"""Zero-Copy PagedAttention Qwen2/Qwen2.5 Execution Engine backed by CUDAPagedKVOffloader.

Directly binds weights from any HuggingFace ``Qwen2ForCausalLM`` (e.g., ``Qwen/Qwen2.5-1.5B-Instruct``
or ``Qwen/Qwen2.5-3B-Instruct``) with ZERO weight duplication and executes all attention layers
directly against Kestrel's block-indexed physical KV pool (``CUDAPagedKVOffloader.hbm_pool``):

- **Zero DynamicCache duplication**: KV states live exclusively in ``hbm_pool`` (Tier-1 GPU)
  and ``host_pool`` (Tier-2 page-locked Host DRAM).
- **Genuine HBM slot reclamation during tool pauses**: ``offload_sequence_async`` +
  ``finish_offload_and_free_hbm`` returns physical HBM block slots back to ``_free_hbm_slots``
  so other concurrent agent sessions reuse the exact same HBM memory without OOM.
- **Relocation-transparent predictive H2D prefetch**: ``prefetch_sequence_async`` allocates
  fresh HBM slots (potentially completely different from pre-offload slots), launches coalesced
  non-blocking H2D DMA on ``h2d_stream``, updates ``block_table``, and synchronizes on the GPU
  compute stream via ``wait_event`` with bit-exact continuation logits.
"""

from __future__ import annotations

import math
import time
from collections import deque
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
from torch import nn

from kestrel.decoding.constrained_decoder import ConstrainedDecoder
from kestrel.decoding.tokenizer import TokenizerProtocol
from kestrel.engine.paged_attention import (
    paged_attention_decode,
    paged_attention_prefill,
    store_kv_to_paged_cache,
    triton_paged_attention_available,
)
from kestrel.kv.cuda_offload import CUDAPagedKVOffloader


class KestrelOOMError(RuntimeError):
    """Raised when the physical HBM KV block pool has insufficient free blocks for admission."""


def _prof_ctx(name: str):
    if hasattr(torch, "profiler") and hasattr(torch.profiler, "record_function"):
        return torch.profiler.record_function(name)
    return nullcontext()


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply NeoX rotary embeddings to packed ``q [T, H_q, D]`` and ``k [T, H_kv, D]``."""
    # cos, sin: [T, 1, D]
    q_embed = (q * cos) + (_rotate_half(q) * sin)
    k_embed = (k * cos) + (_rotate_half(k) * sin)
    return q_embed, k_embed


@dataclass
class PagedSequenceState:
    """Physical KV residency and block table state for one live sequence."""

    seq_id: str
    token_ids: list[int] = field(default_factory=list)
    hbm_block_table: list[int] = field(default_factory=list)
    host_block_table: list[int] = field(default_factory=list)
    tier: str = "empty"  # empty | hbm_active | offloading | host_pinned | prefetching | evicted
    pending_d2h_tid: int | None = None
    pending_h2d_tid: int | None = None
    last_compute_event: Any | None = None

    @property
    def context_len(self) -> int:
        return len(self.token_ids)


@dataclass
class PagedGenerationResult:
    """Real wall-clock generation telemetry from KestrelPagedQwenEngine."""

    output_text: str
    output_token_ids: list[int]
    total_tokens: int
    model_forward_calls: int
    jump_forward_events: int
    jump_forward_tokens: int
    prefill_ms: float
    decode_ms: float
    wall_ms: float
    step_reduction_pct: float
    used_triton: bool


class KestrelPagedQwenEngine:
    """Zero-copy PagedAttention execution runtime for HuggingFace Qwen2/Qwen2.5 models."""

    def __init__(
        self,
        hf_model: nn.Module,
        *,
        num_hbm_blocks: int,
        num_host_blocks: int,
        block_size: int = 16,
        device: str | torch.device | None = None,
        dtype: torch.dtype | None = None,
        use_triton: bool = True,
    ) -> None:
        self.hf_model = hf_model
        self.hf_model.eval()
        self.cfg = hf_model.config

        first_param = next(hf_model.parameters())
        self.device = torch.device(device) if device is not None else first_param.device
        self.dtype = dtype if dtype is not None else first_param.dtype
        if first_param.device != self.device or first_param.dtype != self.dtype:
            self.hf_model.to(device=self.device, dtype=self.dtype)

        self.num_layers = int(self.cfg.num_hidden_layers)
        self.num_heads = int(self.cfg.num_attention_heads)
        self.num_kv_heads = int(self.cfg.num_key_value_heads)
        self.hidden_size = int(self.cfg.hidden_size)
        self.head_dim = int(getattr(self.cfg, "head_dim", self.hidden_size // self.num_heads))
        self.vocab_size = int(self.cfg.vocab_size)
        self.block_size = int(block_size)
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.use_triton = bool(use_triton and triton_paged_attention_available(self.device))

        # Bind model submodules zero-copy
        self.embed_tokens = hf_model.model.embed_tokens
        self.layers = hf_model.model.layers
        self.norm = hf_model.model.norm
        self.rotary_emb = hf_model.model.rotary_emb
        self.lm_head = hf_model.lm_head

        # Authoritative physical two-tier KV block pool (no second DynamicCache!)
        self.offloader = CUDAPagedKVOffloader(
            num_hbm_blocks=num_hbm_blocks,
            num_host_blocks=num_host_blocks,
            num_layers=self.num_layers,
            num_kv_heads=self.num_kv_heads,
            block_size=self.block_size,
            head_dim=self.head_dim,
            dtype=self.dtype,
            device=self.device,
        )

        self._free_hbm_slots: deque[int] = deque(range(num_hbm_blocks))
        self._free_host_slots: deque[int] = deque(range(num_host_blocks))
        self._sequences: dict[str, PagedSequenceState] = {}
        self._next_transfer_id = 1

    @classmethod
    def from_pretrained(
        cls,
        model_id: str = "Qwen/Qwen2.5-1.5B-Instruct",
        *,
        num_hbm_blocks: int = 512,
        num_host_blocks: int = 2048,
        block_size: int = 16,
        device: str = "auto",
        dtype: str = "auto",
        use_triton: bool = True,
    ) -> tuple[KestrelPagedQwenEngine, Any]:
        """Load a real HuggingFace Qwen2/Qwen2.5 model + tokenizer into KestrelPagedQwenEngine."""
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if device == "auto":
            resolved_dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            resolved_dev = torch.device(device)

        if dtype == "auto":
            resolved_dtype = torch.float16 if resolved_dev.type == "cuda" else torch.float32
        elif dtype == "fp16":
            resolved_dtype = torch.float16
        elif dtype == "bf16":
            resolved_dtype = torch.bfloat16
        else:
            resolved_dtype = torch.float32

        hf_tok = AutoTokenizer.from_pretrained(model_id)
        try:
            hf_model = AutoModelForCausalLM.from_pretrained(model_id, dtype=resolved_dtype)
        except TypeError:
            hf_model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=resolved_dtype)
        hf_model.to(resolved_dev)
        engine = cls(
            hf_model,
            num_hbm_blocks=num_hbm_blocks,
            num_host_blocks=num_host_blocks,
            block_size=block_size,
            device=resolved_dev,
            dtype=resolved_dtype,
            use_triton=use_triton,
        )
        return engine, hf_tok

    # ------------------------------------------------------------------
    # Physical Block Slot Allocation & Pool Telemetry
    # ------------------------------------------------------------------
    @property
    def free_hbm_blocks(self) -> int:
        return len(self._free_hbm_slots)

    @property
    def used_hbm_blocks(self) -> int:
        return self.offloader.num_hbm_blocks - len(self._free_hbm_slots)

    @property
    def free_host_blocks(self) -> int:
        return len(self._free_host_slots)

    @property
    def used_host_blocks(self) -> int:
        return self.offloader.num_host_blocks - len(self._free_host_slots)

    def get_sequence(self, seq_id: str) -> PagedSequenceState | None:
        return self._sequences.get(seq_id)

    def _alloc_hbm_slots(self, count: int) -> list[int]:
        if count <= 0:
            return []
        if len(self._free_hbm_slots) < count:
            raise KestrelOOMError(
                f"HBM KV pool exhausted: requested {count} blocks, only {len(self._free_hbm_slots)} free "
                f"(capacity={self.offloader.num_hbm_blocks}, active_seqs={len(self._sequences)})"
            )
        return [self._free_hbm_slots.popleft() for _ in range(count)]

    def _free_hbm_slot_list(self, slots: list[int]) -> None:
        for s in slots:
            self._free_hbm_slots.append(s)

    def _alloc_host_slots(self, count: int) -> list[int]:
        if count <= 0:
            return []
        if len(self._free_host_slots) < count:
            raise KestrelOOMError(
                f"Pinned Host KV pool exhausted: requested {count} blocks, only {len(self._free_host_slots)} free"
            )
        return [self._free_host_slots.popleft() for _ in range(count)]

    def _free_host_slot_list(self, slots: list[int]) -> None:
        for s in slots:
            self._free_host_slots.append(s)

    def _ensure_hbm_blocks_for_len(self, state: PagedSequenceState, target_len: int) -> None:
        needed_blocks = (target_len + self.block_size - 1) // self.block_size
        delta = needed_blocks - len(state.hbm_block_table)
        if delta > 0:
            state.hbm_block_table.extend(self._alloc_hbm_slots(delta))

    def _build_slot_mapping(self, block_table: list[int], start_pos: int, length: int) -> torch.Tensor:
        slots = [
            block_table[(start_pos + i) // self.block_size] * self.block_size
            + ((start_pos + i) % self.block_size)
            for i in range(length)
        ]
        return torch.tensor(slots, dtype=torch.int64, device=self.device)

    # ------------------------------------------------------------------
    # Core Paged Transformer Forward (Zero DynamicCache, Direct hbm_pool)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def _forward_packed(
        self,
        packed_input_ids: torch.Tensor,  # [total_tokens]
        packed_positions: torch.Tensor,  # [total_tokens]
        slot_mapping: torch.Tensor,  # [total_tokens]
        block_tables: torch.Tensor,  # [num_seqs, max_blocks]
        context_lens: torch.Tensor,  # [num_seqs]
        *,
        is_decode: bool,
        query_starts: torch.Tensor | None = None,
        query_lens: torch.Tensor | None = None,
        max_q_len: int | None = None,
        return_last_only: bool = True,
    ) -> torch.Tensor:
        """Run all Qwen2 transformer layers directly against ``self.offloader.hbm_pool``."""
        with _prof_ctx("kestrel_qwen_decode" if is_decode else "kestrel_qwen_prefill"):
            hidden = self.embed_tokens(packed_input_ids)  # [T, hidden_size]
            total_tokens = int(packed_input_ids.shape[0])

            # Compute exact HuggingFace Qwen2 rotary cos/sin for packed positions
            cos, sin = self.rotary_emb(hidden.unsqueeze(0), packed_positions.unsqueeze(0))
            cos = cos.squeeze(0).unsqueeze(1)  # [T, 1, head_dim]
            sin = sin.squeeze(0).unsqueeze(1)  # [T, 1, head_dim]

            for layer_idx, layer in enumerate(self.layers):
                residual = hidden
                normed = layer.input_layernorm(hidden)
                attn = layer.self_attn

                q = attn.q_proj(normed).view(total_tokens, self.num_heads, self.head_dim)
                k = attn.k_proj(normed).view(total_tokens, self.num_kv_heads, self.head_dim)
                v = attn.v_proj(normed).view(total_tokens, self.num_kv_heads, self.head_dim)

                q, k = _apply_rotary_pos_emb(q, k, cos, sin)

                k_cache, v_cache = self.offloader.layer_kv_cache(layer_idx)
                store_kv_to_paged_cache(
                    k, v, k_cache, v_cache, slot_mapping, use_triton=self.use_triton
                )

                if is_decode:
                    attn_out = paged_attention_decode(
                        q,
                        k_cache,
                        v_cache,
                        block_tables,
                        context_lens,
                        scale=self.scale,
                        use_triton=self.use_triton,
                    )
                else:
                    assert query_starts is not None and query_lens is not None
                    attn_out = paged_attention_prefill(
                        q,
                        k_cache,
                        v_cache,
                        block_tables,
                        context_lens,
                        query_starts,
                        query_lens,
                        scale=self.scale,
                        use_triton=self.use_triton,
                        max_q_len=max_q_len,
                    )

                attn_out = attn_out.reshape(total_tokens, self.num_heads * self.head_dim)
                hidden = residual + attn.o_proj(attn_out)

                residual = hidden
                hidden = residual + layer.mlp(layer.post_attention_layernorm(hidden))

            if return_last_only and not is_decode and query_starts is not None and query_lens is not None:
                last_indices = (query_starts + query_lens - 1).to(dtype=torch.long)
                hidden = hidden[last_indices]

            hidden = self.norm(hidden)
            return self.lm_head(hidden)

    # ------------------------------------------------------------------
    # Sequence Prefill, Incremental Append (Resume / Jump-Forward) & Decode
    # ------------------------------------------------------------------
    @torch.no_grad()
    def prefill_sequence(
        self,
        seq_id: str,
        token_ids: list[int],
        *,
        return_all_logits: bool = False,
    ) -> torch.Tensor:
        """Allocate physical HBM blocks and prefill a fresh sequence (or recompute after eviction)."""
        if not token_ids:
            raise ValueError("token_ids cannot be empty")
        if seq_id in self._sequences:
            self.release_sequence(seq_id)

        state = PagedSequenceState(seq_id=seq_id, tier="hbm_active")
        self._ensure_hbm_blocks_for_len(state, len(token_ids))
        state.token_ids = list(token_ids)
        self._sequences[seq_id] = state

        inp = torch.tensor(token_ids, dtype=torch.long, device=self.device)
        pos = torch.arange(0, len(token_ids), dtype=torch.long, device=self.device)
        slot_map = self._build_slot_mapping(state.hbm_block_table, 0, len(token_ids))
        bt = torch.tensor([state.hbm_block_table], dtype=torch.int32, device=self.device)
        ctx = torch.tensor([len(token_ids)], dtype=torch.int32, device=self.device)
        q_starts = torch.tensor([0], dtype=torch.int32, device=self.device)
        q_lens = torch.tensor([len(token_ids)], dtype=torch.int32, device=self.device)

        out = self._forward_packed(
            inp,
            pos,
            slot_map,
            bt,
            ctx,
            is_decode=False,
            query_starts=q_starts,
            query_lens=q_lens,
            max_q_len=len(token_ids),
            return_last_only=not return_all_logits,
        )
        if self.offloader.is_cuda:
            ev = torch.cuda.Event()
            ev.record(torch.cuda.current_stream(self.device))
            state.last_compute_event = ev
        return out

    @torch.no_grad()
    def append_and_prefill(
        self,
        seq_id: str,
        new_token_ids: list[int],
        *,
        return_all_logits: bool = False,
    ) -> torch.Tensor:
        """Append tokens (tool observations or Jump-Forward chunks) reusing paged KV in HBM."""
        if not new_token_ids:
            raise ValueError("new_token_ids cannot be empty")
        state = self._sequences.get(seq_id)
        if state is None or state.tier == "evicted":
            full = (list(state.token_ids) if state else []) + list(new_token_ids)
            return self.prefill_sequence(seq_id, full, return_all_logits=return_all_logits)

        if state.tier == "host_pinned":
            self.prefetch_sequence_async(seq_id)
        if state.tier == "prefetching":
            self.wait_prefetch_on_compute_stream(seq_id)
        if state.tier == "offloading":
            # Early tool return before D2H finished: HBM blocks are still intact!
            if state.pending_d2h_tid is not None:
                self.offloader.synchronize_batch(state.pending_d2h_tid)
                state.pending_d2h_tid = None
            state.tier = "hbm_active"

        past_len = len(state.token_ids)
        new_total = past_len + len(new_token_ids)
        self._ensure_hbm_blocks_for_len(state, new_total)
        state.token_ids.extend(new_token_ids)
        state.tier = "hbm_active"

        inp = torch.tensor(new_token_ids, dtype=torch.long, device=self.device)
        pos = torch.arange(past_len, new_total, dtype=torch.long, device=self.device)
        slot_map = self._build_slot_mapping(state.hbm_block_table, past_len, len(new_token_ids))
        bt = torch.tensor([state.hbm_block_table], dtype=torch.int32, device=self.device)
        ctx = torch.tensor([new_total], dtype=torch.int32, device=self.device)
        q_starts = torch.tensor([0], dtype=torch.int32, device=self.device)
        q_lens = torch.tensor([len(new_token_ids)], dtype=torch.int32, device=self.device)

        out = self._forward_packed(
            inp,
            pos,
            slot_map,
            bt,
            ctx,
            is_decode=False,
            query_starts=q_starts,
            query_lens=q_lens,
            max_q_len=len(new_token_ids),
            return_last_only=not return_all_logits,
        )
        if self.offloader.is_cuda:
            ev = torch.cuda.Event()
            ev.record(torch.cuda.current_stream(self.device))
            state.last_compute_event = ev
        return out

    @torch.no_grad()
    def decode_step(self, seq_id: str, next_token_id: int) -> torch.Tensor:
        """Single-sequence single-token PagedAttention decode step."""
        return self.decode_batch([seq_id], [next_token_id])

    @torch.no_grad()
    def decode_batch(self, seq_ids: list[str], next_token_ids: list[int]) -> torch.Tensor:
        """Batched multi-sequence PagedAttention decode across non-contiguous physical block tables."""
        assert len(seq_ids) == len(next_token_ids) and len(seq_ids) > 0
        positions: list[int] = []
        slots: list[int] = []
        ctx_lens: list[int] = []
        tables: list[list[int]] = []

        for sid, tid in zip(seq_ids, next_token_ids):
            state = self._sequences[sid]
            if state.tier == "host_pinned":
                self.prefetch_sequence_async(sid)
            if state.tier == "prefetching":
                self.wait_prefetch_on_compute_stream(sid)
            pos = len(state.token_ids)
            new_len = pos + 1
            self._ensure_hbm_blocks_for_len(state, new_len)
            state.token_ids.append(tid)
            state.tier = "hbm_active"

            phys_blk = state.hbm_block_table[pos // self.block_size]
            blk_off = pos % self.block_size
            positions.append(pos)
            slots.append(phys_blk * self.block_size + blk_off)
            ctx_lens.append(new_len)
            tables.append(state.hbm_block_table)

        max_blks = max(len(bt) for bt in tables)
        padded_bt = [bt + [0] * (max_blks - len(bt)) for bt in tables]

        inp = torch.tensor(next_token_ids, dtype=torch.long, device=self.device)
        pos_t = torch.tensor(positions, dtype=torch.long, device=self.device)
        slot_t = torch.tensor(slots, dtype=torch.int64, device=self.device)
        bt_t = torch.tensor(padded_bt, dtype=torch.int32, device=self.device)
        ctx_t = torch.tensor(ctx_lens, dtype=torch.int32, device=self.device)

        out = self._forward_packed(
            inp,
            pos_t,
            slot_t,
            bt_t,
            ctx_t,
            is_decode=True,
        )
        if self.offloader.is_cuda:
            ev = torch.cuda.Event()
            ev.record(torch.cuda.current_stream(self.device))
            for sid in seq_ids:
                self._sequences[sid].last_compute_event = ev
        return out

    # ------------------------------------------------------------------
    # Tool-Pause Dual-Stream Async KV Offload, HBM Free & Predictive Prefetch
    # ------------------------------------------------------------------
    def offload_sequence_async(self, seq_id: str) -> int:
        """Start coalesced non-blocking D2H offload of a paused sequence's physical KV blocks."""
        state = self._sequences[seq_id]
        if state.tier == "host_pinned":
            return 0
        if not state.hbm_block_table:
            state.tier = "host_pinned"
            return 0

        n_blocks = len(state.hbm_block_table)
        # Reuse existing host shadow slots when length matches, or reallocate cleanly
        if len(state.host_block_table) != n_blocks:
            if state.host_block_table:
                self._free_host_slot_list(state.host_block_table)
            state.host_block_table = self._alloc_host_slots(n_blocks)

        tid = self._next_transfer_id
        self._next_transfer_id += 1
        compute_stream = (
            torch.cuda.current_stream(self.device)
            if (self.offloader.is_cuda and state.last_compute_event is None)
            else None
        )
        self.offloader.offload_blocks_async(
            tid,
            state.hbm_block_table,
            state.host_block_table,
            compute_stream=compute_stream,
            ready_event=state.last_compute_event,
        )
        state.pending_d2h_tid = tid
        state.tier = "offloading"
        return tid

    def finish_offload_and_free_hbm(self, seq_id: str, *, synchronize: bool = True) -> int:
        """Complete D2H offload and IMMEDIATELY return physical HBM slots to the free pool."""
        state = self._sequences[seq_id]
        if state.tier != "offloading":
            return 0
        if state.pending_d2h_tid is not None:
            if synchronize:
                self.offloader.synchronize_batch(state.pending_d2h_tid)
            else:
                tr = self.offloader._in_flight_batches.get(state.pending_d2h_tid)
                if tr is not None and tr.cuda_event is not None and not tr.cuda_event.query():
                    return 0
                self.offloader._in_flight_batches.pop(state.pending_d2h_tid, None)
            state.pending_d2h_tid = None

        freed = len(state.hbm_block_table)
        self._free_hbm_slot_list(state.hbm_block_table)
        state.hbm_block_table = []
        state.tier = "host_pinned"
        return freed

    def prefetch_sequence_async(self, seq_id: str) -> int:
        """Allocate fresh HBM slots and launch coalesced non-blocking H2D prefetch on ``h2d_stream``."""
        state = self._sequences[seq_id]
        if state.tier == "hbm_active":
            return 0
        if state.tier == "offloading":
            self.finish_offload_and_free_hbm(seq_id, synchronize=True)
        if state.tier == "prefetching":
            return state.pending_h2d_tid or 0
        if state.tier != "host_pinned" or not state.host_block_table:
            raise RuntimeError(f"Sequence {seq_id!r} is not offloaded in host_pinned tier (tier={state.tier})")

        new_hbm_slots = self._alloc_hbm_slots(len(state.host_block_table))
        tid = self._next_transfer_id
        self._next_transfer_id += 1
        self.offloader.prefetch_blocks_async(tid, state.host_block_table, new_hbm_slots)
        state.hbm_block_table = new_hbm_slots
        state.pending_h2d_tid = tid
        state.tier = "prefetching"
        return tid

    def wait_prefetch_on_compute_stream(
        self,
        seq_id: str,
        *,
        release_host_shadow: bool = False,
    ) -> None:
        """Insert GPU-side stream wait (zero CPU stall) before resuming attention on prefetched KV."""
        state = self._sequences[seq_id]
        if state.pending_h2d_tid is not None:
            self.offloader.wait_batch_on_compute_stream(state.pending_h2d_tid)
            if not self.offloader.is_cuda:
                self.offloader.synchronize_batch(state.pending_h2d_tid)
            state.pending_h2d_tid = None
        state.tier = "hbm_active"
        if release_host_shadow and state.host_block_table:
            self._free_host_slot_list(state.host_block_table)
            state.host_block_table = []

    def evict_sequence_hbm(self, seq_id: str) -> int:
        """EVICT baseline: drop HBM slots (and any Host shadow) forcing full recompute on resume."""
        state = self._sequences[seq_id]
        if state.pending_d2h_tid is not None:
            self.offloader.synchronize_batch(state.pending_d2h_tid)
            state.pending_d2h_tid = None
        if state.pending_h2d_tid is not None:
            self.offloader.synchronize_batch(state.pending_h2d_tid)
            state.pending_h2d_tid = None
        freed = len(state.hbm_block_table)
        self._free_hbm_slot_list(state.hbm_block_table)
        self._free_host_slot_list(state.host_block_table)
        state.hbm_block_table = []
        state.host_block_table = []
        state.tier = "evicted"
        return freed

    def release_sequence(self, seq_id: str) -> int:
        """Completely release a finished sequence's HBM and Host physical slots."""
        state = self._sequences.pop(seq_id, None)
        if state is None:
            return 0
        if state.pending_d2h_tid is not None:
            self.offloader.synchronize_batch(state.pending_d2h_tid)
        if state.pending_h2d_tid is not None:
            self.offloader.synchronize_batch(state.pending_h2d_tid)
        freed = len(state.hbm_block_table)
        self._free_hbm_slot_list(state.hbm_block_table)
        self._free_host_slot_list(state.host_block_table)
        return freed

    def verify_slot_invariants(self) -> None:
        """Assert strict physical slot exclusivity and zero leaks across HBM and Host pools."""
        seen_hbm: set[int] = set()
        seen_host: set[int] = set()
        for state in self._sequences.values():
            for s in state.hbm_block_table:
                assert s not in seen_hbm, f"Duplicate HBM slot {s}"
                seen_hbm.add(s)
            for s in state.host_block_table:
                assert s not in seen_host, f"Duplicate Host slot {s}"
                seen_host.add(s)
        free_hbm = set(self._free_hbm_slots)
        free_host = set(self._free_host_slots)
        assert len(free_hbm) == len(self._free_hbm_slots), "Duplicate slot in _free_hbm_slots"
        assert len(free_host) == len(self._free_host_slots), "Duplicate slot in _free_host_slots"
        assert seen_hbm.isdisjoint(free_hbm), "HBM slot simultaneously allocated and free"
        assert seen_host.isdisjoint(free_host), "Host slot simultaneously allocated and free"
        assert len(seen_hbm) + len(free_hbm) == self.offloader.num_hbm_blocks
        assert len(seen_host) + len(free_host) == self.offloader.num_host_blocks

    # ------------------------------------------------------------------
    # High-Level Constrained (Jump-Forward) & Free-Form Generation APIs
    # ------------------------------------------------------------------
    @torch.no_grad()
    def generate_constrained(
        self,
        seq_id: str,
        prompt_ids: list[int],
        tokenizer: TokenizerProtocol,
        schema: dict[str, Any],
        *,
        max_new_tokens: int = 96,
        enable_jump_forward: bool = True,
        continue_existing: bool = False,
        decoder: ConstrainedDecoder | None = None,
    ) -> PagedGenerationResult:
        """Generate strict JSON-Schema output with PagedAttention + Jump-Forward chunked prefill."""
        dec = decoder or ConstrainedDecoder(schema, tokenizer)
        state = dec.dfa.start_state

        if self.offloader.is_cuda:
            torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()

        if continue_existing and seq_id in self._sequences:
            logits_t = self.append_and_prefill(seq_id, prompt_ids)
        else:
            logits_t = self.prefill_sequence(seq_id, prompt_ids)
        if self.offloader.is_cuda:
            torch.cuda.synchronize(self.device)
        t_after_prefill = time.perf_counter()

        last_logits = logits_t[-1].float().cpu().numpy()
        forward_calls = 1
        generated: list[int] = []
        jf_events = 0
        jf_tokens = 0

        while len(generated) < max_new_tokens:
            if enable_jump_forward:
                jf = dec.try_jump_forward(state)
                if jf.jumped and jf.forced_token_ids:
                    generated.extend(jf.forced_token_ids)
                    state = jf.new_state
                    jf_events += 1
                    jf_tokens += len(jf.forced_token_ids)
                    if dec.dfa.is_accepting(state) and not dec.dfa.transitions.get(state):
                        # Still commit forced tokens into KV cache if conversation continues
                        self.append_and_prefill(seq_id, jf.forced_token_ids)
                        forward_calls += 1
                        break
                    logits_t = self.append_and_prefill(seq_id, jf.forced_token_ids)
                    last_logits = logits_t[-1].float().cpu().numpy()
                    forward_calls += 1
                    continue

            if dec.dfa.is_accepting(state) and not dec.dfa.transitions.get(state):
                break

            masked = dec.apply_logit_mask(last_logits, state)
            next_tid = int(np.argmax(masked))
            if not np.isfinite(masked[next_tid]) or next_tid == tokenizer.eos_token_id:
                break

            piece = tokenizer.id_to_piece(next_tid)
            nxt_state = dec.dfa.step_string(state, piece)
            if nxt_state is None:
                break
            generated.append(next_tid)
            state = nxt_state

            if dec.dfa.is_accepting(state) and not dec.dfa.transitions.get(state):
                self.decode_step(seq_id, next_tid)
                forward_calls += 1
                break

            logits_t = self.decode_step(seq_id, next_tid)
            last_logits = logits_t[-1].float().cpu().numpy()
            forward_calls += 1

        if self.offloader.is_cuda:
            torch.cuda.synchronize(self.device)
        t_end = time.perf_counter()
        wall_ms = (t_end - t0) * 1000.0
        prefill_ms = (t_after_prefill - t0) * 1000.0
        decode_ms = (t_end - t_after_prefill) * 1000.0
        total_toks = len(generated)
        decode_calls = max(0, forward_calls - 1)
        reduction_pct = (1.0 - decode_calls / max(total_toks, 1)) * 100.0

        return PagedGenerationResult(
            output_text=tokenizer.decode(generated),
            output_token_ids=generated,
            total_tokens=total_toks,
            model_forward_calls=forward_calls,
            jump_forward_events=jf_events,
            jump_forward_tokens=jf_tokens,
            prefill_ms=round(prefill_ms, 3),
            decode_ms=round(decode_ms, 3),
            wall_ms=round(wall_ms, 3),
            step_reduction_pct=round(max(0.0, reduction_pct), 2),
            used_triton=self.use_triton,
        )

    @torch.no_grad()
    def generate_text(
        self,
        seq_id: str,
        prompt_ids: list[int],
        tokenizer: TokenizerProtocol,
        *,
        max_new_tokens: int = 128,
        temperature: float = 0.0,
        stop_token_ids: set[int] | None = None,
        continue_existing: bool = False,
        on_token: Callable[[int, str], None] | None = None,
    ) -> PagedGenerationResult:
        """Generate free-form text using PagedAttention KV cache (supports multi-turn resume)."""
        stops = set(stop_token_ids or set())
        stops.add(tokenizer.eos_token_id)

        if self.offloader.is_cuda:
            torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()

        if continue_existing and seq_id in self._sequences:
            logits_t = self.append_and_prefill(seq_id, prompt_ids)
        else:
            logits_t = self.prefill_sequence(seq_id, prompt_ids)
        if self.offloader.is_cuda:
            torch.cuda.synchronize(self.device)
        t_after_prefill = time.perf_counter()

        generated: list[int] = []
        forward_calls = 1
        cur_logits = logits_t[-1].float()

        for _ in range(max_new_tokens):
            if temperature <= 1e-5:
                next_tid = int(torch.argmax(cur_logits).item())
            else:
                probs = torch.softmax(cur_logits / temperature, dim=-1)
                next_tid = int(torch.multinomial(probs, num_samples=1).item())
            if next_tid in stops:
                break
            generated.append(next_tid)
            if on_token is not None:
                on_token(next_tid, tokenizer.id_to_piece(next_tid))
            if len(generated) >= max_new_tokens:
                break
            logits_t = self.decode_step(seq_id, next_tid)
            cur_logits = logits_t[-1].float()
            forward_calls += 1

        if self.offloader.is_cuda:
            torch.cuda.synchronize(self.device)
        t_end = time.perf_counter()
        return PagedGenerationResult(
            output_text=tokenizer.decode(generated),
            output_token_ids=generated,
            total_tokens=len(generated),
            model_forward_calls=forward_calls,
            jump_forward_events=0,
            jump_forward_tokens=0,
            prefill_ms=round((t_after_prefill - t0) * 1000.0, 3),
            decode_ms=round((t_end - t_after_prefill) * 1000.0, 3),
            wall_ms=round((t_end - t0) * 1000.0, 3),
            step_reduction_pct=0.0,
            used_triton=self.use_triton,
        )
