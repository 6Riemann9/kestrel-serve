"""Zero-Copy PagedAttention Qwen2/Qwen2.5 Execution Engine backed by CUDAPagedKVOffloader.

Directly binds weights from any HuggingFace ``Qwen2ForCausalLM`` (e.g., ``Qwen/Qwen2.5-1.5B-Instruct``
or ``Qwen/Qwen2.5-3B-Instruct``) with ZERO weight duplication and executes all attention layers
directly against Kestrel's block-indexed physical KV pool (``CUDAPagedKVOffloader.hbm_pool``):

- **Native-Speed Full Prefill + Split-KV FlashDecoding**: Cold full prefills store KV into
  ``hbm_pool`` and dispatch fused ``F.scaled_dot_product_attention`` for full Tensor Core throughput;
  incremental tool-resume, prefix-cached continuation, Jump-Forward, and decode use 2-stage
  Split-KV Triton PagedAttention kernels.
- **Physical HBM Radix Prefix Cache + CoW Fork**: Sealed full blocks are indexed by chained
  ``blake2b`` prefix hashes with O(1) LRU eviction, zero-recompute cross-request prefix hits,
  zero-copy ``fork_sequence()`` for Parallel DAG / Best-of-N branches, and automatic shared-prefix
  protection during tool-pause offloading.
- **Non-Blocking 3-Stream Offload & Predictive Prefetch**: Supports non-blocking ``cuda_event.query()``
  slot reclamation (never stalling the serving loop), early-tool-return cancellation, and
  relocation-transparent H2D prefetch with bit-exact continuation logits.
- **GPU-Side Constrained Decoding**: ``generate_constrained`` masks logits directly on device
  via ``ConstrainedDecoder.select_next_token_torch`` (single 4-byte int sync, zero full-vocab D2H).
"""

from __future__ import annotations

import math
import time
from collections import OrderedDict, deque
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import nn

from kestrel.decoding.constrained_decoder import ConstrainedDecoder
from kestrel.decoding.tokenizer import TokenizerProtocol
from kestrel.engine.paged_attention import (
    paged_attention_decode,
    paged_attention_prefill,
    sdpa_full_prefill,
    store_kv_to_paged_cache,
    triton_paged_attention_available,
)
from kestrel.kv.block import compute_next_block_hash
from kestrel.kv.cuda_offload import CUDAPagedKVOffloader


class KestrelOOMError(RuntimeError):
    """Raised when the physical HBM KV block pool has insufficient free + evictable blocks."""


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
    q_embed = (q * cos) + (_rotate_half(q) * sin)
    k_embed = (k * cos) + (_rotate_half(k) * sin)
    return q_embed, k_embed


def resolve_torch_dtype(dtype: str | torch.dtype, device: torch.device) -> torch.dtype:
    """Resolve user-provided dtype string cleanly (supporting both fp16 and float16 aliases)."""
    if isinstance(dtype, torch.dtype):
        return dtype
    key = str(dtype).strip().lower()
    if key == "auto":
        return torch.float16 if device.type == "cuda" else torch.float32
    if key in ("fp16", "float16", "half"):
        return torch.float16
    if key in ("bf16", "bfloat16"):
        return torch.bfloat16
    if key in ("fp32", "float32", "float"):
        return torch.float32
    raise ValueError(
        f"Unsupported dtype {dtype!r}; expected one of: auto, float16/fp16, bfloat16/bf16, float32/fp32"
    )


@dataclass
class PhysPrefixEntry:
    """One sealed full KV block cached in physical HBM for cross-request Radix prefix sharing."""

    block_hash: int
    hbm_slot: int
    token_ids: tuple[int, ...]
    ref_count: int = 0


@dataclass
class PagedSequenceState:
    """Physical KV residency and block table state for one live sequence."""

    seq_id: str
    token_ids: list[int] = field(default_factory=list)
    hbm_block_table: list[int] = field(default_factory=list)
    # Parallel to hbm_block_table: chained blake2b hash if bound to _prefix_entries, else None
    prefix_hashes: list[int | None] = field(default_factory=list)
    # Number of leading shared prefix blocks kept pinned in HBM while private suffix is offloaded
    pinned_prefix_blocks: int = 0
    host_block_table: list[int] = field(default_factory=list)
    tier: str = "empty"  # empty | hbm_active | offloading | host_pinned | prefetching | evicted
    pending_d2h_tid: int | None = None
    pending_h2d_tid: int | None = None
    last_compute_event: Any | None = None
    last_prefix_hit_blocks: int = 0

    @property
    def context_len(self) -> int:
        return len(self.token_ids)


@dataclass
class _GraphHostStage:
    """One slot in a pinned CPU staging ring preventing async H2D overwrite races."""

    input_ids: torch.Tensor
    positions: torch.Tensor
    slot_mapping: torch.Tensor
    block_tables: torch.Tensor
    context_lens: torch.Tensor
    copy_event: Any  # torch.cuda.Event
    in_use: bool = False


@dataclass
class _DecodeGraphBucket:
    """Captured static-shape CUDA Graph and multi-slot pinned staging ring for one batch size."""

    batch_size: int
    max_blocks: int
    max_context_len: int
    num_splits: int
    graph: Any  # torch.cuda.CUDAGraph
    # GPU static input/output tensors
    input_ids: torch.Tensor
    positions: torch.Tensor
    slot_mapping: torch.Tensor
    block_tables: torch.Tensor
    context_lens: torch.Tensor
    static_logits: torch.Tensor
    # Strong references to the RoPE tables captured inside the graph (prevents UAF)
    captured_cos_cache: torch.Tensor
    captured_sin_cache: torch.Tensor
    # 4-slot pinned CPU staging ring (eliminates CPU/GPU overwrite race on back-to-back steps)
    stages: list[_GraphHostStage]
    stage_idx: int = 0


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
    prefix_hit_blocks: int = 0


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
        dtype: str | torch.dtype | None = None,
        use_triton: bool = True,
        enable_prefix_cache: bool = True,
    ) -> None:
        self.hf_model = hf_model
        self.hf_model.eval()
        self.cfg = hf_model.config

        first_param = next(hf_model.parameters())
        self.device = torch.device(device) if device is not None else first_param.device
        self.dtype = (
            resolve_torch_dtype(dtype, self.device) if dtype is not None else first_param.dtype
        )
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
        self.enable_prefix_cache = bool(enable_prefix_cache)

        # Bind model submodules zero-copy
        self.embed_tokens = hf_model.model.embed_tokens
        self.layers = hf_model.model.layers
        self.norm = hf_model.model.norm
        self.rotary_emb = hf_model.model.rotary_emb
        self.lm_head = hf_model.lm_head

        # Authoritative physical two-tier KV block pool (zero duplicate DynamicCache)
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

        # Physical HBM Radix Prefix Cache (chained blake2b hash -> PhysPrefixEntry) + O(1) LRU
        self._prefix_entries: dict[int, PhysPrefixEntry] = {}
        self._prefix_lru: OrderedDict[int, int] = OrderedDict()  # ref_count==0 hashes -> hbm_slot
        self._dirty_added_hashes: set[int] = set()
        self._dirty_removed_hashes: set[int] = set()
        self.prefix_cache_hits_blocks = 0
        self.prefix_cache_evictions = 0

        # Orphaned in-flight D2H transfers whose sequences cancelled early and resumed in HBM
        self._orphaned_d2h: list[tuple[int, list[int]]] = []

        # Precomputed static RoPE cos/sin table (CUDA-Graph safe, zero per-step rotary overhead)
        self._rope_cache_len = 0
        self._cos_cache: torch.Tensor | None = None
        self._sin_cache: torch.Tensor | None = None
        init_rope_len = min(int(getattr(self.cfg, "max_position_embeddings", 4096)), 8192)
        self._ensure_rope_cache(max(init_rope_len, num_hbm_blocks * block_size))

        # Static-shape CUDA Graph decode runners keyed by padded batch size
        self._decode_graphs: dict[int, _DecodeGraphBucket] = {}
        self._graph_pool: Any | None = None
        self._graph_max_blocks: int = 0
        self._graph_max_ctx_len: int = 0
        self._graph_num_splits: int = 16
        self._graph_mid_o: torch.Tensor | None = None
        self._graph_mid_lse: torch.Tensor | None = None
        self._graph_attn_out: torch.Tensor | None = None
        self.cuda_graph_replays: int = 0
        self.cuda_graph_capture_ms: float = 0.0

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
        enable_prefix_cache: bool = True,
        enable_cuda_graphs: bool = False,
    ) -> tuple[KestrelPagedQwenEngine, Any]:
        """Load a real HuggingFace Qwen2/Qwen2.5 model + tokenizer into KestrelPagedQwenEngine."""
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if device == "auto":
            resolved_dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            resolved_dev = torch.device(device)

        resolved_dtype = resolve_torch_dtype(dtype, resolved_dev)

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
            enable_prefix_cache=enable_prefix_cache,
        )
        if enable_cuda_graphs and engine.offloader.is_cuda and engine.use_triton:
            engine.capture_decode_graphs()
        return engine, hf_tok

    # ------------------------------------------------------------------
    # Physical Block Slot Allocation, Prefix Cache & Pool Telemetry
    # ------------------------------------------------------------------
    @property
    def free_hbm_blocks(self) -> int:
        return len(self._free_hbm_slots)

    @property
    def evictable_prefix_blocks(self) -> int:
        return len(self._prefix_lru)

    @property
    def allocatable_hbm_blocks(self) -> int:
        return len(self._free_hbm_slots) + len(self._prefix_lru)

    @property
    def used_hbm_blocks(self) -> int:
        return self.offloader.num_hbm_blocks - len(self._free_hbm_slots)

    @property
    def active_hbm_blocks(self) -> int:
        """HBM blocks actively referenced by live/pinned sequences (excluding evictable prefix cache)."""
        return self.offloader.num_hbm_blocks - len(self._free_hbm_slots) - len(self._prefix_lru)

    @property
    def free_host_blocks(self) -> int:
        return len(self._free_host_slots)

    @property
    def used_host_blocks(self) -> int:
        return self.offloader.num_host_blocks - len(self._free_host_slots)

    def get_sequence(self, seq_id: str) -> PagedSequenceState | None:
        return self._sequences.get(seq_id)

    def poll_background_transfers(self) -> dict[str, int]:
        """Non-blocking poll of all in-flight D2H offloads and orphaned cancellations via ``Event.query()``.

        Returns counts of newly freed HBM and Host blocks without stalling the GPU or CPU.
        """
        freed_hbm = 0
        freed_host = 0

        # 1. Reap host slots from cancelled early-return D2H transfers once DMA finishes
        still_orphaned: list[tuple[int, list[int]]] = []
        for tid, host_slots in self._orphaned_d2h:
            tr = self.offloader._in_flight_batches.get(tid)
            if tr is not None and tr.cuda_event is not None and not tr.cuda_event.query():
                still_orphaned.append((tid, host_slots))
                continue
            self.offloader._in_flight_batches.pop(tid, None)
            self._free_host_slot_list(host_slots)
            freed_host += len(host_slots)
        self._orphaned_d2h = still_orphaned

        # 2. Complete any finished non-blocking D2H offloads and return physical HBM slots immediately
        for seq_id, state in list(self._sequences.items()):
            if state.tier == "offloading":
                n = self.finish_offload_and_free_hbm(seq_id, synchronize=False)
                if n > 0:
                    freed_hbm += n

        return {"freed_hbm_blocks": freed_hbm, "freed_host_blocks": freed_host}

    def hbm_prefix_hashes(self) -> set[int]:
        """Return set of all chained prefix block hashes currently resident in physical HBM."""
        return set(self._prefix_entries.keys())

    def drain_prefix_deltas(self) -> tuple[set[int], set[int]]:
        """Consume and clear incremental HBM prefix-hash changes ``(added, removed)`` in O(|delta|)."""
        added = self._dirty_added_hashes
        removed = self._dirty_removed_hashes
        self._dirty_added_hashes = set()
        self._dirty_removed_hashes = set()
        return added, removed

    def _note_prefix_added(self, bhash: int) -> None:
        self._dirty_removed_hashes.discard(bhash)
        self._dirty_added_hashes.add(bhash)

    def _note_prefix_removed(self, bhash: int) -> None:
        self._dirty_added_hashes.discard(bhash)
        self._dirty_removed_hashes.add(bhash)

    def clear_prefix_cache(self) -> int:
        """Evict all unreferenced (ref_count == 0) cached prefix blocks back to the free HBM pool."""
        freed = 0
        while self._prefix_lru:
            bhash, slot = self._prefix_lru.popitem(last=False)
            self._prefix_entries.pop(bhash, None)
            self._note_prefix_removed(bhash)
            self._free_hbm_slots.append(slot)
            freed += 1
            self.prefix_cache_evictions += 1
        return freed

    def _evict_prefix_blocks_lru(self, needed: int) -> int:
        evicted = 0
        while evicted < needed and self._prefix_lru:
            bhash, slot = self._prefix_lru.popitem(last=False)
            entry = self._prefix_entries.pop(bhash, None)
            if entry is not None:
                assert entry.ref_count == 0, "Attempted to evict referenced prefix block"
                self._note_prefix_removed(bhash)
                self._free_hbm_slots.append(slot)
                evicted += 1
                self.prefix_cache_evictions += 1
        return evicted

    def _alloc_hbm_slots(self, count: int) -> list[int]:
        if count <= 0:
            return []
        if len(self._free_hbm_slots) < count:
            self.poll_background_transfers()
        if len(self._free_hbm_slots) < count:
            self._evict_prefix_blocks_lru(count - len(self._free_hbm_slots))
        if len(self._free_hbm_slots) < count:
            raise KestrelOOMError(
                f"HBM KV pool exhausted: requested {count} blocks, only "
                f"{len(self._free_hbm_slots)} free + {len(self._prefix_lru)} evictable "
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
            self.poll_background_transfers()
        if len(self._free_host_slots) < count:
            raise KestrelOOMError(
                f"Pinned Host KV pool exhausted: requested {count} blocks, only {len(self._free_host_slots)} free"
            )
        return [self._free_host_slots.popleft() for _ in range(count)]

    def _free_host_slot_list(self, slots: list[int]) -> None:
        for s in slots:
            self._free_host_slots.append(s)

    def _release_hbm_block_ref(
        self,
        slot: int,
        bhash: int | None,
        *,
        keep_in_prefix_cache: bool = True,
    ) -> None:
        """Release one sequence's reference to a physical HBM block (caching sealed blocks in LRU)."""
        if bhash is not None and bhash in self._prefix_entries:
            entry = self._prefix_entries[bhash]
            entry.ref_count -= 1
            if entry.ref_count <= 0:
                entry.ref_count = 0
                if self.enable_prefix_cache and keep_in_prefix_cache:
                    self._prefix_lru[bhash] = entry.hbm_slot
                    self._prefix_lru.move_to_end(bhash)
                else:
                    self._prefix_lru.pop(bhash, None)
                    self._prefix_entries.pop(bhash, None)
                    self._note_prefix_removed(bhash)
                    self._free_hbm_slots.append(entry.hbm_slot)
            return
        self._free_hbm_slots.append(slot)

    def _register_sealed_prefix_blocks(self, state: PagedSequenceState) -> None:
        """Register newly completed full blocks of ``state`` into the physical Radix prefix cache."""
        if not self.enable_prefix_cache:
            return
        num_full = len(state.token_ids) // self.block_size
        parent_hash: int | None = None
        for blk_idx in range(num_full):
            chunk = tuple(
                state.token_ids[blk_idx * self.block_size : (blk_idx + 1) * self.block_size]
            )
            bhash = compute_next_block_hash(parent_hash, chunk)
            parent_hash = bhash

            existing_hash = state.prefix_hashes[blk_idx]
            if existing_hash is not None:
                continue

            cur_slot = state.hbm_block_table[blk_idx]
            existing = self._prefix_entries.get(bhash)
            if existing is not None:
                if existing.token_ids == chunk and existing.hbm_slot != cur_slot:
                    # Deduplicate identical sealed block onto canonical physical HBM slot
                    if existing.ref_count == 0:
                        self._prefix_lru.pop(bhash, None)
                    existing.ref_count += 1
                    state.hbm_block_table[blk_idx] = existing.hbm_slot
                    state.prefix_hashes[blk_idx] = bhash
                    self._free_hbm_slots.append(cur_slot)
                elif existing.token_ids == chunk:
                    state.prefix_hashes[blk_idx] = bhash
                continue

            self._prefix_entries[bhash] = PhysPrefixEntry(
                block_hash=bhash,
                hbm_slot=cur_slot,
                token_ids=chunk,
                ref_count=1,
            )
            self._note_prefix_added(bhash)
            state.prefix_hashes[blk_idx] = bhash

    def _match_prefix_blocks(self, token_ids: list[int]) -> tuple[list[int], list[int]]:
        """Find longest chained prefix match in HBM physical Radix cache.

        Always leaves at least 1 token (or the final block if exact multiple) to run through the
        model so the caller receives accurate next-token logits without mutating shared blocks.
        """
        if not self.enable_prefix_cache or len(token_ids) <= self.block_size:
            return [], []

        max_match_blocks = (len(token_ids) - 1) // self.block_size
        matched_slots: list[int] = []
        matched_hashes: list[int] = []
        parent_hash: int | None = None
        for blk_idx in range(max_match_blocks):
            chunk = tuple(
                token_ids[blk_idx * self.block_size : (blk_idx + 1) * self.block_size]
            )
            bhash = compute_next_block_hash(parent_hash, chunk)
            entry = self._prefix_entries.get(bhash)
            if entry is None or entry.token_ids != chunk:
                break
            matched_slots.append(entry.hbm_slot)
            matched_hashes.append(bhash)
            parent_hash = bhash
        return matched_slots, matched_hashes

    def _ensure_hbm_blocks_for_len(self, state: PagedSequenceState, target_len: int) -> None:
        needed_blocks = (target_len + self.block_size - 1) // self.block_size
        delta = needed_blocks - len(state.hbm_block_table)
        if delta > 0:
            new_slots = self._alloc_hbm_slots(delta)
            state.hbm_block_table.extend(new_slots)
            state.prefix_hashes.extend([None] * delta)

    def _build_slot_mapping(self, block_table: list[int], start_pos: int, length: int) -> torch.Tensor:
        slots = [
            block_table[(start_pos + i) // self.block_size] * self.block_size
            + ((start_pos + i) % self.block_size)
            for i in range(length)
        ]
        return torch.tensor(slots, dtype=torch.int64, device=self.device)

    @torch.no_grad()
    def _ensure_rope_cache(self, min_len: int) -> None:
        """Precompute static RoPE ``(cos, sin)`` table on device for zero-branch CUDA Graph indexing."""
        if min_len <= self._rope_cache_len and self._cos_cache is not None and self._sin_cache is not None:
            return
        # Reallocating RoPE buffers invalidates device addresses captured inside existing CUDA Graphs
        if getattr(self, "_decode_graphs", None):
            self.clear_decode_graphs()
        target_len = max(min_len, self._rope_cache_len * 2, 1024)
        pos = torch.arange(0, target_len, dtype=torch.long, device=self.device).unsqueeze(0)
        dummy_x = torch.empty((1, target_len, self.head_dim), dtype=self.dtype, device=self.device)
        cos, sin = self.rotary_emb(dummy_x, pos)
        self._cos_cache = cos.squeeze(0).unsqueeze(1).contiguous()  # [target_len, 1, head_dim]
        self._sin_cache = sin.squeeze(0).unsqueeze(1).contiguous()
        self._rope_cache_len = target_len

    def clear_decode_graphs(self) -> None:
        """Release all captured CUDA Graph buckets cleanly."""
        self._decode_graphs.clear()
        self._graph_pool = None
        self._graph_max_blocks = 0
        self._graph_max_ctx_len = 0
        self._graph_mid_o = None
        self._graph_mid_lse = None
        self._graph_attn_out = None

    @property
    def cuda_graphs_enabled(self) -> bool:
        return bool(self._decode_graphs)

    @property
    def captured_graph_batch_sizes(self) -> list[int]:
        return sorted(self._decode_graphs.keys())

    @torch.no_grad()
    def capture_decode_graphs(
        self,
        batch_sizes: tuple[int, ...] = (1, 2, 4, 8, 12, 16),
        *,
        max_context_len: int = 4096,
        num_splits: int = 16,
    ) -> list[int]:
        """Capture static-shape ``torch.cuda.CUDAGraph`` decode buckets sharing one graph memory pool.

        Eliminates ~280 per-step Python/CUDA kernel launch overheads across all 28 Qwen2.5 layers,
        pushing Tesla T4 FP16 decode latency close to the 320 GB/s HBM memory-bandwidth roofline.
        No-op on CPU or when Triton is unavailable.
        """
        if not (self.offloader.is_cuda and self.use_triton):
            return []

        t0 = time.perf_counter()
        max_blocks = min(
            self.offloader.num_hbm_blocks,
            (max_context_len + self.block_size - 1) // self.block_size,
        )
        effective_max_ctx = min(max_context_len, max_blocks * self.block_size)
        # Pre-allocate generous RoPE cache BEFORE capture so normal long sequences never reallocate it
        self._ensure_rope_cache(max(effective_max_ctx + 512, 8192))
        assert self._cos_cache is not None and self._sin_cache is not None
        sizes = sorted({int(b) for b in batch_sizes if b > 0})
        max_b = max(sizes)

        # Shared static scratch buffers for zero-allocation Split-KV decode inside CUDA Graphs
        self._graph_max_blocks = max_blocks
        self._graph_max_ctx_len = effective_max_ctx
        self._graph_num_splits = num_splits
        self._graph_mid_o = torch.empty(
            (max_b, self.num_heads, num_splits, self.head_dim), dtype=torch.float32, device=self.device
        )
        self._graph_mid_lse = torch.empty(
            (max_b, self.num_heads, num_splits), dtype=torch.float32, device=self.device
        )
        self._graph_attn_out = torch.empty(
            (max_b, self.num_heads, self.head_dim), dtype=self.dtype, device=self.device
        )
        self._graph_pool = torch.cuda.graph_pool_handle()
        self._decode_graphs.clear()

        capture_stream = torch.cuda.Stream(device=self.device)
        torch.cuda.synchronize(self.device)

        for bsz in sizes:
            s_inp = torch.zeros((bsz,), dtype=torch.long, device=self.device)
            s_pos = torch.zeros((bsz,), dtype=torch.long, device=self.device)
            # slot_mapping == -1 makes _store_kv_paged_kernel return immediately -> 0 side effects!
            s_slot = torch.full((bsz,), -1, dtype=torch.int64, device=self.device)
            s_bt = torch.zeros((bsz, max_blocks), dtype=torch.int32, device=self.device)
            s_ctx = torch.ones((bsz,), dtype=torch.int32, device=self.device)

            stages = [
                _GraphHostStage(
                    input_ids=torch.zeros((bsz,), dtype=torch.long, pin_memory=True),
                    positions=torch.zeros((bsz,), dtype=torch.long, pin_memory=True),
                    slot_mapping=torch.full((bsz,), -1, dtype=torch.int64, pin_memory=True),
                    block_tables=torch.zeros((bsz, max_blocks), dtype=torch.int32, pin_memory=True),
                    context_lens=torch.ones((bsz,), dtype=torch.int32, pin_memory=True),
                    copy_event=torch.cuda.Event(),
                )
                for _ in range(4)
            ]

            mid_o_v = self._graph_mid_o[:bsz]
            mid_lse_v = self._graph_mid_lse[:bsz]
            attn_out_v = self._graph_attn_out[:bsz]

            # Warmup on dedicated non-default capture_stream (JIT compiles Triton + cuBLAS handles)
            with torch.cuda.stream(capture_stream):
                for _ in range(3):
                    _ = self._forward_packed(
                        s_inp,
                        s_pos,
                        s_slot,
                        s_bt,
                        s_ctx,
                        is_decode=True,
                        max_ctx_len=effective_max_ctx,
                        force_num_splits=num_splits,
                        static_mid_o=mid_o_v,
                        static_mid_lse=mid_lse_v,
                        static_attn_out=attn_out_v,
                    )
            capture_stream.synchronize()

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=self._graph_pool, stream=capture_stream):
                s_out = self._forward_packed(
                    s_inp,
                    s_pos,
                    s_slot,
                    s_bt,
                    s_ctx,
                    is_decode=True,
                    max_ctx_len=effective_max_ctx,
                    force_num_splits=num_splits,
                    static_mid_o=mid_o_v,
                    static_mid_lse=mid_lse_v,
                    static_attn_out=attn_out_v,
                )
            capture_stream.synchronize()

            self._decode_graphs[bsz] = _DecodeGraphBucket(
                batch_size=bsz,
                max_blocks=max_blocks,
                max_context_len=effective_max_ctx,
                num_splits=num_splits,
                graph=g,
                input_ids=s_inp,
                positions=s_pos,
                slot_mapping=s_slot,
                block_tables=s_bt,
                context_lens=s_ctx,
                static_logits=s_out,
                captured_cos_cache=self._cos_cache,
                captured_sin_cache=self._sin_cache,
                stages=stages,
            )

        torch.cuda.synchronize(self.device)
        self.cuda_graph_capture_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return sizes

    # ------------------------------------------------------------------
    # Core Paged Transformer Forward (SDPA Full Prefill + Split-KV Triton / CUDA Graph)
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
        is_cold_single_prefill: bool = False,
        query_starts: torch.Tensor | None = None,
        query_lens: torch.Tensor | None = None,
        max_q_len: int | None = None,
        max_ctx_len: int | None = None,
        return_last_only: bool = True,
        force_num_splits: int | None = None,
        static_mid_o: torch.Tensor | None = None,
        static_mid_lse: torch.Tensor | None = None,
        static_attn_out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run all Qwen2 transformer layers directly against ``self.offloader.hbm_pool``."""
        with _prof_ctx("kestrel_qwen_decode" if is_decode else "kestrel_qwen_prefill"):
            hidden = self.embed_tokens(packed_input_ids)
            total_tokens = int(packed_input_ids.shape[0])

            assert self._cos_cache is not None and self._sin_cache is not None
            cos = self._cos_cache.index_select(0, packed_positions)
            sin = self._sin_cache.index_select(0, packed_positions)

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
                        max_ctx_len=max_ctx_len,
                        force_num_splits=force_num_splits,
                        static_mid_o=static_mid_o,
                        static_mid_lse=static_mid_lse,
                        out=static_attn_out,
                    )
                elif is_cold_single_prefill:
                    # Cold full prefill (past_len == 0): fused SDPA on contiguous (q, k, v) after
                    # storing KV into hbm_pool — matches native HF/FlashAttention Tensor Core speed!
                    attn_out = sdpa_full_prefill(q, k, v, scale=self.scale)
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
                        max_ctx_len=max_ctx_len,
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
    # Sequence Prefill (with Physical Radix Cache), CoW Fork, Append & Batched Decode
    # ------------------------------------------------------------------
    @torch.no_grad()
    def prefill_sequence(
        self,
        seq_id: str,
        token_ids: list[int],
        *,
        return_all_logits: bool = False,
        use_prefix_cache: bool = True,
    ) -> torch.Tensor:
        """Allocate physical HBM blocks (reusing Radix cached prefix blocks when available) and prefill."""
        if not token_ids:
            raise ValueError("token_ids cannot be empty")
        if seq_id in self._sequences:
            self.release_sequence(seq_id)

        state = PagedSequenceState(seq_id=seq_id, tier="hbm_active")

        matched_slots: list[int] = []
        matched_hashes: list[int] = []
        if use_prefix_cache and self.enable_prefix_cache and not return_all_logits:
            matched_slots, matched_hashes = self._match_prefix_blocks(token_ids)

        # Promote matched prefix blocks BEFORE allocating miss blocks so they cannot be self-evicted!
        for bhash in matched_hashes:
            entry = self._prefix_entries[bhash]
            if entry.ref_count == 0:
                self._prefix_lru.pop(bhash, None)
            entry.ref_count += 1

        matched_tokens = len(matched_slots) * self.block_size
        state.hbm_block_table = list(matched_slots)
        state.prefix_hashes = list(matched_hashes)
        state.last_prefix_hit_blocks = len(matched_slots)
        if matched_slots:
            self.prefix_cache_hits_blocks += len(matched_slots)

        try:
            self._ensure_hbm_blocks_for_len(state, len(token_ids))
        except Exception:
            # Roll back promoted prefix refs on OOM so invariants stay exact
            for slot, bhash in zip(matched_slots, matched_hashes):
                self._release_hbm_block_ref(slot, bhash, keep_in_prefix_cache=True)
            raise

        state.token_ids = list(token_ids)
        self._sequences[seq_id] = state

        q_tokens = token_ids[matched_tokens:]
        q_len = len(q_tokens)
        self._ensure_rope_cache(len(token_ids) + 16)
        inp = torch.tensor(q_tokens, dtype=torch.long, device=self.device)
        pos = torch.arange(matched_tokens, len(token_ids), dtype=torch.long, device=self.device)
        slot_map = self._build_slot_mapping(state.hbm_block_table, matched_tokens, q_len)
        bt = torch.tensor([state.hbm_block_table], dtype=torch.int32, device=self.device)
        ctx = torch.tensor([len(token_ids)], dtype=torch.int32, device=self.device)
        q_starts = torch.tensor([0], dtype=torch.int32, device=self.device)
        q_lens = torch.tensor([q_len], dtype=torch.int32, device=self.device)

        out = self._forward_packed(
            inp,
            pos,
            slot_map,
            bt,
            ctx,
            is_decode=False,
            is_cold_single_prefill=(matched_tokens == 0),
            query_starts=q_starts,
            query_lens=q_lens,
            max_q_len=q_len,
            max_ctx_len=len(token_ids),
            return_last_only=not return_all_logits,
        )
        self._register_sealed_prefix_blocks(state)
        if self.offloader.is_cuda:
            ev = torch.cuda.Event()
            ev.record(torch.cuda.current_stream(self.device))
            state.last_compute_event = ev
        return out

    @torch.no_grad()
    def fork_sequence(self, src_seq_id: str, dst_seq_id: str) -> PagedSequenceState:
        """Zero-copy CoW fork of ``src_seq_id`` for Parallel DAG / Best-of-N branches.

        Sealed full blocks are shared via ``ref_count += 1``; any partial tail block is copied into
        one private HBM slot so divergent decodes never overwrite sibling KV state.
        """
        src = self._sequences[src_seq_id]
        if src.tier != "hbm_active":
            raise RuntimeError(f"Can only fork hbm_active sequence (got tier={src.tier})")
        if dst_seq_id in self._sequences:
            self.release_sequence(dst_seq_id)

        # Ensure all full blocks of src are registered in prefix table so ref_count tracks both branches
        old_flag = self.enable_prefix_cache
        self.enable_prefix_cache = True
        self._register_sealed_prefix_blocks(src)
        self.enable_prefix_cache = old_flag

        num_full = len(src.token_ids) // self.block_size
        has_partial = (len(src.token_ids) % self.block_size) > 0

        dst_blocks: list[int] = []
        dst_hashes: list[int | None] = []
        for idx in range(num_full):
            bhash = src.prefix_hashes[idx]
            assert bhash is not None and bhash in self._prefix_entries
            entry = self._prefix_entries[bhash]
            if entry.ref_count == 0:
                self._prefix_lru.pop(bhash, None)
            entry.ref_count += 1
            dst_blocks.append(entry.hbm_slot)
            dst_hashes.append(bhash)

        if has_partial:
            try:
                priv_slot = self._alloc_hbm_slots(1)[0]
            except Exception:
                for slot, bhash in zip(dst_blocks, dst_hashes):
                    self._release_hbm_block_ref(slot, bhash, keep_in_prefix_cache=True)
                raise
            self.offloader.hbm_pool[priv_slot].copy_(
                self.offloader.hbm_pool[src.hbm_block_table[num_full]]
            )
            dst_blocks.append(priv_slot)
            dst_hashes.append(None)

        dst = PagedSequenceState(
            seq_id=dst_seq_id,
            token_ids=list(src.token_ids),
            hbm_block_table=dst_blocks,
            prefix_hashes=dst_hashes,
            tier="hbm_active",
            last_compute_event=src.last_compute_event,
            last_prefix_hit_blocks=num_full,
        )
        self._sequences[dst_seq_id] = dst
        return dst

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
            return self.prefill_sequence(
                seq_id,
                full,
                return_all_logits=return_all_logits,
                use_prefix_cache=(state is None or state.tier != "evicted"),
            )

        if state.tier == "host_pinned":
            self.prefetch_sequence_async(seq_id)
        if state.tier == "prefetching":
            self.wait_prefetch_on_compute_stream(seq_id)
        if state.tier == "offloading":
            self.cancel_offload_and_resume(seq_id)

        past_len = len(state.token_ids)
        new_total = past_len + len(new_token_ids)
        self._ensure_rope_cache(new_total + 16)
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
            is_cold_single_prefill=False,
            query_starts=q_starts,
            query_lens=q_lens,
            max_q_len=len(new_token_ids),
            max_ctx_len=new_total,
            return_last_only=not return_all_logits,
        )
        self._register_sealed_prefix_blocks(state)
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
            if state.tier == "offloading":
                self.cancel_offload_and_resume(sid)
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
        max_ctx = max(ctx_lens)
        self._ensure_rope_cache(max_ctx + 16)
        actual_bsz = len(seq_ids)

        # Fast-Path: Static CUDA Graph replay via 4-slot pinned CPU staging ring!
        bucket = None
        if (
            self._decode_graphs
            and max_blks <= self._graph_max_blocks
            and max_ctx <= self._graph_max_ctx_len
        ):
            for b_cap in sorted(self._decode_graphs.keys()):
                if actual_bsz <= b_cap:
                    bucket = self._decode_graphs[b_cap]
                    break

        if bucket is not None:
            b_cap = bucket.batch_size
            stage = bucket.stages[bucket.stage_idx]
            bucket.stage_idx = (bucket.stage_idx + 1) % len(bucket.stages)
            if stage.in_use and not stage.copy_event.query():
                stage.copy_event.synchronize()

            h_inp_np = stage.input_ids.numpy()
            h_pos_np = stage.positions.numpy()
            h_slot_np = stage.slot_mapping.numpy()
            h_ctx_np = stage.context_lens.numpy()
            h_bt_np = stage.block_tables.numpy()

            for r in range(actual_bsz):
                h_inp_np[r] = next_token_ids[r]
                h_pos_np[r] = positions[r]
                h_slot_np[r] = slots[r]
                h_ctx_np[r] = ctx_lens[r]
                bt_row = tables[r]
                h_bt_np[r, : len(bt_row)] = bt_row
            if actual_bsz < b_cap:
                h_inp_np[actual_bsz:b_cap] = 0
                h_pos_np[actual_bsz:b_cap] = 0
                h_slot_np[actual_bsz:b_cap] = -1  # Padding rows skip KV write cleanly!
                h_ctx_np[actual_bsz:b_cap] = 1  # Padding rows read valid slot 0 without NaN
                h_bt_np[actual_bsz:b_cap, 0] = 0

            cur_stream = torch.cuda.current_stream(self.device)
            bucket.input_ids.copy_(stage.input_ids, non_blocking=True)
            bucket.positions.copy_(stage.positions, non_blocking=True)
            bucket.slot_mapping.copy_(stage.slot_mapping, non_blocking=True)
            bucket.block_tables.copy_(stage.block_tables, non_blocking=True)
            bucket.context_lens.copy_(stage.context_lens, non_blocking=True)
            stage.copy_event.record(cur_stream)
            stage.in_use = True

            with _prof_ctx("kestrel_cuda_graph_decode_replay"):
                bucket.graph.replay()
            self.cuda_graph_replays += 1
            out = bucket.static_logits[:actual_bsz].clone()
        else:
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
                max_ctx_len=max_ctx,
            )
        for sid in seq_ids:
            st = self._sequences[sid]
            if len(st.token_ids) % self.block_size == 0:
                self._register_sealed_prefix_blocks(st)
        if self.offloader.is_cuda:
            ev = torch.cuda.Event()
            ev.record(torch.cuda.current_stream(self.device))
            for sid in seq_ids:
                self._sequences[sid].last_compute_event = ev
        return out

    # ------------------------------------------------------------------
    # Tool-Pause Dual-Stream Async KV Offload, Early Cancel & Predictive Prefetch
    # ------------------------------------------------------------------
    def _count_shared_prefix_blocks(self, state: PagedSequenceState) -> int:
        """Count contiguous leading blocks actively shared by other live sequences (ref_count > 1)."""
        shared = 0
        for bhash in state.prefix_hashes:
            if bhash is not None and bhash in self._prefix_entries and self._prefix_entries[bhash].ref_count > 1:
                shared += 1
            else:
                break
        return shared

    def offload_sequence_async(self, seq_id: str, *, keep_shared_prefix: bool = True) -> int:
        """Start coalesced non-blocking D2H offload of a paused sequence's private KV blocks.

        Shared prefix blocks (``ref_count > 1``) stay pinned in HBM automatically when
        ``keep_shared_prefix=True`` so siblings never lose shared context and PCIe bandwidth is
        spent only on private suffix blocks.
        """
        state = self._sequences[seq_id]
        if state.tier in ("host_pinned", "offloading"):
            return state.pending_d2h_tid or 0
        if not state.hbm_block_table:
            state.tier = "host_pinned"
            return 0

        shared_n = self._count_shared_prefix_blocks(state) if keep_shared_prefix else 0
        state.pinned_prefix_blocks = shared_n
        private_hbm_slots = state.hbm_block_table[shared_n:]
        n_priv = len(private_hbm_slots)
        if n_priv == 0:
            state.tier = "hbm_active"
            return 0

        if len(state.host_block_table) != n_priv:
            if state.host_block_table:
                self._free_host_slot_list(state.host_block_table)
            state.host_block_table = self._alloc_host_slots(n_priv)

        tid = self._next_transfer_id
        self._next_transfer_id += 1
        compute_stream = (
            torch.cuda.current_stream(self.device)
            if (self.offloader.is_cuda and state.last_compute_event is None)
            else None
        )
        self.offloader.offload_blocks_async(
            tid,
            private_hbm_slots,
            state.host_block_table,
            compute_stream=compute_stream,
            ready_event=state.last_compute_event,
        )
        state.pending_d2h_tid = tid
        state.tier = "offloading"
        return tid

    def cancel_offload_and_resume(self, seq_id: str) -> bool:
        """Early-tool-return fast-path: keep still-intact HBM blocks with 0 ms H2D reload stall."""
        state = self._sequences[seq_id]
        if state.tier != "offloading":
            return False
        if state.pending_d2h_tid is not None:
            tid = state.pending_d2h_tid
            state.pending_d2h_tid = None
            tr = self.offloader._in_flight_batches.get(tid)
            if tr is not None and tr.cuda_event is not None and not tr.cuda_event.query():
                # Defer freeing the host destination slots until the async D2H DMA completes
                self._orphaned_d2h.append((tid, list(state.host_block_table)))
                state.host_block_table = []
            else:
                self.offloader._in_flight_batches.pop(tid, None)
        state.pinned_prefix_blocks = 0
        state.tier = "hbm_active"
        return True

    def finish_offload_and_free_hbm(self, seq_id: str, *, synchronize: bool = True) -> int:
        """Complete D2H offload and IMMEDIATELY return private physical HBM slots to the free pool.

        When ``synchronize=False``, checks ``cuda_event.query()`` non-blockingly and returns ``0``
        if DMA is still in flight.
        """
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

        shared_n = state.pinned_prefix_blocks
        priv_slots = state.hbm_block_table[shared_n:]
        priv_hashes = state.prefix_hashes[shared_n:]
        freed = len(priv_slots)

        # Explicitly free private HBM slots (do NOT keep offloaded private blocks pinned in HBM LRU!)
        for slot, bhash in zip(priv_slots, priv_hashes):
            self._release_hbm_block_ref(slot, bhash, keep_in_prefix_cache=False)

        state.hbm_block_table = state.hbm_block_table[:shared_n]
        state.prefix_hashes = state.prefix_hashes[:shared_n]
        state.tier = "host_pinned"
        return freed

    def prefetch_sequence_async(self, seq_id: str) -> int:
        """Allocate fresh HBM slots for private suffix and launch coalesced non-blocking H2D prefetch."""
        state = self._sequences[seq_id]
        if state.tier == "hbm_active":
            return 0
        if state.tier == "offloading":
            # Early return while HBM is still resident — zero DMA reload needed!
            self.cancel_offload_and_resume(seq_id)
            return 0
        if state.tier == "prefetching":
            return state.pending_h2d_tid or 0
        if state.tier != "host_pinned" or not state.host_block_table:
            raise RuntimeError(
                f"Sequence {seq_id!r} is not offloaded in host_pinned tier (tier={state.tier})"
            )

        new_priv_slots = self._alloc_hbm_slots(len(state.host_block_table))
        tid = self._next_transfer_id
        self._next_transfer_id += 1
        self.offloader.prefetch_blocks_async(tid, state.host_block_table, new_priv_slots)
        state.hbm_block_table = state.hbm_block_table[: state.pinned_prefix_blocks] + new_priv_slots
        state.prefix_hashes = state.prefix_hashes[: state.pinned_prefix_blocks] + (
            [None] * len(new_priv_slots)
        )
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
        state.pinned_prefix_blocks = 0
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
        for slot, bhash in zip(state.hbm_block_table, state.prefix_hashes):
            self._release_hbm_block_ref(slot, bhash, keep_in_prefix_cache=False)
        self._free_host_slot_list(state.host_block_table)
        state.hbm_block_table = []
        state.prefix_hashes = []
        state.pinned_prefix_blocks = 0
        state.host_block_table = []
        state.tier = "evicted"
        return freed

    def release_sequence(self, seq_id: str, *, keep_prefix_cache: bool = True) -> int:
        """Release a finished sequence's HBM and Host physical slots (retaining sealed prefix blocks in LRU)."""
        state = self._sequences.pop(seq_id, None)
        if state is None:
            return 0
        if state.pending_d2h_tid is not None:
            self.offloader.synchronize_batch(state.pending_d2h_tid)
        if state.pending_h2d_tid is not None:
            self.offloader.synchronize_batch(state.pending_h2d_tid)
        freed = len(state.hbm_block_table)
        for slot, bhash in zip(state.hbm_block_table, state.prefix_hashes):
            self._release_hbm_block_ref(slot, bhash, keep_in_prefix_cache=keep_prefix_cache)
        self._free_host_slot_list(state.host_block_table)
        return freed

    def verify_slot_invariants(self) -> None:
        """Assert strict physical slot accounting across live sequences, Radix prefix cache, and free lists."""
        # Reap any finished orphaned transfers first
        self.poll_background_transfers()
        ref_counts_from_seqs: dict[int, int] = {}
        priv_hbm_slots: set[int] = set()
        seen_host: set[int] = set()

        for state in self._sequences.values():
            assert len(state.hbm_block_table) == len(state.prefix_hashes)
            for slot, bhash in zip(state.hbm_block_table, state.prefix_hashes):
                if bhash is not None:
                    assert bhash in self._prefix_entries, f"Dangling prefix hash {bhash}"
                    assert self._prefix_entries[bhash].hbm_slot == slot
                    ref_counts_from_seqs[bhash] = ref_counts_from_seqs.get(bhash, 0) + 1
                else:
                    assert slot not in priv_hbm_slots, f"Duplicate private HBM slot {slot}"
                    priv_hbm_slots.add(slot)
            for s in state.host_block_table:
                assert s not in seen_host, f"Duplicate Host slot {s}"
                seen_host.add(s)

        for _, orphan_slots in self._orphaned_d2h:
            for s in orphan_slots:
                assert s not in seen_host, f"Duplicate orphaned Host slot {s}"
                seen_host.add(s)

        prefix_hbm_slots: set[int] = set()
        for bhash, entry in self._prefix_entries.items():
            expected_rc = ref_counts_from_seqs.get(bhash, 0)
            assert entry.ref_count == expected_rc, (
                f"Prefix ref_count mismatch for {bhash}: {entry.ref_count} vs {expected_rc}"
            )
            assert entry.hbm_slot not in prefix_hbm_slots, f"Duplicate prefix HBM slot {entry.hbm_slot}"
            assert entry.hbm_slot not in priv_hbm_slots, f"Prefix slot {entry.hbm_slot} also private"
            prefix_hbm_slots.add(entry.hbm_slot)
            if entry.ref_count == 0:
                assert bhash in self._prefix_lru, f"Zero-ref prefix {bhash} missing from LRU"
            else:
                assert bhash not in self._prefix_lru, f"Active prefix {bhash} present in LRU"

        assert len(self._prefix_lru) == sum(
            1 for e in self._prefix_entries.values() if e.ref_count == 0
        )

        free_hbm = set(self._free_hbm_slots)
        free_host = set(self._free_host_slots)
        assert len(free_hbm) == len(self._free_hbm_slots), "Duplicate slot in _free_hbm_slots"
        assert len(free_host) == len(self._free_host_slots), "Duplicate slot in _free_host_slots"

        all_used_hbm = priv_hbm_slots | prefix_hbm_slots
        assert all_used_hbm.isdisjoint(free_hbm), "HBM slot simultaneously allocated and free"
        assert seen_host.isdisjoint(free_host), "Host slot simultaneously allocated and free"
        assert len(all_used_hbm) + len(free_hbm) == self.offloader.num_hbm_blocks, (
            f"HBM slot leak: used={len(all_used_hbm)} free={len(free_hbm)} cap={self.offloader.num_hbm_blocks}"
        )
        assert len(seen_host) + len(free_host) == self.offloader.num_host_blocks, (
            f"Host slot leak: used={len(seen_host)} free={len(free_host)} cap={self.offloader.num_host_blocks}"
        )

    # ------------------------------------------------------------------
    # High-Level Constrained (GPU-Mask Jump-Forward) & Free-Form Generation APIs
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
        use_prefix_cache: bool = True,
    ) -> PagedGenerationResult:
        """Generate strict JSON-Schema output with PagedAttention + GPU-side logit mask + Jump-Forward."""
        dec = decoder or ConstrainedDecoder(schema, tokenizer)
        state = dec.dfa.start_state

        if self.offloader.is_cuda:
            torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()

        if continue_existing and seq_id in self._sequences:
            logits_t = self.append_and_prefill(seq_id, prompt_ids)
        else:
            logits_t = self.prefill_sequence(seq_id, prompt_ids, use_prefix_cache=use_prefix_cache)
        if self.offloader.is_cuda:
            torch.cuda.synchronize(self.device)
        t_after_prefill = time.perf_counter()

        prefix_hits = self._sequences[seq_id].last_prefix_hit_blocks
        cur_logits = logits_t[-1]  # Stays on GPU — zero full-vocab D2H copy!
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
                        self.append_and_prefill(seq_id, jf.forced_token_ids)
                        forward_calls += 1
                        break
                    logits_t = self.append_and_prefill(seq_id, jf.forced_token_ids)
                    cur_logits = logits_t[-1]
                    forward_calls += 1
                    continue

            if dec.dfa.is_accepting(state) and not dec.dfa.transitions.get(state):
                break

            # Mask & argmax directly on GPU (transfers a single 4-byte int, NOT 152K float32 logits!)
            next_tid = dec.select_next_token_torch(cur_logits, state)
            if next_tid is None or next_tid == tokenizer.eos_token_id:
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
            cur_logits = logits_t[-1]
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
            prefix_hit_blocks=prefix_hits,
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
        use_prefix_cache: bool = True,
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
            logits_t = self.prefill_sequence(seq_id, prompt_ids, use_prefix_cache=use_prefix_cache)
        if self.offloader.is_cuda:
            torch.cuda.synchronize(self.device)
        t_after_prefill = time.perf_counter()

        prefix_hits = self._sequences[seq_id].last_prefix_hit_blocks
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
            prefix_hit_blocks=prefix_hits,
        )
