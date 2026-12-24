"""Real PyTorch & HuggingFace Transformer Execution Backends for Kestrel.

Provides TWO zero-redundancy GPU KV offload architectures (eliminating double-HBM allocation):

1. **Primary Engine — ``KestrelPagedQwenEngine``** (in ``kestrel.engine.paged_qwen``):
   True PagedAttention (CUDA Triton kernels + exact PyTorch fallback) reading and writing
   directly against ``CUDAPagedKVOffloader.hbm_pool`` via ``block_tables``. Zero HF
   ``DynamicCache`` overhead, zero GPU-to-GPU repack copies, and instant physical slot
   reclamation during agent tool pauses.

2. **Generic HuggingFace Adapter — ``PinnedHostKVPool`` & ``KestrelOffloadableCache``**:
   For arbitrary HuggingFace models using native ``transformers.DynamicCache``: allocates
   ONLY page-locked CPU host buffers (ZERO duplicate GPU ``hbm_pool``!), copies each layer's
   ``(K, V)`` directly D2H on ``d2h_stream`` with ``non_blocking=True``, immediately drops GPU
   tensor references to reclaim real ``torch.cuda.memory_allocated()``, and asynchronously
   prefetches back on ``h2d_stream`` before tool completion.

3. **Lightweight CPU Test Model — ``TinyCausalLM`` & ``torch_generate_constrained``**:
   Minimal 2-layer PyTorch GQA Transformer for fast CPU CI verification without multi-GB weights.
"""

from __future__ import annotations

import math
import time
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from kestrel.decoding.constrained_decoder import ConstrainedDecoder
from kestrel.decoding.tokenizer import TokenizerProtocol
from kestrel.engine.paged_qwen import (
    KestrelOOMError,
    KestrelPagedQwenEngine,
    PagedGenerationResult,
    PagedSequenceState,
)


def _prof_ctx(name: str):
    if hasattr(torch, "profiler") and hasattr(torch.profiler, "record_function"):
        return torch.profiler.record_function(name)
    return nullcontext()


class TinyGQAAttention(nn.Module):
    """Minimal Grouped-Query Attention (GQA) block with explicit incremental KV cache."""

    def __init__(self, hidden_dim: int, num_heads: int, num_kv_heads: int) -> None:
        super().__init__()
        assert hidden_dim % num_heads == 0
        assert num_heads % num_kv_heads == 0
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = hidden_dim // num_heads
        self.gqa_groups = num_heads // num_kv_heads

        self.q_proj = nn.Linear(hidden_dim, num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_dim, num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_dim, num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        bsz, seq_len, _ = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        if past_kv is not None:
            k = torch.cat([past_kv[0], k], dim=2)
            v = torch.cat([past_kv[1], v], dim=2)
        present_kv = (k, v)

        k_exp = k.repeat_interleave(self.gqa_groups, dim=1)
        v_exp = v.repeat_interleave(self.gqa_groups, dim=1)

        total_len = k_exp.shape[2]
        scores = torch.matmul(q, k_exp.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if seq_len > 1:
            past_len = total_len - seq_len
            mask = torch.triu(
                torch.ones((seq_len, total_len), device=x.device, dtype=torch.bool),
                diagonal=past_len + 1,
            )
            scores = scores.masked_fill(mask.unsqueeze(0).unsqueeze(0), float("-inf"))
        attn = F.softmax(scores, dim=-1)
        out = torch.matmul(attn, v_exp)
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, self.num_heads * self.head_dim)
        return self.o_proj(out), present_kv


class TinyCausalLM(nn.Module):
    """Real PyTorch 2-layer GQA Causal LM with HuggingFace-compatible forward signature."""

    def __init__(
        self,
        vocab_size: int = 256,
        hidden_dim: int = 64,
        num_layers: int = 2,
        num_heads: int = 4,
        num_kv_heads: int = 2,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.num_layers = num_layers
        self.num_kv_heads = num_kv_heads
        self.head_dim = hidden_dim // num_heads

        self.embed = nn.Embedding(vocab_size, hidden_dim)
        self.layers = nn.ModuleList(
            [TinyGQAAttention(hidden_dim, num_heads, num_kv_heads) for _ in range(num_layers)]
        )
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(num_layers)])
        self.lm_head = nn.Linear(hidden_dim, vocab_size, bias=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        past_key_values: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        use_cache: bool = True,
    ) -> dict[str, Any]:
        h = self.embed(input_ids)
        new_past: list[tuple[torch.Tensor, torch.Tensor]] = []
        for idx, (layer, norm) in enumerate(zip(self.layers, self.norms)):
            pkv = past_key_values[idx] if past_key_values is not None else None
            attn_out, present = layer(norm(h), past_kv=pkv)
            h = h + attn_out
            if use_cache:
                new_past.append(present)
        logits = self.lm_head(h)
        return {"logits": logits, "past_key_values": new_past if use_cache else None}


# ------------------------------------------------------------------
# Generic HF DynamicCache Normalization & Zero-Duplicate-HBM Offloader
# ------------------------------------------------------------------
def extract_kv_list(past_key_values: Any) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Normalize HuggingFace ``DynamicCache`` (v4/v5) or tuple-list KV cache into ``[(K, V), ...]``."""
    if past_key_values is None:
        return []
    if hasattr(past_key_values, "layers") and past_key_values.layers:
        return [(layer.keys, layer.values) for layer in past_key_values.layers]
    if hasattr(past_key_values, "key_cache") and hasattr(past_key_values, "value_cache"):
        return list(zip(past_key_values.key_cache, past_key_values.value_cache))
    return [(kv[0], kv[1]) for kv in past_key_values]


def rebuild_hf_or_list_cache(
    kv_list: list[tuple[torch.Tensor, torch.Tensor]],
    *,
    as_hf_dynamic_cache: bool = False,
) -> Any:
    """Reconstruct either a transformers ``DynamicCache`` or standard ``[(K, V), ...]`` list."""
    if not as_hf_dynamic_cache:
        return kv_list
    from transformers.cache_utils import DynamicCache

    cache = DynamicCache()
    for layer_idx, (k, v) in enumerate(kv_list):
        cache.update(k, v, layer_idx)
    return cache


class PinnedHostKVPool:
    """CPU-only page-locked Host DRAM pool for zero-duplicate-HBM HuggingFace offloading.

    Unlike pre-allocating a redundant GPU ``hbm_pool`` alongside HuggingFace ``DynamicCache``,
    this pool allocates ONLY pinned host buffers on CPU. During tool pauses, live GPU ``(K, V)``
    tensors are copied directly D2H on ``d2h_stream`` (zero GPU-to-GPU copies!) and dropped so
    actual ``torch.cuda.memory_allocated()`` shrinks immediately.
    """

    def __init__(
        self,
        *,
        max_slots: int,
        num_layers: int,
        num_kv_heads: int,
        max_seq_len: int,
        head_dim: int,
        dtype: torch.dtype = torch.float16,
        device: str | torch.device | None = None,
    ) -> None:
        self.max_slots = max_slots
        self.num_layers = num_layers
        self.num_kv_heads = num_kv_heads
        self.max_seq_len = max_seq_len
        self.head_dim = head_dim
        self.dtype = dtype
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.is_cuda = self.device.type == "cuda"

        # CPU page-locked storage ONLY — zero GPU HBM allocated by the pool itself!
        self.host_buffers = torch.empty(
            (max_slots, num_layers, 2, 1, num_kv_heads, max_seq_len, head_dim),
            dtype=dtype,
            device="cpu",
            pin_memory=self.is_cuda,
        )
        self._free_slots: list[int] = list(range(max_slots - 1, -1, -1))
        self.d2h_stream = torch.cuda.Stream(device=self.device) if self.is_cuda else None
        self.h2d_stream = torch.cuda.Stream(device=self.device) if self.is_cuda else None
        self.total_bytes_d2h = 0
        self.total_bytes_h2d = 0

    def acquire_slot(self) -> int:
        if not self._free_slots:
            raise KestrelOOMError("PinnedHostKVPool exhausted")
        return self._free_slots.pop()

    def release_slot(self, slot: int) -> None:
        self._free_slots.append(slot)


class KestrelOffloadableCache:
    """Direct D2H/H2D offload handle for native HuggingFace ``DynamicCache`` with ZERO HBM doubling."""

    def __init__(self, host_pool: PinnedHostKVPool) -> None:
        self.host_pool = host_pool
        self._next_handle_id = 1
        self._handles: dict[int, dict[str, Any]] = {}

    def offload_async(self, past_key_values: Any) -> int:
        """Copy HF ``(K, V)`` directly from GPU to pinned CPU slot on ``d2h_stream`` (1 copy, 0 GPU repack)."""
        kv_list = extract_kv_list(past_key_values)
        if not kv_list:
            raise ValueError("Cannot offload empty past_key_values")
        bsz, n_kv, seq_len, head_dim = kv_list[0][0].shape
        assert bsz == 1, "KestrelOffloadableCache expects batch_size=1"
        if seq_len > self.host_pool.max_seq_len:
            raise ValueError(f"seq_len={seq_len} exceeds pool max_seq_len={self.host_pool.max_seq_len}")

        slot = self.host_pool.acquire_slot()
        hid = self._next_handle_id
        self._next_handle_id += 1
        src_dev = kv_list[0][0].device
        src_dtype = kv_list[0][0].dtype
        done_ev = None

        with _prof_ctx("kestrel_hf_direct_d2h"):
            if self.host_pool.is_cuda and self.host_pool.d2h_stream is not None and src_dev.type == "cuda":
                ready_ev = torch.cuda.Event()
                ready_ev.record(torch.cuda.current_stream(src_dev))
                self.host_pool.d2h_stream.wait_event(ready_ev)
                with torch.cuda.stream(self.host_pool.d2h_stream):
                    for layer_idx, (k, v) in enumerate(kv_list):
                        self.host_pool.host_buffers[slot, layer_idx, 0, :, :, :seq_len, :].copy_(
                            k, non_blocking=True
                        )
                        self.host_pool.host_buffers[slot, layer_idx, 1, :, :, :seq_len, :].copy_(
                            v, non_blocking=True
                        )
                    done_ev = torch.cuda.Event()
                    done_ev.record(self.host_pool.d2h_stream)
            else:
                for layer_idx, (k, v) in enumerate(kv_list):
                    self.host_pool.host_buffers[slot, layer_idx, 0, :, :, :seq_len, :].copy_(k)
                    self.host_pool.host_buffers[slot, layer_idx, 1, :, :, :seq_len, :].copy_(v)

        bytes_moved = len(kv_list) * 2 * bsz * n_kv * seq_len * head_dim * kv_list[0][0].element_size()
        self.host_pool.total_bytes_d2h += int(bytes_moved)

        self._handles[hid] = {
            "slot": slot,
            "num_layers": len(kv_list),
            "num_kv_heads": n_kv,
            "seq_len": seq_len,
            "head_dim": head_dim,
            "device": src_dev,
            "dtype": src_dtype,
            "d2h_event": done_ev,
            "h2d_event": None,
            "staged_gpu_kv": None,
        }
        return hid

    def wait_offload_complete(self, handle_id: int) -> None:
        meta = self._handles[handle_id]
        if meta["d2h_event"] is not None:
            meta["d2h_event"].synchronize()
            meta["d2h_event"] = None

    def prefetch_async(self, handle_id: int) -> None:
        """Start non-blocking H2D copy directly into fresh GPU ``(K, V)`` tensors on ``h2d_stream``."""
        meta = self._handles[handle_id]
        self.wait_offload_complete(handle_id)
        slot = meta["slot"]
        seq_len = meta["seq_len"]
        dev = meta["device"]
        dtype = meta["dtype"]
        shape = (1, meta["num_kv_heads"], seq_len, meta["head_dim"])

        gpu_kv: list[tuple[torch.Tensor, torch.Tensor]] = []
        done_ev = None
        with _prof_ctx("kestrel_hf_direct_h2d"):
            if self.host_pool.is_cuda and self.host_pool.h2d_stream is not None and dev.type == "cuda":
                with torch.cuda.stream(self.host_pool.h2d_stream):
                    for layer_idx in range(meta["num_layers"]):
                        k_dst = torch.empty(shape, dtype=dtype, device=dev)
                        v_dst = torch.empty(shape, dtype=dtype, device=dev)
                        k_dst.copy_(
                            self.host_pool.host_buffers[slot, layer_idx, 0, :, :, :seq_len, :],
                            non_blocking=True,
                        )
                        v_dst.copy_(
                            self.host_pool.host_buffers[slot, layer_idx, 1, :, :, :seq_len, :],
                            non_blocking=True,
                        )
                        gpu_kv.append((k_dst, v_dst))
                    done_ev = torch.cuda.Event()
                    done_ev.record(self.host_pool.h2d_stream)
            else:
                for layer_idx in range(meta["num_layers"]):
                    k_dst = self.host_pool.host_buffers[slot, layer_idx, 0, :, :, :seq_len, :].to(
                        device=dev, dtype=dtype, copy=True
                    )
                    v_dst = self.host_pool.host_buffers[slot, layer_idx, 1, :, :, :seq_len, :].to(
                        device=dev, dtype=dtype, copy=True
                    )
                    gpu_kv.append((k_dst, v_dst))

        bytes_moved = meta["num_layers"] * 2 * meta["num_kv_heads"] * seq_len * meta["head_dim"] * gpu_kv[0][0].element_size()
        self.host_pool.total_bytes_h2d += int(bytes_moved)
        meta["staged_gpu_kv"] = gpu_kv
        meta["h2d_event"] = done_ev

    def finalize_prefetch(self, handle_id: int, *, as_hf_dynamic_cache: bool = False) -> Any:
        """Record GPU compute-stream wait on H2D completion (no CPU stall!) and return live cache."""
        meta = self._handles[handle_id]
        if meta["staged_gpu_kv"] is None:
            self.prefetch_async(handle_id)
        if meta["h2d_event"] is not None and self.host_pool.is_cuda:
            torch.cuda.current_stream(meta["device"]).wait_event(meta["h2d_event"])
            meta["h2d_event"] = None
        kv_list = meta["staged_gpu_kv"]
        meta["staged_gpu_kv"] = None
        return rebuild_hf_or_list_cache(kv_list, as_hf_dynamic_cache=as_hf_dynamic_cache)

    def release(self, handle_id: int) -> None:
        meta = self._handles.pop(handle_id, None)
        if meta is not None:
            if meta["d2h_event"] is not None:
                meta["d2h_event"].synchronize()
            if meta["h2d_event"] is not None:
                meta["h2d_event"].synchronize()
            self.host_pool.release_slot(meta["slot"])


@dataclass
class TorchJumpForwardBenchmarkResult:
    """Real PyTorch wall-clock comparison of standard constrained decode vs Jump-Forward."""

    output_text: str
    total_tokens: int
    model_forward_calls: int
    jump_forward_events: int
    jump_forward_tokens: int
    wall_ms: float
    step_reduction_pct: float


@torch.no_grad()
def torch_generate_constrained(
    model: nn.Module,
    tokenizer: TokenizerProtocol,
    prompt_ids: list[int],
    schema: dict[str, Any],
    *,
    max_new_tokens: int = 96,
    enable_jump_forward: bool = True,
    device: str | torch.device = "cpu",
) -> TorchJumpForwardBenchmarkResult:
    """Run real PyTorch KV-cached generation with FSM Logit Masking & Jump-Forward prefill!"""
    dev = torch.device(device)
    decoder = ConstrainedDecoder(schema, tokenizer)
    state = decoder.dfa.start_state

    def _call_model(inp: torch.Tensor, past: Any) -> tuple[torch.Tensor, Any]:
        out = model(input_ids=inp, past_key_values=past, use_cache=True)
        if isinstance(out, dict):
            return out["logits"], out["past_key_values"]
        return out.logits, out.past_key_values

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t0 = time.perf_counter()

    prompt_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=dev)
    logits_t, past = _call_model(prompt_tensor, None)
    last_logits = logits_t[0, -1].float().cpu().numpy()
    forward_calls = 1

    generated: list[int] = []
    jf_events = 0
    jf_tokens = 0

    while len(generated) < max_new_tokens:
        if enable_jump_forward:
            jf = decoder.try_jump_forward(state)
            if jf.jumped and jf.forced_token_ids:
                generated.extend(jf.forced_token_ids)
                state = jf.new_state
                jf_events += 1
                jf_tokens += len(jf.forced_token_ids)
                if decoder.dfa.is_accepting(state) and not decoder.dfa.transitions.get(state):
                    break
                chunk_t = torch.tensor([jf.forced_token_ids], dtype=torch.long, device=dev)
                logits_t, past = _call_model(chunk_t, past)
                last_logits = logits_t[0, -1].float().cpu().numpy()
                forward_calls += 1
                continue

        if decoder.dfa.is_accepting(state) and not decoder.dfa.transitions.get(state):
            break

        masked = decoder.apply_logit_mask(last_logits, state)
        next_tid = int(np.argmax(masked))
        if not np.isfinite(masked[next_tid]) or next_tid == tokenizer.eos_token_id:
            break

        piece = tokenizer.id_to_piece(next_tid)
        nxt_state = decoder.dfa.step_string(state, piece)
        if nxt_state is None:
            break
        generated.append(next_tid)
        state = nxt_state

        if decoder.dfa.is_accepting(state) and not decoder.dfa.transitions.get(state):
            break

        step_t = torch.tensor([[next_tid]], dtype=torch.long, device=dev)
        logits_t, past = _call_model(step_t, past)
        last_logits = logits_t[0, -1].float().cpu().numpy()
        forward_calls += 1

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    total_toks = len(generated)
    decode_calls = max(0, forward_calls - 1)
    reduction_pct = (1.0 - decode_calls / max(total_toks, 1)) * 100.0

    return TorchJumpForwardBenchmarkResult(
        output_text=tokenizer.decode(generated),
        total_tokens=total_toks,
        model_forward_calls=forward_calls,
        jump_forward_events=jf_events,
        jump_forward_tokens=jf_tokens,
        wall_ms=round(wall_ms, 3),
        step_reduction_pct=round(max(0.0, reduction_pct), 2),
    )


__all__ = [
    "KestrelOOMError",
    "KestrelOffloadableCache",
    "KestrelPagedQwenEngine",
    "PagedGenerationResult",
    "PagedSequenceState",
    "PinnedHostKVPool",
    "TinyCausalLM",
    "TorchJumpForwardBenchmarkResult",
    "extract_kv_list",
    "rebuild_hf_or_list_cache",
    "torch_generate_constrained",
]
