"""Real PyTorch & HuggingFace Transformer Execution Backend for Kestrel.

Provides:
1. ``KestrelTensorKVCache``: Extracts real per-layer ``(K, V)`` tensors into
   ``CUDAPagedKVOffloader``'s pinned host pool asynchronously on ``d2h_stream`` during
   tool pauses (genuinely freeing GPU HBM), and prefetches them back on ``h2d_stream``
   before tool completion with bit-exact tensor preservation!
2. ``hf_generate_with_jump_forward``: Real PyTorch / HuggingFace causal LM generation
   combining ``ConstrainedDecoder`` logit masking + batched Jump-Forward KV prefill
   injection (works identically on ``Qwen2.5-1.5B/3B`` on Colab GPU and on
   ``TinyCausalLM`` on CPU!).
3. ``TinyCausalLM``: Lightweight 2-layer PyTorch GQA Transformer with real KV cache
   used in unit tests to verify bit-exact KV offload/reload equivalence and real
   PyTorch Jump-Forward speedup on CPU without multi-GB weight downloads.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from kestrel.decoding.constrained_decoder import ConstrainedDecoder
from kestrel.decoding.tokenizer import TokenizerProtocol
from kestrel.kv.cuda_offload import CUDAPagedKVOffloader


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

        # Expand GQA KV heads to match Q heads
        k_exp = k.repeat_interleave(self.gqa_groups, dim=1)
        v_exp = v.repeat_interleave(self.gqa_groups, dim=1)

        total_len = k_exp.shape[2]
        scores = torch.matmul(q, k_exp.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if seq_len > 1:
            # Causal mask for prefill / jump-forward multi-token chunks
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
# Real Paged KV Extraction & Async HBM <-> Pinned Host Offload Bridge
# ------------------------------------------------------------------
def extract_kv_list(past_key_values: Any) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Normalize HuggingFace ``DynamicCache`` (v4/v5) or tuple-list KV cache into ``[(K, V), ...]``."""
    if past_key_values is None:
        return []
    # transformers v5 DynamicCache stores .layers[i].keys / .values
    if hasattr(past_key_values, "layers") and past_key_values.layers:
        return [(layer.keys, layer.values) for layer in past_key_values.layers]
    # transformers v4 DynamicCache stores .key_cache / .value_cache
    if hasattr(past_key_values, "key_cache") and hasattr(past_key_values, "value_cache"):
        return list(zip(past_key_values.key_cache, past_key_values.value_cache))
    # Plain list/tuple of (K, V) pairs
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


class KestrelTensorKVBridge:
    """Packs real per-layer ``(K, V)`` tensors into paged blocks for ``CUDAPagedKVOffloader``.

    Demonstrates exact physical offload & reload of real LLM KV caches during tool pauses:
    1. ``pack_and_offload_async(kv_list)`` packs all full ``block_size`` pages into
       ``CUDAPagedKVOffloader`` and submits non-blocking D2H copies on ``d2h_stream``.
       The caller may then drop references to GPU KV tensors so HBM is freed immediately!
    2. ``prefetch_and_unpack(handle)`` submits non-blocking H2D prefetches on ``h2d_stream``,
       synchronizes cleanly on the compute stream, and reconstructs bit-exact ``[(K, V), ...]``!
    """

    def __init__(self, offloader: CUDAPagedKVOffloader) -> None:
        self.offloader = offloader
        self._next_handle_id = 1
        self._handles: dict[int, dict[str, Any]] = {}

    def pack_and_offload_async(
        self,
        past_key_values: Any,
        *,
        hbm_slots: list[int],
        host_slots: list[int],
    ) -> int:
        """Pack batch=1 KV cache into block-first HBM slots and launch async D2H offload."""
        kv_list = extract_kv_list(past_key_values)
        if not kv_list:
            raise ValueError("Cannot offload empty past_key_values")

        bsz, n_kv_heads, seq_len, head_dim = kv_list[0][0].shape
        assert bsz == 1, "Paged offload bridge expects batch_size=1 sequence cache"
        p = self.offloader.block_size
        n_full = seq_len // p
        rem = seq_len % p
        if len(hbm_slots) < n_full or len(host_slots) < n_full:
            raise ValueError(f"Need at least {n_full} HBM & Host slots for seq_len={seq_len}, block_size={p}")

        handle_id = self._next_handle_id
        self._next_handle_id += 1

        block_ids: list[int] = []
        for blk_idx in range(n_full):
            s0 = blk_idx * p
            s1 = s0 + p
            hbm_slot = hbm_slots[blk_idx]
            host_slot = host_slots[blk_idx]
            # Write each layer's K and V slice into Block-First pool tensor
            for layer_idx, (k, v) in enumerate(kv_list):
                self.offloader.hbm_pool[hbm_slot, layer_idx, 0].copy_(k[0, :, s0:s1, :])
                self.offloader.hbm_pool[hbm_slot, layer_idx, 1].copy_(v[0, :, s0:s1, :])
            bid = handle_id * 10_000 + blk_idx
            self.offloader.offload_block_async(bid, hbm_slot, host_slot)
            block_ids.append(bid)

        # Keep small partial tail (< block_size tokens) on CPU as well
        tail_cpu: list[tuple[torch.Tensor, torch.Tensor]] = []
        if rem > 0:
            s0 = n_full * p
            for k, v in kv_list:
                tail_cpu.append((k[:, :, s0:, :].detach().cpu(), v[:, :, s0:, :].detach().cpu()))

        self._handles[handle_id] = {
            "num_layers": len(kv_list),
            "num_kv_heads": n_kv_heads,
            "head_dim": head_dim,
            "seq_len": seq_len,
            "n_full": n_full,
            "host_slots": list(host_slots[:n_full]),
            "block_ids": block_ids,
            "tail_cpu": tail_cpu,
            "orig_dtype": kv_list[0][0].dtype,
            "orig_device": kv_list[0][0].device,
        }
        return handle_id

    def wait_offload_complete(self, handle_id: int) -> None:
        meta = self._handles[handle_id]
        for bid in meta["block_ids"]:
            self.offloader.synchronize_block(bid)

    def prefetch_async(self, handle_id: int, dst_hbm_slots: list[int]) -> list[int]:
        """Launch async H2D prefetch for all offloaded blocks of ``handle_id``."""
        meta = self._handles[handle_id]
        n_full = meta["n_full"]
        assert len(dst_hbm_slots) >= n_full
        prefetch_bids: list[int] = []
        for idx in range(n_full):
            bid = handle_id * 10_000 + 5_000 + idx
            self.offloader.prefetch_block_async(bid, meta["host_slots"][idx], dst_hbm_slots[idx])
            prefetch_bids.append(bid)
        meta["prefetch_bids"] = prefetch_bids
        meta["dst_hbm_slots"] = list(dst_hbm_slots[:n_full])
        return prefetch_bids

    def unpack_reloaded(
        self,
        handle_id: int,
        *,
        as_hf_dynamic_cache: bool = False,
    ) -> Any:
        """Wait on H2D events and reconstruct bit-exact per-layer ``(K, V)`` tensors."""
        meta = self._handles[handle_id]
        for bid in meta.get("prefetch_bids", []):
            self.offloader.synchronize_block(bid)

        n_layers = meta["num_layers"]
        n_full = meta["n_full"]
        p = self.offloader.block_size
        dst_slots = meta["dst_hbm_slots"]
        dev = meta["orig_device"]
        dtype = meta["orig_dtype"]

        kv_list: list[tuple[torch.Tensor, torch.Tensor]] = []
        for layer_idx in range(n_layers):
            if n_full > 0:
                k_blocks = [
                    self.offloader.hbm_pool[slot, layer_idx, 0].unsqueeze(0)
                    for slot in dst_slots
                ]
                v_blocks = [
                    self.offloader.hbm_pool[slot, layer_idx, 1].unsqueeze(0)
                    for slot in dst_slots
                ]
                k_full = torch.cat(k_blocks, dim=2)
                v_full = torch.cat(v_blocks, dim=2)
            else:
                k_full = torch.empty((1, meta["num_kv_heads"], 0, meta["head_dim"]), device=dev, dtype=dtype)
                v_full = torch.empty((1, meta["num_kv_heads"], 0, meta["head_dim"]), device=dev, dtype=dtype)

            if meta["tail_cpu"]:
                kt, vt = meta["tail_cpu"][layer_idx]
                k_full = torch.cat([k_full, kt.to(device=dev, dtype=dtype)], dim=2)
                v_full = torch.cat([v_full, vt.to(device=dev, dtype=dtype)], dim=2)

            kv_list.append((k_full.to(dtype=dtype), v_full.to(dtype=dtype)))

        return rebuild_hf_or_list_cache(kv_list, as_hf_dynamic_cache=as_hf_dynamic_cache)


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
    """Run real PyTorch KV-cached generation with FSM Logit Masking & Jump-Forward prefill!

    Works seamlessly with BOTH ``TinyCausalLM`` (CPU unit tests) and real HuggingFace
    ``AutoModelForCausalLM`` (e.g., ``Qwen2.5-1.5B-Instruct`` on Google Colab GPU).
    """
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

    # 1. Initial prompt prefill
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
                # Batch-prefill ALL deterministic forced tokens in a SINGLE forward pass!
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
    # Exclude initial prompt prefill call when reporting decode forward-step savings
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
