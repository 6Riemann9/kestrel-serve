"""True PagedAttention Operators (CUDA Triton Kernels + Exact PyTorch Fallback).

Reads and writes directly against Kestrel's physical block-indexed KV tensor pool:
    ``hbm_pool[:, layer_idx, 0]`` -> ``k_cache`` of shape ``[num_blocks, num_kv_heads, block_size, head_dim]``
    ``hbm_pool[:, layer_idx, 1]`` -> ``v_cache`` of shape ``[num_blocks, num_kv_heads, block_size, head_dim]``

Zero redundant ``DynamicCache`` concatenation, zero duplicate GPU HBM pools, and seamless
support for physical block relocation after async D2H offload -> H2D prefetch via ``block_tables``.
"""

from __future__ import annotations

import math
from contextlib import nullcontext

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except (ImportError, RuntimeError):  # pragma: no cover - CPU / non-Triton environments
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False


def _prof_ctx(name: str):
    if hasattr(torch, "profiler") and hasattr(torch.profiler, "record_function"):
        return torch.profiler.record_function(name)
    return nullcontext()


if HAS_TRITON:

    @triton.jit
    def _store_kv_paged_kernel(
        k_ptr,
        v_ptr,
        k_cache_ptr,
        v_cache_ptr,
        slot_mapping_ptr,
        stride_kt,
        stride_kh,
        stride_kd,
        stride_vt,
        stride_vh,
        stride_vd,
        stride_kcb,
        stride_kch,
        stride_kct,
        stride_kcd,
        stride_vcb,
        stride_vch,
        stride_vct,
        stride_vcd,
        BLOCK_SIZE: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        tok_idx = tl.program_id(0)
        kv_head_idx = tl.program_id(1)
        slot = tl.load(slot_mapping_ptr + tok_idx)
        if slot < 0:
            return
        phys_blk = slot // BLOCK_SIZE
        blk_off = slot % BLOCK_SIZE

        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < HEAD_DIM

        k_src = k_ptr + tok_idx * stride_kt + kv_head_idx * stride_kh + offs_d * stride_kd
        v_src = v_ptr + tok_idx * stride_vt + kv_head_idx * stride_vh + offs_d * stride_vd
        k_val = tl.load(k_src, mask=mask_d, other=0.0)
        v_val = tl.load(v_src, mask=mask_d, other=0.0)

        k_dst = (
            k_cache_ptr
            + phys_blk * stride_kcb
            + kv_head_idx * stride_kch
            + blk_off * stride_kct
            + offs_d * stride_kcd
        )
        v_dst = (
            v_cache_ptr
            + phys_blk * stride_vcb
            + kv_head_idx * stride_vch
            + blk_off * stride_vct
            + offs_d * stride_vcd
        )
        tl.store(k_dst, k_val, mask=mask_d)
        tl.store(v_dst, v_val, mask=mask_d)

    @triton.jit
    def _paged_attention_decode_kernel(
        q_ptr,
        k_cache_ptr,
        v_cache_ptr,
        block_tables_ptr,
        context_lens_ptr,
        out_ptr,
        scale,
        stride_qs,
        stride_qh,
        stride_qd,
        stride_kcb,
        stride_kch,
        stride_kct,
        stride_kcd,
        stride_vcb,
        stride_vch,
        stride_vct,
        stride_vcd,
        stride_bts,
        stride_btb,
        stride_os,
        stride_oh,
        stride_od,
        GQA_GROUPS: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        seq_idx = tl.program_id(0)
        head_idx = tl.program_id(1)
        kv_head_idx = head_idx // GQA_GROUPS

        ctx_len = tl.load(context_lens_ptr + seq_idx)
        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < HEAD_DIM
        offs_t = tl.arange(0, BLOCK_SIZE)

        q_vec = tl.load(
            q_ptr + seq_idx * stride_qs + head_idx * stride_qh + offs_d * stride_qd,
            mask=mask_d,
            other=0.0,
        ).to(tl.float32)

        m_i = -float("inf")
        l_i = 0.0
        acc = tl.zeros([BLOCK_D], dtype=tl.float32)

        num_blocks = tl.cdiv(ctx_len, BLOCK_SIZE)
        for blk_idx in range(num_blocks):
            phys_blk = tl.load(block_tables_ptr + seq_idx * stride_bts + blk_idx * stride_btb)
            tok_pos = blk_idx * BLOCK_SIZE + offs_t
            valid_t = tok_pos < ctx_len

            k_ptrs = (
                k_cache_ptr
                + phys_blk * stride_kcb
                + kv_head_idx * stride_kch
                + offs_t[:, None] * stride_kct
                + offs_d[None, :] * stride_kcd
            )
            k_blk = tl.load(k_ptrs, mask=valid_t[:, None] & mask_d[None, :], other=0.0).to(tl.float32)

            scores = tl.sum(k_blk * q_vec[None, :], axis=1) * scale
            scores = tl.where(valid_t, scores, -float("inf"))

            blk_max = tl.max(scores, axis=0)
            m_new = tl.maximum(m_i, blk_max)
            alpha = tl.exp(m_i - m_new)
            p = tl.where(valid_t, tl.exp(scores - m_new), 0.0)

            v_ptrs = (
                v_cache_ptr
                + phys_blk * stride_vcb
                + kv_head_idx * stride_vch
                + offs_t[:, None] * stride_vct
                + offs_d[None, :] * stride_vcd
            )
            v_blk = tl.load(v_ptrs, mask=valid_t[:, None] & mask_d[None, :], other=0.0).to(tl.float32)

            acc = acc * alpha + tl.sum(p[:, None] * v_blk, axis=0)
            l_i = l_i * alpha + tl.sum(p, axis=0)
            m_i = m_new

        out_vec = acc / tl.maximum(l_i, 1e-12)
        tl.store(
            out_ptr + seq_idx * stride_os + head_idx * stride_oh + offs_d * stride_od,
            out_vec.to(out_ptr.dtype.element_ty),
            mask=mask_d,
        )

    @triton.jit
    def _paged_attention_prefill_kernel(
        q_ptr,
        k_cache_ptr,
        v_cache_ptr,
        block_tables_ptr,
        context_lens_ptr,
        query_starts_ptr,
        query_lens_ptr,
        out_ptr,
        scale,
        stride_qt,
        stride_qh,
        stride_qd,
        stride_kcb,
        stride_kch,
        stride_kct,
        stride_kcd,
        stride_vcb,
        stride_vch,
        stride_vct,
        stride_vcd,
        stride_bts,
        stride_btb,
        stride_ot,
        stride_oh,
        stride_od,
        GQA_GROUPS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        seq_idx = tl.program_id(0)
        head_idx = tl.program_id(1)
        q_blk_idx = tl.program_id(2)
        kv_head_idx = head_idx // GQA_GROUPS

        q_start = tl.load(query_starts_ptr + seq_idx)
        q_len = tl.load(query_lens_ptr + seq_idx)
        ctx_len = tl.load(context_lens_ptr + seq_idx)
        past_len = ctx_len - q_len

        q_offs = q_blk_idx * BLOCK_M + tl.arange(0, BLOCK_M)
        q_mask = q_offs < q_len
        if q_blk_idx * BLOCK_M >= q_len:
            return

        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < HEAD_DIM
        offs_n = tl.arange(0, BLOCK_SIZE)

        q_ptrs = (
            q_ptr
            + (q_start + q_offs[:, None]) * stride_qt
            + head_idx * stride_qh
            + offs_d[None, :] * stride_qd
        )
        q_blk = tl.load(q_ptrs, mask=q_mask[:, None] & mask_d[None, :], other=0.0)

        m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, BLOCK_D], dtype=tl.float32)

        # Causal upper bound for the last query token in this BLOCK_M tile
        max_q_pos = tl.minimum(past_len + q_blk_idx * BLOCK_M + BLOCK_M - 1, ctx_len - 1)
        num_kv_blocks = tl.cdiv(max_q_pos + 1, BLOCK_SIZE)
        q_abs_pos = past_len + q_offs  # [BLOCK_M]

        for blk_idx in range(num_kv_blocks):
            phys_blk = tl.load(block_tables_ptr + seq_idx * stride_bts + blk_idx * stride_btb)
            kv_pos = blk_idx * BLOCK_SIZE + offs_n  # [BLOCK_SIZE]
            causal_mask = (kv_pos[None, :] <= q_abs_pos[:, None]) & (kv_pos[None, :] < ctx_len) & q_mask[:, None]

            k_ptrs = (
                k_cache_ptr
                + phys_blk * stride_kcb
                + kv_head_idx * stride_kch
                + offs_n[:, None] * stride_kct
                + offs_d[None, :] * stride_kcd
            )
            k_blk = tl.load(k_ptrs, mask=(kv_pos[:, None] < ctx_len) & mask_d[None, :], other=0.0)

            # Tensor Core dot: [BLOCK_M, BLOCK_D] @ [BLOCK_D, BLOCK_SIZE] -> [BLOCK_M, BLOCK_SIZE]
            scores = tl.dot(q_blk, tl.trans(k_blk)).to(tl.float32) * scale
            scores = tl.where(causal_mask, scores, -float("inf"))

            blk_max = tl.max(scores, axis=1)
            has_valid = blk_max > -1e30
            m_new = tl.where(has_valid, tl.maximum(m_i, blk_max), m_i)
            alpha = tl.where(has_valid & (m_i > -1e30), tl.exp(m_i - m_new), tl.where(has_valid, 0.0, 1.0))
            p = tl.where(causal_mask, tl.exp(scores - m_new[:, None]), 0.0)

            v_ptrs = (
                v_cache_ptr
                + phys_blk * stride_vcb
                + kv_head_idx * stride_vch
                + offs_n[:, None] * stride_vct
                + offs_d[None, :] * stride_vcd
            )
            v_blk = tl.load(v_ptrs, mask=(kv_pos[:, None] < ctx_len) & mask_d[None, :], other=0.0)

            acc = acc * alpha[:, None] + tl.dot(p.to(v_blk.dtype), v_blk).to(tl.float32)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            m_i = m_new

        out_blk = acc / tl.maximum(l_i[:, None], 1e-12)
        out_ptrs = (
            out_ptr
            + (q_start + q_offs[:, None]) * stride_ot
            + head_idx * stride_oh
            + offs_d[None, :] * stride_od
        )
        tl.store(out_ptrs, out_blk.to(out_ptr.dtype.element_ty), mask=q_mask[:, None] & mask_d[None, :])


def _next_pow2(n: int) -> int:
    return 1 << (max(1, n) - 1).bit_length()


def triton_paged_attention_available(device: torch.device | str | None = None) -> bool:
    """Return True when native CUDA Triton PagedAttention kernels can execute on ``device``."""
    if not HAS_TRITON:
        return False
    if device is None:
        return torch.cuda.is_available()
    dev = torch.device(device)
    return dev.type == "cuda" and torch.cuda.is_available()


def store_kv_to_paged_cache(
    k: torch.Tensor,
    v: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    *,
    use_triton: bool = True,
) -> None:
    """Write ``k, v`` of shape ``[num_tokens, num_kv_heads, head_dim]`` directly into paged KV cache.

    ``k_cache`` and ``v_cache`` are zero-copy layer views of ``CUDAPagedKVOffloader.hbm_pool`` with
    shape ``[num_hbm_blocks, num_kv_heads, block_size, head_dim]``.
    ``slot_mapping`` has shape ``[num_tokens]`` with ``slot = phys_block * block_size + offset``
    (negative slots are ignored).
    """
    num_tokens, num_kv_heads, head_dim = k.shape
    if num_tokens == 0:
        return
    block_size = k_cache.shape[2]

    with _prof_ctx("kestrel_store_kv_paged"):
        if use_triton and HAS_TRITON and k.is_cuda and k_cache.is_cuda:
            block_d = max(16, _next_pow2(head_dim))
            grid = (num_tokens, num_kv_heads)
            _store_kv_paged_kernel[grid](
                k,
                v,
                k_cache,
                v_cache,
                slot_mapping,
                k.stride(0),
                k.stride(1),
                k.stride(2),
                v.stride(0),
                v.stride(1),
                v.stride(2),
                k_cache.stride(0),
                k_cache.stride(1),
                k_cache.stride(2),
                k_cache.stride(3),
                v_cache.stride(0),
                v_cache.stride(1),
                v_cache.stride(2),
                v_cache.stride(3),
                BLOCK_SIZE=block_size,
                HEAD_DIM=head_dim,
                BLOCK_D=block_d,
            )
            return

        # Exact vectorized PyTorch fallback (also writes in-place into hbm_pool view!)
        valid = slot_mapping >= 0
        if not bool(valid.any()):
            return
        slots = slot_mapping[valid].to(dtype=torch.long)
        phys_blks = torch.div(slots, block_size, rounding_mode="floor")
        blk_offs = slots % block_size
        k_src = k[valid].to(dtype=k_cache.dtype)
        v_src = v[valid].to(dtype=v_cache.dtype)
        # Advanced indexing across non-adjacent dims (0 and 2) yields shape [N, num_kv_heads, head_dim]
        k_cache[phys_blks, :, blk_offs, :] = k_src
        v_cache[phys_blks, :, blk_offs, :] = v_src


def paged_attention_decode(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_tables: torch.Tensor,
    context_lens: torch.Tensor,
    *,
    scale: float | None = None,
    use_triton: bool = True,
) -> torch.Tensor:
    """Single-token-per-sequence PagedAttention decode reading directly from ``k_cache`` / ``v_cache``.

    Args:
        q: ``[num_seqs, num_heads, head_dim]``
        k_cache, v_cache: ``[num_hbm_blocks, num_kv_heads, block_size, head_dim]``
        block_tables: ``[num_seqs, max_blocks_per_seq]`` physical block indices
        context_lens: ``[num_seqs]`` total causal context length per sequence
    """
    num_seqs, num_heads, head_dim = q.shape
    num_kv_heads = k_cache.shape[1]
    block_size = k_cache.shape[2]
    assert num_heads % num_kv_heads == 0
    gqa_groups = num_heads // num_kv_heads
    attn_scale = (1.0 / math.sqrt(head_dim)) if scale is None else scale

    with _prof_ctx("kestrel_paged_attn_decode"):
        if use_triton and HAS_TRITON and q.is_cuda and k_cache.is_cuda and (block_size & (block_size - 1) == 0):
            out = torch.empty_like(q)
            block_d = max(16, _next_pow2(head_dim))
            grid = (num_seqs, num_heads)
            _paged_attention_decode_kernel[grid](
                q,
                k_cache,
                v_cache,
                block_tables,
                context_lens,
                out,
                attn_scale,
                q.stride(0),
                q.stride(1),
                q.stride(2),
                k_cache.stride(0),
                k_cache.stride(1),
                k_cache.stride(2),
                k_cache.stride(3),
                v_cache.stride(0),
                v_cache.stride(1),
                v_cache.stride(2),
                v_cache.stride(3),
                block_tables.stride(0),
                block_tables.stride(1),
                out.stride(0),
                out.stride(1),
                out.stride(2),
                GQA_GROUPS=gqa_groups,
                BLOCK_SIZE=block_size,
                HEAD_DIM=head_dim,
                BLOCK_D=block_d,
            )
            return out

        # Exact PyTorch reference implementation over physical block_tables (no global KV copy)
        outputs: list[torch.Tensor] = []
        for s in range(num_seqs):
            ctx_len = int(context_lens[s].item())
            n_blks = (ctx_len + block_size - 1) // block_size
            phys_blks = block_tables[s, :n_blks].to(dtype=torch.long)
            # Gather sequence blocks: [n_blks, num_kv_heads, block_size, head_dim] -> [num_kv_heads, ctx_len, head_dim]
            k_seq = k_cache[phys_blks].permute(1, 0, 2, 3).reshape(num_kv_heads, n_blks * block_size, head_dim)[:, :ctx_len, :]
            v_seq = v_cache[phys_blks].permute(1, 0, 2, 3).reshape(num_kv_heads, n_blks * block_size, head_dim)[:, :ctx_len, :]
            if gqa_groups > 1:
                k_seq = k_seq.repeat_interleave(gqa_groups, dim=0)
                v_seq = v_seq.repeat_interleave(gqa_groups, dim=0)
            q_s = q[s].unsqueeze(1).float()  # [num_heads, 1, head_dim]
            scores = torch.matmul(q_s, k_seq.float().transpose(-2, -1)) * attn_scale
            probs = F.softmax(scores, dim=-1)
            out_s = torch.matmul(probs, v_seq.float()).squeeze(1).to(dtype=q.dtype)
            outputs.append(out_s)
        return torch.stack(outputs, dim=0)


def paged_attention_prefill(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_tables: torch.Tensor,
    context_lens: torch.Tensor,
    query_starts: torch.Tensor,
    query_lens: torch.Tensor,
    *,
    scale: float | None = None,
    use_triton: bool = True,
    max_q_len: int | None = None,
) -> torch.Tensor:
    """Variable-length causal PagedAttention for Prefill, Prefix-Cached Resume, and Jump-Forward.

    Args:
        q: packed queries ``[total_q_tokens, num_heads, head_dim]``
        k_cache, v_cache: ``[num_hbm_blocks, num_kv_heads, block_size, head_dim]``
        block_tables: ``[num_seqs, max_blocks_per_seq]``
        context_lens: ``[num_seqs]`` total causal length (``past_len + q_len``)
        query_starts: ``[num_seqs]`` start offset in packed ``q``
        query_lens: ``[num_seqs]`` number of query tokens per sequence
    """
    _total_q, num_heads, head_dim = q.shape
    num_seqs = int(context_lens.shape[0])
    num_kv_heads = k_cache.shape[1]
    block_size = k_cache.shape[2]
    assert num_heads % num_kv_heads == 0
    gqa_groups = num_heads // num_kv_heads
    attn_scale = (1.0 / math.sqrt(head_dim)) if scale is None else scale

    with _prof_ctx("kestrel_paged_attn_prefill"):
        can_triton = (
            use_triton
            and HAS_TRITON
            and q.is_cuda
            and k_cache.is_cuda
            and block_size >= 16
            and (block_size & (block_size - 1) == 0)
            and head_dim >= 16
        )
        if can_triton:
            out = torch.empty_like(q)
            block_m = 16
            block_d = max(16, _next_pow2(head_dim))
            resolved_max_q = max_q_len if max_q_len is not None else (
                int(query_lens.max().item()) if num_seqs > 0 else 0
            )
            if resolved_max_q == 0:
                return out
            grid = (num_seqs, num_heads, (resolved_max_q + block_m - 1) // block_m)
            _paged_attention_prefill_kernel[grid](
                q,
                k_cache,
                v_cache,
                block_tables,
                context_lens,
                query_starts,
                query_lens,
                out,
                attn_scale,
                q.stride(0),
                q.stride(1),
                q.stride(2),
                k_cache.stride(0),
                k_cache.stride(1),
                k_cache.stride(2),
                k_cache.stride(3),
                v_cache.stride(0),
                v_cache.stride(1),
                v_cache.stride(2),
                v_cache.stride(3),
                block_tables.stride(0),
                block_tables.stride(1),
                out.stride(0),
                out.stride(1),
                out.stride(2),
                GQA_GROUPS=gqa_groups,
                BLOCK_M=block_m,
                BLOCK_SIZE=block_size,
                HEAD_DIM=head_dim,
                BLOCK_D=block_d,
            )
            return out

        # Exact PyTorch fallback supporting prefix-cached resume & jump-forward chunks
        out = torch.empty_like(q)
        for s in range(num_seqs):
            q_start = int(query_starts[s].item())
            q_len = int(query_lens[s].item())
            if q_len <= 0:
                continue
            ctx_len = int(context_lens[s].item())
            past_len = ctx_len - q_len
            n_blks = (ctx_len + block_size - 1) // block_size
            phys_blks = block_tables[s, :n_blks].to(dtype=torch.long)

            k_seq = k_cache[phys_blks].permute(1, 0, 2, 3).reshape(num_kv_heads, n_blks * block_size, head_dim)[:, :ctx_len, :]
            v_seq = v_cache[phys_blks].permute(1, 0, 2, 3).reshape(num_kv_heads, n_blks * block_size, head_dim)[:, :ctx_len, :]
            if gqa_groups > 1:
                k_seq = k_seq.repeat_interleave(gqa_groups, dim=0)
                v_seq = v_seq.repeat_interleave(gqa_groups, dim=0)

            q_s = q[q_start : q_start + q_len].transpose(0, 1).float()  # [num_heads, q_len, head_dim]
            scores = torch.matmul(q_s, k_seq.float().transpose(-2, -1)) * attn_scale
            q_pos = torch.arange(past_len, ctx_len, device=q.device).unsqueeze(1)
            kv_pos = torch.arange(0, ctx_len, device=q.device).unsqueeze(0)
            causal_mask = kv_pos > q_pos
            scores = scores.masked_fill(causal_mask.unsqueeze(0), float("-inf"))
            probs = F.softmax(scores, dim=-1)
            out_s = torch.matmul(probs, v_seq.float()).transpose(0, 1).to(dtype=q.dtype)
            out[q_start : q_start + q_len] = out_s
        return out
