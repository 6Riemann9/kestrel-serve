"""Bit-exact PyTorch KV Offload/Prefetch and Real Torch Jump-Forward Verification Tests."""

from __future__ import annotations

import json

import jsonschema
import torch

from kestrel.decoding.tokenizer import SimpleSubwordTokenizer
from kestrel.engine.hf_backend import (
    KestrelOffloadableCache,
    PinnedHostKVPool,
    TinyCausalLM,
    torch_generate_constrained,
)
from kestrel.kv.cuda_offload import CUDAPagedKVOffloader


def test_direct_pinned_host_offload_bit_exact_roundtrip_without_duplicate_hbm_pool() -> None:
    """Verify zero-duplicate-HBM direct D2H/H2D offload on real PyTorch Transformer KV tensors."""
    torch.manual_seed(7)
    model = TinyCausalLM(vocab_size=128, hidden_dim=32, num_layers=2, num_heads=4, num_kv_heads=2)
    model.eval()

    prompt = torch.randint(1, 128, (1, 37), dtype=torch.long)
    next_tok = torch.randint(1, 128, (1, 1), dtype=torch.long)

    with torch.no_grad():
        out0 = model(prompt, use_cache=True)
        ref_logits = model(next_tok, past_key_values=out0["past_key_values"], use_cache=True)["logits"]

        host_pool = PinnedHostKVPool(
            max_slots=4,
            num_layers=2,
            num_kv_heads=2,
            max_seq_len=64,
            head_dim=8,
            dtype=torch.float32,
            device="cpu",
        )
        cache_mgr = KestrelOffloadableCache(host_pool)
        hid = cache_mgr.offload_async(out0["past_key_values"])
        cache_mgr.wait_offload_complete(hid)

        # Destroy original KV tensors in-place to prove reload comes purely from CPU host_pool
        for k, v in out0["past_key_values"]:
            k.fill_(999.0)
            v.fill_(999.0)

        cache_mgr.prefetch_async(hid)
        reloaded_kv = cache_mgr.finalize_prefetch(hid)
        reloaded_logits = model(next_tok, past_key_values=reloaded_kv, use_cache=True)["logits"]
        cache_mgr.release(hid)

    max_diff = float((ref_logits - reloaded_logits).abs().max().item())
    assert max_diff == 0.0, f"Expected bit-exact KV reload, got max_diff={max_diff}"
    assert host_pool.total_bytes_d2h > 0
    assert host_pool.total_bytes_h2d == host_pool.total_bytes_d2h


def test_cuda_paged_offloader_coalesced_batch_dma_and_bandwidth() -> None:
    offloader = CUDAPagedKVOffloader(
        num_hbm_blocks=8,
        num_host_blocks=8,
        num_layers=2,
        num_kv_heads=2,
        block_size=16,
        head_dim=8,
        dtype=torch.float32,
        device="cpu",
    )
    src_data = torch.randn_like(offloader.hbm_pool[:4])
    offloader.hbm_pool[:4].copy_(src_data)

    # Coalesced batch D2H across 2 contiguous runs: [0,1] -> [2,3] and [3] -> [6]
    tr_d2h = offloader.offload_blocks_async(1, hbm_slots=[0, 1, 3], host_slots=[2, 3, 6])
    assert tr_d2h.num_runs == 2
    offloader.synchronize_batch(1)

    offloader.hbm_pool.zero_()
    # Relocate to brand-new HBM slots [4, 5, 7]
    tr_h2d = offloader.prefetch_blocks_async(2, host_slots=[2, 3, 6], hbm_slots=[4, 5, 7])
    assert tr_h2d.num_runs == 2
    offloader.synchronize_batch(2)

    assert torch.equal(offloader.hbm_pool[4], src_data[0])
    assert torch.equal(offloader.hbm_pool[5], src_data[1])
    assert torch.equal(offloader.hbm_pool[7], src_data[3])

    bw = offloader.benchmark_pcie_bandwidth_gbps(num_blocks=4, iters=3)
    assert bw["d2h_gbps"] > 0.0 and bw["h2d_gbps"] > 0.0


def test_real_pytorch_jump_forward_constrained_generation() -> None:
    torch.manual_seed(123)
    tok = SimpleSubwordTokenizer()
    model = TinyCausalLM(vocab_size=tok.vocab_size, hidden_dim=48, num_layers=2, num_heads=4, num_kv_heads=2)
    model.eval()

    schema = {
        "type": "object",
        "properties": {
            "tool": {"type": "string", "enum": ["python_exec", "sql_query"]},
            "arguments": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "maxLength": 16},
                    "limit": {"type": "integer"},
                },
                "required": ["query", "limit"],
            },
        },
        "required": ["tool", "arguments"],
    }
    prompt_ids = tok.encode("System: Return tool JSON.\n")

    std = torch_generate_constrained(
        model, tok, prompt_ids, schema, max_new_tokens=80, enable_jump_forward=False
    )
    jf = torch_generate_constrained(
        model, tok, prompt_ids, schema, max_new_tokens=80, enable_jump_forward=True
    )

    jsonschema.validate(instance=json.loads(std.output_text), schema=schema)
    jsonschema.validate(instance=json.loads(jf.output_text), schema=schema)
    assert jf.jump_forward_events >= 2
    assert jf.model_forward_calls < std.model_forward_calls
