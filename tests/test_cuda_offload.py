"""Bit-exact PyTorch KV Offload/Prefetch and Real Torch Jump-Forward Verification Tests."""

from __future__ import annotations

import json

import jsonschema
import torch

from kestrel.decoding.tokenizer import SimpleSubwordTokenizer
from kestrel.engine.hf_backend import KestrelTensorKVBridge, TinyCausalLM, torch_generate_constrained
from kestrel.kv.cuda_offload import CUDAPagedKVOffloader


def test_cuda_offloader_bit_exact_kv_cache_roundtrip_on_real_pytorch_transformer() -> None:
    """Verify real PyTorch Transformer KV offload -> zero GPU pool -> prefetch -> bit-exact logits!"""
    torch.manual_seed(7)
    model = TinyCausalLM(vocab_size=128, hidden_dim=32, num_layers=2, num_heads=4, num_kv_heads=2)
    model.eval()

    # 37 tokens = 2 full blocks (block_size=16) + 5-token partial tail
    prompt = torch.randint(1, 128, (1, 37), dtype=torch.long)
    next_tok = torch.randint(1, 128, (1, 1), dtype=torch.long)

    with torch.no_grad():
        out0 = model(prompt, use_cache=True)
        ref_logits = model(next_tok, past_key_values=out0["past_key_values"], use_cache=True)["logits"]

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
        bridge = KestrelTensorKVBridge(offloader)
        hid = bridge.pack_and_offload_async(
            out0["past_key_values"], hbm_slots=[0, 1], host_slots=[2, 3]
        )
        bridge.wait_offload_complete(hid)

        # Explicitly destroy HBM slots to prove reloaded cache truly comes from Host pool
        offloader.hbm_pool.fill_(999.0)
        bridge.prefetch_async(hid, dst_hbm_slots=[5, 6])
        reloaded_kv = bridge.unpack_reloaded(hid)
        reloaded_logits = model(next_tok, past_key_values=reloaded_kv, use_cache=True)["logits"]

    max_diff = float((ref_logits - reloaded_logits).abs().max().item())
    assert max_diff == 0.0, f"Expected bit-exact KV reload, got max_diff={max_diff}"
    assert offloader.total_bytes_d2h == 2 * offloader.bytes_per_block
    assert offloader.total_bytes_h2d == 2 * offloader.bytes_per_block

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
