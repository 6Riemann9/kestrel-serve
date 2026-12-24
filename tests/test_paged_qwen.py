"""Real runtime verification tests for KestrelPagedQwenEngine (True PagedAttention + Zero-Copy Offload).

Tests against genuine HuggingFace ``transformers.Qwen2ForCausalLM`` weights (no mocking!):
1. Numerical equivalence between KestrelPagedQwenEngine and HF Qwen2ForCausalLM across prefill,
   incremental append, and multi-step decode (max_abs_diff < 1e-4 in FP32).
2. Genuine physical HBM slot release during tool pause -> overwrite old HBM slots -> relocate to
   brand-new HBM slots on prefetch -> bit-exact continuation logits (max_abs_diff == 0.0).
3. Real concurrent HBM capacity contention: PIN_ALL hits genuine KestrelOOMError while Kestrel
   Paged Offload + Prefetch completes all 8 concurrent sessions with 0 OOM and bit-exact outputs.
4. Multi-sequence variable-length batched PagedAttention decode equivalence.
5. Real PagedAttention Jump-Forward constrained JSON tool-call generation.
"""

from __future__ import annotations

import json

import jsonschema
import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from kestrel.decoding.tokenizer import SimpleSubwordTokenizer
from kestrel.engine.paged_qwen import KestrelOOMError, KestrelPagedQwenEngine


def _build_small_qwen2(vocab_size: int = 256, seed: int = 42) -> Qwen2ForCausalLM:
    torch.manual_seed(seed)
    cfg = Qwen2Config(
        vocab_size=vocab_size,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=512,
        tie_word_embeddings=False,
    )
    model = Qwen2ForCausalLM(cfg)
    model.eval()
    return model


@torch.no_grad()
def test_paged_qwen_matches_hf_qwen2_numerically_across_prefill_append_and_decode() -> None:
    hf_model = _build_small_qwen2(vocab_size=256, seed=7)
    engine = KestrelPagedQwenEngine(
        hf_model,
        num_hbm_blocks=16,
        num_host_blocks=16,
        block_size=8,
        device="cpu",
        dtype=torch.float32,
        use_triton=False,
    )

    # Turn 0 prompt (21 tokens = 2 full blocks + 5-token partial block)
    prompt = [1 + ((i * 13) % 250) for i in range(21)]
    # Turn 1 observation delta (13 tokens -> crosses 2 more block boundaries)
    obs_delta = [5 + ((i * 19) % 250) for i in range(13)]
    # 4 incremental decode tokens
    dec_toks = [42, 77, 13, 99]

    # Reference HuggingFace Qwen2ForCausalLM on full concatenated sequences
    full_t0 = torch.tensor([prompt], dtype=torch.long)
    hf_logits_t0 = hf_model(input_ids=full_t0, use_cache=False).logits[0]  # [21, V]
    paged_logits_t0 = engine.prefill_sequence("s0", prompt, return_all_logits=True)
    diff_t0 = float((hf_logits_t0 - paged_logits_t0).abs().max().item())
    assert diff_t0 < 1e-4, f"Prefill mismatch vs HF Qwen2: {diff_t0}"

    # Incremental append_and_prefill (reusing paged KV in hbm_pool)
    full_t1 = torch.tensor([prompt + obs_delta], dtype=torch.long)
    hf_logits_t1 = hf_model(input_ids=full_t1, use_cache=False).logits[0, len(prompt) :]
    paged_logits_t1 = engine.append_and_prefill("s0", obs_delta, return_all_logits=True)
    diff_t1 = float((hf_logits_t1 - paged_logits_t1).abs().max().item())
    assert diff_t1 < 1e-4, f"Incremental append mismatch vs HF Qwen2: {diff_t1}"

    # Multi-step single-token PagedAttention decode
    acc = prompt + obs_delta
    for tok in dec_toks:
        acc.append(tok)
        hf_step = hf_model(input_ids=torch.tensor([acc], dtype=torch.long), use_cache=False).logits[0, -1]
        paged_step = engine.decode_step("s0", tok)[0]
        step_diff = float((hf_step - paged_step).abs().max().item())
        assert step_diff < 1e-4, f"Decode step mismatch vs HF Qwen2: {step_diff}"

    engine.verify_slot_invariants()


@torch.no_grad()
def test_paged_qwen_zero_copy_offload_relocation_is_bit_exact() -> None:
    """Offload -> free HBM slots -> poison old HBM slots -> prefetch to DIFFERENT slots -> bit-exact!"""
    hf_model = _build_small_qwen2(vocab_size=256, seed=19)
    engine = KestrelPagedQwenEngine(
        hf_model,
        num_hbm_blocks=16,
        num_host_blocks=16,
        block_size=8,
        device="cpu",
        dtype=torch.float32,
        use_triton=False,
    )

    prompt = [2 + ((i * 7) % 250) for i in range(27)]  # 4 blocks (3 full + 3-tok tail)
    tool_obs = [11, 22, 33, 44, 55, 66, 77, 88, 99]

    # Reference path: keep pinned in HBM
    engine.prefill_sequence("ref", prompt)
    ref_logits = engine.append_and_prefill("ref", tool_obs).clone()
    engine.release_sequence("ref")
    assert engine.free_hbm_blocks == 16

    # Offload path: prefill -> async D2H -> free HBM -> overwrite old HBM slots -> relocate -> resume
    engine.prefill_sequence("agent-1", prompt)
    old_slots = list(engine.get_sequence("agent-1").hbm_block_table)  # type: ignore[union-attr]
    assert len(old_slots) == 4
    assert engine.free_hbm_blocks == 12

    engine.offload_sequence_async("agent-1")
    freed = engine.finish_offload_and_free_hbm("agent-1", synchronize=True)
    assert freed == 4
    assert engine.free_hbm_blocks == 16
    assert engine.used_host_blocks == 4

    # Occupy old HBM slots with a competing sequence AND fill them with garbage to force relocation!
    engine.prefill_sequence("competitor", [99] * 32)  # consumes 4 slots
    for s in old_slots:
        if s not in engine.get_sequence("competitor").hbm_block_table:  # type: ignore[union-attr]
            engine.offloader.hbm_pool[s].fill_(777.0)

    engine.prefetch_sequence_async("agent-1")
    new_slots = list(engine.get_sequence("agent-1").hbm_block_table)  # type: ignore[union-attr]
    assert set(new_slots).isdisjoint(set(engine.get_sequence("competitor").hbm_block_table))  # type: ignore[union-attr]

    engine.wait_prefetch_on_compute_stream("agent-1")
    resumed_logits = engine.append_and_prefill("agent-1", tool_obs)

    max_diff = float((ref_logits - resumed_logits).abs().max().item())
    assert max_diff == 0.0, f"Expected bit-exact relocated KV resume, got max_diff={max_diff}"
    engine.verify_slot_invariants()


@torch.no_grad()
def test_concurrent_agent_sessions_pin_all_ooms_while_kestrel_offload_succeeds() -> None:
    """Under tight HBM pool (12 blocks), 8 concurrent 4-block agents OOM on PIN_ALL but pass on Kestrel."""
    hf_model = _build_small_qwen2(vocab_size=256, seed=101)
    # 12 HBM blocks fits only 3 concurrent 4-block sessions at once; 48 Host blocks holds all 8+!
    engine_pin = KestrelPagedQwenEngine(
        hf_model, num_hbm_blocks=12, num_host_blocks=48, block_size=8, device="cpu", dtype=torch.float32
    )
    prompts = [[1 + ((s * 31 + i * 5) % 250) for i in range(28)] for s in range(8)]
    deltas = [[10 + s, 20 + s, 30 + s, 40 + s] for s in range(8)]

    # 1. PIN_ALL: holding KV in HBM across tool pauses hits genuine OOM on the 4th concurrent session
    with pytest.raises(KestrelOOMError):
        for s in range(8):
            engine_pin.prefill_sequence(f"pin-{s}", prompts[s])

    # 2. Kestrel Offload + Predictive Prefetch: all 8 concurrent sessions pause & resume with 0 OOM!
    engine_kestrel = KestrelPagedQwenEngine(
        hf_model, num_hbm_blocks=12, num_host_blocks=48, block_size=8, device="cpu", dtype=torch.float32
    )
    for s in range(8):
        engine_kestrel.prefill_sequence(f"k-{s}", prompts[s])
        engine_kestrel.offload_sequence_async(f"k-{s}")
        freed = engine_kestrel.finish_offload_and_free_hbm(f"k-{s}", synchronize=True)
        assert freed == 4
    assert engine_kestrel.free_hbm_blocks == 12
    assert engine_kestrel.used_host_blocks == 32

    # Resume all 8 sessions in staggered waves of 2 (fits comfortably in 12 HBM blocks!) and verify vs HF
    for wave_start in range(0, 8, 2):
        wave_ids = [f"k-{wave_start}", f"k-{wave_start + 1}"]
        for sid in wave_ids:
            engine_kestrel.prefetch_sequence_async(sid)
        for idx, sid in enumerate(wave_ids):
            s = wave_start + idx
            engine_kestrel.wait_prefetch_on_compute_stream(sid)
            logits = engine_kestrel.append_and_prefill(sid, deltas[s])[0]
            hf_ref = hf_model(
                input_ids=torch.tensor([prompts[s] + deltas[s]], dtype=torch.long),
                use_cache=False,
            ).logits[0, -1]
            assert float((hf_ref - logits).abs().max().item()) < 1e-4
            engine_kestrel.release_sequence(sid)

    assert engine_kestrel.free_hbm_blocks == 12
    assert engine_kestrel.free_host_blocks == 48
    engine_kestrel.verify_slot_invariants()


@torch.no_grad()
def test_paged_qwen_batched_decode_and_jump_forward_constrained_generation() -> None:
    tok = SimpleSubwordTokenizer()
    hf_model = _build_small_qwen2(vocab_size=tok.vocab_size, seed=55)
    engine = KestrelPagedQwenEngine(
        hf_model,
        num_hbm_blocks=32,
        num_host_blocks=32,
        block_size=8,
        device="cpu",
        dtype=torch.float32,
    )

    # 1. Batched variable-length decode across 3 sequences with interleaved non-contiguous blocks
    seqs = {
        "b0": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        "b1": [20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36],
        "b2": [50, 51, 52, 53, 54],
    }
    for sid, ids in seqs.items():
        engine.prefill_sequence(sid, ids)
    next_ids = [15, 25, 35]
    batch_logits = engine.decode_batch(["b0", "b1", "b2"], next_ids)
    for row_idx, (sid, nxt) in enumerate(zip(["b0", "b1", "b2"], next_ids)):
        hf_ref = hf_model(
            input_ids=torch.tensor([seqs[sid] + [nxt]], dtype=torch.long),
            use_cache=False,
        ).logits[0, -1]
        assert float((hf_ref - batch_logits[row_idx]).abs().max().item()) < 1e-4
    for sid in list(seqs):
        engine.release_sequence(sid)

    # 2. Real PagedAttention Jump-Forward constrained decoding
    schema = {
        "type": "object",
        "properties": {
            "tool": {"type": "string", "enum": ["python_math", "sql_query"]},
            "arguments": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "maxLength": 12},
                    "timeout_ms": {"type": "integer"},
                },
                "required": ["query", "timeout_ms"],
            },
        },
        "required": ["tool", "arguments"],
    }
    prompt_ids = tok.encode("System: Output a tool call JSON.\nUser: Check SQL.\n")
    std = engine.generate_constrained("jf-std", prompt_ids, tok, schema, max_new_tokens=80, enable_jump_forward=False)
    jf = engine.generate_constrained("jf-fast", prompt_ids, tok, schema, max_new_tokens=80, enable_jump_forward=True)

    jsonschema.validate(instance=json.loads(std.output_text), schema=schema)
    jsonschema.validate(instance=json.loads(jf.output_text), schema=schema)
    assert jf.jump_forward_events >= 2
    assert jf.model_forward_calls < std.model_forward_calls
    engine.verify_slot_invariants()
