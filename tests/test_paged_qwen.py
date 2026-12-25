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
from kestrel.engine.paged_qwen import KestrelOOMError, KestrelPagedQwenEngine, resolve_torch_dtype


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

    # Reference path: keep pinned in HBM (do not leave prefix cache behind for the offload test)
    engine.prefill_sequence("ref", prompt)
    ref_logits = engine.append_and_prefill("ref", tool_obs).clone()
    engine.release_sequence("ref", keep_prefix_cache=False)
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

    assert engine_kestrel.active_hbm_blocks == 0
    assert engine_kestrel.allocatable_hbm_blocks == 12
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


@torch.no_grad()
def test_paged_qwen_physical_radix_prefix_cache_zero_recompute_and_lru_eviction() -> None:
    """Verify real cross-request physical HBM Radix prefix hits, numerical match, and O(1) LRU eviction."""
    hf_model = _build_small_qwen2(vocab_size=256, seed=77)
    engine = KestrelPagedQwenEngine(
        hf_model,
        num_hbm_blocks=8,
        num_host_blocks=8,
        block_size=8,
        device="cpu",
        dtype=torch.float32,
        enable_prefix_cache=True,
    )

    shared_sys = [10 + (i % 40) for i in range(24)]  # 3 full blocks
    req_a = shared_sys + [101, 102, 103, 104, 105]  # 4 blocks total
    req_b = shared_sys + [201, 202, 203, 204, 205]  # shares first 3 blocks!

    logits_a = engine.prefill_sequence("req-a", req_a)[0]
    assert engine.get_sequence("req-a").last_prefix_hit_blocks == 0  # type: ignore[union-attr]
    # Second concurrent request must share the exact 3 physical HBM slots (uses only 1 new slot!)
    logits_b = engine.prefill_sequence("req-b", req_b)[0]
    st_a = engine.get_sequence("req-a")
    st_b = engine.get_sequence("req-b")
    assert st_a is not None and st_b is not None
    assert st_b.last_prefix_hit_blocks == 3
    assert st_a.hbm_block_table[:3] == st_b.hbm_block_table[:3]
    assert st_a.hbm_block_table[3] != st_b.hbm_block_table[3]
    assert engine.active_hbm_blocks == 5  # 3 shared + 1 priv A + 1 priv B (NOT 8!)

    hf_ref_a = hf_model(input_ids=torch.tensor([req_a], dtype=torch.long), use_cache=False).logits[0, -1]
    hf_ref_b = hf_model(input_ids=torch.tensor([req_b], dtype=torch.long), use_cache=False).logits[0, -1]
    assert float((hf_ref_a - logits_a).abs().max().item()) < 1e-4
    assert float((hf_ref_b - logits_b).abs().max().item()) < 1e-4

    # Release both -> 3 shared prefix blocks move into _prefix_lru (evictable, zero-recompute on next hit)
    engine.release_sequence("req-a")
    engine.release_sequence("req-b")
    assert engine.active_hbm_blocks == 0
    assert engine.evictable_prefix_blocks == 3

    # Request C with different prefix needs 6 blocks (> 5 free), automatically evicting LRU prefix blocks
    req_c = [220 + (i % 20) for i in range(44)]  # 6 blocks
    logits_c = engine.prefill_sequence("req-c", req_c)[0]
    hf_ref_c = hf_model(input_ids=torch.tensor([req_c], dtype=torch.long), use_cache=False).logits[0, -1]
    assert float((hf_ref_c - logits_c).abs().max().item()) < 1e-4
    assert engine.prefix_cache_evictions >= 1
    engine.release_sequence("req-c")
    engine.verify_slot_invariants()


@torch.no_grad()
def test_paged_qwen_cow_fork_shared_prefix_offload_and_early_cancel() -> None:
    """Verify zero-copy CoW fork, shared-prefix protection during offload, and early-return cancel."""
    hf_model = _build_small_qwen2(vocab_size=256, seed=88)
    engine = KestrelPagedQwenEngine(
        hf_model,
        num_hbm_blocks=16,
        num_host_blocks=16,
        block_size=8,
        device="cpu",
        dtype=torch.float32,
        enable_prefix_cache=True,
    )

    root_prompt = [5 + (i * 3 % 200) for i in range(20)]  # 2 full blocks + 4-tok partial tail
    engine.prefill_sequence("root", root_prompt)
    engine.fork_sequence("root", "branch-1")

    st_root = engine.get_sequence("root")
    st_b1 = engine.get_sequence("branch-1")
    assert st_root is not None and st_b1 is not None
    # Sealed full blocks shared zero-copy; partial tail isolated privately
    assert st_root.hbm_block_table[:2] == st_b1.hbm_block_table[:2]
    assert st_root.hbm_block_table[2] != st_b1.hbm_block_table[2]

    # Diverge branch-1 and offload it: the 2 shared prefix blocks MUST stay pinned in HBM!
    engine.append_and_prefill("branch-1", [30, 31, 32, 33, 34, 35, 36, 37])  # now 28 toks (4 blocks)
    engine.offload_sequence_async("branch-1", keep_shared_prefix=True)
    assert st_b1.pinned_prefix_blocks == 2
    assert len(st_b1.host_block_table) == 2  # only the 2 private suffix blocks offloaded!

    # Test early-return cancel fast-path (keeps HBM intact, 0 H2D reload)
    assert engine.cancel_offload_and_resume("branch-1") is True
    assert st_b1.tier == "hbm_active"

    # Now complete a full offload -> free ONLY private blocks -> prefetch -> verify exact logits vs HF
    engine.offload_sequence_async("branch-1", keep_shared_prefix=True)
    freed = engine.finish_offload_and_free_hbm("branch-1", synchronize=True)
    assert freed == 2
    assert len(st_b1.hbm_block_table) == 2  # 2 shared prefix blocks stayed in HBM!

    engine.prefetch_sequence_async("branch-1")
    engine.wait_prefetch_on_compute_stream("branch-1")
    out_logits = engine.append_and_prefill("branch-1", [91, 92, 93])[0]
    full_b1 = root_prompt + [30, 31, 32, 33, 34, 35, 36, 37, 91, 92, 93]
    hf_ref = hf_model(input_ids=torch.tensor([full_b1], dtype=torch.long), use_cache=False).logits[0, -1]
    assert float((hf_ref - out_logits).abs().max().item()) < 1e-4

    engine.release_sequence("root")
    engine.release_sequence("branch-1")
    engine.verify_slot_invariants()


def test_resolve_torch_dtype_aliases_and_validation() -> None:
    cpu = torch.device("cpu")
    cuda = torch.device("cuda")
    assert resolve_torch_dtype("float16", cuda) == torch.float16
    assert resolve_torch_dtype("fp16", cpu) == torch.float16
    assert resolve_torch_dtype("bfloat16", cuda) == torch.bfloat16
    assert resolve_torch_dtype("bf16", cpu) == torch.bfloat16
    assert resolve_torch_dtype("float32", cuda) == torch.float32
    assert resolve_torch_dtype("auto", cuda) == torch.float16
    assert resolve_torch_dtype("auto", cpu) == torch.float32
    with pytest.raises(ValueError):
        resolve_torch_dtype("int4_fake", cpu)


@torch.no_grad()
def test_paged_qwen_prefix_deltas_and_cpu_cuda_graph_graceful_noop() -> None:
    """Verify O(|delta|) prefix hash tracking and graceful no-op CUDA Graph capture on CPU."""
    hf_model = _build_small_qwen2(vocab_size=256, seed=131)
    engine = KestrelPagedQwenEngine(
        hf_model, num_hbm_blocks=6, num_host_blocks=8, block_size=8, device="cpu", dtype=torch.float32
    )
    assert engine.capture_decode_graphs() == []
    assert engine.cuda_graphs_enabled is False

    # Prefill 24 toks = 3 full blocks -> 3 hashes added in delta
    engine.prefill_sequence("s1", [10 + i for i in range(24)])
    added, removed = engine.drain_prefix_deltas()
    assert len(added) == 3 and len(removed) == 0
    assert added == engine.hbm_prefix_hashes()

    # Release to LRU (still in HBM -> no removals yet)
    engine.release_sequence("s1")
    added2, removed2 = engine.drain_prefix_deltas()
    assert len(added2) == 0 and len(removed2) == 0

    # Clear prefix cache -> all 3 hashes reported in removed delta!
    engine.clear_prefix_cache()
    added3, removed3 = engine.drain_prefix_deltas()
    assert len(added3) == 0 and removed3 == added
    assert len(engine.hbm_prefix_hashes()) == 0
    engine.verify_slot_invariants()
