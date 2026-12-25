"""Full Experimental Ablation Suite for Kestrel.

Executes four reproducible benchmark experiments:
1. 5-Policy Matrix Ablation across HBM pressure regimes (tight -> comfortable HBM)
2. Incremental Component Attribution (+Lease -> +Prefetch -> +DAG Sched -> +JumpForward -> +Prune)
3. 4-Worker Multi-Replica Prefix-Affinity Router Benchmark under skewed hotspot traffic
4. Real PyTorch Constrained Decoding Jump-Forward & Bit-Exact KV Offload Microbenchmark
"""

from __future__ import annotations

import argparse
import copy
import json
import random
from pathlib import Path
from typing import Any

import jsonschema
import torch

from benchmarks.workloads import (
    TOOL_CALL_SCHEMA,
    generate_bon_verifier_jobs,
    generate_mixed_agent_workload,
    generate_parallel_dag_jobs,
    generate_react_coding_jobs,
)
from kestrel.config import (
    EngineConfig,
    KVPoolConfig,
    LeasePolicyConfig,
    LeasePolicyMode,
    RouterConfig,
    RoutingStrategy,
    SchedulerConfig,
    SchedulerPolicy,
)
from kestrel.decoding.tokenizer import SimpleSubwordTokenizer
from kestrel.engine.continuous_batch import (
    AgentBranchSpec,
    AgentJobSpec,
    AgentStepSpec,
    KestrelWorkerEngine,
)
from kestrel.engine.hardware_profile import get_hardware_profile
from kestrel.engine.paged_qwen import KestrelPagedQwenEngine
from kestrel.kv.tool_latency import ToolLatencyEstimator
from kestrel.router.prefix_router import PrefixAffinityRouter, WorkerDirectoryEntry


def _run_single_config(
    jobs: list[AgentJobSpec],
    *,
    hardware_name: str,
    hbm_blocks: int,
    host_blocks: int,
    lease_mode: LeasePolicyMode,
    sched_policy: SchedulerPolicy,
    enable_jf: bool,
    enable_prune: bool,
    seed: int = 42,
) -> dict[str, Any]:
    hw = get_hardware_profile(hardware_name)
    cfg = EngineConfig(
        hardware=hw,
        kv_pool=KVPoolConfig(
            block_size=16,
            hbm_blocks=hbm_blocks,
            host_blocks=host_blocks,
            kv_bytes_per_token=hw.kv_bytes_per_token,
        ),
        lease=LeasePolicyConfig(
            mode=lease_mode,
            enable_predictive_prefetch=(lease_mode == LeasePolicyMode.KESTREL),
        ),
        scheduler=SchedulerConfig(
            policy=sched_policy,
            max_batch_tokens=4096,
            max_batch_seqs=24,
        ),
        enable_jump_forward=enable_jf,
        enable_branch_pruning=enable_prune,
        seed=seed,
    )
    est = ToolLatencyEstimator()
    est.seed_prior("ast_lookup", 45.0, 10.0)
    est.seed_prior("doc_search", 900.0, 140.0)
    est.seed_prior("pytest_sandbox", 2200.0, 350.0)

    eng = KestrelWorkerEngine("w0", cfg, latency_estimator=est)
    for job in copy.deepcopy(jobs):
        eng.submit_job(job)
    summary = eng.run_until_idle()
    m = summary["metrics"]
    jct = m["histograms"].get("agent_jct_ms", {"mean": 0, "p50": 0, "p95": 0, "p99": 0})
    ttft = m["histograms"].get("ttft_ms", {"mean": 0, "p50": 0, "p95": 0, "p99": 0})
    reload_st = m["histograms"].get("exposed_reload_stall_ms", {"mean": 0, "p95": 0})
    counters = m["counters"]
    derived = m["derived"]
    turn_exposed = [t.exposed_reload_ms for t in eng.completed_turns]
    turn_exposed_mean = sum(turn_exposed) / max(len(turn_exposed), 1)
    return {
        "jobs_completed": summary["jobs_completed"],
        "turns_completed": summary["turns_completed"],
        "total_clock_ms": summary["total_clock_ms"],
        "jct_mean_ms": jct["mean"],
        "jct_p50_ms": jct["p50"],
        "jct_p95_ms": jct["p95"],
        "ttft_mean_ms": ttft["mean"],
        "ttft_p50_ms": ttft["p50"],
        "ttft_p95_ms": ttft["p95"],
        "exposed_reload_mean_ms": reload_st["mean"],
        "turn_exposed_reload_mean_ms": round(turn_exposed_mean, 3),
        "verifier_overhead_ms": round(float(counters.get("verifier_overhead_ms", 0.0)), 2),
        "kv_reuse_rate": derived["kv_reuse_rate"],
        "hbm_hit_rate": derived["hbm_hit_rate"],
        "prefetch_accuracy": derived["prefetch_accuracy"],
        "kv_blocks_recomputed": int(counters.get("kv_blocks_recomputed", 0)),
        "kv_blocks_hit_hbm": int(counters.get("kv_blocks_hit_hbm", 0)),
        "kv_blocks_hit_host": int(counters.get("kv_blocks_hit_host", 0)),
        "jump_forward_steps_saved": int(counters.get("jump_forward_steps_saved", 0)),
        "branches_pruned": int(counters.get("branches_pruned", 0)),
        "lease_decisions": summary["lease_decisions"],
    }


def experiment_1_policy_sweep(hardware_name: str = "colab-t4-qwen7b") -> dict[str, Any]:
    """Compare 5 policies across realistic long-context HBM pressure regimes."""
    jobs = generate_mixed_agent_workload(scale="standard", seed=42)
    hbm_sweep = [512, 640, 768, 1024]
    policies = [
        ("EVICT + FCFS", LeasePolicyMode.EVICT, SchedulerPolicy.FCFS, False, False),
        ("PIN_ALL + FCFS", LeasePolicyMode.PIN_ALL, SchedulerPolicy.FCFS, False, False),
        ("LRU_OFFLOAD + FCFS", LeasePolicyMode.LRU_OFFLOAD, SchedulerPolicy.FCFS, False, False),
        ("KESTREL (Lease Only)", LeasePolicyMode.KESTREL_NO_PREFETCH, SchedulerPolicy.PREFIX_LOCALITY, False, False),
        ("KESTREL (Full)", LeasePolicyMode.KESTREL, SchedulerPolicy.CRITICAL_PATH_DAG, True, True),
    ]

    sweep_results: dict[str, list[dict[str, Any]]] = {}
    for hbm_b in hbm_sweep:
        row: list[dict[str, Any]] = []
        for label, lm, sp, jf, pr in policies:
            stats = _run_single_config(
                jobs,
                hardware_name=hardware_name,
                hbm_blocks=hbm_b,
                host_blocks=4096,
                lease_mode=lm,
                sched_policy=sp,
                enable_jf=jf,
                enable_prune=pr,
            )
            stats["label"] = label
            row.append(stats)
        sweep_results[str(hbm_b)] = row
    return {
        "hardware": hardware_name,
        "num_jobs": len(jobs),
        "hbm_blocks_sweep": hbm_sweep,
        "by_hbm_blocks": sweep_results,
    }


def experiment_2_component_attribution(hardware_name: str = "colab-t4-qwen7b") -> dict[str, Any]:
    """Incremental ablation isolating each Kestrel subsystem across workload types."""
    workloads = {
        "mixed": generate_mixed_agent_workload(scale="standard", seed=42),
        "react_coding": generate_react_coding_jobs(num_jobs=14, seed=42),
        "parallel_dag": generate_parallel_dag_jobs(num_jobs=8, fanout=3, seed=101),
        "bon_verifier": generate_bon_verifier_jobs(num_jobs=6, n_branches=4, seed=202),
    }
    stages = [
        ("0. Baseline (EVICT + FCFS)", LeasePolicyMode.EVICT, SchedulerPolicy.FCFS, False, False),
        ("1. + Tiered KV Lease", LeasePolicyMode.KESTREL_NO_PREFETCH, SchedulerPolicy.FCFS, False, False),
        ("2. + Predictive Prefetch", LeasePolicyMode.KESTREL, SchedulerPolicy.FCFS, False, False),
        ("3. + Critical-Path DAG Sched", LeasePolicyMode.KESTREL, SchedulerPolicy.CRITICAL_PATH_DAG, False, False),
        ("4. + Jump-Forward FSM", LeasePolicyMode.KESTREL, SchedulerPolicy.CRITICAL_PATH_DAG, True, False),
        ("5. + Verifier Branch Prune (Full)", LeasePolicyMode.KESTREL, SchedulerPolicy.CRITICAL_PATH_DAG, True, True),
    ]
    out: dict[str, list[dict[str, Any]]] = {}
    for wl_name, jobs in workloads.items():
        wl_rows = []
        for stage_name, lm, sp, jf, pr in stages:
            res = _run_single_config(
                jobs,
                hardware_name=hardware_name,
                hbm_blocks=640,
                host_blocks=4096,
                lease_mode=lm,
                sched_policy=sp,
                enable_jf=jf,
                enable_prune=pr,
            )
            res["stage"] = stage_name
            wl_rows.append(res)
        out[wl_name] = wl_rows
    return out


def experiment_3_cluster_routing(hardware_name: str = "colab-t4-qwen7b") -> dict[str, Any]:
    """Benchmark 4 routing strategies across 4 REAL KestrelWorkerEngine replicas under hotspot skew.

    Uses 4 full discrete-event ``KestrelWorkerEngine`` instances (real PagedRadixKVPool,
    chunked prefill, continuous batching, and queue drainage) instead of a synthetic decay loop.
    Consistent-Hash hashes shared leading prefix blocks (fair cache-aware baseline).
    """
    hw = get_hardware_profile(hardware_name)
    rng = random.Random(77)
    num_workers = 4
    block_size = 16

    # 24 multi-turn agent sessions sharing 4 system/repo prefixes (1024 tok each),
    # with hot tenant skew: 55% of arrivals belong to prefix group 0 (hot repo) ->
    # tests whether a router preserves prefix locality AND breaks affinity when worker 0 saturates!
    shared_repo_prefixes = [
        [10 + g * 1000 + (i % 900) for i in range(1024)] for g in range(4)
    ]
    sessions: list[tuple[str, int, list[int]]] = []
    for s in range(24):
        group_idx = 0 if s < 6 else 1 + ((s - 6) % 3)
        sess_tokens = shared_repo_prefixes[group_idx] + [
            20_000 + s * 512 + i for i in range(512)
        ]
        sessions.append((f"sess-{s:02d}", group_idx, sess_tokens))

    # Build arrival-timestamped multi-turn trace (120 turns, inter-arrival ~95ms -> drives real queueing)
    turn_trace: list[tuple[float, str, list[int]]] = []
    session_turns = {sid: 0 for sid, _, _ in sessions}
    t_arr = 0.0
    for _ in range(120):
        t_arr += rng.uniform(55.0, 135.0)
        if rng.random() < 0.55:
            s_idx = rng.randrange(0, 6)  # Hot prefix group 0
        else:
            s_idx = rng.randrange(6, 24)
        sid, _, base = sessions[s_idx]
        t_num = session_turns[sid]
        session_turns[sid] += 1
        prompt = base + [50_000 + s_idx * 1000 + j for j in range(t_num * 96)]
        turn_trace.append((t_arr, sid, prompt))

    strategies = [
        ("Round-Robin", RoutingStrategy.ROUND_ROBIN),
        ("Least-Loaded", RoutingStrategy.LEAST_LOADED),
        ("Consistent-Hash (Prefix)", RoutingStrategy.CONSISTENT_HASH),
        ("Kestrel Prefix-Affinity", RoutingStrategy.KESTREL_PREFIX_AFFINITY),
    ]

    results: list[dict[str, Any]] = []
    for label, strat in strategies:
        router = PrefixAffinityRouter(
            RouterConfig(strategy=strat, overload_hbm_threshold=0.72, overload_penalty_ms=550.0)
        )
        workers: dict[str, KestrelWorkerEngine] = {}
        worker_counts: dict[str, int] = {f"w{i}": 0 for i in range(num_workers)}

        for i in range(num_workers):
            wid = f"w{i}"
            w_cfg = EngineConfig(
                hardware=hw,
                kv_pool=KVPoolConfig(
                    block_size=block_size,
                    hbm_blocks=640,
                    host_blocks=2048,
                    kv_bytes_per_token=hw.kv_bytes_per_token,
                ),
                lease=LeasePolicyConfig(mode=LeasePolicyMode.KESTREL),
                scheduler=SchedulerConfig(
                    policy=SchedulerPolicy.CRITICAL_PATH_DAG,
                    max_batch_tokens=2048,
                    max_batch_seqs=16,
                ),
                enable_jump_forward=False,
                enable_branch_pruning=False,
            )
            workers[wid] = KestrelWorkerEngine(wid, w_cfg)
            router.register_worker(
                WorkerDirectoryEntry(worker_id=wid, hardware=hw, block_size=block_size)
            )

        for turn_idx, (arrival_ms, sid, tokens) in enumerate(turn_trace):
            # Advance ALL 4 real worker engines to the arrival timestamp and sync O(|delta|) router updates!
            for wid, eng in workers.items():
                eng.advance_until(arrival_ms)
                router.apply_worker_delta(
                    wid,
                    prefix_deltas=eng.pool.drain_prefix_deltas(),
                    estimated_queue_wait_ms=eng.estimated_queue_wait_ms(),
                    active_seqs=len(eng._running) + len(eng._waiting),
                    hbm_utilization=eng.pool.hbm_utilization,
                    hbm_pressure=eng.pool.hbm_pressure,
                )

            dec = router.route(tokens, session_key=sid)
            wid = dec.selected_worker_id
            worker_counts[wid] += 1

            # Submit this turn as a genuine single-turn job into the selected KestrelWorkerEngine
            job = AgentJobSpec(
                job_id=f"rt-{turn_idx:03d}-{sid}",
                workload_type="chat",
                arrival_ms=arrival_ms,
                deadline_ms=arrival_ms + 3000.0,
                branches=[
                    AgentBranchSpec(
                        branch_id="turn",
                        shared_prefix_tokens=tokens,
                        steps=[
                            AgentStepSpec(
                                prompt_delta_tokens=[],
                                decode_tokens=16,
                                has_structured_tool_call=False,
                            )
                        ],
                    )
                ],
            )
            workers[wid].submit_job(job)

        # Drain all 4 real workers to completion and aggregate true end-to-end turn latencies
        turn_latencies: list[float] = []
        total_blocks = 0
        hit_blocks = 0
        for eng in workers.values():
            eng.run_until_idle()
            for tr in eng.completed_turns:
                turn_latencies.append(tr.ttft_ms + tr.decode_ms)
                total_blocks += tr.hbm_hit_blocks + tr.host_hit_blocks + tr.recompute_blocks
                hit_blocks += tr.hbm_hit_blocks + tr.host_hit_blocks

        lat_sorted = sorted(turn_latencies)
        p95 = lat_sorted[int(0.95 * (len(lat_sorted) - 1))]
        mean_lat = sum(turn_latencies) / max(len(turn_latencies), 1)
        imbalance = max(worker_counts.values()) / max(min(worker_counts.values()), 1)
        results.append(
            {
                "label": label,
                "strategy": strat.value,
                "mean_turn_latency_ms": round(mean_lat, 2),
                "p95_turn_latency_ms": round(p95, 2),
                "prefix_block_hit_rate": round(hit_blocks / max(total_blocks, 1), 4),
                "load_imbalance_ratio": round(imbalance, 2),
                "affinity_breaks": router.total_affinity_breaks,
                "worker_counts": worker_counts,
            }
        )
    return {"num_workers": num_workers, "num_turns": len(turn_trace), "strategies": results}


def experiment_4_torch_microbenchmarks() -> dict[str, Any]:
    """Run real PagedAttention Qwen2 Jump-Forward & zero-copy KV offload roundtrip checks."""
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(42)
    tok = SimpleSubwordTokenizer()
    cfg = Qwen2Config(
        vocab_size=tok.vocab_size,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=512,
        tie_word_embeddings=False,
    )
    hf_model = Qwen2ForCausalLM(cfg)
    hf_model.eval()
    engine = KestrelPagedQwenEngine(
        hf_model,
        num_hbm_blocks=32,
        num_host_blocks=32,
        block_size=16,
        device="cpu",
        dtype=torch.float32,
    )

    schemas = {
        "tool_call_simple": TOOL_CALL_SCHEMA,
        "code_patch_action": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["apply_patch", "run_pytest", "inspect_ast"]},
                "path": {"type": "string", "maxLength": 20},
                "line_start": {"type": "integer"},
                "dry_run": {"type": "boolean"},
            },
            "required": ["action", "path", "line_start", "dry_run"],
        },
        "verifier_verdict": {
            "type": "object",
            "properties": {
                "verdict": {"type": "string", "enum": ["accept", "prune", "retry"]},
                "confidence": {"type": "number"},
                "reason": {"type": "string", "maxLength": 20},
            },
            "required": ["verdict", "confidence", "reason"],
        },
    }

    prompt_ids = tok.encode("System: Output a structured tool call JSON object.\nUser: Run check.\n")
    jf_rows: list[dict[str, Any]] = []
    for name, schema in schemas.items():
        std = engine.generate_constrained(
            f"std-{name}", prompt_ids, tok, schema, max_new_tokens=96, enable_jump_forward=False
        )
        engine.release_sequence(f"std-{name}")
        jf = engine.generate_constrained(
            f"jf-{name}", prompt_ids, tok, schema, max_new_tokens=96, enable_jump_forward=True
        )
        engine.release_sequence(f"jf-{name}")
        jsonschema.validate(instance=json.loads(std.output_text), schema=schema)
        jsonschema.validate(instance=json.loads(jf.output_text), schema=schema)
        jf_rows.append(
            {
                "schema": name,
                "std_tokens": std.total_tokens,
                "std_forward_calls": std.model_forward_calls,
                "std_wall_ms": std.wall_ms,
                "jf_tokens": jf.total_tokens,
                "jf_forward_calls": jf.model_forward_calls,
                "jf_wall_ms": jf.wall_ms,
                "jf_tokens_skipped": jf.jump_forward_tokens,
                "forward_call_reduction_pct": round(
                    (1.0 - jf.model_forward_calls / max(std.model_forward_calls, 1)) * 100.0, 2
                ),
                "wall_speedup": round(std.wall_ms / max(jf.wall_ms, 0.01), 2),
                "schema_valid": True,
            }
        )

    # Zero-copy PagedAttention KV offload -> overwrite old HBM slots -> relocate -> bit-exact check
    engine.clear_prefix_cache()
    seq_prompt = prompt_ids[:36]
    tool_delta = prompt_ids[:6]
    engine.prefill_sequence("ref", seq_prompt, use_prefix_cache=False)
    logits_ref = engine.append_and_prefill("ref", tool_delta).clone()
    engine.release_sequence("ref", keep_prefix_cache=False)

    engine.prefill_sequence("offload-test", seq_prompt, use_prefix_cache=False)
    engine.offload_sequence_async("offload-test", keep_shared_prefix=False)
    engine.finish_offload_and_free_hbm("offload-test", synchronize=True)
    # Poison entire HBM pool to prove continuation truly loads from Pinned Host DRAM
    engine.offloader.hbm_pool.fill_(999.0)
    engine.prefetch_sequence_async("offload-test")
    engine.wait_prefetch_on_compute_stream("offload-test")
    logits_reloaded = engine.append_and_prefill("offload-test", tool_delta)
    engine.release_sequence("offload-test", keep_prefix_cache=False)
    max_abs_diff = float((logits_ref - logits_reloaded).abs().max().item())

    return {
        "jump_forward_microbenchmark": jf_rows,
        "kv_offload_roundtrip": {
            "device": str(engine.device),
            "engine": "KestrelPagedQwenEngine",
            "seq_len": len(seq_prompt),
            "max_abs_logit_diff": max_abs_diff,
            "bit_exact": max_abs_diff == 0.0,
        },
    }


def experiment_1b_kv_tiering_regime(hardware_name: str = "a100-80g-qwen32b") -> dict[str, Any]:
    """Isolate pure KV Tiering (NO Jump-Forward, NO Pruning) on large-KV moderate-load agents.

    Why separate from saturated Exp 1: under heavy queueing (15-25s queue wait), a 5-15ms H2D
    saving is buried inside queueing noise. On a 32B-scale KV cache (256 KiB/tok -> ~1 GB per 4K
    turn, ~42ms PCIe Gen4 DMA) under moderate concurrency (staggered arrivals), Lease + Predictive
    Prefetch cleanly separates from naive LRU_OFFLOAD by pinning fast tools and hiding H2D latency.
    """
    rng = random.Random(314)
    shared_sys = [100 + (i % 400) for i in range(512)]
    jobs: list[AgentJobSpec] = []
    # 12 multi-turn agents with 4096-tok initial contexts (256 blocks each), staggered every 350ms
    for j in range(12):
        priv = [10_000 + j * 4096 + i for i in range(3584)]
        steps = [
            AgentStepSpec(
                prompt_delta_tokens=priv,
                decode_tokens=32,
                tool_name="ast_lookup",  # fast ~45ms tool -> Kestrel pins (0ms reload)
                tool_rtt_ms=max(20.0, rng.gauss(45.0, 10.0)),
                tool_result_tokens=[50_000 + j * 256 + i for i in range(96)],
            ),
            AgentStepSpec(
                prompt_delta_tokens=[],
                decode_tokens=32,
                tool_name="pytest_sandbox",  # slow ~1800ms tool -> Kestrel offloads + prefetches!
                tool_rtt_ms=max(900.0, rng.gauss(1800.0, 220.0)),
                tool_result_tokens=[60_000 + j * 256 + i for i in range(128)],
            ),
            AgentStepSpec(
                prompt_delta_tokens=[],
                decode_tokens=32,
                tool_name="doc_search",  # medium ~850ms tool -> Kestrel offloads + prefetches!
                tool_rtt_ms=max(450.0, rng.gauss(850.0, 120.0)),
                tool_result_tokens=[70_000 + j * 256 + i for i in range(96)],
            ),
            AgentStepSpec(
                prompt_delta_tokens=[],
                decode_tokens=32,
                tool_name=None,
                tool_rtt_ms=0.0,
                tool_result_tokens=[],
            ),
        ]
        jobs.append(
            AgentJobSpec(
                job_id=f"tier32b-{j:02d}",
                workload_type="react_coding",
                arrival_ms=j * 320.0,
                deadline_ms=j * 320.0 + 15_000.0,
                branches=[
                    AgentBranchSpec(
                        branch_id=f"tier32b-{j:02d}:main",
                        shared_prefix_tokens=shared_sys,
                        steps=steps,
                    )
                ],
            )
        )

    # 1024 HBM blocks (~4 GB KV budget for 32B model -> holds ~4 active 4K sessions concurrently)
    policies = [
        ("EVICT + FCFS", LeasePolicyMode.EVICT, SchedulerPolicy.FCFS),
        ("PIN_ALL + FCFS", LeasePolicyMode.PIN_ALL, SchedulerPolicy.FCFS),
        ("LRU_OFFLOAD + FCFS", LeasePolicyMode.LRU_OFFLOAD, SchedulerPolicy.FCFS),
        ("KESTREL (Lease Only)", LeasePolicyMode.KESTREL_NO_PREFETCH, SchedulerPolicy.FCFS),
        ("KESTREL (Lease + Prefetch)", LeasePolicyMode.KESTREL, SchedulerPolicy.FCFS),
    ]
    rows: list[dict[str, Any]] = []
    for label, lm, sp in policies:
        stats = _run_single_config(
            jobs,
            hardware_name=hardware_name,
            hbm_blocks=1024,
            host_blocks=8192,
            lease_mode=lm,
            sched_policy=sp,
            enable_jf=False,
            enable_prune=False,
        )
        stats["label"] = label
        rows.append(stats)

    return {
        "hardware": hardware_name,
        "hbm_blocks": 1024,
        "host_blocks": 8192,
        "num_jobs": len(jobs),
        "note": "Pure KV-tiering comparison (Jump-Forward & Branch Pruning disabled) on 32B-scale KV under moderate load",
        "policies": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Kestrel full ablation & microbenchmark suite")
    parser.add_argument("--hardware", default="colab-t4-qwen7b")
    parser.add_argument("--output", default="results/ablation_results.json")
    args = parser.parse_args()

    print(f"[1/5] Running 5-Policy HBM Pressure Sweep ({args.hardware})...")
    exp1 = experiment_1_policy_sweep(args.hardware)
    print("[2/5] Running Pure Large-KV Tiering Regime Ablation (a100-80g-qwen32b, moderate load)...")
    exp1b = experiment_1b_kv_tiering_regime("a100-80g-qwen32b")
    print("[3/5] Running Incremental Component Attribution across 4 Workloads...")
    exp2 = experiment_2_component_attribution(args.hardware)
    print("[4/5] Running 4-Worker Prefix-Affinity Router Benchmark...")
    exp3 = experiment_3_cluster_routing(args.hardware)
    print("[5/5] Running Real PyTorch Jump-Forward & Bit-Exact KV Offload Microbenchmarks...")
    exp4 = experiment_4_torch_microbenchmarks()

    payload = {
        "exp1_policy_sweep": exp1,
        "exp1b_kv_tiering_regime": exp1b,
        "exp2_component_attribution": exp2,
        "exp3_cluster_routing": exp3,
        "exp4_torch_microbenchmarks": exp4,
    }
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved complete ablation results to {out_path}")

    # Print executive summary table
    row_ref = exp1["by_hbm_blocks"]["640"]
    print("\n=== Executive Summary (HBM=640 blocks, Realistic 2K-4K Agentic Workload) ===")
    print(f"{'Policy':<24} {'P95 JCT(ms)':>12} {'P95 TTFT(ms)':>13} {'KV Reuse':>10} {'Recomp Blk':>11} {'JF Saved':>9} {'Pruned':>7}")
    for r in row_ref:
        print(
            f"{r['label']:<24} {r['jct_p95_ms']:>12.1f} {r['ttft_p95_ms']:>13.1f} "
            f"{r['kv_reuse_rate']*100:>9.1f}% {r['kv_blocks_recomputed']:>11d} "
            f"{r['jump_forward_steps_saved']:>9d} {r['branches_pruned']:>7d}"
        )


if __name__ == "__main__":
    main()
