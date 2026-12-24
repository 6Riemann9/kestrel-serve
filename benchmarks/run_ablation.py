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
from kestrel.engine.continuous_batch import AgentJobSpec, KestrelWorkerEngine
from kestrel.engine.hardware_profile import get_hardware_profile
from kestrel.engine.hf_backend import KestrelTensorKVBridge, TinyCausalLM, torch_generate_constrained
from kestrel.kv.block import compute_block_hashes
from kestrel.kv.cuda_offload import CUDAPagedKVOffloader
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
            max_batch_tokens=1024,
            max_batch_seqs=24,
        ),
        enable_jump_forward=enable_jf,
        enable_branch_pruning=enable_prune,
        seed=seed,
    )
    est = ToolLatencyEstimator()
    est.seed_prior("ast_lookup", 45.0, 10.0)
    est.seed_prior("doc_search", 320.0, 55.0)
    est.seed_prior("pytest_sandbox", 820.0, 130.0)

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
    """Compare 5 policies across HBM pressure sweep on the standard mixed Agent workload."""
    jobs = generate_mixed_agent_workload(scale="standard", seed=42)
    hbm_sweep = [96, 128, 160, 224]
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
                host_blocks=1536,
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
        "react_coding": generate_react_coding_jobs(num_jobs=18, seed=42),
        "parallel_dag": generate_parallel_dag_jobs(num_jobs=12, fanout=3, seed=101),
        "bon_verifier": generate_bon_verifier_jobs(num_jobs=10, n_branches=4, seed=202),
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
                hbm_blocks=128,
                host_blocks=1536,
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
    """Benchmark 4 routing strategies across 4 replicas under multi-turn skewed agent traffic."""
    hw = get_hardware_profile(hardware_name)
    rng = random.Random(77)
    num_workers = 4
    block_size = 16

    # 30 agent sessions, each with 5 multi-turn continuations sharing growing prefixes,
    # plus a Zipf-like hot tenant (first 6 sessions account for 50% of turns -> tests hotspot overflow!)
    sessions: list[tuple[str, list[int]]] = []
    for s in range(30):
        sys_prefix = [10 + (s % 4) * 50 + (i % 40) for i in range(256)]
        sess_tokens = sys_prefix + [500 + s * 100 + i for i in range(192)]
        sessions.append((f"sess-{s:02d}", sess_tokens))

    turn_trace: list[tuple[str, list[int]]] = []
    session_turns = {sid: 0 for sid, _ in sessions}
    for step in range(180):
        # Skew: 50% traffic targets hot subset (sessions 0..5)
        if rng.random() < 0.50:
            s_idx = rng.randrange(0, 6)
        else:
            s_idx = rng.randrange(6, 30)
        sid, base = sessions[s_idx]
        t_num = session_turns[sid]
        session_turns[sid] += 1
        # Append turn continuation tokens (growing context)
        prompt = base + [9000 + s_idx * 50 + j for j in range(t_num * 48)]
        turn_trace.append((sid, prompt))

    strategies = [
        ("Round-Robin", RoutingStrategy.ROUND_ROBIN),
        ("Least-Loaded", RoutingStrategy.LEAST_LOADED),
        ("Consistent-Hash", RoutingStrategy.CONSISTENT_HASH),
        ("Kestrel Prefix-Affinity", RoutingStrategy.KESTREL_PREFIX_AFFINITY),
    ]

    results: list[dict[str, Any]] = []
    for label, strat in strategies:
        router = PrefixAffinityRouter(
            RouterConfig(strategy=strat, overload_hbm_threshold=0.72, overload_penalty_ms=420.0)
        )
        worker_caches: dict[str, dict[int, str]] = {f"w{i}": {} for i in range(num_workers)}
        worker_queues: dict[str, float] = {f"w{i}": 0.0 for i in range(num_workers)}
        worker_counts: dict[str, int] = {f"w{i}": 0 for i in range(num_workers)}
        for i in range(num_workers):
            router.register_worker(
                WorkerDirectoryEntry(worker_id=f"w{i}", hardware=hw, block_size=block_size)
            )

        latencies: list[float] = []
        total_blocks = 0
        hit_blocks = 0
        for sid, tokens in turn_trace:
            # Exponential queue decay between arrivals
            for wid in worker_queues:
                worker_queues[wid] = max(0.0, worker_queues[wid] - 18.0)
                pressure = min(0.98, worker_queues[wid] / 260.0)
                router.update_worker_state(
                    wid,
                    prefix_hashes=worker_caches[wid],
                    estimated_queue_wait_ms=worker_queues[wid],
                    active_seqs=int(worker_queues[wid] // 35),
                    hbm_utilization=pressure,
                    hbm_pressure=pressure,
                )

            dec = router.route(tokens, session_key=sid)
            wid = dec.selected_worker_id
            worker_counts[wid] += 1

            hashes = compute_block_hashes(tokens, block_size)
            total_blocks += len(hashes)
            hit_blocks += dec.matched_hbm_blocks + dec.matched_host_blocks

            miss_tokens = max(0, len(tokens) - (dec.matched_hbm_blocks + dec.matched_host_blocks) * block_size)
            exec_ms = hw.prefill_ms(miss_tokens, len(tokens)) + hw.dma_ms(dec.matched_host_blocks * block_size)
            turn_lat = worker_queues[wid] + exec_ms
            latencies.append(turn_lat)
            worker_queues[wid] += exec_ms

            # Insert new blocks into chosen worker's cache (bounded LRU size=600 blocks)
            w_cache = worker_caches[wid]
            for ph in hashes:
                w_cache[ph] = "hbm"
            if len(w_cache) > 600:
                excess = len(w_cache) - 600
                for old_k in list(w_cache.keys())[:excess]:
                    del w_cache[old_k]

        lat_sorted = sorted(latencies)
        p95 = lat_sorted[int(0.95 * (len(lat_sorted) - 1))]
        mean_lat = sum(latencies) / len(latencies)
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
    """Run real PyTorch Jump-Forward constrained decoding & bit-exact KV offload checks."""
    torch.manual_seed(42)
    tok = SimpleSubwordTokenizer()
    model = TinyCausalLM(vocab_size=tok.vocab_size, hidden_dim=64, num_layers=2, num_heads=4, num_kv_heads=2)
    model.eval()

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
        std = torch_generate_constrained(
            model, tok, prompt_ids, schema, max_new_tokens=96, enable_jump_forward=False
        )
        jf = torch_generate_constrained(
            model, tok, prompt_ids, schema, max_new_tokens=96, enable_jump_forward=True
        )
        # Verify 100% strict JSON Schema conformance on BOTH outputs
        jsonschema.validate(instance=json.loads(std.output_text), schema=schema)
        jsonschema.validate(instance=json.loads(jf.output_text), schema=schema)
        jf_rows.append(
            {
                "schema": name,
                "std_tokens": std.total_tokens,
                "std_forward_calls": std.model_forward_calls,
                "jf_tokens": jf.total_tokens,
                "jf_forward_calls": jf.model_forward_calls,
                "jf_tokens_skipped": jf.jump_forward_tokens,
                "forward_call_reduction_pct": round(
                    (1.0 - jf.model_forward_calls / max(std.model_forward_calls, 1)) * 100.0, 2
                ),
                "schema_valid": True,
            }
        )

    # Bit-exact PyTorch KV offload & reload verification
    seq_tensor = torch.tensor([prompt_ids[:36]], dtype=torch.long)
    out_orig = model(seq_tensor, use_cache=True)
    next_tok = torch.tensor([[prompt_ids[0]]], dtype=torch.long)
    logits_ref = model(next_tok, past_key_values=out_orig["past_key_values"], use_cache=True)["logits"]

    offloader = CUDAPagedKVOffloader(
        num_hbm_blocks=8,
        num_host_blocks=16,
        num_layers=2,
        num_kv_heads=2,
        block_size=16,
        head_dim=16,
        dtype=torch.float32,
        device="cpu",
    )
    bridge = KestrelTensorKVBridge(offloader)
    hid = bridge.pack_and_offload_async(out_orig["past_key_values"], hbm_slots=[0, 1], host_slots=[0, 1])
    bridge.wait_offload_complete(hid)
    # Overwrite original HBM slots to prove reload actually comes from Host pool
    offloader.hbm_pool.zero_()
    bridge.prefetch_async(hid, dst_hbm_slots=[4, 5])
    reloaded_kv = bridge.unpack_reloaded(hid)
    logits_reloaded = model(next_tok, past_key_values=reloaded_kv, use_cache=True)["logits"]
    max_abs_diff = float((logits_ref - logits_reloaded).abs().max().item())

    return {
        "jump_forward_microbenchmark": jf_rows,
        "kv_offload_roundtrip": {
            "device": str(offloader.device),
            "seq_len": int(seq_tensor.shape[1]),
            "max_abs_logit_diff": max_abs_diff,
            "bit_exact": max_abs_diff == 0.0,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Kestrel full ablation & microbenchmark suite")
    parser.add_argument("--hardware", default="colab-t4-qwen7b")
    parser.add_argument("--output", default="results/ablation_results.json")
    args = parser.parse_args()

    print(f"[1/4] Running 5-Policy HBM Pressure Sweep ({args.hardware})...")
    exp1 = experiment_1_policy_sweep(args.hardware)
    print("[2/4] Running Incremental Component Attribution across 4 Workloads...")
    exp2 = experiment_2_component_attribution(args.hardware)
    print("[3/4] Running 4-Worker Prefix-Affinity Router Benchmark...")
    exp3 = experiment_3_cluster_routing(args.hardware)
    print("[4/4] Running Real PyTorch Jump-Forward & Bit-Exact KV Offload Microbenchmarks...")
    exp4 = experiment_4_torch_microbenchmarks()

    payload = {
        "exp1_policy_sweep": exp1,
        "exp2_component_attribution": exp2,
        "exp3_cluster_routing": exp3,
        "exp4_torch_microbenchmarks": exp4,
    }
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved complete ablation results to {out_path}")

    # Print executive summary table
    row_128 = exp1["by_hbm_blocks"]["128"]
    print("\n=== Executive Summary (HBM=128 blocks, Mixed Agentic Workload) ===")
    print(f"{'Policy':<24} {'P95 JCT(ms)':>12} {'P95 TTFT(ms)':>13} {'KV Reuse':>10} {'Recomp Blk':>11} {'JF Saved':>9} {'Pruned':>7}")
    for r in row_128:
        print(
            f"{r['label']:<24} {r['jct_p95_ms']:>12.1f} {r['ttft_p95_ms']:>13.1f} "
            f"{r['kv_reuse_rate']*100:>9.1f}% {r['kv_blocks_recomputed']:>11d} "
            f"{r['jump_forward_steps_saved']:>9d} {r['branches_pruned']:>7d}"
        )


if __name__ == "__main__":
    main()
