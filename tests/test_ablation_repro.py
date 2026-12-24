"""Reproducibility & invariant tests for Kestrel ablation suite and Colab GPU notebook."""

from __future__ import annotations

import ast
import json
from pathlib import Path

from benchmarks.run_ablation import experiment_3_cluster_routing, experiment_4_torch_microbenchmarks
from kestrel.server.app import run_policy_ablation_matrix


def test_ablation_kestrel_full_outperforms_baselines_under_contention() -> None:
    res = run_policy_ablation_matrix(
        scale="fast",
        hardware_name="colab-t4-qwen7b",
        hbm_blocks=512,
        host_blocks=4096,
        seed=42,
    )
    policies = {p["label"]: p for p in res["policies"]}
    evict = policies["EVICT + FCFS"]
    pin_all = policies["PIN_ALL + FCFS"]
    kestrel = policies["KESTREL (Full)"]

    assert kestrel["jobs_completed"] == res["num_jobs"]
    assert kestrel["jct_p95_ms"] < evict["jct_p95_ms"]
    assert kestrel["jct_p95_ms"] < pin_all["jct_p95_ms"]
    assert kestrel["kv_reuse_rate"] > evict["kv_reuse_rate"]
    assert kestrel["jump_forward_steps_saved"] > 0
    assert kestrel["branches_pruned"] > 0


def test_cluster_routing_kestrel_beats_round_robin_and_consistent_hash() -> None:
    res = experiment_3_cluster_routing("colab-t4-qwen7b")
    by_name = {r["label"]: r for r in res["strategies"]}
    rr = by_name["Round-Robin"]
    ch = by_name["Consistent-Hash (Prefix)"]
    kestrel = by_name["Kestrel Prefix-Affinity"]

    assert kestrel["prefix_block_hit_rate"] > rr["prefix_block_hit_rate"]
    assert kestrel["p95_turn_latency_ms"] < rr["p95_turn_latency_ms"]
    assert kestrel["p95_turn_latency_ms"] < ch["p95_turn_latency_ms"]


def test_torch_microbenchmarks_bit_exact_and_valid_json() -> None:
    res = experiment_4_torch_microbenchmarks()
    assert res["kv_offload_roundtrip"]["bit_exact"] is True
    assert res["kv_offload_roundtrip"]["max_abs_logit_diff"] == 0.0
    for row in res["jump_forward_microbenchmark"]:
        assert row["schema_valid"] is True
        assert row["forward_call_reduction_pct"] > 25.0


def test_colab_notebook_valid_json_and_all_code_cells_parse_cleanly() -> None:
    nb_path = Path(__file__).resolve().parent.parent / "colab" / "kestrel_gpu_benchmark.ipynb"
    assert nb_path.exists(), "Colab GPU notebook must exist"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) >= 5
    for idx, cell in enumerate(code_cells):
        src = "".join(cell["source"]) if isinstance(cell["source"], list) else cell["source"]
        ast.parse(src, filename=f"colab_cell_{idx}")


def test_cuda_dual_stream_timeline_renderer_parses_chrome_trace_and_measures_overlap(tmp_path) -> None:
    from benchmarks.run_gpu_benchmark import render_cuda_timeline_from_trace

    fake_trace = {
        "traceEvents": [
            {"ph": "X", "cat": "kernel", "name": "_paged_attention_decode_kernel", "ts": 1000.0, "dur": 5000.0, "args": {"stream": 7}},
            {"ph": "X", "cat": "gpu_memcpy", "name": "Memcpy DtoH (Device -> Pinned)", "ts": 1500.0, "dur": 3000.0, "args": {"stream": 14}},
            {"ph": "X", "cat": "gpu_memcpy", "name": "Memcpy HtoD (Pinned -> Device)", "ts": 2500.0, "dur": 3500.0, "args": {"stream": 15}},
        ]
    }
    tr_path = tmp_path / "trace.json"
    out_png = tmp_path / "timeline.png"
    tr_path.write_text(json.dumps(fake_trace), encoding="utf-8")

    stats = render_cuda_timeline_from_trace(tr_path, out_png, title_suffix=" (test)")
    assert out_png.exists() and out_png.stat().st_size > 1000
    assert stats["gpu_event_count"] == 3
    assert stats["overlap_ms"] > 4.0
    assert stats["overlap_pct"] > 80.0

