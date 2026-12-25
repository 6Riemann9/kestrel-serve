"""Real CUDA GPU Benchmark & Dual-Stream Profiling Suite for KestrelPagedQwenEngine.

Rigorous, zero-inflation GPU benchmarks against native HuggingFace SDPA on NVIDIA GPUs (T4/L4/A100):
  A. Native HF SDPA vs KestrelPagedQwenEngine prefill/decode throughput + physical Radix prefix-cache
     hit speedup + coalesced PCIe D2H/H2D bandwidth + bit-exact offload->relocate->prefetch check.
  B1. Tool-return Resume TTFT sweep (512..4096 tok) compared directly against NATIVE HuggingFace
      `F.scaled_dot_product_attention` (`hf_model(..., use_cache=True)`) as the Evict baseline.
  B2. True Asynchronous Dynamic Concurrency Stress Test: 12 concurrent `asyncio` agent coroutines
      with shared 1024-tok system prompt + 1024-tok private context + mixed fast (35ms) and
      stochastic log-normal slow (median 450ms, sigma=0.45) tool RTTs under a constrained 224 MB
      (512-block) KV budget simulating 7B/14B KV headroom — driving real `decode_batch()`,
      single-source `evaluate_lease_costs()`, non-blocking `Event.query()` offload reclamation,
      early-return offload cancellation, and Radix prefix sharing.
  C. Sustained Multi-Round `torch.profiler` 3-Stream Capture: multiple interleaved prefills,
     `decode_batch(batch_size=3)` steps, 4 async D2H offloads, and 4 async H2D prefetches running
     continuously across Compute / d2h_stream / h2d_stream.
  D. De-inflated GPU-Side Logit-Mask Jump-Forward Wall-Clock Benchmark: both Standard FSM and
     Jump-Forward mask & argmax directly on GPU (`select_next_token_torch`, single 4-byte sync,
     zero full-vocab D2H copy) using semantically matched prompts for each JSON schema.

Usage:
    python -m benchmarks.run_gpu_benchmark --out-dir results/gpu
"""

from __future__ import annotations

import argparse
import asyncio
import gc
import gzip
import json
import math
import random
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import jsonschema
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from kestrel.config import HardwareProfile, LeasePolicyConfig, LeasePolicyMode
from kestrel.decoding.constrained_decoder import ConstrainedDecoder
from kestrel.decoding.tokenizer import HFTokenizerAdapter
from kestrel.engine.hardware_profile import save_hardware_profile
from kestrel.engine.live_runtime import LiveHFPagedRuntime
from kestrel.engine.paged_qwen import KestrelOOMError, KestrelPagedQwenEngine
from kestrel.kv.lease_manager import LeaseAction, evaluate_lease_costs


def render_cuda_timeline_from_trace(
    trace_path: Path, out_png: Path, title_suffix: str = ""
) -> dict[str, Any]:
    """Parse genuine `torch.profiler` Chrome Trace JSON(.gz) and render a 2-panel 3-stream timeline."""
    if trace_path.suffix == ".gz":
        with gzip.open(trace_path, "rt", encoding="utf-8") as fh:
            raw = json.load(fh)
    else:
        raw = json.loads(trace_path.read_text(encoding="utf-8"))
    events = raw.get("traceEvents", [])

    gpu_events: list[dict[str, Any]] = []
    for ev in events:
        if ev.get("ph") != "X":
            continue
        cat = str(ev.get("cat", "")).lower()
        if cat not in ("kernel", "gpu_memcpy", "gpu_memset"):
            continue
        dur = float(ev.get("dur", 0.0))
        ts = float(ev.get("ts", 0.0))
        if dur <= 0.0:
            continue
        name = str(ev.get("name", ""))
        args = ev.get("args", {}) or {}
        stream = args.get("stream", ev.get("tid", 0))
        gpu_events.append(
            {
                "name": name,
                "cat": cat,
                "ts": ts,
                "dur": dur,
                "end": ts + dur,
                "stream": str(stream),
            }
        )

    if not gpu_events:
        return {"gpu_event_count": 0, "overlap_pct": 0.0, "streams": []}

    t_min = min(e["ts"] for e in gpu_events)
    for e in gpu_events:
        e["rel_start_ms"] = (e["ts"] - t_min) / 1000.0
        e["rel_end_ms"] = (e["end"] - t_min) / 1000.0
        e["dur_ms"] = e["dur"] / 1000.0

    by_stream: dict[str, list[dict[str, Any]]] = {}
    for e in gpu_events:
        by_stream.setdefault(e["stream"], []).append(e)

    stream_roles: dict[str, tuple[str, str]] = {}
    for sid, evs in by_stream.items():
        d2h_dur = sum(
            e["dur_ms"] for e in evs if "dtoh" in e["name"].lower() or "d2h" in e["name"].lower()
        )
        h2d_dur = sum(
            e["dur_ms"] for e in evs if "htod" in e["name"].lower() or "h2d" in e["name"].lower()
        )
        kern_dur = sum(e["dur_ms"] for e in evs if e["cat"] == "kernel")
        if d2h_dur > max(h2d_dur, kern_dur):
            stream_roles[sid] = (f"CUDA Stream {sid} — Async D2H Offload", "#f59e0b")
        elif h2d_dur > max(d2h_dur, kern_dur):
            stream_roles[sid] = (f"CUDA Stream {sid} — Async H2D Prefetch", "#38bdf8")
        else:
            stream_roles[sid] = (f"CUDA Stream {sid} — Compute (Qwen2.5 / PagedAttn)", "#10b981")

    def _merge_intervals(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
        if not intervals:
            return []
        intervals.sort()
        merged = [intervals[0]]
        for s, e in intervals[1:]:
            ps, pe = merged[-1]
            if s <= pe:
                merged[-1] = (ps, max(pe, e))
            else:
                merged.append((s, e))
        return merged

    compute_iv = _merge_intervals(
        [(e["rel_start_ms"], e["rel_end_ms"]) for e in gpu_events if e["cat"] == "kernel"]
    )
    async_dma_streams = {sid for sid, (lbl, _) in stream_roles.items() if "Compute" not in lbl}
    dma_raw = [
        (e["rel_start_ms"], e["rel_end_ms"])
        for e in gpu_events
        if e["cat"] == "gpu_memcpy" and (not async_dma_streams or e["stream"] in async_dma_streams)
    ]
    dma_iv = _merge_intervals(dma_raw)
    total_dma_ms = sum(e - s for s, e in dma_iv)
    total_compute_ms = sum(e - s for s, e in compute_iv)

    overlap_ms = 0.0
    for cs, ce in compute_iv:
        for ds, de in dma_iv:
            ov = min(ce, de) - max(cs, ds)
            if ov > 0:
                overlap_ms += ov
    overlap_pct = (
        (overlap_ms / max(min(total_dma_ms, total_compute_ms), 1e-6)) * 100.0 if dma_iv else 0.0
    )

    ordered_streams = sorted(
        by_stream.keys(),
        key=lambda sid: (
            0 if "Compute" in stream_roles[sid][0] else 1 if "D2H" in stream_roles[sid][0] else 2,
            sid,
        ),
    )

    plt.rcParams.update(
        {
            "figure.facecolor": "#0d1117",
            "axes.facecolor": "#161b22",
            "axes.edgecolor": "#30363d",
            "axes.labelcolor": "#e6edf3",
            "text.color": "#e6edf3",
            "xtick.color": "#8b949e",
            "ytick.color": "#e6edf3",
        }
    )

    total_span_ms = max(e["rel_end_ms"] for e in gpu_events)
    # Pick the densest DMA cluster (or first major cluster) for a clean microscope zoom
    zoom_span: tuple[float, float] | None = None
    if dma_iv:
        # Cluster DMA intervals separated by <= 25ms, pick longest cluster
        clusters: list[tuple[float, float, float]] = []
        cs, ce = dma_iv[0]
        cdur = ce - cs
        for s, e in dma_iv[1:]:
            if s - ce <= 25.0:
                ce = max(ce, e)
                cdur += e - s
            else:
                clusters.append((cdur, cs, ce))
                cs, ce, cdur = s, e, e - s
        clusters.append((cdur, cs, ce))
        clusters.sort(reverse=True)
        _, best_s, best_e = clusters[0]
        pad = max(6.0, (best_e - best_s) * 0.45)
        zoom_span = (max(0.0, best_s - pad), min(total_span_ms, best_e + pad))

    has_zoom = bool(zoom_span) and (total_span_ms > (zoom_span[1] - zoom_span[0]) * 1.8)
    if has_zoom and zoom_span is not None:
        fig, (ax_top, ax_zoom) = plt.subplots(
            2, 1, figsize=(14.0, max(6.2, 1.15 * len(ordered_streams) * 2 + 1.6)), dpi=180
        )
        axes_to_draw = [(ax_top, None), (ax_zoom, zoom_span)]
    else:
        fig, ax_top = plt.subplots(
            figsize=(13.8, max(3.8, 1.35 * len(ordered_streams) + 1.3)), dpi=180
        )
        axes_to_draw = [(ax_top, None)]

    from matplotlib.patches import Patch

    legend_handles = [
        Patch(facecolor="#10b981", label="Qwen2.5 GEMM / SDPA / MLP Kernels"),
        Patch(facecolor="#a855f7", label="Triton Split-KV PagedAttention Kernels"),
        Patch(facecolor="#f59e0b", label="Async PCIe D2H Offload (d2h_stream)"),
        Patch(facecolor="#38bdf8", label="Async PCIe H2D Prefetch (h2d_stream)"),
    ]

    for ax, xlim in axes_to_draw:
        y_ticks: list[float] = []
        y_labels: list[str] = []
        for row_idx, sid in enumerate(ordered_streams):
            label, default_color = stream_roles[sid]
            y_ticks.append(float(row_idx))
            y_labels.append(label)
            for ev in by_stream[sid]:
                if xlim is not None and (ev["rel_end_ms"] < xlim[0] or ev["rel_start_ms"] > xlim[1]):
                    continue
                name_low = ev["name"].lower()
                if "dtoh" in name_low:
                    col = "#f59e0b"
                elif "htod" in name_low:
                    col = "#38bdf8"
                elif "paged_attention" in name_low or "store_kv" in name_low:
                    col = "#a855f7"
                else:
                    col = default_color
                ax.barh(
                    y=row_idx,
                    width=max(ev["dur_ms"], 0.02 if xlim is not None else 0.08),
                    left=ev["rel_start_ms"],
                    height=0.56,
                    color=col,
                    alpha=0.92,
                    edgecolor="none",
                )
        ax.set_yticks(y_ticks)
        ax.set_yticklabels(y_labels, fontsize=9.2, fontweight="bold")
        ax.invert_yaxis()
        ax.grid(axis="x", color="#21262d", linestyle="--", linewidth=0.7)
        if xlim is not None:
            ax.set_xlim(xlim[0], xlim[1])
            ax.set_xlabel(
                "GPU Wall-Clock Time (ms) — Zoomed Multi-Stream Concurrent Overlap Window (torch.profiler CUDA Trace)"
            )
            ax.set_title(
                f"Zoomed View ({xlim[0]:.1f}–{xlim[1]:.1f} ms): Compute Kernels Running Concurrently with Full-Duplex PCIe D2H & H2D DMA",
                fontsize=10.5,
                fontweight="bold",
                pad=6,
            )
            ax.legend(
                handles=legend_handles,
                loc="upper center",
                bbox_to_anchor=(0.5, -0.26),
                fontsize=8.6,
                facecolor="#0d1117",
                edgecolor="#30363d",
                ncol=4,
            )
        else:
            ax.set_xlabel(
                "GPU Wall-Clock Time (ms) — Sustained Multi-Round Prefill + decode_batch + Interleaved D2H/H2D Trace"
                if has_zoom
                else "GPU Wall-Clock Time (ms) — Captured Directly via torch.profiler (CUDA Activities)"
            )
            ax.set_title(
                f"Real CUDA 3-Stream Sustained Overlap Timeline{title_suffix}\n"
                f"Compute Active: {total_compute_ms:.2f} ms | Async DMA (D2H+H2D): {total_dma_ms:.2f} ms ({len(dma_raw)} ops) | "
                f"True Compute||DMA Overlap: {overlap_ms:.2f} ms ({min(100.0, overlap_pct):.1f}%)",
                fontsize=11.3,
                fontweight="bold",
                pad=8,
            )
            if has_zoom and zoom_span is not None:
                z0, z1 = zoom_span
                ax.axvspan(z0, z1, color="#fde047", alpha=0.14)
                ax.axvline(z0, color="#fde047", linestyle=":", linewidth=1.2, alpha=0.85)
                ax.axvline(z1, color="#fde047", linestyle=":", linewidth=1.2, alpha=0.85)
                txt_x = z1 + total_span_ms * 0.015 if z1 < total_span_ms * 0.72 else max(0.0, z0 - total_span_ms * 0.22)
                ax.text(
                    txt_x,
                    1.0,
                    f"Zoomed Window\n({z0:.1f}–{z1:.1f} ms)",
                    color="#fde047",
                    fontsize=8.5,
                    fontweight="bold",
                    va="center",
                )
            else:
                ax.legend(
                    handles=legend_handles,
                    loc="upper center",
                    bbox_to_anchor=(0.5, -0.26),
                    fontsize=8.6,
                    facecolor="#0d1117",
                    edgecolor="#30363d",
                    ncol=4,
                )

    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)

    return {
        "gpu_event_count": len(gpu_events),
        "dma_op_count": len(dma_raw),
        "streams": [stream_roles[s][0] for s in ordered_streams],
        "compute_active_ms": round(total_compute_ms, 3),
        "dma_active_ms": round(total_dma_ms, 3),
        "overlap_ms": round(overlap_ms, 3),
        "overlap_pct": round(min(100.0, overlap_pct), 2),
    }


def plot_gpu_benchmark_summary(results: dict[str, Any], out_png: Path) -> None:
    """Render 2x2 de-inflated real GPU summary: CUDA Graph Decode, Resume TTFT, 12x Async Concurrency, Jump-Forward."""
    plt.rcParams.update(
        {
            "figure.facecolor": "#0d1117",
            "axes.facecolor": "#161b22",
            "axes.edgecolor": "#30363d",
            "axes.labelcolor": "#e6edf3",
            "text.color": "#e6edf3",
            "xtick.color": "#8b949e",
            "ytick.color": "#8b949e",
            "grid.color": "#21262d",
            "grid.linestyle": "--",
        }
    )
    fig, axes_grid = plt.subplots(2, 2, figsize=(15.8, 9.6), dpi=180)
    ax_a, ax_b = axes_grid[0]
    ax_c, ax_d = axes_grid[1]
    gpu_short = results["gpu_name"]
    model_short = results["model_id"].split("/")[-1]

    # Panel A: 4K FP16 Decode Latency & Roofline (HF Native SDPA vs Kestrel Eager vs Kestrel CUDA Graph)
    kp = results["exp_a_paged_and_pcie"]["kernel_parity_4096"]
    b8 = results["exp_a_paged_and_pcie"].get("batched_decode_b8_768", {})
    dec_labels = [
        "HF Native SDPA\n(4K, B=1)",
        "Kestrel Eager\nSplit-KV (4K, B=1)",
        "Kestrel CUDA Graph\nSplit-KV (4K, B=1)",
    ]
    dec_vals = [
        kp["hf_native_decode_4k_ms"],
        kp["kestrel_splitk_decode_4k_ms"],
        kp.get("kestrel_cuda_graph_decode_4k_ms", kp["kestrel_splitk_decode_4k_ms"]),
    ]
    dec_colors = ["#64748b", "#a855f7", "#10b981"]
    bars_a = ax_a.bar(range(3), dec_vals, color=dec_colors, width=0.52)
    ax_a.set_xticks(range(3))
    ax_a.set_xticklabels(dec_labels, fontsize=8.8)
    ax_a.set_ylabel("Per-Step Decode Latency (ms) — Lower is Better")
    top_a = max(dec_vals) * 1.32 if max(dec_vals) > 0 else 50.0
    ax_a.set_ylim(0, top_a)
    b8_sub = (
        f" · B=8 Batched: {b8['eager_step_ms']:.1f}→{b8['cuda_graph_step_ms']:.1f} ms ({b8['cuda_graph_tps']:.0f} tok/s)"
        if b8
        else ""
    )
    ax_a.set_title(
        f"A. 4K FP16 Decode vs Native HF SDPA (10-Step Mean)\n"
        f"CUDA Graph Effective HBM BW: {kp.get('cuda_graph_hbm_bw_gbps', 0):.1f} GB/s{b8_sub}",
        fontsize=10.3,
    )
    ax_a.grid(axis="y", alpha=0.6)
    dec_tags = [
        f"{dec_vals[0]:.1f} ms\n({kp.get('hf_native_hbm_bw_gbps', 0):.0f} GB/s)",
        f"{dec_vals[1]:.1f} ms\n(Eager Python)",
        f"{dec_vals[2]:.1f} ms\n({kp.get('cuda_graph_speedup_vs_hf', 1.0):.2f}× vs HF · {kp.get('cuda_graph_speedup_vs_eager', 1.0):.2f}× vs Eager)",
    ]
    for bar, tag, col in zip(bars_a, dec_tags, ["#cbd5e1", "#d8b4fe", "#34d399"]):
        ax_a.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + top_a * 0.025,
            tag,
            ha="center",
            va="bottom",
            fontsize=8.3,
            color=col,
            fontweight="bold",
        )

    # Panel B: Resume TTFT vs Native HF SDPA Baseline
    kv_rows = results["exp_b_resume_ttft"]
    ctxs = [r["ctx_len"] for r in kv_rows]
    x = np.arange(len(ctxs))
    w = 0.25
    ax_b.bar(
        x - w,
        [r["hf_sdpa_evict_ttft_ms"] for r in kv_rows],
        w,
        color="#f43f5e",
        label="HF Native SDPA (Evict)",
    )
    ax_b.bar(
        x,
        [r["reactive_reload_ttft_ms"] for r in kv_rows],
        w,
        color="#a855f7",
        label="Reactive H2D Reload",
    )
    ax_b.bar(
        x + w,
        [r["kestrel_prefetch_ttft_ms"] for r in kv_rows],
        w,
        color="#10b981",
        label="Kestrel Predictive Prefetch",
    )
    ax_b.set_xticks(x)
    ax_b.set_xticklabels([f"{c} tok" for c in ctxs], fontsize=9)
    ax_b.set_ylabel("Real GPU Resume TTFT (ms)")
    ax_b.set_title(
        f"B. Tool-Return Resume TTFT vs Native HF SDPA\n({model_short} on {gpu_short} · 4K: {kv_rows[-1]['speedup_prefetch_vs_hf_sdpa']:.1f}× vs HF SDPA)",
        fontsize=10.3,
    )
    ax_b.grid(axis="y", alpha=0.6)
    ax_b.legend(fontsize=8.2, facecolor="#0d1117", edgecolor="#30363d")

    # Panel C: True Async Dynamic 12-Session Concurrency (Constrained 224 MB KV Budget)
    conc = results["exp_b_async_concurrency"]
    labels = ["PIN_ALL\n(OOM Cap)", "EVICT\n(Recompute)", "LRU Offload\n(Reactive)", "Kestrel\n(Lease+PF+Radix)"]
    p95_vals = [
        0.0,
        conc["evict"]["resume_ttft_p95_ms"],
        conc["lru_offload"]["resume_ttft_p95_ms"],
        conc["kestrel"]["resume_ttft_p95_ms"],
    ]
    colors = ["#f43f5e", "#f59e0b", "#a855f7", "#10b981"]
    bars = ax_c.bar(range(4), p95_vals, color=colors, width=0.56)
    ax_c.set_xticks(range(4))
    ax_c.set_xticklabels(labels, fontsize=8.6)
    ax_c.set_ylabel("P95 Resume TTFT (ms) — Lower is Better")
    top_y = max(p95_vals) * 1.28 if max(p95_vals) > 0 else 100.0
    ax_c.set_ylim(0, top_y)
    ax_c.set_title(
        f"C. {conc['target_concurrency']}× Async 2K Agents (224 MB KV Budget)\n"
        f"Log-Normal Tool RTT · CUDA Graph decode_batch (max B={conc['kestrel']['max_decode_batch_size']})",
        fontsize=10.3,
    )
    ax_c.grid(axis="y", alpha=0.6)
    tags = [
        f"OOM @{conc['pin_all_max_concurrent_before_oom']}/{conc['target_concurrency']}",
        f"{p95_vals[1]:.0f} ms\n(12/12)",
        f"{p95_vals[2]:.1f} ms\n(12/12)",
        f"{p95_vals[3]:.1f} ms\n({conc['kestrel_speedup_vs_evict_p95']:.1f}× vs Evict)",
    ]
    for bar, tag in zip(bars, tags):
        y_pos = max(bar.get_height(), top_y * 0.08) + top_y * 0.025
        ax_c.text(
            bar.get_x() + bar.get_width() / 2,
            y_pos,
            tag,
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
        )

    # Panel D: De-Inflated GPU-Mask Jump-Forward Wall-Clock (with CUDA Graph Decode)
    jf_rows = results["exp_d_jump_forward"]
    s_names = [r["schema"] for r in jf_rows]
    x2 = np.arange(len(s_names))
    ax_d.bar(
        x2 - 0.18,
        [r["std_wall_ms"] for r in jf_rows],
        0.34,
        color="#64748b",
        label="Standard FSM (GPU Mask + CUDA Graph)",
    )
    b2 = ax_d.bar(
        x2 + 0.18,
        [r["jf_wall_ms"] for r in jf_rows],
        0.34,
        color="#10b981",
        label="Kestrel Jump-Forward (GPU Mask + CUDA Graph)",
    )
    ax_d.set_xticks(x2)
    ax_d.set_xticklabels(s_names, fontsize=9)
    ax_d.set_ylabel("Real GPU Wall-Clock Time (ms)")
    ax_d.set_title(
        f"D. Real {model_short} Jump-Forward (GPU Mask + CUDA Graph)\n"
        f"(Zero CPU Logit Copy · 100% Schema Valid)",
        fontsize=10.3,
    )
    ax_d.grid(axis="y", alpha=0.6)
    ax_d.legend(fontsize=8.0, facecolor="#0d1117", edgecolor="#30363d")
    max_w = max(r["std_wall_ms"] for r in jf_rows)
    ax_d.set_ylim(0, max_w * 1.26)
    for r, bar in zip(jf_rows, b2):
        ax_d.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max_w * 0.025,
            f"{r['wall_speedup']:.2f}×\n({r['std_ms_per_call']:.1f}ms/step)",
            ha="center",
            va="bottom",
            fontsize=8.4,
            color="#34d399",
            fontweight="bold",
        )

    fig.suptitle(
        f"Kestrel Real GPU Benchmarks vs Native HF SDPA — {model_short} on {gpu_short}",
        fontsize=13.2,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def _run_coro_sync(coro: Any) -> Any:
    """Run an async coroutine cleanly from both normal Python scripts AND Jupyter/Colab kernels."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    box: dict[str, Any] = {}

    def _runner() -> None:
        try:
            box["result"] = asyncio.run(coro)
        except BaseException as exc:  # noqa: BLE001
            box["error"] = exc

    t = threading.Thread(target=_runner, daemon=True)
    t.start()
    t.join()
    if "error" in box:
        raise box["error"]
    return box["result"]


async def _run_async_concurrency_policy(
    *,
    engine: KestrelPagedQwenEngine,
    adapter: HFTokenizerAdapter,
    shared_prefix: list[int],
    private_suffixes: list[list[int]],
    tool_delta_ids: list[int],
    tool_rtts_per_session: list[list[tuple[str, float]]],
    policy_mode: LeasePolicyMode,
    hardware_profile: HardwareProfile,
) -> dict[str, Any]:
    """Run 12 true concurrent asyncio agent coroutines through LiveHFPagedRuntime continuous batching."""
    engine.clear_prefix_cache()
    engine.enable_prefix_cache = policy_mode == LeasePolicyMode.KESTREL
    lease_cfg = LeasePolicyConfig(
        mode=policy_mode,
        enable_predictive_prefetch=(policy_mode == LeasePolicyMode.KESTREL),
    )
    rt = LiveHFPagedRuntime(
        engine,
        adapter,
        model_id="benchmark-live",
        hardware_profile=hardware_profile,
        lease_config=lease_cfg,
    )
    # Seed realistic priors for fast vs slow tools
    rt.latency_estimator.seed_prior("fast_math", 35.0, 8.0)
    rt.latency_estimator.seed_prior("slow_sandbox", 480.0, 160.0)

    resume_ttfts_ms: list[float] = []
    decision_counts: dict[str, int] = {a.value: 0 for a in LeaseAction}
    prefix_hits_before = engine.prefix_cache_hits_blocks
    cg_replays_before = engine.cuda_graph_replays
    t_wall0 = time.perf_counter()

    async def _agent_session(idx: int) -> None:
        # Stagger arrivals realistically over 0..220ms
        await asyncio.sleep(idx * 0.018)
        seq_id = f"conc-{policy_mode.value}-{idx}"
        prompt_ids = shared_prefix + private_suffixes[idx]

        try:
            # Turn 0: initial prefill + 6-token batched decode
            await rt._submit_generation(
                seq_id=seq_id,
                prompt_ids=prompt_ids,
                max_new_tokens=6,
                temperature=0.0,
                keep_sequence_alive=True,
                use_prefix_cache=(policy_mode == LeasePolicyMode.KESTREL),
            )

            for tool_name, rtt_s in tool_rtts_per_session[idx]:
                # Pause & apply policy using the single-source evaluate_lease_costs
                def _apply_pause(tn: str = tool_name) -> tuple[LeaseAction, float | None]:
                    st = engine.get_sequence(seq_id)
                    if st is None:
                        return LeaseAction.PIN_HBM, None
                    shared_n = (
                        engine._count_shared_prefix_blocks(st)
                        if policy_mode == LeasePolicyMode.KESTREL
                        else 0
                    )
                    priv_blks = max(0, len(st.hbm_block_table) - shared_n)
                    rho = engine.active_hbm_blocks / max(engine.offloader.num_hbm_blocks, 1)
                    act, _, _, _, _, _, _, trig = evaluate_lease_costs(
                        hardware=hardware_profile,
                        config=lease_cfg,
                        latency=rt.latency_estimator,
                        tool_name=tn,
                        private_blocks=priv_blks,
                        total_context_tokens=st.context_len,
                        hbm_pressure=rho,
                        block_size=engine.block_size,
                        hbm_capacity=engine.offloader.num_hbm_blocks,
                        host_capacity=engine.offloader.num_host_blocks,
                    )
                    decision_counts[act.value] = decision_counts.get(act.value, 0) + 1
                    if act in (LeaseAction.OFFLOAD_AND_PREFETCH, LeaseAction.OFFLOAD_REACTIVE):
                        engine.offload_sequence_async(
                            seq_id, keep_shared_prefix=(policy_mode == LeasePolicyMode.KESTREL)
                        )
                    elif act == LeaseAction.EVICT_AND_RECOMPUTE:
                        engine.evict_sequence_hbm(seq_id)
                    return act, trig

                act, trig_ms = await rt._run_control_op(_apply_pause)

                # Schedule predictive prefetch ONLY if policy is KESTREL + OFFLOAD_AND_PREFETCH
                pf_task: asyncio.Task[None] | None = None
                if act == LeaseAction.OFFLOAD_AND_PREFETCH and trig_ms is not None:

                    async def _pf_timer(delay_s: float = max(0.0, trig_ms / 1000.0)) -> None:
                        await asyncio.sleep(delay_s)

                        def _try_pf() -> None:
                            st = engine.get_sequence(seq_id)
                            if st is not None and st.tier == "host_pinned":
                                reserved = rt._reserved_decode_headroom_blocks()
                                if engine.allocatable_hbm_blocks >= len(st.host_block_table) + reserved + 4:
                                    try:
                                        engine.prefetch_sequence_async(seq_id)
                                    except KestrelOOMError:
                                        pass

                        await rt._run_control_op(_try_pf)

                    pf_task = asyncio.create_task(_pf_timer())

                # Real stochastic tool I/O wait (log-normal jitter!)
                await asyncio.sleep(rtt_s)
                if pf_task is not None and not pf_task.done():
                    pf_task.cancel()
                    try:
                        await pf_task
                    except asyncio.CancelledError:
                        pass

                # Tool returns NOW -> measure real end-to-end Resume TTFT!
                t_res0 = time.perf_counter()

                def _prep_resume() -> None:
                    st = engine.get_sequence(seq_id)
                    if st is None:
                        return
                    if st.tier == "offloading":
                        if engine.cancel_offload_and_resume(seq_id):
                            rt.early_offload_cancels += 1
                    elif st.tier == "prefetching":
                        engine.wait_prefetch_on_compute_stream(seq_id)

                await rt._run_control_op(_prep_resume)
                gen = await rt._submit_generation(
                    seq_id=seq_id,
                    prompt_ids=tool_delta_ids,
                    max_new_tokens=6,
                    temperature=0.0,
                    continue_existing=True,
                    keep_sequence_alive=True,
                    use_prefix_cache=(policy_mode == LeasePolicyMode.KESTREL),
                )
                # True exposed Resume TTFT = wall time from tool return until first resumed token!
                resume_ttfts_ms.append((time.perf_counter() - t_res0) * 1000.0 - gen.decode_ms)
                rt.latency_estimator.observe(tool_name, rtt_s * 1000.0)
        finally:
            await rt._run_control_op(lambda: engine.release_sequence(seq_id, keep_prefix_cache=(policy_mode == LeasePolicyMode.KESTREL)))

    await asyncio.gather(*[_agent_session(i) for i in range(len(private_suffixes))])
    # Cancel scheduler cleanly before next benchmark stage
    if rt._scheduler_task is not None:
        rt._scheduler_task.cancel()
        try:
            await rt._scheduler_task
        except asyncio.CancelledError:
            pass
    torch.cuda.synchronize()
    total_wall_ms = (time.perf_counter() - t_wall0) * 1000.0
    engine.clear_prefix_cache()
    engine.verify_slot_invariants()

    arr = np.asarray(resume_ttfts_ms, dtype=np.float64)
    return {
        "completed_sessions": len(private_suffixes),
        "total_resumes": len(resume_ttfts_ms),
        "total_wall_ms": round(total_wall_ms, 2),
        "resume_ttft_mean_ms": round(float(np.mean(arr)), 2),
        "resume_ttft_p50_ms": round(float(np.percentile(arr, 50)), 2),
        "resume_ttft_p95_ms": round(float(np.percentile(arr, 95)), 2),
        "max_decode_batch_size": rt.max_decode_batch_size,
        "total_decode_batches": rt.total_decode_batches,
        "cuda_graph_replays": engine.cuda_graph_replays - cg_replays_before,
        "prefix_cache_hits_blocks": engine.prefix_cache_hits_blocks - prefix_hits_before,
        "early_offload_cancels": rt.early_offload_cancels,
        "async_offloads_reclaimed_blocks": rt.async_offloads_reclaimed,
        "lease_decisions": decision_counts,
    }


def run_all_gpu_benchmarks(
    *,
    model_id: str | None = None,
    out_dir: Path = Path("results/gpu"),
    block_size: int = 16,
) -> dict[str, Any]:
    """Execute Experiments A-D on a real CUDA GPU and write verified artifacts to ``out_dir``."""
    assert torch.cuda.is_available(), "CUDA GPU is required for run_gpu_benchmark!"
    out_dir.mkdir(parents=True, exist_ok=True)

    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    resolved_model = model_id or (
        "Qwen/Qwen2.5-3B-Instruct" if vram_gb >= 20.0 else "Qwen/Qwen2.5-1.5B-Instruct"
    )
    print(f"[GPU] {gpu_name} ({vram_gb:.2f} GB) | Model: {resolved_model} | PyTorch {torch.__version__}")

    hf_tok = AutoTokenizer.from_pretrained(resolved_model)
    try:
        hf_model = AutoModelForCausalLM.from_pretrained(
            resolved_model, dtype=torch.float16, attn_implementation="sdpa"
        )
    except TypeError:
        hf_model = AutoModelForCausalLM.from_pretrained(
            resolved_model, torch_dtype=torch.float16, attn_implementation="sdpa"
        )
    hf_model.to("cuda")
    hf_model.eval()

    # Fast HFTokenizerAdapter cold vs warm disk-cache benchmark
    with tempfile.TemporaryDirectory() as tmp_cache:
        adapter_cold = HFTokenizerAdapter(hf_tok, cache_dir=tmp_cache)
        adapter_warm = HFTokenizerAdapter(hf_tok, cache_dir=tmp_cache)
        tok_bench = {
            "vocab_size": adapter_cold.vocab_size,
            "cold_build_ms": adapter_cold.build_ms,
            "warm_cache_load_ms": adapter_warm.build_ms,
            "loaded_from_cache": adapter_warm.loaded_from_cache,
        }
    adapter = HFTokenizerAdapter(hf_tok)
    print(
        f"[Tokenizer] {tok_bench['vocab_size']} vocab cold: {tok_bench['cold_build_ms']:.1f} ms | "
        f"warm cache: {tok_bench['warm_cache_load_ms']:.1f} ms"
    )

    # Constrained 512-block (224 MB) HBM KV budget simulating 7B/14B per-GPU KV headroom on 16GB card
    HBM_BLOCKS = 512
    HOST_BLOCKS = 3072
    engine = KestrelPagedQwenEngine(
        hf_model,
        num_hbm_blocks=HBM_BLOCKS,
        num_host_blocks=HOST_BLOCKS,
        block_size=block_size,
        device="cuda",
        dtype=torch.float16,
        use_triton=True,
        enable_prefix_cache=True,
    )
    print(
        f"[Engine] Triton Split-KV={engine.use_triton} | "
        f"HBM KV Pool={engine.offloader.hbm_pool_bytes / 1024**2:.1f} MB ({HBM_BLOCKS} blk) | "
        f"Pinned Host Pool={engine.offloader.host_pool_bytes / 1024**2:.1f} MB ({HOST_BLOCKS} blk)"
    )

    # ------------------------------------------------------------------
    # Experiment A: Native HF SDPA vs Kestrel Throughput, Radix Prefix Hit & Bit-Exact Relocation
    # ------------------------------------------------------------------
    bw = engine.offloader.benchmark_pcie_bandwidth_gbps(num_blocks=64, iters=15)
    print(
        f"[Exp A] Coalesced PCIe DMA: D2H={bw['d2h_gbps']:.2f} GB/s | H2D={bw['h2d_gbps']:.2f} GB/s | "
        f"Block={engine.offloader.bytes_per_block / 1024:.1f} KiB"
    )

    base_doc = (
        "System: You are an AI systems engineer auditing paged KV cache residency "
        "policies across multi-turn agent tool loops and parallel DAG join barriers. "
    ) * 280
    all_ids = adapter.encode(base_doc)
    tool_delta_ids = adapter.encode(
        "\n[Tool:pytest_sandbox] 36 passed, 0 failed in 0.84s\nassistant: "
    )

    # 1) Numerical equivalence vs native HF Qwen2 SDPA + bit-exact relocated offload
    check_ids = all_ids[:512]
    with torch.no_grad():
        hf_ref = hf_model(
            input_ids=torch.tensor([check_ids + tool_delta_ids], dtype=torch.long, device="cuda"),
            use_cache=False,
        ).logits[0, -1]
        engine.prefill_sequence("num-check", check_ids, use_prefix_cache=False)
        paged_direct = engine.append_and_prefill("num-check", tool_delta_ids)[0].clone()
        engine.release_sequence("num-check", keep_prefix_cache=False)

        engine.prefill_sequence("reloc-check", check_ids, use_prefix_cache=False)
        engine.offload_sequence_async("reloc-check", keep_shared_prefix=False)
        engine.finish_offload_and_free_hbm("reloc-check", synchronize=True)
        engine.prefill_sequence("occupy", all_ids[100:612], use_prefix_cache=False)
        engine.prefetch_sequence_async("reloc-check")
        engine.wait_prefetch_on_compute_stream("reloc-check")
        paged_reloc = engine.append_and_prefill("reloc-check", tool_delta_ids)[0].clone()
        engine.release_sequence("occupy", keep_prefix_cache=False)
        engine.release_sequence("reloc-check", keep_prefix_cache=False)

    hf_max_diff = float((hf_ref.float() - paged_direct.float()).abs().max().item())
    reloc_bit_diff = float((paged_direct - paged_reloc).abs().max().item())

    # 2) Direct Kernel Parity Benchmark: Native HF SDPA vs Kestrel Eager Split-KV vs Kestrel CUDA Graph
    # Measure 10-step steady-state decode mean for BOTH HF Native SDPA and Kestrel (zero single-step jitter)
    DECODE_ITERS = 10
    p4k_ids = all_ids[:4096]
    p4k_t = torch.tensor([p4k_ids], dtype=torch.long, device="cuda")
    dec_toks = [tool_delta_ids[i % len(tool_delta_ids)] for i in range(DECODE_ITERS)]
    with torch.no_grad():
        # Warmup both
        _ = hf_model(input_ids=p4k_t, use_cache=True)
        engine.prefill_sequence("w4k", p4k_ids, use_prefix_cache=False)
        _ = engine.decode_step("w4k", dec_toks[0])
        engine.release_sequence("w4k", keep_prefix_cache=False)
        torch.cuda.synchronize()

        t0 = time.perf_counter()
        hf_out = hf_model(input_ids=p4k_t, use_cache=True)
        torch.cuda.synchronize()
        hf_prefill_4k_ms = (time.perf_counter() - t0) * 1000.0

        pkv = hf_out.past_key_values
        t0 = time.perf_counter()
        for tid in dec_toks:
            step_t = torch.tensor([[tid]], dtype=torch.long, device="cuda")
            hf_step = hf_model(input_ids=step_t, past_key_values=pkv, use_cache=True)
            pkv = hf_step.past_key_values
        torch.cuda.synchronize()
        hf_decode_4k_ms = ((time.perf_counter() - t0) * 1000.0) / DECODE_ITERS
        del hf_out, hf_step, pkv

        t0 = time.perf_counter()
        engine.prefill_sequence("k4k-eager", p4k_ids, use_prefix_cache=False)
        torch.cuda.synchronize()
        kestrel_prefill_4k_ms = (time.perf_counter() - t0) * 1000.0

        # Eager Split-KV decode (10-step mean) + capture step-0 reference logits for CUDA Graph parity check
        t0 = time.perf_counter()
        eager_step0_logits = engine.decode_step("k4k-eager", dec_toks[0])[0].clone()
        for tid in dec_toks[1:]:
            _ = engine.decode_step("k4k-eager", tid)
        torch.cuda.synchronize()
        kestrel_decode_4k_ms = ((time.perf_counter() - t0) * 1000.0) / DECODE_ITERS
        engine.release_sequence("k4k-eager", keep_prefix_cache=False)

        # Batched Decode (B=8, L=768 -> 8*49 = 392 < 512 blocks) Eager baseline BEFORE graph capture
        b8_sids = [f"b8-eager-{i}" for i in range(8)]
        for i, sid in enumerate(b8_sids):
            engine.prefill_sequence(sid, all_ids[i * 64 : i * 64 + 768], use_prefix_cache=False)
        _ = engine.decode_batch(b8_sids, [dec_toks[0]] * 8)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for tid in dec_toks:
            _ = engine.decode_batch(b8_sids, [tid] * 8)
        torch.cuda.synchronize()
        b8_eager_step_ms = ((time.perf_counter() - t0) * 1000.0) / DECODE_ITERS
        for sid in b8_sids:
            engine.release_sequence(sid, keep_prefix_cache=False)

        # Capture static-shape bucketed CUDA Graphs (max_context_len=4224 covers 4096 + tool_delta + decode!)
        captured_buckets = engine.capture_decode_graphs(
            batch_sizes=(1, 2, 4, 8, 12, 16), max_context_len=4224, num_splits=16
        )

        # CUDA Graph 4K decode (10-step mean) + numerical equivalence check vs Eager Split-KV
        engine.prefill_sequence("k4k-cg", p4k_ids, use_prefix_cache=False)
        cg_step0_logits = engine.decode_step("k4k-cg", dec_toks[0])[0].clone()
        torch.cuda.synchronize()
        cg_vs_eager_max_diff = float(
            (eager_step0_logits.float() - cg_step0_logits.float()).abs().max().item()
        )
        engine.release_sequence("k4k-cg", keep_prefix_cache=False)
        assert cg_vs_eager_max_diff < 1e-2, f"CUDA Graph vs Eager logit diff too large: {cg_vs_eager_max_diff}"

        engine.prefill_sequence("k4k-cg-bench", p4k_ids, use_prefix_cache=False)
        torch.cuda.synchronize()
        cg_replays_before = engine.cuda_graph_replays
        t0 = time.perf_counter()
        for tid in dec_toks:
            _ = engine.decode_step("k4k-cg-bench", tid)
        torch.cuda.synchronize()
        kestrel_cg_decode_4k_ms = ((time.perf_counter() - t0) * 1000.0) / DECODE_ITERS
        cg_replays_used = engine.cuda_graph_replays - cg_replays_before
        assert cg_replays_used == DECODE_ITERS, f"Expected {DECODE_ITERS} CUDA Graph replays, got {cg_replays_used}"
        engine.release_sequence("k4k-cg-bench", keep_prefix_cache=False)

        # Batched Decode (B=8, L=768) with CUDA Graph bucket=8
        b8_cg_sids = [f"b8-cg-{i}" for i in range(8)]
        for i, sid in enumerate(b8_cg_sids):
            engine.prefill_sequence(sid, all_ids[i * 64 : i * 64 + 768], use_prefix_cache=False)
        _ = engine.decode_batch(b8_cg_sids, [dec_toks[0]] * 8)
        torch.cuda.synchronize()
        cg_b8_before = engine.cuda_graph_replays
        t0 = time.perf_counter()
        for tid in dec_toks:
            _ = engine.decode_batch(b8_cg_sids, [tid] * 8)
        torch.cuda.synchronize()
        b8_cg_step_ms = ((time.perf_counter() - t0) * 1000.0) / DECODE_ITERS
        assert engine.cuda_graph_replays - cg_b8_before == DECODE_ITERS
        for sid in b8_cg_sids:
            engine.release_sequence(sid, keep_prefix_cache=False)

    # Effective HBM memory-bandwidth math (weights + 4K KV read per decode step)
    model_weight_bytes = sum(p.numel() * p.element_size() for p in hf_model.parameters())
    kv_read_bytes_4k = 4096 * engine.num_layers * 2 * engine.num_kv_heads * engine.head_dim * 2
    decode_bytes_4k = model_weight_bytes + kv_read_bytes_4k
    hf_hbm_bw_gbps = (decode_bytes_4k / (hf_decode_4k_ms / 1000.0)) / 1e9
    cg_hbm_bw_gbps = (decode_bytes_4k / (kestrel_cg_decode_4k_ms / 1000.0)) / 1e9

    # 3) Real CUDA Hardware Early-Return In-Flight D2H Cancel Verification (4096 tok = 112 MB ~ 9.5ms D2H)
    engine.prefill_sequence("cancel-ref", p4k_ids, use_prefix_cache=False)
    cancel_ref_logits = engine.append_and_prefill("cancel-ref", tool_delta_ids)[0].clone()
    engine.release_sequence("cancel-ref", keep_prefix_cache=False)

    engine.prefill_sequence("cancel-live", p4k_ids, use_prefix_cache=False)
    torch.cuda.synchronize()
    cancel_tid = engine.offload_sequence_async("cancel-live", keep_shared_prefix=False)
    in_flight_tr = engine.offloader._in_flight_batches.get(cancel_tid)
    d2h_was_in_flight = bool(
        in_flight_tr is not None
        and in_flight_tr.cuda_event is not None
        and not in_flight_tr.cuda_event.query()
    )
    t_can0 = time.perf_counter()
    cancel_ok = engine.cancel_offload_and_resume("cancel-live")
    orphans_queued = len(engine._orphaned_d2h)
    cancel_live_logits = engine.append_and_prefill("cancel-live", tool_delta_ids)[0].clone()
    torch.cuda.synchronize()
    cancel_resume_ms = (time.perf_counter() - t_can0) * 1000.0
    cancel_bit_diff = float((cancel_ref_logits - cancel_live_logits).abs().max().item())
    engine.release_sequence("cancel-live", keep_prefix_cache=False)
    # Wait briefly for orphaned D2H to finish on d2h_stream and verify 100% slot reclamation!
    deadline = time.perf_counter() + 1.0
    while engine._orphaned_d2h and time.perf_counter() < deadline:
        engine.poll_background_transfers()
        if engine._orphaned_d2h:
            time.sleep(0.002)
    orphans_remaining = len(engine._orphaned_d2h)
    engine.verify_slot_invariants()
    assert cancel_ok and cancel_bit_diff == 0.0 and orphans_remaining == 0, (
        f"Early-return cancel check failed: ok={cancel_ok}, diff={cancel_bit_diff}, rem={orphans_remaining}"
    )

    # 4) Physical Radix Prefix Cache Hit Speedup (1024-tok shared system prompt + 64-tok user query)
    # Warm up Split-KV incremental prefill Triton JIT before timing so we measure steady-state GPU time!
    shared_1k = all_ids[:1024]
    q_a = shared_1k + all_ids[2000:2064]
    q_b = shared_1k + all_ids[2200:2264]
    q_w = shared_1k + all_ids[2400:2464]
    engine.clear_prefix_cache()
    engine.prefill_sequence("rad-w1", q_a, use_prefix_cache=True)
    engine.prefill_sequence("rad-w2", q_w, use_prefix_cache=True)
    engine.release_sequence("rad-w1", keep_prefix_cache=False)
    engine.release_sequence("rad-w2", keep_prefix_cache=False)
    engine.clear_prefix_cache()
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    engine.prefill_sequence("rad-a", q_a, use_prefix_cache=True)
    torch.cuda.synchronize()
    cold_1k_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    engine.prefill_sequence("rad-b", q_b, use_prefix_cache=True)
    torch.cuda.synchronize()
    warm_radix_1k_ms = (time.perf_counter() - t0) * 1000.0
    radix_hits = engine.get_sequence("rad-b").last_prefix_hit_blocks  # type: ignore[union-attr]
    engine.release_sequence("rad-a", keep_prefix_cache=False)
    engine.release_sequence("rad-b", keep_prefix_cache=False)
    engine.clear_prefix_cache()

    exp_a = {
        "used_triton": engine.use_triton,
        "pcie_bw": bw,
        "hf_fp16_max_abs_logit_diff": round(hf_max_diff, 5),
        "relocated_offload_bit_diff": reloc_bit_diff,
        "relocated_bit_exact": reloc_bit_diff == 0.0,
        "cuda_graph_capture": {
            "captured_batch_sizes": captured_buckets,
            "capture_ms": engine.cuda_graph_capture_ms,
            "vs_eager_max_abs_logit_diff": round(cg_vs_eager_max_diff, 6),
        },
        "kernel_parity_4096": {
            "hf_native_sdpa_prefill_ms": round(hf_prefill_4k_ms, 2),
            "hf_native_sdpa_prefill_tps": round(4096.0 / (hf_prefill_4k_ms / 1000.0), 1),
            "kestrel_prefill_ms": round(kestrel_prefill_4k_ms, 2),
            "kestrel_prefill_tps": round(4096.0 / (kestrel_prefill_4k_ms / 1000.0), 1),
            "hf_native_decode_4k_ms": round(hf_decode_4k_ms, 2),
            "kestrel_splitk_decode_4k_ms": round(kestrel_decode_4k_ms, 2),
            "kestrel_cuda_graph_decode_4k_ms": round(kestrel_cg_decode_4k_ms, 2),
            "cuda_graph_speedup_vs_hf": round(hf_decode_4k_ms / max(kestrel_cg_decode_4k_ms, 0.1), 2),
            "cuda_graph_speedup_vs_eager": round(
                kestrel_decode_4k_ms / max(kestrel_cg_decode_4k_ms, 0.1), 2
            ),
            "decode_bytes_4k_gb": round(decode_bytes_4k / 1e9, 3),
            "hf_native_hbm_bw_gbps": round(hf_hbm_bw_gbps, 1),
            "cuda_graph_hbm_bw_gbps": round(cg_hbm_bw_gbps, 1),
        },
        "batched_decode_b8_768": {
            "batch_size": 8,
            "ctx_len": 768,
            "eager_step_ms": round(b8_eager_step_ms, 2),
            "cuda_graph_step_ms": round(b8_cg_step_ms, 2),
            "eager_tps": round(8.0 / (b8_eager_step_ms / 1000.0), 1),
            "cuda_graph_tps": round(8.0 / (b8_cg_step_ms / 1000.0), 1),
            "speedup": round(b8_eager_step_ms / max(b8_cg_step_ms, 0.1), 2),
        },
        "early_return_d2h_cancel": {
            "ctx_len": 4096,
            "d2h_was_in_flight": d2h_was_in_flight,
            "cancelled": cancel_ok,
            "orphaned_d2h_queued": orphans_queued,
            "orphaned_d2h_remaining_after_poll": orphans_remaining,
            "cancel_resume_ms": round(cancel_resume_ms, 2),
            "bit_diff": cancel_bit_diff,
            "bit_exact": cancel_bit_diff == 0.0,
        },
        "radix_prefix_cache_1024": {
            "cold_prefill_ms": round(cold_1k_ms, 2),
            "warm_radix_hit_ms": round(warm_radix_1k_ms, 2),
            "hit_blocks": radix_hits,
            "speedup": round(cold_1k_ms / max(warm_radix_1k_ms, 0.1), 2),
        },
    }
    print(
        f"[Exp A] 4K Prefill: HF Native SDPA={hf_prefill_4k_ms:.1f}ms ({exp_a['kernel_parity_4096']['hf_native_sdpa_prefill_tps']} tok/s) "
        f"vs Kestrel={kestrel_prefill_4k_ms:.1f}ms ({exp_a['kernel_parity_4096']['kestrel_prefill_tps']} tok/s)\n"
        f"[Exp A] 4K Decode (10-step mean): HF Native={hf_decode_4k_ms:.1f}ms ({hf_hbm_bw_gbps:.0f} GB/s) | "
        f"Kestrel Eager={kestrel_decode_4k_ms:.1f}ms | "
        f"Kestrel CUDA Graph={kestrel_cg_decode_4k_ms:.1f}ms ({cg_hbm_bw_gbps:.0f} GB/s, "
        f"{exp_a['kernel_parity_4096']['cuda_graph_speedup_vs_hf']}x vs HF, "
        f"{exp_a['kernel_parity_4096']['cuda_graph_speedup_vs_eager']}x vs Eager, diff={cg_vs_eager_max_diff:.5f})\n"
        f"[Exp A] Batched Decode B=8 (L=768): Eager={b8_eager_step_ms:.1f}ms ({exp_a['batched_decode_b8_768']['eager_tps']} tok/s) -> "
        f"CUDA Graph={b8_cg_step_ms:.1f}ms ({exp_a['batched_decode_b8_768']['cuda_graph_tps']} tok/s, {exp_a['batched_decode_b8_768']['speedup']}x)\n"
        f"[Exp A] Early-Return D2H Cancel (4K/112MB): in_flight={d2h_was_in_flight}, cancelled={cancel_ok}, "
        f"resume={cancel_resume_ms:.1f}ms, bit_diff={cancel_bit_diff}, orphans_left={orphans_remaining} | "
        f"Radix 1K hit: {cold_1k_ms:.1f}ms -> {warm_radix_1k_ms:.1f}ms ({exp_a['radix_prefix_cache_1024']['speedup']}x)"
    )

    # ------------------------------------------------------------------
    # Experiment B1: Tool-Return Resume TTFT Directly Against Native HF SDPA Evict Baseline
    # ------------------------------------------------------------------
    kv_bench_rows: list[dict[str, Any]] = []
    tool_rtt_s = 0.25
    for ctx_len in [512, 1024, 2048, 4096]:
        prompt_ids = all_ids[:ctx_len]
        full_ids = prompt_ids + tool_delta_ids
        full_t = torch.tensor([full_ids], dtype=torch.long, device="cuda")

        # Warmup
        with torch.no_grad():
            _ = hf_model(input_ids=full_t, use_cache=True)
        engine.prefill_sequence("warm", prompt_ids, use_prefix_cache=False)
        engine.release_sequence("warm", keep_prefix_cache=False)
        torch.cuda.synchronize()

        # 1) NATIVE HuggingFace SDPA Evict + Full Recompute baseline (zero self-handicap!)
        with torch.no_grad():
            t0 = time.perf_counter()
            _ = hf_model(input_ids=full_t, use_cache=True)
            torch.cuda.synchronize()
            hf_sdpa_evict_ms = (time.perf_counter() - t0) * 1000.0

        # 2) Kestrel Evict + Full Recompute (matches HF SDPA!)
        t0 = time.perf_counter()
        engine.prefill_sequence("evict-rec", full_ids, use_prefix_cache=False)
        torch.cuda.synchronize()
        kestrel_evict_ms = (time.perf_counter() - t0) * 1000.0
        engine.release_sequence("evict-rec", keep_prefix_cache=False)

        # 3) Prefill -> Async D2H offload -> Free HBM physical slots
        t_pre0 = time.perf_counter()
        engine.prefill_sequence("kestrel-seq", prompt_ids, use_prefix_cache=False)
        torch.cuda.synchronize()
        initial_prefill_ms = (time.perf_counter() - t_pre0) * 1000.0

        t_d2h0 = time.perf_counter()
        engine.offload_sequence_async("kestrel-seq", keep_shared_prefix=False)
        freed_blks = engine.finish_offload_and_free_hbm("kestrel-seq", synchronize=True)
        torch.cuda.synchronize()
        d2h_ms = (time.perf_counter() - t_d2h0) * 1000.0

        # 4) Reactive H2D Reload + Split-KV delta prefill
        t_rel0 = time.perf_counter()
        engine.prefetch_sequence_async("kestrel-seq")
        engine.wait_prefetch_on_compute_stream("kestrel-seq")
        _ = engine.append_and_prefill("kestrel-seq", tool_delta_ids)
        torch.cuda.synchronize()
        reactive_reload_ms = (time.perf_counter() - t_rel0) * 1000.0
        engine.release_sequence("kestrel-seq", keep_prefix_cache=False)

        # 5) Kestrel Predictive H2D Prefetch overlapped BEFORE tool finishes
        engine.prefill_sequence("kestrel-pf", prompt_ids, use_prefix_cache=False)
        engine.offload_sequence_async("kestrel-pf", keep_shared_prefix=False)
        engine.finish_offload_and_free_hbm("kestrel-pf", synchronize=True)

        tool_start = time.perf_counter()
        lead_s = max(0.015, (d2h_ms * 1.5) / 1000.0)
        time.sleep(max(0.0, tool_rtt_s - lead_s))
        engine.prefetch_sequence_async("kestrel-pf")
        rem = tool_rtt_s - (time.perf_counter() - tool_start)
        if rem > 0:
            time.sleep(rem)

        t_pf0 = time.perf_counter()
        engine.wait_prefetch_on_compute_stream("kestrel-pf")
        _ = engine.append_and_prefill("kestrel-pf", tool_delta_ids)
        torch.cuda.synchronize()
        kestrel_prefetch_ms = (time.perf_counter() - t_pf0) * 1000.0
        engine.release_sequence("kestrel-pf", keep_prefix_cache=False)

        row = {
            "ctx_len": ctx_len,
            "blocks_freed": freed_blks,
            "hbm_pool_freed_mb": round(freed_blks * engine.offloader.bytes_per_block / 1024**2, 2),
            "initial_prefill_ms": round(initial_prefill_ms, 2),
            "d2h_offload_ms": round(d2h_ms, 2),
            "hf_sdpa_evict_ttft_ms": round(hf_sdpa_evict_ms, 2),
            "kestrel_evict_ttft_ms": round(kestrel_evict_ms, 2),
            "reactive_reload_ttft_ms": round(reactive_reload_ms, 2),
            "kestrel_prefetch_ttft_ms": round(kestrel_prefetch_ms, 2),
            "speedup_prefetch_vs_hf_sdpa": round(hf_sdpa_evict_ms / max(kestrel_prefetch_ms, 0.1), 2),
            "speedup_prefetch_vs_reactive": round(reactive_reload_ms / max(kestrel_prefetch_ms, 0.1), 2),
        }
        kv_bench_rows.append(row)
        print(
            f"[Exp B1] L={ctx_len:4d} | HF-SDPA-Evict={row['hf_sdpa_evict_ttft_ms']:6.1f}ms | "
            f"Kestrel-Evict={row['kestrel_evict_ttft_ms']:6.1f}ms | "
            f"Reactive={row['reactive_reload_ttft_ms']:5.1f}ms | "
            f"KestrelPrefetch={row['kestrel_prefetch_ttft_ms']:5.1f}ms "
            f"({row['speedup_prefetch_vs_hf_sdpa']}x vs HF SDPA, {row['speedup_prefetch_vs_reactive']}x vs Reactive)"
        )

    # Calibrate hardware profile directly from measured T4 numbers for Exp B2 lease cost model
    longest = kv_bench_rows[-1]
    measured_prefill_tps = (longest["ctx_len"] / max(longest["initial_prefill_ms"], 1.0)) * 1000.0
    kv_bytes_per_tok = engine.num_layers * 2 * engine.num_kv_heads * engine.head_dim * 2
    cal_profile = HardwareProfile(
        name=f"gpu-calibrated-{resolved_model.split('/')[-1].lower()}",
        model_name=resolved_model,
        hbm_kv_gb=round(vram_gb * 0.45, 2),
        host_pinned_kv_gb=10.0,
        pcie_bw_gbps=round(min(bw["d2h_gbps"], bw["h2d_gbps"]), 2),
        prefill_tok_per_s=round(measured_prefill_tps, 1),
        kv_bytes_per_token=kv_bytes_per_tok,
    )

    # ------------------------------------------------------------------
    # Experiment B2: True Async Dynamic 12-Session Concurrency with Log-Normal Tool RTT Jitter
    # ------------------------------------------------------------------
    TARGET_CONCURRENCY = 12
    SHARED_LEN = 1024  # 64 blocks
    PRIV_LEN = 960  # 60 blocks -> 124 blocks initially, grows to <=128 blocks across 2 turns (4x128=512!)
    shared_prefix = all_ids[:SHARED_LEN]
    private_suffixes = [
        all_ids[1200 + i * 96 : 1200 + i * 96 + PRIV_LEN] for i in range(TARGET_CONCURRENCY)
    ]

    # Deterministic stochastic log-normal tool RTTs (2 turns per session: 1 fast + 1 jittered slow)
    rng = random.Random(2026)
    tool_rtts_per_session: list[list[tuple[str, float]]] = []
    for i in range(TARGET_CONCURRENCY):
        fast_rtt = max(0.015, rng.gauss(0.035, 0.008))
        slow_rtt = min(1.2, max(0.12, math.exp(math.log(0.45) + rng.gauss(0.0, 0.45))))
        # Alternate fast/slow order across sessions for realistic mixed concurrency
        pair = [("fast_math", fast_rtt), ("slow_sandbox", slow_rtt)]
        if i % 2 == 1:
            pair.reverse()
        tool_rtts_per_session.append(pair)

    # 1) PIN_ALL capacity ceiling (no prefix cache, holds all 128 blocks/session across tool pauses)
    engine.clear_prefix_cache()
    engine.enable_prefix_cache = False
    pin_admitted = 0
    try:
        for i in range(TARGET_CONCURRENCY):
            engine.prefill_sequence(f"pin-{i}", shared_prefix + private_suffixes[i], use_prefix_cache=False)
            pin_admitted += 1
    except KestrelOOMError:
        pass
    for i in range(pin_admitted):
        engine.release_sequence(f"pin-{i}", keep_prefix_cache=False)
    engine.verify_slot_invariants()

    # 2-4) Real asyncio concurrent dynamic serving runs for EVICT, LRU_OFFLOAD, and KESTREL
    evict_conc = _run_coro_sync(
        _run_async_concurrency_policy(
            engine=engine,
            adapter=adapter,
            shared_prefix=shared_prefix,
            private_suffixes=private_suffixes,
            tool_delta_ids=tool_delta_ids,
            tool_rtts_per_session=tool_rtts_per_session,
            policy_mode=LeasePolicyMode.EVICT,
            hardware_profile=cal_profile,
        )
    )
    lru_conc = _run_coro_sync(
        _run_async_concurrency_policy(
            engine=engine,
            adapter=adapter,
            shared_prefix=shared_prefix,
            private_suffixes=private_suffixes,
            tool_delta_ids=tool_delta_ids,
            tool_rtts_per_session=tool_rtts_per_session,
            policy_mode=LeasePolicyMode.LRU_OFFLOAD,
            hardware_profile=cal_profile,
        )
    )
    kestrel_conc = _run_coro_sync(
        _run_async_concurrency_policy(
            engine=engine,
            adapter=adapter,
            shared_prefix=shared_prefix,
            private_suffixes=private_suffixes,
            tool_delta_ids=tool_delta_ids,
            tool_rtts_per_session=tool_rtts_per_session,
            policy_mode=LeasePolicyMode.KESTREL,
            hardware_profile=cal_profile,
        )
    )
    engine.enable_prefix_cache = True

    exp_b2 = {
        "target_concurrency": TARGET_CONCURRENCY,
        "ctx_len": SHARED_LEN + PRIV_LEN,
        "shared_prefix_len": SHARED_LEN,
        "hbm_blocks_budget": HBM_BLOCKS,
        "hbm_budget_mb": round(engine.offloader.hbm_pool_bytes / 1024**2, 1),
        "budget_note": "Constrained 224 MB KV pool simulating 7B/14B per-GPU KV headroom on 16 GB VRAM",
        "pin_all_max_concurrent_before_oom": pin_admitted,
        "evict": evict_conc,
        "lru_offload": lru_conc,
        "kestrel": kestrel_conc,
        "kestrel_speedup_vs_evict_p95": round(
            evict_conc["resume_ttft_p95_ms"] / max(kestrel_conc["resume_ttft_p95_ms"], 0.1), 2
        ),
        "kestrel_speedup_vs_lru_p95": round(
            lru_conc["resume_ttft_p95_ms"] / max(kestrel_conc["resume_ttft_p95_ms"], 0.1), 2
        ),
    }
    print(
        f"[Exp B2 Async] 12x 2K Concurrent Agents (224MB KV budget): PIN_ALL OOMs @{pin_admitted}/12 | "
        f"EVICT P95={evict_conc['resume_ttft_p95_ms']}ms | "
        f"LRU P95={lru_conc['resume_ttft_p95_ms']}ms | "
        f"Kestrel P95={kestrel_conc['resume_ttft_p95_ms']}ms "
        f"({exp_b2['kestrel_speedup_vs_evict_p95']}x vs Evict, {exp_b2['kestrel_speedup_vs_lru_p95']}x vs LRU) | "
        f"max_decode_batch={kestrel_conc['max_decode_batch_size']} | "
        f"leases={kestrel_conc['lease_decisions']} | early_cancels={kestrel_conc['early_offload_cancels']}"
    )

    # ------------------------------------------------------------------
    # Experiment C: Sustained Multi-Round `torch.profiler` 3-Stream Capture
    # (4x Async D2H + 4x Async H2D interleaved across Compute Prefill + decode_batch(B=3))
    # Peak HBM blocks = 3*32 (act) + 4*32 (off) + 4*32 (pf) + 64 (burst) = 416 < 512 (guaranteed 0 OOM!)
    # ------------------------------------------------------------------
    engine.clear_prefix_cache()
    engine.enable_prefix_cache = False
    for i in range(3):
        engine.prefill_sequence(f"act-{i}", all_ids[i * 128 : i * 128 + 512], use_prefix_cache=False)
    for i in range(4):
        engine.prefill_sequence(f"off-{i}", all_ids[500 + i * 160 : 500 + i * 160 + 512], use_prefix_cache=False)
        engine.prefill_sequence(f"pf-{i}", all_ids[1500 + i * 160 : 1500 + i * 160 + 512], use_prefix_cache=False)
        engine.offload_sequence_async(f"pf-{i}", keep_shared_prefix=False)
        engine.finish_offload_and_free_hbm(f"pf-{i}", synchronize=True)
    _ = engine.decode_batch(["act-0", "act-1", "act-2"], [tool_delta_ids[0]] * 3)
    torch.cuda.synchronize()

    trace_path = out_dir / "kestrel_cuda_dual_stream_trace.json"
    timeline_png = out_dir / "cuda_dual_stream_timeline.png"
    d2h_tids: list[int] = []
    h2d_tids: list[int] = []
    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ],
        record_shapes=False,
    ) as prof:
        for round_idx in range(4):
            # Queue heavy compute on Compute Stream (1024-tok prefill + 3-way batched decode)
            _ = engine.prefill_sequence(
                f"burst-{round_idx}",
                all_ids[2200 + round_idx * 128 : 2200 + round_idx * 128 + 1024],
                use_prefix_cache=False,
            )
            # Launch BOTH async D2H and async H2D while Compute Stream is busy!
            d2h_tids.append(engine.offload_sequence_async(f"off-{round_idx}", keep_shared_prefix=False))
            h2d_tids.append(engine.prefetch_sequence_async(f"pf-{round_idx}"))
            # Interleave 3 steps of genuine multi-sequence decode_batch(B=3) on Compute Stream
            for step_i in range(3):
                _ = engine.decode_batch(
                    ["act-0", "act-1", "act-2"],
                    [tool_delta_ids[(round_idx + step_i) % len(tool_delta_ids)]] * 3,
                )
            # Release completed burst sequence without blocking DMA streams
            engine.release_sequence(f"burst-{round_idx}", keep_prefix_cache=False)
            # Non-blocking poll of any already-finished D2H transfers
            engine.poll_background_transfers()
        for tid in d2h_tids:
            engine.offloader.synchronize_batch(tid)
        for tid in h2d_tids:
            engine.offloader.synchronize_batch(tid)
        torch.cuda.synchronize()

    prof.export_chrome_trace(str(trace_path))
    for i in range(3):
        engine.release_sequence(f"act-{i}", keep_prefix_cache=False)
    for i in range(4):
        engine.release_sequence(f"off-{i}", keep_prefix_cache=False)
        engine.release_sequence(f"pf-{i}", keep_prefix_cache=False)
    engine.enable_prefix_cache = True
    engine.verify_slot_invariants()

    prof_stats = render_cuda_timeline_from_trace(
        trace_path, timeline_png, title_suffix=f" ({resolved_model.split('/')[-1]} on {gpu_name})"
    )
    print(
        f"[Exp C Sustained] 4xD2H + 4xH2D + Prefill/decode_batch(B=3): "
        f"{prof_stats['overlap_ms']}ms / {prof_stats['dma_active_ms']}ms "
        f"({prof_stats['overlap_pct']}% overlap across {prof_stats['dma_op_count']} DMA ops, "
        f"{prof_stats['gpu_event_count']} GPU events) -> {timeline_png}"
    )

    # ------------------------------------------------------------------
    # Experiment D: De-Inflated GPU-Mask Jump-Forward Wall-Clock (Matched Prompts!)
    # ------------------------------------------------------------------
    jf_cases = [
        (
            "agent_tool_call",
            (
                "<|im_start|>system\nRespond ONLY with a valid JSON tool call.<|im_end|>\n"
                "<|im_start|>user\nRun sandbox_test on tests/test_radix_pool.py with 4000ms timeout.<|im_end|>\n"
                "<|im_start|>assistant\n"
            ),
            {
                "type": "object",
                "properties": {
                    "tool": {"type": "string", "enum": ["python_math", "sql_query", "doc_search", "sandbox_test"]},
                    "arguments": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string", "maxLength": 36},
                            "timeout_ms": {"type": "integer"},
                        },
                        "required": ["query", "timeout_ms"],
                    },
                },
                "required": ["tool", "arguments"],
            },
        ),
        (
            "verifier_decision",
            (
                "<|im_start|>system\nYou are a strict test verifier. Respond ONLY with a valid JSON verdict.<|im_end|>\n"
                "<|im_start|>user\nBranch B passed all 36 pytest invariants with 0 OOM and bit-exact logits. "
                "Decide whether to accept, prune, or retry with confidence score and brief rationale.<|im_end|>\n"
                "<|im_start|>assistant\n"
            ),
            {
                "type": "object",
                "properties": {
                    "verdict": {"type": "string", "enum": ["accept", "prune", "retry"]},
                    "confidence": {"type": "number"},
                    "rationale": {"type": "string", "maxLength": 32},
                },
                "required": ["verdict", "confidence", "rationale"],
            },
        ),
    ]

    jf_gpu_rows: list[dict[str, Any]] = []
    for name, prompt_str, schema in jf_cases:
        p_ids = adapter.encode(prompt_str)
        dec = ConstrainedDecoder(schema, adapter)
        # Warmup GPU mask cache + Triton kernels
        _ = engine.generate_constrained(
            "jf-warm", p_ids, adapter, schema, max_new_tokens=64, enable_jump_forward=False, decoder=dec, use_prefix_cache=False
        )
        engine.release_sequence("jf-warm", keep_prefix_cache=False)

        cg_std_0 = engine.cuda_graph_replays
        std = engine.generate_constrained(
            "jf-std", p_ids, adapter, schema, max_new_tokens=64, enable_jump_forward=False, decoder=dec, use_prefix_cache=False
        )
        std_cg_replays = engine.cuda_graph_replays - cg_std_0
        engine.release_sequence("jf-std", keep_prefix_cache=False)

        cg_jf_0 = engine.cuda_graph_replays
        jf = engine.generate_constrained(
            "jf-opt", p_ids, adapter, schema, max_new_tokens=64, enable_jump_forward=True, decoder=dec, use_prefix_cache=False
        )
        jf_cg_replays = engine.cuda_graph_replays - cg_jf_0
        engine.release_sequence("jf-opt", keep_prefix_cache=False)

        jsonschema.validate(instance=json.loads(std.output_text), schema=schema)
        jsonschema.validate(instance=json.loads(jf.output_text), schema=schema)
        wall_speedup = std.wall_ms / max(jf.wall_ms, 0.1)
        call_red = (1.0 - jf.model_forward_calls / max(std.model_forward_calls, 1)) * 100.0
        jf_gpu_rows.append(
            {
                "schema": name,
                "std_calls": std.model_forward_calls,
                "jf_calls": jf.model_forward_calls,
                "std_cuda_graph_replays": std_cg_replays,
                "jf_cuda_graph_replays": jf_cg_replays,
                "call_reduction_pct": round(call_red, 1),
                "std_wall_ms": std.wall_ms,
                "jf_wall_ms": jf.wall_ms,
                "std_ms_per_call": round(std.wall_ms / max(std.model_forward_calls, 1), 2),
                "jf_ms_per_call": round(jf.wall_ms / max(jf.model_forward_calls, 1), 2),
                "wall_speedup": round(wall_speedup, 2),
                "output": jf.output_text,
            }
        )
        print(
            f"[Exp D GPU-Mask+CG] {name}: Std={std.model_forward_calls} calls ({std.wall_ms:.1f}ms, {jf_gpu_rows[-1]['std_ms_per_call']}ms/call, cg={std_cg_replays}) -> "
            f"JF={jf.model_forward_calls} calls ({jf.wall_ms:.1f}ms, cg={jf_cg_replays}) | Wall {wall_speedup:.2f}x | Valid JSON!"
        )

    save_hardware_profile(cal_profile, out_dir / "gpu_calibrated_profile.json")

    payload = {
        "gpu_name": gpu_name,
        "vram_gb": round(vram_gb, 2),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "model_id": resolved_model,
        "tokenizer_bench": tok_bench,
        "exp_a_paged_and_pcie": exp_a,
        "exp_b_resume_ttft": kv_bench_rows,
        "exp_b_async_concurrency": exp_b2,
        "exp_c_dual_stream_profiler": prof_stats,
        "exp_d_jump_forward": jf_gpu_rows,
    }
    (out_dir / "gpu_benchmark_results.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    plot_gpu_benchmark_summary(payload, out_dir / "gpu_benchmark_summary.png")

    del engine, hf_model
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[DONE] Saved verified GPU results, calibrated profile, trace & charts to {out_dir}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Kestrel real CUDA GPU benchmark & dual-stream profiler"
    )
    parser.add_argument("--model", default=None, help="HuggingFace Qwen2.5 model ID")
    parser.add_argument("--out-dir", default="results/gpu")
    parser.add_argument("--block-size", type=int, default=16)
    args = parser.parse_args()
    run_all_gpu_benchmarks(
        model_id=args.model, out_dir=Path(args.out_dir), block_size=args.block_size
    )


if __name__ == "__main__":
    main()
