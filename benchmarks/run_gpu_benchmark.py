"""Real CUDA GPU Benchmark & Dual-Stream Profiling Suite for KestrelPagedQwenEngine.

Runs 4 genuine CUDA GPU experiments on Google Colab (T4 / L4 / A100) or local NVIDIA GPUs:
  A. Triton PagedAttention numerical verification & coalesced PCIe D2H/H2D bandwidth
  B. Multi-concurrency (8-16 agent sessions, 2K-4K ctx) OOM resilience & Resume TTFT
     (PIN_ALL OOM vs EVICT+Recompute vs Reactive Reload vs Kestrel Predictive Prefetch)
  C. Genuine `torch.profiler` Dual-Stream overlap capture (Compute Stream || D2H || H2D)
     exporting real Chrome/Perfetto Trace JSON + rendering `cuda_dual_stream_timeline.png`
  D. Real Qwen2.5 Jump-Forward constrained decoding wall-clock speedup + fast 152K
     `HFTokenizerAdapter` cold/warm startup measurement.

Usage:
    python -m benchmarks.run_gpu_benchmark --out-dir results/gpu
"""

from __future__ import annotations

import argparse
import gc
import gzip
import json
import tempfile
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

from kestrel.config import HardwareProfile
from kestrel.decoding.constrained_decoder import ConstrainedDecoder
from kestrel.decoding.tokenizer import HFTokenizerAdapter
from kestrel.engine.hardware_profile import save_hardware_profile
from kestrel.engine.paged_qwen import KestrelOOMError, KestrelPagedQwenEngine


def render_cuda_timeline_from_trace(trace_path: Path, out_png: Path, title_suffix: str = "") -> dict[str, Any]:
    """Parse genuine `torch.profiler` Chrome Trace JSON(.gz) and render a 2-panel GPU multi-stream timeline."""
    if trace_path.suffix == ".gz":
        with gzip.open(trace_path, "rt", encoding="utf-8") as fh:
            raw = json.load(fh)
    else:
        raw = json.loads(trace_path.read_text(encoding="utf-8"))
    events = raw.get("traceEvents", [])

    # Collect genuine GPU execution events (kernels & async memcpy) with positive duration
    gpu_events: list[dict[str, Any]] = []
    for ev in events:
        if ev.get("ph") != "X":
            continue
        cat = str(ev.get("cat", "")).lower()
        if cat not in ("kernel", "gpu_memcpy", "gpu_memset", "cuda_runtime"):
            continue
        if cat == "cuda_runtime":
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

    # Classify CUDA streams by dominant activity (Compute kernels vs D2H vs H2D)
    by_stream: dict[str, list[dict[str, Any]]] = {}
    for e in gpu_events:
        by_stream.setdefault(e["stream"], []).append(e)

    stream_roles: dict[str, tuple[str, str]] = {}
    for sid, evs in by_stream.items():
        d2h_dur = sum(e["dur_ms"] for e in evs if "dtoh" in e["name"].lower() or "d2h" in e["name"].lower())
        h2d_dur = sum(e["dur_ms"] for e in evs if "htod" in e["name"].lower() or "h2d" in e["name"].lower())
        kern_dur = sum(e["dur_ms"] for e in evs if e["cat"] == "kernel")
        if d2h_dur > max(h2d_dur, kern_dur):
            stream_roles[sid] = (f"CUDA Stream {sid} — Async D2H Offload", "#f59e0b")
        elif h2d_dur > max(d2h_dur, kern_dur):
            stream_roles[sid] = (f"CUDA Stream {sid} — Async H2D Prefetch", "#38bdf8")
        else:
            stream_roles[sid] = (f"CUDA Stream {sid} — Compute (Qwen2.5 / PagedAttn)", "#10b981")

    # Measure true wall-clock overlap between compute intervals and DMA (D2H + H2D) intervals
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
    dma_iv = _merge_intervals(
        [
            (e["rel_start_ms"], e["rel_end_ms"])
            for e in gpu_events
            if e["cat"] == "gpu_memcpy" and (not async_dma_streams or e["stream"] in async_dma_streams)
        ]
    )
    total_dma_ms = sum(e - s for s, e in dma_iv)
    total_compute_ms = sum(e - s for s, e in compute_iv)

    overlap_ms = 0.0
    for cs, ce in compute_iv:
        for ds, de in dma_iv:
            ov = min(ce, de) - max(cs, ds)
            if ov > 0:
                overlap_ms += ov
    overlap_pct = (overlap_ms / max(min(total_dma_ms, total_compute_ms), 1e-6)) * 100.0 if dma_iv else 0.0

    # Render publication-quality dark-theme timeline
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
    zoom_span = (
        (max(0.0, dma_iv[0][0] - 7.0), min(total_span_ms, dma_iv[-1][1] + 7.0))
        if dma_iv
        else None
    )
    has_zoom = bool(zoom_span) and (total_span_ms > (zoom_span[1] - zoom_span[0]) * 2.5)
    if has_zoom and zoom_span is not None:
        fig, (ax_top, ax_zoom) = plt.subplots(
            2, 1, figsize=(13.8, max(6.0, 1.15 * len(ordered_streams) * 2 + 1.5)), dpi=180
        )
        axes_to_draw = [(ax_top, None), (ax_zoom, zoom_span)]
    else:
        fig, ax_top = plt.subplots(figsize=(13.5, max(3.6, 1.35 * len(ordered_streams) + 1.2)), dpi=180)
        axes_to_draw = [(ax_top, None)]

    from matplotlib.patches import Patch

    legend_handles = [
        Patch(facecolor="#10b981", label="Qwen2.5 GEMM / Norm / MLP Kernels"),
        Patch(facecolor="#a855f7", label="Triton PagedAttention Kernels"),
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
                    width=max(ev["dur_ms"], 0.015 if xlim is not None else 0.04),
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
            ax.set_xlabel("GPU Wall-Clock Time (ms) — Zoomed 3-Stream Concurrent Overlap Window (torch.profiler CUDA Trace)")
            ax.set_title(
                f"Zoomed View ({xlim[0]:.1f}–{xlim[1]:.1f} ms): Compute Stream Kernels Running in Parallel with Full-Duplex PCIe D2H & H2D DMA",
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
            ax.set_xlabel("GPU Wall-Clock Time (ms) — Full 28-Layer Prefill + Decode Trace" if has_zoom else "GPU Wall-Clock Time (ms) — Captured Directly via torch.profiler (CUDA Activities)")
            ax.set_title(
                f"Real CUDA 3-Stream Overlap Timeline{title_suffix}\n"
                f"Compute Active: {total_compute_ms:.2f} ms | Async DMA (D2H+H2D): {total_dma_ms:.2f} ms | "
                f"True Compute||DMA Overlap: {overlap_ms:.2f} ms ({min(100.0, overlap_pct):.1f}%)",
                fontsize=11.5,
                fontweight="bold",
                pad=8,
            )
            if has_zoom and zoom_span is not None:
                z0, z1 = zoom_span
                ax.axvspan(z0, z1, color="#fde047", alpha=0.14)
                ax.axvline(z0, color="#fde047", linestyle=":", linewidth=1.2, alpha=0.85)
                ax.axvline(z1, color="#fde047", linestyle=":", linewidth=1.2, alpha=0.85)
                ax.text(
                    z1 + 6.0,
                    1.0,
                    f"← Zoomed 3-Stream Window\n   ({z0:.1f}–{z1:.1f} ms)",
                    color="#fde047",
                    fontsize=8.6,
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
        "streams": [stream_roles[s][0] for s in ordered_streams],
        "compute_active_ms": round(total_compute_ms, 3),
        "dma_active_ms": round(total_dma_ms, 3),
        "overlap_ms": round(overlap_ms, 3),
        "overlap_pct": round(min(100.0, overlap_pct), 2),
    }


def plot_gpu_benchmark_summary(results: dict[str, Any], out_png: Path) -> None:
    """Render 3-panel real GPU benchmark chart: Resume TTFT, Concurrency Anti-OOM, Jump-Forward Wall Time."""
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
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.7), dpi=180)
    gpu_short = results["gpu_name"]
    model_short = results["model_id"].split("/")[-1]

    # Panel A: Resume TTFT vs Context Length
    ax = axes[0]
    kv_rows = results["exp_b_resume_ttft"]
    ctxs = [r["ctx_len"] for r in kv_rows]
    x = np.arange(len(ctxs))
    w = 0.26
    ax.bar(x - w, [r["evict_recompute_ttft_ms"] for r in kv_rows], w, color="#f43f5e", label="Evict + Full Recompute")
    ax.bar(x, [r["reactive_reload_ttft_ms"] for r in kv_rows], w, color="#a855f7", label="Reactive H2D Reload")
    ax.bar(x + w, [r["kestrel_prefetch_ttft_ms"] for r in kv_rows], w, color="#10b981", label="Kestrel Predictive Prefetch")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{c} tok" for c in ctxs], fontsize=9)
    ax.set_ylabel("Real GPU Resume TTFT (ms)")
    ax.set_title(f"A. Tool-Return Resume TTFT\n({model_short} on {gpu_short})")
    ax.grid(axis="y", alpha=0.6)
    ax.legend(fontsize=8, facecolor="#0d1117", edgecolor="#30363d")

    # Panel B: Concurrent Multi-Session Anti-OOM Comparison
    ax = axes[1]
    conc = results["exp_b_concurrent_oom"]
    policies = ["PIN_ALL\n(OOM Cap)", "EVICT\n(Recompute)", "Kestrel Paged\nOffload+Prefetch"]
    completed = [
        conc["pin_all_max_concurrent_before_oom"],
        conc["target_concurrency"],
        conc["kestrel_completed_sessions"],
    ]
    mean_resumes = [
        0.0,
        conc["evict_mean_resume_ttft_ms"],
        conc["kestrel_mean_resume_ttft_ms"],
    ]
    bars = ax.bar(range(3), completed, color=["#f43f5e", "#f59e0b", "#10b981"], width=0.55)
    ax.set_xticks(range(3))
    ax.set_xticklabels(policies, fontsize=9)
    ax.set_ylabel(f"Completed Concurrent {conc['ctx_len']}-tok Sessions")
    ax.set_ylim(0, conc["target_concurrency"] * 1.28)
    ax.set_title(
        f"B. {conc['target_concurrency']}-Session Concurrency ({conc['hbm_blocks']} HBM Blk Pool)\n"
        f"PIN_ALL OOMs at {conc['pin_all_max_concurrent_before_oom']} vs Kestrel 0 OOM"
    )
    ax.grid(axis="y", alpha=0.6)
    tags = [
        f"OOM @{completed[0]}/{conc['target_concurrency']}",
        f"{completed[1]}/{conc['target_concurrency']}\n({mean_resumes[1]:.0f}ms TTFT)",
        f"{completed[2]}/{conc['target_concurrency']}\n({mean_resumes[2]:.1f}ms TTFT)",
    ]
    for bar, tag in zip(bars, tags):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + conc["target_concurrency"] * 0.03,
            tag,
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )

    # Panel C: Real GPU Wall-Clock Jump-Forward Constrained Decoding
    ax = axes[2]
    jf_rows = results["exp_d_jump_forward"]
    s_names = [r["schema"] for r in jf_rows]
    x2 = np.arange(len(s_names))
    ax.bar(x2 - 0.18, [r["std_wall_ms"] for r in jf_rows], 0.34, color="#64748b", label="Standard FSM Masking")
    b2 = ax.bar(x2 + 0.18, [r["jf_wall_ms"] for r in jf_rows], 0.34, color="#10b981", label="Kestrel Jump-Forward")
    ax.set_xticks(x2)
    ax.set_xticklabels(s_names, fontsize=9)
    ax.set_ylabel("Real GPU Wall-Clock Time (ms)")
    ax.set_title(f"C. Real {model_short} Jump-Forward\n(100% JSON Schema Valid)")
    ax.grid(axis="y", alpha=0.6)
    ax.legend(fontsize=8, facecolor="#0d1117", edgecolor="#30363d")
    for r, bar in zip(jf_rows, b2):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(x["std_wall_ms"] for x in jf_rows) * 0.02,
            f"{r['wall_speedup']:.2f}×",
            ha="center",
            va="bottom",
            fontsize=9,
            color="#34d399",
            fontweight="bold",
        )

    fig.suptitle(
        f"Kestrel True PagedAttention GPU Benchmarks — {model_short} on {gpu_short}",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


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

    # Load real HuggingFace Qwen2.5 weights once (zero-copy bound into KestrelPagedQwenEngine)
    hf_tok = AutoTokenizer.from_pretrained(resolved_model)
    try:
        hf_model = AutoModelForCausalLM.from_pretrained(resolved_model, dtype=torch.float16)
    except TypeError:
        hf_model = AutoModelForCausalLM.from_pretrained(resolved_model, torch_dtype=torch.float16)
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
        f"[Tokenizer] 152K vocab cold build: {tok_bench['cold_build_ms']:.1f} ms | "
        f"warm cache load: {tok_bench['warm_cache_load_ms']:.1f} ms"
    )

    # Create authoritative PagedAttention engine (512 HBM blocks = 8192 tok pool, 3072 Host blocks = 49152 tok pool)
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
    )
    print(
        f"[Engine] Triton PagedAttention={engine.use_triton} | "
        f"HBM KV Pool={engine.offloader.hbm_pool_bytes / 1024**2:.1f} MB ({HBM_BLOCKS} blk) | "
        f"Pinned Host Pool={engine.offloader.host_pool_bytes / 1024**2:.1f} MB ({HOST_BLOCKS} blk)"
    )

    # ------------------------------------------------------------------
    # Experiment A: Coalesced PCIe Bandwidth + Triton Numerical Equivalence
    # ------------------------------------------------------------------
    bw = engine.offloader.benchmark_pcie_bandwidth_gbps(num_blocks=64, iters=15)
    print(
        f"[Exp A] Coalesced PCIe DMA: D2H={bw['d2h_gbps']:.2f} GB/s | H2D={bw['h2d_gbps']:.2f} GB/s | "
        f"Block={engine.offloader.bytes_per_block / 1024:.1f} KiB"
    )

    base_doc = (
        "System: You are an AI systems engineer auditing paged KV cache residency "
        "policies across multi-turn agent tool loops and parallel DAG join barriers. "
    ) * 260
    all_ids = adapter.encode(base_doc)
    tool_delta_ids = adapter.encode(
        "\n[Tool:pytest_sandbox] 28 passed, 0 failed in 0.84s\nassistant: "
    )

    # Verify numerical alignment against native HF Qwen2ForCausalLM on a 512-tok prompt + delta
    check_ids = all_ids[:512]
    with torch.no_grad():
        hf_ref = hf_model(
            input_ids=torch.tensor([check_ids + tool_delta_ids], dtype=torch.long, device="cuda"),
            use_cache=False,
        ).logits[0, -1]
        engine.prefill_sequence("num-check", check_ids)
        paged_direct = engine.append_and_prefill("num-check", tool_delta_ids)[0].clone()
        engine.release_sequence("num-check")

        engine.prefill_sequence("reloc-check", check_ids)
        engine.offload_sequence_async("reloc-check")
        engine.finish_offload_and_free_hbm("reloc-check", synchronize=True)
        # Relocate into different HBM slots after occupying old ones
        engine.prefill_sequence("occupy", all_ids[:512])
        engine.prefetch_sequence_async("reloc-check")
        engine.wait_prefetch_on_compute_stream("reloc-check")
        paged_reloc = engine.append_and_prefill("reloc-check", tool_delta_ids)[0].clone()
        engine.release_sequence("occupy")
        engine.release_sequence("reloc-check")

    hf_max_diff = float((hf_ref.float() - paged_direct.float()).abs().max().item())
    reloc_bit_diff = float((paged_direct - paged_reloc).abs().max().item())
    exp_a = {
        "used_triton": engine.use_triton,
        "pcie_bw": bw,
        "hf_fp16_max_abs_logit_diff": round(hf_max_diff, 5),
        "relocated_offload_bit_diff": reloc_bit_diff,
        "relocated_bit_exact": reloc_bit_diff == 0.0,
    }
    print(
        f"[Exp A] HF Qwen2 FP16 logit diff={hf_max_diff:.5f} | "
        f"Offload->Relocate->Prefetch bit_diff={reloc_bit_diff:.1e}"
    )

    # ------------------------------------------------------------------
    # Experiment B1: Single-Request Resume TTFT Across Context Lengths (512..4096)
    # ------------------------------------------------------------------
    kv_bench_rows: list[dict[str, Any]] = []
    tool_rtt_s = 0.25  # 250ms real tool pause window
    for ctx_len in [512, 1024, 2048, 4096]:
        prompt_ids = all_ids[:ctx_len]
        full_ids = prompt_ids + tool_delta_ids

        # Warmup once
        engine.prefill_sequence("warm", prompt_ids)
        engine.release_sequence("warm")
        torch.cuda.synchronize()

        # 1) Initial prefill + EVICT full recompute TTFT
        t0 = time.perf_counter()
        engine.prefill_sequence("evict-rec", full_ids)
        torch.cuda.synchronize()
        evict_recompute_ms = (time.perf_counter() - t0) * 1000.0
        engine.release_sequence("evict-rec")

        # 2) Prefill -> Async D2H offload -> Free HBM physical slots
        t_pre0 = time.perf_counter()
        engine.prefill_sequence("kestrel-seq", prompt_ids)
        torch.cuda.synchronize()
        initial_prefill_ms = (time.perf_counter() - t_pre0) * 1000.0
        blocks_held = len(engine.get_sequence("kestrel-seq").hbm_block_table)  # type: ignore[union-attr]

        t_d2h0 = time.perf_counter()
        engine.offload_sequence_async("kestrel-seq")
        freed_blks = engine.finish_offload_and_free_hbm("kestrel-seq", synchronize=True)
        torch.cuda.synchronize()
        d2h_ms = (time.perf_counter() - t_d2h0) * 1000.0

        # 3) Reactive H2D Reload + delta prefill TTFT
        t_rel0 = time.perf_counter()
        engine.prefetch_sequence_async("kestrel-seq")
        engine.wait_prefetch_on_compute_stream("kestrel-seq")
        _ = engine.append_and_prefill("kestrel-seq", tool_delta_ids)
        torch.cuda.synchronize()
        reactive_reload_ms = (time.perf_counter() - t_rel0) * 1000.0
        engine.release_sequence("kestrel-seq")

        # 4) Kestrel Predictive H2D Prefetch overlapped BEFORE tool finishes!
        engine.prefill_sequence("kestrel-pf", prompt_ids)
        engine.offload_sequence_async("kestrel-pf")
        engine.finish_offload_and_free_hbm("kestrel-pf", synchronize=True)

        tool_start = time.perf_counter()
        lead_s = max(0.015, (d2h_ms * 1.5) / 1000.0)
        time.sleep(max(0.0, tool_rtt_s - lead_s))
        engine.prefetch_sequence_async("kestrel-pf")
        rem = tool_rtt_s - (time.perf_counter() - tool_start)
        if rem > 0:
            time.sleep(rem)

        # Tool returns NOW -> measure exposed GPU resume TTFT!
        t_pf0 = time.perf_counter()
        engine.wait_prefetch_on_compute_stream("kestrel-pf")
        _ = engine.append_and_prefill("kestrel-pf", tool_delta_ids)
        torch.cuda.synchronize()
        kestrel_prefetch_ms = (time.perf_counter() - t_pf0) * 1000.0
        engine.release_sequence("kestrel-pf")

        row = {
            "ctx_len": ctx_len,
            "blocks_freed": freed_blks,
            "hbm_pool_freed_mb": round(freed_blks * engine.offloader.bytes_per_block / 1024**2, 2),
            "initial_prefill_ms": round(initial_prefill_ms, 2),
            "d2h_offload_ms": round(d2h_ms, 2),
            "evict_recompute_ttft_ms": round(evict_recompute_ms, 2),
            "reactive_reload_ttft_ms": round(reactive_reload_ms, 2),
            "kestrel_prefetch_ttft_ms": round(kestrel_prefetch_ms, 2),
            "speedup_prefetch_vs_recompute": round(evict_recompute_ms / max(kestrel_prefetch_ms, 0.1), 2),
            "speedup_prefetch_vs_reactive": round(reactive_reload_ms / max(kestrel_prefetch_ms, 0.1), 2),
        }
        assert blocks_held == freed_blks
        kv_bench_rows.append(row)
        print(
            f"[Exp B1] L={ctx_len:4d} | Evict={row['evict_recompute_ttft_ms']:6.1f}ms | "
            f"Reactive={row['reactive_reload_ttft_ms']:5.1f}ms | "
            f"KestrelPrefetch={row['kestrel_prefetch_ttft_ms']:5.1f}ms "
            f"({row['speedup_prefetch_vs_recompute']}x vs Evict, {row['speedup_prefetch_vs_reactive']}x vs Reactive) | "
            f"Freed={row['hbm_pool_freed_mb']:.1f}MB ({freed_blks} blk)"
        )

    # ------------------------------------------------------------------
    # Experiment B2: 12-Session Concurrent 2048-tok Agent Anti-OOM & Resume TTFT
    # ------------------------------------------------------------------
    TARGET_CONCURRENCY = 12
    CONC_CTX_LEN = 2048  # 128 blocks/session -> 512 HBM blocks fits only 4 pinned sessions!
    conc_prompts = [all_ids[i * 16 : i * 16 + CONC_CTX_LEN] for i in range(TARGET_CONCURRENCY)]

    # 1) PIN_ALL: measure exact concurrency before real KestrelOOMError!
    pin_admitted = 0
    try:
        for i in range(TARGET_CONCURRENCY):
            engine.prefill_sequence(f"pin-{i}", conc_prompts[i])
            pin_admitted += 1
    except KestrelOOMError:
        pass
    for i in range(pin_admitted):
        engine.release_sequence(f"pin-{i}")
    engine.verify_slot_invariants()

    # 2) EVICT: all 12 complete without OOM, but pay full 2K prefill recompute on every tool return
    evict_resume_latencies: list[float] = []
    for i in range(TARGET_CONCURRENCY):
        engine.prefill_sequence(f"ev-{i}", conc_prompts[i])
        engine.evict_sequence_hbm(f"ev-{i}")
    for i in range(TARGET_CONCURRENCY):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        engine.append_and_prefill(f"ev-{i}", tool_delta_ids)
        torch.cuda.synchronize()
        evict_resume_latencies.append((time.perf_counter() - t0) * 1000.0)
        engine.release_sequence(f"ev-{i}")
    engine.verify_slot_invariants()

    # 3) Kestrel Paged Offload + Predictive Prefetch: all 12 concurrent paused sessions fit with 0 OOM!
    for i in range(TARGET_CONCURRENCY):
        engine.prefill_sequence(f"ks-{i}", conc_prompts[i])
        engine.offload_sequence_async(f"ks-{i}")
        engine.finish_offload_and_free_hbm(f"ks-{i}", synchronize=True)
    assert engine.free_hbm_blocks == HBM_BLOCKS
    assert engine.used_host_blocks == TARGET_CONCURRENCY * (CONC_CTX_LEN // block_size)

    kestrel_resume_latencies: list[float] = []
    # Resume in staggered waves of 3 (using predictive prefetch ahead of tool return)
    for w0 in range(0, TARGET_CONCURRENCY, 3):
        wave = [f"ks-{j}" for j in range(w0, min(w0 + 3, TARGET_CONCURRENCY))]
        for sid in wave:
            engine.prefetch_sequence_async(sid)
        # Tool finishes ~30ms after predictive prefetch launch -> H2D overlaps with remaining tool wait
        time.sleep(0.04)
        for sid in wave:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            engine.wait_prefetch_on_compute_stream(sid)
            engine.append_and_prefill(sid, tool_delta_ids)
            torch.cuda.synchronize()
            kestrel_resume_latencies.append((time.perf_counter() - t0) * 1000.0)
            engine.release_sequence(sid)
    engine.verify_slot_invariants()

    exp_b2 = {
        "target_concurrency": TARGET_CONCURRENCY,
        "ctx_len": CONC_CTX_LEN,
        "hbm_blocks": HBM_BLOCKS,
        "host_blocks": HOST_BLOCKS,
        "pin_all_max_concurrent_before_oom": pin_admitted,
        "kestrel_completed_sessions": len(kestrel_resume_latencies),
        "evict_mean_resume_ttft_ms": round(float(np.mean(evict_resume_latencies)), 2),
        "kestrel_mean_resume_ttft_ms": round(float(np.mean(kestrel_resume_latencies)), 2),
        "resume_ttft_speedup": round(
            float(np.mean(evict_resume_latencies)) / max(float(np.mean(kestrel_resume_latencies)), 0.1), 2
        ),
    }
    print(
        f"[Exp B2] {TARGET_CONCURRENCY}x {CONC_CTX_LEN}-tok Concurrent Agents ({HBM_BLOCKS} HBM blk): "
        f"PIN_ALL OOMs at {pin_admitted}/{TARGET_CONCURRENCY} | "
        f"EVICT Resume TTFT={exp_b2['evict_mean_resume_ttft_ms']}ms | "
        f"Kestrel 0 OOM ({exp_b2['kestrel_completed_sessions']}/{TARGET_CONCURRENCY}), "
        f"Resume TTFT={exp_b2['kestrel_mean_resume_ttft_ms']}ms ({exp_b2['resume_ttft_speedup']}x faster!)"
    )

    # ------------------------------------------------------------------
    # Experiment C: Real `torch.profiler` 3-Stream Overlap Capture
    # (Compute Stream || d2h_stream || h2d_stream)
    # ------------------------------------------------------------------
    # Prepare 2 paused 2048-tok sequences (128 blocks = 56 MB each) + warm up Triton kernels first
    # so the profiler captures true steady-state GPU execution without cold JIT compilation noise.
    engine.prefill_sequence("prof-warm", all_ids[:1024])
    _ = engine.decode_step("prof-warm", tool_delta_ids[0])
    engine.release_sequence("prof-warm")

    engine.prefill_sequence("prof-offload", all_ids[100:2148])  # records its own last_compute_event
    engine.prefill_sequence("prof-prefetch", all_ids[200:2248])
    engine.offload_sequence_async("prof-prefetch")
    engine.finish_offload_and_free_hbm("prof-prefetch", synchronize=True)
    torch.cuda.synchronize()

    trace_path = out_dir / "kestrel_cuda_dual_stream_trace.json"
    timeline_png = out_dir / "cuda_dual_stream_timeline.png"
    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ],
        record_shapes=False,
    ) as prof:
        # 1) Queue heavy real Qwen2.5 1024-tok prefill (~240ms of GPU Compute on Compute Stream)
        #    CPU dispatch returns asynchronously in ~2ms while GPU SMs stay 100% busy!
        _ = engine.prefill_sequence("prof-active", all_ids[300:1324])
        # 2) Immediately launch async D2H (Stream d2h) & async H2D (Stream h2d) while Compute Stream
        #    is STILL crunching through all 28 Qwen2.5 layers on the GPU! Because prof-offload waits
        #    ONLY on its own completed `last_compute_event`, all 3 CUDA streams execute in parallel!
        d2h_tid = engine.offload_sequence_async("prof-offload")
        h2d_tid = engine.prefetch_sequence_async("prof-prefetch")
        # 3) Queue a second concurrent delta prefill + decode steps on Compute Stream
        _ = engine.append_and_prefill("prof-active", tool_delta_ids)
        for step_tok in tool_delta_ids[:3]:
            _ = engine.decode_step("prof-active", step_tok)
        engine.offloader.synchronize_batch(d2h_tid)
        engine.offloader.synchronize_batch(h2d_tid)
        torch.cuda.synchronize()

    prof.export_chrome_trace(str(trace_path))
    engine.release_sequence("prof-active")
    engine.release_sequence("prof-offload")
    engine.release_sequence("prof-prefetch")
    engine.verify_slot_invariants()

    prof_stats = render_cuda_timeline_from_trace(
        trace_path, timeline_png, title_suffix=f" ({resolved_model.split('/')[-1]} on {gpu_name})"
    )
    print(
        f"[Exp C] torch.profiler Dual-Stream Overlap: {prof_stats['overlap_ms']}ms "
        f"({prof_stats['overlap_pct']}% overlap) across {prof_stats['gpu_event_count']} GPU events -> {timeline_png}"
    )

    # ------------------------------------------------------------------
    # Experiment D: Real Qwen2.5 Jump-Forward Wall-Clock Speedup (Cached Schema FSM)
    # ------------------------------------------------------------------
    tool_schemas = {
        "agent_tool_call": {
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
        "verifier_decision": {
            "type": "object",
            "properties": {
                "verdict": {"type": "string", "enum": ["accept", "prune", "retry"]},
                "confidence": {"type": "number"},
                "rationale": {"type": "string", "maxLength": 32},
            },
            "required": ["verdict", "confidence", "rationale"],
        },
    }
    jf_prompt = (
        "<|im_start|>system\nRespond ONLY with a valid JSON tool call.<|im_end|>\n"
        "<|im_start|>user\nRun sandbox_test on tests/test_radix_pool.py with 4000ms timeout.<|im_end|>\n"
        "<|im_start|>assistant\n"
    )
    jf_prompt_ids = adapter.encode(jf_prompt)

    jf_gpu_rows: list[dict[str, Any]] = []
    for name, schema in tool_schemas.items():
        # Compile & warm schema FSM mask cache once (standard serving practice)
        dec = ConstrainedDecoder(schema, adapter)
        _ = engine.generate_constrained(
            "jf-warm", jf_prompt_ids, adapter, schema, max_new_tokens=64, enable_jump_forward=False, decoder=dec
        )
        engine.release_sequence("jf-warm")

        std = engine.generate_constrained(
            "jf-std", jf_prompt_ids, adapter, schema, max_new_tokens=64, enable_jump_forward=False, decoder=dec
        )
        engine.release_sequence("jf-std")
        jf = engine.generate_constrained(
            "jf-opt", jf_prompt_ids, adapter, schema, max_new_tokens=64, enable_jump_forward=True, decoder=dec
        )
        engine.release_sequence("jf-opt")

        jsonschema.validate(instance=json.loads(std.output_text), schema=schema)
        jsonschema.validate(instance=json.loads(jf.output_text), schema=schema)
        wall_speedup = std.wall_ms / max(jf.wall_ms, 0.1)
        call_red = (1.0 - jf.model_forward_calls / max(std.model_forward_calls, 1)) * 100.0
        jf_gpu_rows.append(
            {
                "schema": name,
                "std_calls": std.model_forward_calls,
                "jf_calls": jf.model_forward_calls,
                "call_reduction_pct": round(call_red, 1),
                "std_wall_ms": std.wall_ms,
                "jf_wall_ms": jf.wall_ms,
                "wall_speedup": round(wall_speedup, 2),
                "output": jf.output_text,
            }
        )
        print(
            f"[Exp D] {name}: Std={std.model_forward_calls} calls ({std.wall_ms:.1f}ms) -> "
            f"JumpFwd={jf.model_forward_calls} calls ({jf.wall_ms:.1f}ms) | "
            f"Calls -{call_red:.1f}% | Wall {wall_speedup:.2f}x | Valid JSON!"
        )

    # Export calibrated hardware profile + JSON results + summary PNG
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
        "exp_b_concurrent_oom": exp_b2,
        "exp_c_dual_stream_profiler": prof_stats,
        "exp_d_jump_forward": jf_gpu_rows,
    }
    (out_dir / "gpu_benchmark_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    plot_gpu_benchmark_summary(payload, out_dir / "gpu_benchmark_summary.png")

    del engine, hf_model
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[DONE] Saved GPU results, calibrated profile, Chrome trace & charts to {out_dir}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Kestrel real CUDA GPU benchmark & dual-stream profiler")
    parser.add_argument("--model", default=None, help="HuggingFace Qwen2.5 model ID")
    parser.add_argument("--out-dir", default="results/gpu")
    parser.add_argument("--block-size", type=int, default=16)
    args = parser.parse_args()
    run_all_gpu_benchmarks(model_id=args.model, out_dir=Path(args.out_dir), block_size=args.block_size)


if __name__ == "__main__":
    main()
