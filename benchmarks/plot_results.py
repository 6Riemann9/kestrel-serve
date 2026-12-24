"""Generate publication-quality benchmark figures from ``ablation_results.json``."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _apply_style() -> None:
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
            "grid.linewidth": 0.7,
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
        }
    )


def plot_ablation_overview(data: dict, out_path: Path) -> None:
    """3-panel overview: P95 JCT, P95 TTFT & KV Reuse, and HBM Capacity Sweep."""
    _apply_style()
    exp1 = data["exp1_policy_sweep"]
    hbm_sizes = exp1["hbm_blocks_sweep"]
    ref_hbm = hbm_sizes[1] if len(hbm_sizes) > 1 else hbm_sizes[0]
    row_ref = exp1["by_hbm_blocks"][str(ref_hbm)]
    labels = [
        r["label"]
        .replace("LRU_OFFLOAD + FCFS", "LRU Offload\n+ FCFS")
        .replace(" + ", "\n+ ")
        .replace(" (", "\n(")
        for r in row_ref
    ]
    colors = ["#f43f5e", "#f59e0b", "#a855f7", "#38bdf8", "#10b981"]

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), dpi=180)

    # Panel A: P95 Agent JCT
    ax = axes[0]
    jcts = [r["jct_p95_ms"] for r in row_ref]
    bars = ax.bar(range(len(labels)), jcts, color=colors, width=0.62, edgecolor="#0d1117")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("P95 Agent Job Completion Time (ms)")
    ax.set_title(f"A. P95 Agent JCT (Lower is Better)\n[{ref_hbm} HBM Blocks · 2K–4K Agent Simulator]")
    ax.grid(axis="y", alpha=0.6)
    for bar, v in zip(bars, jcts):
        ax.text(bar.get_x() + bar.get_width() / 2, v + max(jcts) * 0.02, f"{v:.0f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    # Panel B: P95 TTFT vs KV Reuse
    ax = axes[1]
    ttfts = [r["ttft_p95_ms"] for r in row_ref]
    reuse = [r["kv_reuse_rate"] * 100.0 for r in row_ref]
    bars2 = ax.bar(range(len(labels)), ttfts, color=colors, width=0.58, alpha=0.9)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("P95 Turn TTFT (ms)")
    ax.set_title("B. P95 TTFT & KV Cache Reuse %\n[Tool-Return Resume Latency]")
    ax.grid(axis="y", alpha=0.6)
    for bar, v in zip(bars2, ttfts):
        ax.text(bar.get_x() + bar.get_width() / 2, v + max(ttfts) * 0.02, f"{v:.0f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax2 = ax.twinx()
    ax2.plot(range(len(labels)), reuse, color="#fde047", marker="o", linewidth=2.2, markersize=6, label="KV Reuse %")
    ax2.set_ylabel("KV Cache Reuse Rate (%)", color="#fde047")
    ax2.tick_params(axis="y", colors="#fde047")
    ax2.set_ylim(0, 108)

    # Panel C: HBM Pressure Sweep
    ax = axes[2]
    policy_names = [r["label"] for r in row_ref]
    markers = ["x", "s", "^", "D", "o"]
    for p_idx, p_name in enumerate(policy_names):
        ys = [exp1["by_hbm_blocks"][str(hb)][p_idx]["jct_p95_ms"] for hb in hbm_sizes]
        ax.plot(hbm_sizes, ys, marker=markers[p_idx], color=colors[p_idx], linewidth=2.2, markersize=6, label=p_name)
    ax.set_xlabel("GPU HBM KV Capacity (Blocks × 16 tok)")
    ax.set_ylabel("P95 Agent JCT (ms)")
    ax.set_title("C. HBM Capacity Pressure Sweep\n[PIN_ALL Cliff vs EVICT Wall vs Kestrel]")
    ax.grid(True, alpha=0.6)
    ax.legend(fontsize=7.8, loc="upper right", facecolor="#0d1117", edgecolor="#30363d")

    fig.suptitle("Kestrel Cluster Simulator — 5-Policy Ablation (2K–4K Agent Contexts, Colab T4 / Qwen2.5-7B Roofline)", fontsize=13.0, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_component_attribution(data: dict, out_path: Path) -> None:
    """2-panel figure: Incremental subsystem attribution + PyTorch Jump-Forward reduction."""
    _apply_style()
    stages = data["exp2_component_attribution"]["mixed"]
    jf_rows = data["exp4_torch_microbenchmarks"]["jump_forward_microbenchmark"]

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.6), dpi=180)

    # Panel A: Incremental P95 JCT Attribution
    ax = axes[0]
    stage_labels = [s["stage"] for s in stages]
    jcts = [s["jct_p95_ms"] for s in stages]
    y_pos = np.arange(len(stage_labels))
    bar_colors = ["#f43f5e", "#fb923c", "#facc15", "#38bdf8", "#818cf8", "#10b981"]
    bars = ax.barh(y_pos, jcts, color=bar_colors, height=0.62)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(stage_labels, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("P95 Agent JCT (ms) — Lower is Better")
    ax.set_title("A. Incremental Subsystem Attribution (Mixed Agentic Workload)")
    ax.grid(axis="x", alpha=0.6)
    base_jct = jcts[0]
    for bar, v in zip(bars, jcts):
        delta = (1.0 - v / max(base_jct, 1.0)) * 100.0
        tag = f" ({-delta:+.1f}%)" if v != base_jct else " (baseline)"
        ax.text(v + max(jcts) * 0.015, bar.get_y() + bar.get_height() / 2, f"{v:.0f} ms{tag}", va="center", fontsize=8.5, fontweight="bold")
    ax.set_xlim(0, max(jcts) * 1.28)

    # Panel B: Real PyTorch FSM Jump-Forward Forward-Pass Reduction
    ax = axes[1]
    s_names = [r["schema"] for r in jf_rows]
    std_calls = [r["std_forward_calls"] for r in jf_rows]
    jf_calls = [r["jf_forward_calls"] for r in jf_rows]
    x = np.arange(len(s_names))
    w = 0.34
    ax.bar(x - w / 2, std_calls, width=w, color="#64748b", label="Standard FSM Masking")
    b2 = ax.bar(x + w / 2, jf_calls, width=w, color="#10b981", label="Kestrel Jump-Forward FSM")
    ax.set_xticks(x)
    ax.set_xticklabels(s_names, fontsize=9.5)
    ax.set_ylabel("PyTorch Model Forward Calls")
    ax.set_ylim(0, max(std_calls) * 1.28)
    ax.set_title("B. Real PagedAttention Qwen2 Jump-Forward Forward-Call Reduction\n(100% JSON Schema Valid)")
    ax.grid(axis="y", alpha=0.6)
    ax.legend(loc="upper right", facecolor="#0d1117", edgecolor="#30363d")
    for idx, (r, bar) in enumerate(zip(jf_rows, b2)):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1.0,
            f"-{r['forward_call_reduction_pct']:.1f}%",
            ha="center",
            va="bottom",
            fontsize=9,
            color="#34d399",
            fontweight="bold",
        )

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_router_comparison(data: dict, out_path: Path) -> None:
    """2-panel figure comparing 4 multi-worker routing strategies under hotspot skew."""
    _apply_style()
    rows = data["exp3_cluster_routing"]["strategies"]
    labels = [
        r["label"]
        .replace("Consistent-Hash (Prefix)", "Consistent-Hash\n(Prefix)")
        .replace("Kestrel Prefix-Affinity", "Kestrel\nPrefix-Affinity")
        for r in rows
    ]
    colors = ["#64748b", "#f59e0b", "#a855f7", "#10b981"]

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 4.6), dpi=180)

    # Panel A: Mean & P95 Turn Latency
    ax = axes[0]
    x = np.arange(len(labels))
    w = 0.35
    means = [r["mean_turn_latency_ms"] for r in rows]
    p95s = [r["p95_turn_latency_ms"] for r in rows]
    ax.bar(x - w / 2, means, width=w, color="#38bdf8", label="Mean Turn Latency (ms)")
    ax.bar(x + w / 2, p95s, width=w, color="#f43f5e", alpha=0.85, label="P95 Turn Latency (ms)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Latency (ms) — Lower is Better")
    ax.set_ylim(0, max(p95s) * 1.16)
    ax.set_title("A. 4 Real Worker Engines Turn Latency (Skewed Prefix Traffic)")
    ax.grid(axis="y", alpha=0.6)
    ax.legend(loc="upper left", facecolor="#0d1117", edgecolor="#30363d")
    for xi, m, p in zip(x, means, p95s):
        ax.text(xi - w / 2, m + max(p95s) * 0.02, f"{m:.0f}", ha="center", fontsize=8.5, fontweight="bold")
        ax.text(xi + w / 2, p + max(p95s) * 0.02, f"{p:.0f}", ha="center", fontsize=8.5, fontweight="bold")

    # Panel B: Prefix Cache Hit Rate vs Load Imbalance
    ax = axes[1]
    hits = [r["prefix_block_hit_rate"] * 100.0 for r in rows]
    imb = [r["load_imbalance_ratio"] for r in rows]
    bars = ax.bar(x, hits, width=0.52, color=colors)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Prefix Block Hit Rate (%)")
    ax.set_ylim(0, 118)
    ax.set_title("B. Prefix Cache Hit Rate vs Worker Load Imbalance Ratio")
    ax.grid(axis="y", alpha=0.6)
    for bar, h in zip(bars, hits):
        ax.text(bar.get_x() + bar.get_width() / 2, h - 7.5, f"{h:.1f}%", ha="center", fontsize=8.8, fontweight="bold", color="#ffffff")
    ax2 = ax.twinx()
    ax2.plot(x, imb, color="#fde047", marker="D", linewidth=2.2, markersize=6.5, label="Max/Min Load Ratio")
    ax2.set_ylim(-4, max(imb) * 1.18)
    ax2.set_ylabel("Load Imbalance (Max / Min Turns)", color="#fde047")
    ax2.tick_params(axis="y", colors="#fde047")
    ax2.legend(loc="upper left", facecolor="#0d1117", edgecolor="#30363d")

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Kestrel benchmark figures")
    parser.add_argument("--input", default="results/ablation_results.json")
    parser.add_argument("--out-dir", default="docs/assets")
    args = parser.parse_args()

    data = json.loads(Path(args.input).read_text(encoding="utf-8"))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    plot_ablation_overview(data, out_dir / "ablation_overview.png")
    plot_component_attribution(data, out_dir / "component_attribution.png")
    plot_router_comparison(data, out_dir / "router_comparison.png")
    print(f"Generated 3 charts in {out_dir}")


if __name__ == "__main__":
    main()
