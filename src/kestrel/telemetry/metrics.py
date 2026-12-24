"""Metrics registry with exact percentiles and Prometheus exposition output."""

from __future__ import annotations

import threading
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class PercentileStats:
    """Exact summary statistics for a latency or numeric observation series."""

    count: int
    mean: float
    p50: float
    p90: float
    p95: float
    p99: float
    min_val: float
    max_val: float

    def to_dict(self) -> dict[str, float | int]:
        return {
            "count": self.count,
            "mean": round(self.mean, 3),
            "p50": round(self.p50, 3),
            "p90": round(self.p90, 3),
            "p95": round(self.p95, 3),
            "p99": round(self.p99, 3),
            "min": round(self.min_val, 3),
            "max": round(self.max_val, 3),
        }


def compute_percentiles(values: list[float]) -> PercentileStats:
    if not values:
        return PercentileStats(0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    arr = np.asarray(values, dtype=np.float64)
    p50, p90, p95, p99 = np.percentile(arr, [50, 90, 95, 99])
    return PercentileStats(
        count=int(arr.size),
        mean=float(np.mean(arr)),
        p50=float(p50),
        p90=float(p90),
        p95=float(p95),
        p99=float(p99),
        min_val=float(np.min(arr)),
        max_val=float(np.max(arr)),
    )


class MetricsRegistry:
    """Thread-safe counters, gauges, and latency histograms with Prometheus export."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counters: dict[str, float] = defaultdict(float)
        self._gauges: dict[str, float] = {}
        self._histograms: dict[str, list[float]] = defaultdict(list)

    def inc(self, name: str, value: float = 1.0) -> None:
        with self._lock:
            self._counters[name] += value

    def set_gauge(self, name: str, value: float) -> None:
        with self._lock:
            self._gauges[name] = value

    def observe(self, name: str, value: float) -> None:
        with self._lock:
            self._histograms[name].append(float(value))

    def counter(self, name: str) -> float:
        with self._lock:
            return float(self._counters.get(name, 0.0))

    def gauge(self, name: str) -> float:
        with self._lock:
            return float(self._gauges.get(name, 0.0))

    def histogram_stats(self, name: str) -> PercentileStats:
        with self._lock:
            vals = list(self._histograms.get(name, []))
        return compute_percentiles(vals)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            counters = dict(self._counters)
            gauges = dict(self._gauges)
            histograms = {k: compute_percentiles(v).to_dict() for k, v in self._histograms.items()}

        # Derived high-level KPIs
        hbm_hits = counters.get("kv_blocks_hit_hbm", 0.0)
        host_hits = counters.get("kv_blocks_hit_host", 0.0)
        recomputed = counters.get("kv_blocks_recomputed", 0.0)
        total_kv_lookups = hbm_hits + host_hits + recomputed
        kv_reuse_rate = (hbm_hits + host_hits) / total_kv_lookups if total_kv_lookups > 0 else 0.0
        hbm_hit_rate = hbm_hits / total_kv_lookups if total_kv_lookups > 0 else 0.0

        prefetches = counters.get("kv_prefetch_issued", 0.0)
        prefetch_hits = counters.get("kv_prefetch_useful", 0.0)
        prefetch_accuracy = prefetch_hits / prefetches if prefetches > 0 else 0.0

        return {
            "counters": counters,
            "gauges": gauges,
            "histograms": histograms,
            "derived": {
                "kv_reuse_rate": round(kv_reuse_rate, 4),
                "hbm_hit_rate": round(hbm_hit_rate, 4),
                "prefetch_accuracy": round(prefetch_accuracy, 4),
            },
        }

    def render_prometheus(self) -> str:
        """Render all metrics in standard Prometheus text exposition format 0.0.4."""
        snap = self.snapshot()
        lines: list[str] = []
        for name, val in sorted(snap["counters"].items()):
            metric = f"kestrel_{name}_total"
            lines.append(f"# TYPE {metric} counter")
            lines.append(f"{metric} {val}")
        for name, val in sorted(snap["gauges"].items()):
            metric = f"kestrel_{name}"
            lines.append(f"# TYPE {metric} gauge")
            lines.append(f"{metric} {val}")
        for name, stats in sorted(snap["histograms"].items()):
            metric = f"kestrel_{name}"
            lines.append(f"# TYPE {metric} summary")
            for q_label, key in [("0.5", "p50"), ("0.9", "p90"), ("0.95", "p95"), ("0.99", "p99")]:
                lines.append(f'{metric}{{quantile="{q_label}"}} {stats[key]}')
            lines.append(f"{metric}_count {stats['count']}")
            lines.append(f"{metric}_sum {round(stats['mean'] * stats['count'], 4)}")
        for name, val in sorted(snap["derived"].items()):
            metric = f"kestrel_{name}"
            lines.append(f"# TYPE {metric} gauge")
            lines.append(f"{metric} {val}")
        return "\n".join(lines) + "\n"

    def reset(self) -> None:
        with self._lock:
            self._counters.clear()
            self._gauges.clear()
            self._histograms.clear()
