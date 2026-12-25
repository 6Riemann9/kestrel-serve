"""Online per-tool RTT quantile & EWMA latency estimator with Bayesian cold-start shrinkage."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ToolLatencyStats:
    """Empirical latency distribution summary for a specific agent tool."""

    tool_name: str
    sample_count: int
    mean_ms: float
    std_ms: float
    p25_ms: float
    p50_ms: float
    p90_ms: float

    @property
    def tail_ratio(self) -> float:
        return self.p90_ms / max(self.p50_ms, 1.0)


class ToolLatencyEstimator:
    """Adaptive online latency model per tool with cold-start shrinkage and drift responsiveness.

    Why shrinkage?
    When an agent invokes a newly-registered tool for the first 1-4 times, raw sample
    quantiles are high-variance. We shrink toward a global prior (``prior_mean_ms``) with
    effective prior weight ``prior_strength`` so early lease decisions stay conservative
    and converge rapidly as real tool RTT samples arrive.
    """

    def __init__(
        self,
        *,
        window_size: int = 128,
        ewma_alpha: float = 0.25,
        prior_mean_ms: float = 600.0,
        prior_std_ms: float = 300.0,
        prior_strength: float = 2.0,
    ) -> None:
        self._window_size = window_size
        self._ewma_alpha = ewma_alpha
        self._prior_mean_ms = prior_mean_ms
        self._prior_std_ms = prior_std_ms
        self._prior_strength = prior_strength

        self._samples: dict[str, deque[float]] = {}
        self._ewma: dict[str, float] = {}
        self._counts: dict[str, int] = {}

    def seed_prior(self, tool_name: str, expected_rtt_ms: float, std_ms: float | None = None) -> None:
        """Optionally register a known tool latency profile (e.g., from tool metadata)."""
        s = std_ms if std_ms is not None else max(10.0, expected_rtt_ms * 0.25)
        buf = self._samples.setdefault(tool_name, deque(maxlen=self._window_size))
        if not buf:
            for factor in (-0.8, -0.25, 0.25, 0.8):
                buf.append(max(5.0, expected_rtt_ms + factor * s))
            self._ewma[tool_name] = expected_rtt_ms
            self._counts[tool_name] = 0

    def has_profile(self, tool_name: str) -> bool:
        """Return True if at least one observation or explicit prior exists for ``tool_name``."""
        buf = self._samples.get(tool_name)
        return bool(buf)

    def observe(self, tool_name: str, rtt_ms: float) -> None:
        """Record a completed tool call duration in milliseconds."""
        val = max(1.0, float(rtt_ms))
        buf = self._samples.setdefault(tool_name, deque(maxlen=self._window_size))
        buf.append(val)
        prev = self._ewma.get(tool_name)
        self._ewma[tool_name] = val if prev is None else (
            self._ewma_alpha * val + (1.0 - self._ewma_alpha) * prev
        )
        self._counts[tool_name] = self._counts.get(tool_name, 0) + 1

    def stats(self, tool_name: str) -> ToolLatencyStats:
        """Return shrunk empirical latency statistics for ``tool_name``."""
        buf = self._samples.get(tool_name)
        n_obs = self._counts.get(tool_name, 0)
        if not buf:
            return ToolLatencyStats(
                tool_name=tool_name,
                sample_count=0,
                mean_ms=self._prior_mean_ms,
                std_ms=self._prior_std_ms,
                p25_ms=max(5.0, self._prior_mean_ms * 0.65),
                p50_ms=self._prior_mean_ms,
                p90_ms=self._prior_mean_ms * 1.65,
            )

        arr = np.asarray(buf, dtype=np.float64)
        sample_mean = float(np.mean(arr))
        sample_std = float(np.std(arr)) if arr.size > 1 else self._prior_std_ms * 0.5

        # Bayesian shrinkage toward prior when n_obs is small
        weight = arr.size / (arr.size + self._prior_strength)
        shrunk_mean = weight * sample_mean + (1.0 - weight) * self._prior_mean_ms
        # Blend with EWMA for fast regime-shift detection
        ewma_val = self._ewma.get(tool_name, shrunk_mean)
        blended_mean = 0.65 * shrunk_mean + 0.35 * ewma_val

        p25, p50, p90 = np.percentile(arr, [25, 50, 90])
        return ToolLatencyStats(
            tool_name=tool_name,
            sample_count=n_obs,
            mean_ms=blended_mean,
            std_ms=max(1.0, weight * sample_std + (1.0 - weight) * self._prior_std_ms),
            p25_ms=float(p25),
            p50_ms=float(p50),
            p90_ms=float(p90),
        )

    def quantile(self, tool_name: str, q: float) -> float:
        """Estimate the ``q``-th quantile (0 < q < 1) of tool RTT in milliseconds."""
        q_clamped = min(max(q, 0.05), 0.99)
        buf = self._samples.get(tool_name)
        if not buf:
            st = self.stats(tool_name)
            return max(5.0, st.mean_ms * (0.5 + q_clamped))
        arr = np.asarray(buf, dtype=np.float64)
        return float(np.percentile(arr, q_clamped * 100.0))

    def expected_exposed_reload_ms(
        self,
        tool_name: str,
        dma_ms: float,
        prefetch_trigger_elapsed_ms: float,
    ) -> float:
        """Compute empirical E[max(0, dma_ms - max(0, T_tool - t_trigger))].

        If a tool finishes before ``t_trigger + dma_ms``, only the uncovered portion
        of the H2D reload stalls the agent turn.
        """
        if dma_ms <= 0:
            return 0.0
        buf = self._samples.get(tool_name)
        if not buf:
            st = self.stats(tool_name)
            # Conservative approximation on cold start
            overlap = max(0.0, st.p50_ms - prefetch_trigger_elapsed_ms)
            return max(0.0, dma_ms - 0.6 * overlap)
        arr = np.asarray(buf, dtype=np.float64)
        overlap = np.maximum(0.0, arr - prefetch_trigger_elapsed_ms)
        exposed = np.maximum(0.0, dma_ms - overlap)
        return float(np.mean(exposed))

    def snapshot(self) -> dict[str, dict[str, float | int]]:
        out: dict[str, dict[str, float | int]] = {}
        for name in sorted(self._samples.keys()):
            st = self.stats(name)
            out[name] = {
                "samples": st.sample_count,
                "mean_ms": round(st.mean_ms, 2),
                "std_ms": round(st.std_ms, 2),
                "p25_ms": round(st.p25_ms, 2),
                "p50_ms": round(st.p50_ms, 2),
                "p90_ms": round(st.p90_ms, 2),
            }
        return out
