"""Structured execution span tracer with Chrome Trace / Gantt Waterfall export."""

from __future__ import annotations

import threading
import uuid
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class SpanKind(str, Enum):
    """Lifecycle phases tracked across Agent turns, KV tiers, and DMA streams."""

    QUEUE_WAIT = "queue_wait"
    PREFILL = "prefill"
    KV_RECOMPUTE = "kv_recompute"
    DECODE = "decode"
    JUMP_FORWARD = "jump_forward"
    TOOL_WAIT = "tool_wait"
    KV_OFFLOAD_DMA = "kv_offload_dma"
    KV_PREFETCH_DMA = "kv_prefetch_dma"
    KV_RELOAD_DMA = "kv_reload_dma"
    BRANCH_PRUNED = "branch_pruned"
    ROUTER_DISPATCH = "router_dispatch"


@dataclass
class TraceSpan:
    """Single timed event inside an agentic inference job."""

    trace_id: str
    job_id: str
    seq_id: str
    worker_id: str
    kind: SpanKind
    start_ms: float
    end_ms: float
    turn_index: int = 0
    span_id: str = field(default_factory=lambda: uuid.uuid4().hex[:10])
    parent_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def duration_ms(self) -> float:
        return max(0.0, self.end_ms - self.start_ms)

    def to_dict(self) -> dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "span_id": self.span_id,
            "parent_id": self.parent_id,
            "job_id": self.job_id,
            "seq_id": self.seq_id,
            "worker_id": self.worker_id,
            "kind": self.kind.value,
            "turn_index": self.turn_index,
            "start_ms": round(self.start_ms, 3),
            "end_ms": round(self.end_ms, 3),
            "duration_ms": round(self.duration_ms, 3),
            "metadata": self.metadata,
        }

    def to_chrome_trace_event(self) -> dict[str, Any]:
        """Export as Perfetto / chrome://tracing Complete ('X') event."""
        return {
            "name": f"{self.kind.value}:t{self.turn_index}",
            "cat": self.kind.value,
            "ph": "X",
            "ts": round(self.start_ms * 1000.0, 1),  # microseconds
            "dur": round(self.duration_ms * 1000.0, 1),
            "pid": self.worker_id,
            "tid": f"{self.job_id}/{self.seq_id}",
            "args": self.metadata,
        }


class TraceCollector:
    """Thread-safe bounded ring-buffer collector of execution spans."""

    def __init__(self, max_spans: int = 20_000) -> None:
        self._max_spans = max_spans
        self._spans: deque[TraceSpan] = deque(maxlen=max_spans)
        self._lock = threading.Lock()

    def record(self, span: TraceSpan) -> TraceSpan:
        with self._lock:
            self._spans.append(span)
        return span

    def record_event(
        self,
        *,
        trace_id: str,
        job_id: str,
        seq_id: str,
        worker_id: str,
        kind: SpanKind,
        start_ms: float,
        end_ms: float,
        turn_index: int = 0,
        parent_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> TraceSpan:
        span = TraceSpan(
            trace_id=trace_id,
            job_id=job_id,
            seq_id=seq_id,
            worker_id=worker_id,
            kind=kind,
            start_ms=start_ms,
            end_ms=end_ms,
            turn_index=turn_index,
            parent_id=parent_id,
            metadata=metadata or {},
        )
        return self.record(span)

    def get_spans(
        self,
        *,
        job_id: str | None = None,
        worker_id: str | None = None,
        limit: int = 500,
    ) -> list[dict[str, Any]]:
        with self._lock:
            spans = list(self._spans)
        if job_id is not None:
            spans = [s for s in spans if s.job_id == job_id]
        if worker_id is not None:
            spans = [s for s in spans if s.worker_id == worker_id]
        return [s.to_dict() for s in spans[-limit:]]

    def recent_jobs(self, limit: int = 30) -> list[dict[str, Any]]:
        """Summarize recent traced agent jobs for Gantt UI selector."""
        with self._lock:
            spans = list(self._spans)
        jobs: dict[str, dict[str, Any]] = {}
        for s in spans:
            entry = jobs.get(s.job_id)
            if entry is None:
                entry = {
                    "job_id": s.job_id,
                    "trace_id": s.trace_id,
                    "start_ms": s.start_ms,
                    "end_ms": s.end_ms,
                    "span_count": 0,
                    "workers": set(),
                    "kinds": set(),
                }
                jobs[s.job_id] = entry
            entry["start_ms"] = min(entry["start_ms"], s.start_ms)
            entry["end_ms"] = max(entry["end_ms"], s.end_ms)
            entry["span_count"] += 1
            entry["workers"].add(s.worker_id)
            entry["kinds"].add(s.kind.value)
        summary = []
        for entry in jobs.values():
            summary.append(
                {
                    "job_id": entry["job_id"],
                    "trace_id": entry["trace_id"],
                    "start_ms": round(entry["start_ms"], 2),
                    "end_ms": round(entry["end_ms"], 2),
                    "duration_ms": round(entry["end_ms"] - entry["start_ms"], 2),
                    "span_count": entry["span_count"],
                    "workers": sorted(entry["workers"]),
                    "kinds": sorted(entry["kinds"]),
                }
            )
        summary.sort(key=lambda x: x["end_ms"], reverse=True)
        return summary[:limit]

    def export_chrome_trace(self, job_id: str | None = None) -> dict[str, Any]:
        with self._lock:
            spans = list(self._spans)
        if job_id is not None:
            spans = [s for s in spans if s.job_id == job_id]
        return {
            "traceEvents": [s.to_chrome_trace_event() for s in spans],
            "displayTimeUnit": "ms",
        }

    def clear(self) -> None:
        with self._lock:
            self._spans.clear()
