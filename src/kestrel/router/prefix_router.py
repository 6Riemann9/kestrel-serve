"""Multi-Worker Prefix-Affinity & Load-Aware Agent Router.

Bridges the gap between stateful prefix-cache locality (like SGLang Router / vLLM AIBrix)
and load balancing under skewed multi-turn agent traffic:

    Cost(r, w) = E[QueueWait(w)]
                 + T_prefill(L - L_hbm(r, w) - L_host(r, w), L)
                 + T_dma(L_host(r, w))
                 + overload_penalty * max(0, rho_w - rho_threshold)^2

Key property:
- Under normal load, multi-turn agent continuations stick to the worker holding their warm
  HBM or Host-offloaded KV prefix (>90% cache affinity).
- Under hotspot overload (when ``QueueWait(w) + OverloadBarrier > T_prefill(L)``), the
  router automatically **breaks affinity** and spills to a cooler worker instead of causing
  head-of-line queue explosion!
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any

from kestrel.config import HardwareProfile, RouterConfig, RoutingStrategy
from kestrel.kv.block import compute_block_hashes


@dataclass
class WorkerDirectoryEntry:
    """Compact control-plane snapshot of one inference worker's cache & load state."""

    worker_id: str
    hardware: HardwareProfile
    block_size: int
    prefix_hashes: dict[int, str] = field(default_factory=dict)  # prefix_hash -> 'hbm' | 'host'
    estimated_queue_wait_ms: float = 0.0
    active_seqs: int = 0
    hbm_utilization: float = 0.0
    hbm_pressure: float = 0.0
    healthy: bool = True


@dataclass
class RoutingDecision:
    """Auditable multi-worker routing decision with per-worker cost breakdown."""

    selected_worker_id: str
    strategy: RoutingStrategy
    matched_hbm_blocks: int
    matched_host_blocks: int
    total_full_blocks: int
    estimated_cost_ms: float
    affinity_broken_due_to_load: bool
    worker_scores: dict[str, dict[str, float | int]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "selected_worker_id": self.selected_worker_id,
            "strategy": self.strategy.value,
            "matched_hbm_blocks": self.matched_hbm_blocks,
            "matched_host_blocks": self.matched_host_blocks,
            "total_full_blocks": self.total_full_blocks,
            "estimated_cost_ms": round(self.estimated_cost_ms, 2),
            "affinity_broken_due_to_load": self.affinity_broken_due_to_load,
            "worker_scores": self.worker_scores,
        }


class PrefixAffinityRouter:
    """Control-plane cluster router balancing KV cache affinity against worker queue depth."""

    def __init__(self, config: RouterConfig) -> None:
        self.config = config
        self._workers: dict[str, WorkerDirectoryEntry] = {}
        self._rr_cursor = 0
        self.total_routed = 0
        self.total_affinity_hits = 0
        self.total_affinity_breaks = 0

    def register_worker(self, entry: WorkerDirectoryEntry) -> None:
        self._workers[entry.worker_id] = entry

    def update_worker_state(
        self,
        worker_id: str,
        *,
        prefix_hashes: dict[int, str],
        estimated_queue_wait_ms: float,
        active_seqs: int,
        hbm_utilization: float,
        hbm_pressure: float,
        healthy: bool = True,
    ) -> None:
        entry = self._workers[worker_id]
        entry.prefix_hashes = prefix_hashes
        entry.estimated_queue_wait_ms = estimated_queue_wait_ms
        entry.active_seqs = active_seqs
        entry.hbm_utilization = hbm_utilization
        entry.hbm_pressure = hbm_pressure
        entry.healthy = healthy

    def apply_worker_delta(
        self,
        worker_id: str,
        *,
        prefix_deltas: dict[int, str | None],
        estimated_queue_wait_ms: float,
        active_seqs: int,
        hbm_utilization: float,
        hbm_pressure: float,
        healthy: bool = True,
    ) -> None:
        """Apply O(|delta|) incremental prefix directory updates without full-table snapshot copies."""
        entry = self._workers[worker_id]
        for ph, tier in prefix_deltas.items():
            if tier is None:
                entry.prefix_hashes.pop(ph, None)
            else:
                entry.prefix_hashes[ph] = tier
        entry.estimated_queue_wait_ms = estimated_queue_wait_ms
        entry.active_seqs = active_seqs
        entry.hbm_utilization = hbm_utilization
        entry.hbm_pressure = hbm_pressure
        entry.healthy = healthy

    def _match_worker_prefix(
        self, entry: WorkerDirectoryEntry, hashes: list[int]
    ) -> tuple[int, int]:
        """Count contiguous causal HBM and Host prefix blocks present on ``entry``."""
        hbm_hits = 0
        host_hits = 0
        for ph in hashes:
            tier = entry.prefix_hashes.get(ph)
            if tier == "hbm":
                hbm_hits += 1
            elif tier == "host":
                host_hits += 1
            else:
                break
        return hbm_hits, host_hits

    def route(self, token_ids: list[int], session_key: str | None = None) -> RoutingDecision:
        """Select optimal inference worker for an incoming prompt / agent continuation."""
        healthy = [w for w in self._workers.values() if w.healthy]
        if not healthy:
            raise RuntimeError("No healthy workers registered in PrefixAffinityRouter")
        healthy.sort(key=lambda w: w.worker_id)

        block_size = healthy[0].block_size
        hashes = compute_block_hashes(token_ids, block_size)
        total_full = len(hashes)
        total_tokens = len(token_ids)

        worker_scores: dict[str, dict[str, float | int]] = {}
        best_cache_worker: str | None = None
        best_cache_blocks = -1

        for w in healthy:
            hbm_blk, host_blk = self._match_worker_prefix(w, hashes)
            matched_blk = hbm_blk + host_blk
            if matched_blk > best_cache_blocks:
                best_cache_blocks = matched_blk
                best_cache_worker = w.worker_id

            miss_tokens = max(0, total_tokens - matched_blk * w.block_size)
            prefill_cost = w.hardware.prefill_ms(miss_tokens, total_tokens)
            reload_cost = w.hardware.dma_ms(host_blk * w.block_size)
            overload_excess = max(0.0, w.hbm_pressure - self.config.overload_hbm_threshold)
            overload_pen = self.config.overload_penalty_ms * (overload_excess / max(1.0 - self.config.overload_hbm_threshold, 0.05)) ** 2
            total_cost = w.estimated_queue_wait_ms + prefill_cost + reload_cost + overload_pen

            worker_scores[w.worker_id] = {
                "hbm_blocks": hbm_blk,
                "host_blocks": host_blk,
                "queue_wait_ms": round(w.estimated_queue_wait_ms, 2),
                "prefill_cost_ms": round(prefill_cost, 2),
                "reload_cost_ms": round(reload_cost, 2),
                "overload_penalty_ms": round(overload_pen, 2),
                "total_cost_ms": round(total_cost, 2),
                "hbm_pressure": round(w.hbm_pressure, 3),
            }

        strategy = self.config.strategy
        if strategy == RoutingStrategy.ROUND_ROBIN:
            chosen = healthy[self._rr_cursor % len(healthy)]
            self._rr_cursor += 1
        elif strategy == RoutingStrategy.LEAST_LOADED:
            chosen = min(
                healthy,
                key=lambda w: (w.estimated_queue_wait_ms, w.active_seqs, w.hbm_pressure, w.worker_id),
            )
        elif strategy == RoutingStrategy.CONSISTENT_HASH:
            # Fair shared-prefix consistent hashing: hash leading prefix blocks (e.g., system
            # + shared job context) rather than opaque session_key so sibling sessions sharing
            # a prefix naturally co-locate, exposing hotspot overload cleanly without a strawman.
            if hashes:
                prefix_sig = hashes[: min(len(hashes), 8)]
                key_material = ",".join(str(h) for h in prefix_sig).encode("utf-8")
            elif session_key:
                key_material = session_key.encode("utf-8")
            else:
                key_material = str(token_ids[:16]).encode("utf-8")
            digest = int.from_bytes(hashlib.blake2b(key_material, digest_size=8).digest(), "little")
            chosen = healthy[digest % len(healthy)]
        else:
            # KESTREL_PREFIX_AFFINITY: exact minimum total expected latency
            chosen = min(
                healthy,
                key=lambda w: (float(worker_scores[w.worker_id]["total_cost_ms"]), w.worker_id),
            )

        sel_info = worker_scores[chosen.worker_id]
        sel_hbm = int(sel_info["hbm_blocks"])
        sel_host = int(sel_info["host_blocks"])
        affinity_broken = (
            best_cache_blocks > 0
            and best_cache_worker is not None
            and chosen.worker_id != best_cache_worker
            and (sel_hbm + sel_host) < best_cache_blocks
        )

        self.total_routed += 1
        if sel_hbm + sel_host > 0:
            self.total_affinity_hits += 1
        if affinity_broken:
            self.total_affinity_breaks += 1

        return RoutingDecision(
            selected_worker_id=chosen.worker_id,
            strategy=strategy,
            matched_hbm_blocks=sel_hbm,
            matched_host_blocks=sel_host,
            total_full_blocks=total_full,
            estimated_cost_ms=float(sel_info["total_cost_ms"]),
            affinity_broken_due_to_load=affinity_broken,
            worker_scores=worker_scores,
        )

    def stats(self) -> dict[str, Any]:
        return {
            "strategy": self.config.strategy.value,
            "worker_count": len(self._workers),
            "total_routed": self.total_routed,
            "affinity_hit_rate": round(
                self.total_affinity_hits / max(self.total_routed, 1), 4
            ),
            "affinity_breaks_for_load": self.total_affinity_breaks,
        }
