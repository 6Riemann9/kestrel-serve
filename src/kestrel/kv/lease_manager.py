"""Tool-RTT-Aware Tiered KV Lease Manager & Predictive H2D Prefetch Scheduler.

Core decision formulation at agent tool-call pause:
Given a sequence holding ``B`` private full blocks (size ``S`` GB, ``L`` tokens)
pausing for tool ``tau`` under current HBM pressure ``rho in [0, 1]``:

    1. PIN_HBM:
         J_pin     = lambda_hbm(rho) * S * E[T_tau]
    2. OFFLOAD_AND_PREFETCH (Tier-2 Host Pinned DRAM):
         J_offload = w_lat * T_exposed(tau, T_dma)
                     + w_pcie * (2 * T_dma)
                     + lambda_host * S * E[T_tau]
    3. EVICT_AND_RECOMPUTE:
         J_evict   = (w_lat + w_compute) * T_prefill(L, L_total)

Shared prefix blocks (``ref_count > 1`` or ``reuse_hits >= 2``) are automatically
protected in HBM when ``enable_shared_prefix_pinning=True`` so only the sequence's
private suffix is offloaded or evicted.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from kestrel.config import HardwareProfile, LeasePolicyConfig, LeasePolicyMode
from kestrel.kv.block import BlockTier
from kestrel.kv.radix_pool import PagedRadixKVPool
from kestrel.kv.tool_latency import ToolLatencyEstimator


class LeaseAction(str, Enum):
    """Decision taken for a sequence's private KV suffix at a tool-call boundary."""

    PIN_HBM = "pin_hbm"
    OFFLOAD_AND_PREFETCH = "offload_and_prefetch"
    OFFLOAD_REACTIVE = "offload_reactive"
    EVICT_AND_RECOMPUTE = "evict_and_recompute"


@dataclass
class LeaseDecision:
    """Auditable record of a KV lease decision at tool-call pause."""

    seq_id: str
    tool_name: str
    action: LeaseAction
    policy_mode: LeasePolicyMode
    pause_started_ms: float
    expected_rtt_ms: float
    hbm_pressure: float
    dma_ms: float
    recompute_ms: float
    j_pin: float
    j_offload: float
    j_evict: float
    shared_pinned_block_ids: list[int] = field(default_factory=list)
    private_block_ids: list[int] = field(default_factory=list)
    prefetch_trigger_at_ms: float | None = None
    prefetch_issued: bool = False
    prefetch_issued_at_ms: float | None = None
    offload_ready_at_ms: float | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "seq_id": self.seq_id,
            "tool_name": self.tool_name,
            "action": self.action.value,
            "policy_mode": self.policy_mode.value,
            "expected_rtt_ms": round(self.expected_rtt_ms, 2),
            "hbm_pressure": round(self.hbm_pressure, 3),
            "dma_ms": round(self.dma_ms, 2),
            "recompute_ms": round(self.recompute_ms, 2),
            "costs": {
                "pin": round(self.j_pin, 2),
                "offload": round(self.j_offload, 2),
                "evict": round(self.j_evict, 2),
            },
            "shared_pinned_blocks": len(self.shared_pinned_block_ids),
            "private_blocks": len(self.private_block_ids),
            "prefetch_trigger_at_ms": (
                round(self.prefetch_trigger_at_ms, 2)
                if self.prefetch_trigger_at_ms is not None
                else None
            ),
            "prefetch_issued": self.prefetch_issued,
        }


@dataclass
class ResumeOutcome:
    """Measured KV residency outcome when a paused sequence resumes after tool return."""

    seq_id: str
    tool_name: str
    observed_rtt_ms: float
    hbm_hit_blocks: int
    host_reload_blocks: int
    prefetch_in_flight_blocks: int
    recompute_blocks: int
    exposed_reload_stall_ms: float
    recompute_stall_ms: float
    prefetch_was_useful: bool
    prefetch_was_wasted: bool
    decision_action: LeaseAction


class KVLeaseManager:
    """Orchestrates tool-pause KV leases, async D2H offload, and predictive H2D prefetch."""

    def __init__(
        self,
        pool: PagedRadixKVPool,
        hardware: HardwareProfile,
        config: LeasePolicyConfig,
        latency_estimator: ToolLatencyEstimator | None = None,
    ) -> None:
        self.pool = pool
        self.hardware = hardware
        self.config = config
        self.latency = latency_estimator or ToolLatencyEstimator()

        self._active_leases: dict[str, LeaseDecision] = {}
        self.decisions_by_action: dict[str, int] = {a.value: 0 for a in LeaseAction}
        self.total_prefetches_issued = 0
        self.total_prefetches_useful = 0
        self.total_prefetches_wasted = 0
        self.total_offloads_started = 0

    @property
    def active_lease_count(self) -> int:
        return len(self._active_leases)

    def _marginal_hbm_cost_per_gb_s(self, rho: float) -> float:
        """Smoothly increasing HBM opportunity cost as utilization crosses watermarks."""
        cfg = self.config
        if rho <= cfg.hbm_low_watermark:
            return cfg.hbm_opp_cost_base_ms_per_gb_s * (0.25 + 0.75 * (rho / max(cfg.hbm_low_watermark, 0.01)))
        if rho <= cfg.hbm_high_watermark:
            frac = (rho - cfg.hbm_low_watermark) / max(cfg.hbm_high_watermark - cfg.hbm_low_watermark, 0.01)
            return cfg.hbm_opp_cost_base_ms_per_gb_s + frac * (cfg.hbm_opp_cost_pressure_gain * 0.45)
        excess = (rho - cfg.hbm_high_watermark) / max(1.0 - cfg.hbm_high_watermark, 0.01)
        # Convex pressure barrier near HBM exhaustion
        return (
            cfg.hbm_opp_cost_base_ms_per_gb_s
            + cfg.hbm_opp_cost_pressure_gain * (0.45 + 0.55 * (1.0 + excess) ** 2)
        )

    def evaluate_costs(
        self,
        *,
        tool_name: str,
        private_blocks: int,
        total_context_tokens: int,
        hbm_pressure: float,
    ) -> tuple[LeaseAction, float, float, float, float, float, float, float | None]:
        """Compute (action, j_pin, j_offload, j_evict, expected_rtt_ms, dma_ms, recompute_ms, trigger_offset_ms)."""
        cfg = self.config
        st = self.latency.stats(tool_name)
        expected_rtt_ms = st.mean_ms
        private_tokens = private_blocks * self.pool.block_size

        dma_ms = self.hardware.dma_ms(private_tokens)
        recompute_ms = self.hardware.prefill_ms(private_tokens, total_context_tokens)

        # 1. PIN cost: HBM capacity-share opportunity cost (scale-invariant across pool sizes & models).
        # Holding a fraction `hbm_share` of the HBM KV pool across E[T_tau] seconds blocks concurrent
        # admission / forces prefix eviction proportional to marginal pressure lambda_hbm(rho).
        hbm_share = private_blocks / max(self.pool.hbm_capacity, 1)
        lam_hbm = self._marginal_hbm_cost_per_gb_s(hbm_pressure)
        j_pin = lam_hbm * hbm_share * (expected_rtt_ms / 1000.0)

        # 2. OFFLOAD cost: exposed reload stall + PCIe overhead + cheap Host DRAM occupancy
        use_prefetch = (
            cfg.mode == LeasePolicyMode.KESTREL and cfg.enable_predictive_prefetch
        )
        if use_prefetch:
            q_rtt = self.latency.quantile(tool_name, cfg.prefetch_quantile)
            trigger_offset_ms = max(dma_ms, q_rtt - dma_ms)
            t_exposed = self.latency.expected_exposed_reload_ms(
                tool_name, dma_ms, trigger_offset_ms
            )
        else:
            trigger_offset_ms = None
            t_exposed = dma_ms

        # Cannot finish D2H before tool returns if expected RTT <= dma_ms
        offload_feasible = (
            private_blocks >= cfg.min_offload_blocks
            and expected_rtt_ms > dma_ms * 1.15
            and self.pool.host_capacity >= private_blocks
        )
        if offload_feasible:
            host_share = private_blocks / max(self.pool.host_capacity, 1)
            j_offload = (
                cfg.latency_weight * t_exposed
                + cfg.pcie_energy_weight * (2.0 * dma_ms)
                + cfg.host_opp_cost_ms_per_gb_s * host_share * (expected_rtt_ms / 1000.0)
            )
        else:
            j_offload = float("inf")

        # 3. EVICT + RECOMPUTE cost
        j_evict = (cfg.latency_weight + cfg.compute_weight) * recompute_ms

        # Policy mode selection
        if cfg.mode == LeasePolicyMode.EVICT:
            action = LeaseAction.EVICT_AND_RECOMPUTE
            trigger_offset_ms = None
        elif cfg.mode == LeasePolicyMode.PIN_ALL:
            action = LeaseAction.PIN_HBM
            trigger_offset_ms = None
        elif cfg.mode == LeasePolicyMode.LRU_OFFLOAD:
            # Tool-unaware reactive LRU offload: blocks stay evictable in HBM and are passively
            # demoted to Host DRAM on HBM eviction pressure, then reactively reloaded on resume.
            action = LeaseAction.OFFLOAD_REACTIVE
            trigger_offset_ms = None
        else:
            # KESTREL or KESTREL_NO_PREFETCH: pick exact argmin of expected cost
            if j_pin <= j_offload and j_pin <= j_evict:
                action = LeaseAction.PIN_HBM
                trigger_offset_ms = None
            elif j_offload <= j_evict:
                action = (
                    LeaseAction.OFFLOAD_AND_PREFETCH
                    if use_prefetch
                    else LeaseAction.OFFLOAD_REACTIVE
                )
            else:
                action = LeaseAction.EVICT_AND_RECOMPUTE
                trigger_offset_ms = None

        return (
            action,
            j_pin,
            j_offload,
            j_evict,
            expected_rtt_ms,
            dma_ms,
            recompute_ms,
            trigger_offset_ms,
        )

    def on_tool_pause(
        self,
        seq_id: str,
        tool_name: str,
        now_ms: float,
    ) -> LeaseDecision:
        """Apply KV lease policy when an agent pauses to execute an external tool."""
        self.pool.advance_dma(now_ms)
        blocks = self.pool.get_sequence_blocks(seq_id)
        total_tokens = len(self.pool.get_sequence_tokens(seq_id))

        # Detach active compute status from blocks while remembering their IDs
        full_blocks = [b for b in blocks if b.is_full]
        partial_blocks = [b for b in blocks if not b.is_full]

        for b in blocks:
            b.active_seqs.discard(seq_id)
            b.ref_count = max(0, b.ref_count - 1)
            if b.ref_count == 0 and not b.active_seqs and b.hbm_slot is not None:
                if b.tier == BlockTier.HBM_ACTIVE:
                    b.tier = BlockTier.HBM_EVICTABLE

        # Drop partial tail blocks cleanly (cheap to recompute, < block_size tokens)
        for pb in partial_blocks:
            if pb.ref_count == 0 and not pb.active_seqs and not pb.lease_holders:
                self.pool.force_evict_block(pb.block_id)

        # Partition full blocks into actively-shared HBM prefix vs offloadable/private suffix.
        # Only pin blocks currently held by ANOTHER actively running sequence (ref_count > 0)
        # or hot shared Radix roots when HBM is below the high watermark. When all sibling
        # branches of a DAG/BoN job are paused on slow tools (ref_count == 0), offloading their
        # shared blocks once deduplicates Host storage and frees HBM for other concurrent jobs!
        rho = self.pool.hbm_pressure
        last_shared_idx = -1
        if self.config.enable_shared_prefix_pinning and self.config.mode in (
            LeasePolicyMode.KESTREL,
            LeasePolicyMode.KESTREL_NO_PREFETCH,
        ):
            for idx, b in enumerate(full_blocks):
                actively_shared = b.ref_count > 0
                hot_radix_root = (
                    rho < self.config.hbm_high_watermark
                    and self.pool.radix_children_count(b.prefix_hash) > 1
                )
                if actively_shared or hot_radix_root:
                    last_shared_idx = idx
        shared_ids = [b.block_id for b in full_blocks[: last_shared_idx + 1]]
        private_ids = [b.block_id for b in full_blocks[last_shared_idx + 1 :]]

        (
            action,
            j_pin,
            j_offload,
            j_evict,
            expected_rtt_ms,
            dma_ms,
            recompute_ms,
            trigger_offset_ms,
        ) = self.evaluate_costs(
            tool_name=tool_name,
            private_blocks=len(private_ids),
            total_context_tokens=max(total_tokens, len(full_blocks) * self.pool.block_size),
            hbm_pressure=rho,
        )

        # Pin actively shared prefix blocks in HBM
        for bid in shared_ids:
            self.pool.pin_block_for_lease(bid, seq_id, now_ms)

        # Execute chosen action on private suffix blocks
        offload_ready_at_ms: float | None = None
        if action == LeaseAction.PIN_HBM:
            for bid in private_ids:
                self.pool.pin_block_for_lease(bid, seq_id, now_ms)
        elif self.config.mode == LeasePolicyMode.LRU_OFFLOAD:
            # Passive LRU offload: leave blocks HBM_EVICTABLE so HBM pressure demotes LRU victims
            # to Host DRAM on demand (tool-unaware, no proactive D2H or predictive H2D prefetch).
            for bid in private_ids:
                self.pool.unpin_block_lease(bid, seq_id)
        elif action in (LeaseAction.OFFLOAD_AND_PREFETCH, LeaseAction.OFFLOAD_REACTIVE):
            per_block_dma = dma_ms / max(len(private_ids), 1)
            started_any = False
            for idx, bid in enumerate(private_ids):
                # Pipelined DMA completion for contiguous block batch
                block_ready = (idx + 1) * per_block_dma
                if self.pool.begin_offload(bid, seq_id, now_ms, block_ready):
                    started_any = True
                else:
                    # Fallback if Host DRAM is full: leave evictable in HBM
                    self.pool.unpin_block_lease(bid, seq_id)
            if started_any:
                offload_ready_at_ms = now_ms + dma_ms
                self.total_offloads_started += 1
        elif action == LeaseAction.EVICT_AND_RECOMPUTE:
            # Make blocks immediately evictable (and force-evict under explicit EVICT mode)
            for bid in private_ids:
                if self.config.mode == LeasePolicyMode.EVICT:
                    self.pool.force_evict_block(bid)
                else:
                    self.pool.unpin_block_lease(bid, seq_id)

        trigger_at = (
            now_ms + trigger_offset_ms
            if (action == LeaseAction.OFFLOAD_AND_PREFETCH and trigger_offset_ms is not None)
            else None
        )
        decision = LeaseDecision(
            seq_id=seq_id,
            tool_name=tool_name,
            action=action,
            policy_mode=self.config.mode,
            pause_started_ms=now_ms,
            expected_rtt_ms=expected_rtt_ms,
            hbm_pressure=rho,
            dma_ms=dma_ms,
            recompute_ms=recompute_ms,
            j_pin=j_pin,
            j_offload=j_offload,
            j_evict=j_evict,
            shared_pinned_block_ids=shared_ids,
            private_block_ids=private_ids,
            prefetch_trigger_at_ms=trigger_at,
            offload_ready_at_ms=offload_ready_at_ms,
        )
        self._active_leases[seq_id] = decision
        self.decisions_by_action[action.value] = self.decisions_by_action.get(action.value, 0) + 1
        return decision

    def tick(self, now_ms: float) -> list[LeaseDecision]:
        """Advance DMA completions, fire predictive H2D prefetches, and expire stale leases.

        Returns list of leases that triggered predictive prefetch during this tick.
        """
        self.pool.advance_dma(now_ms)
        prefetched_now: list[LeaseDecision] = []

        for seq_id, lease in list(self._active_leases.items()):
            # Expire zombie leases exceeding TTL
            if (now_ms - lease.pause_started_ms) > self.config.max_lease_ttl_ms:
                for bid in lease.shared_pinned_block_ids + lease.private_block_ids:
                    self.pool.unpin_block_lease(bid, seq_id)
                del self._active_leases[seq_id]
                continue

            if (
                lease.action == LeaseAction.OFFLOAD_AND_PREFETCH
                and not lease.prefetch_issued
                and lease.prefetch_trigger_at_ms is not None
                and now_ms >= lease.prefetch_trigger_at_ms
            ):
                # Only trigger prefetch if pinned HBM occupancy has headroom (safety valve against
                # thrashing; evictable radix cache blocks are reclaimable and should NOT suppress prefetch!)
                pinned_ratio = self.pool.hbm_pinned_blocks / max(self.pool.hbm_capacity, 1)
                if pinned_ratio >= self.config.prefetch_hbm_headroom_limit:
                    continue
                # Avoid premature prefetch when a burst already fills HBM with active/pinned work;
                # wait until tool is within the final 1.25 * T_dma window so prefetched blocks arrive
                # right before resume rather than sitting pinned in HBM unnecessarily.
                host_blocks = [
                    bid
                    for bid in lease.private_block_ids
                    if (blk := self.pool.get_block(bid)) is not None
                    and blk.tier == BlockTier.HOST_PINNED
                ]
                if not host_blocks:
                    continue
                if not self.pool.can_fit_hbm(len(host_blocks)):
                    continue

                total_dma = self.hardware.dma_ms(len(host_blocks) * self.pool.block_size)
                per_blk = total_dma / max(len(host_blocks), 1)
                started = 0
                for idx, bid in enumerate(host_blocks):
                    if self.pool.begin_prefetch(bid, seq_id, now_ms, (idx + 1) * per_blk):
                        started += 1
                if started > 0:
                    lease.prefetch_issued = True
                    lease.prefetch_issued_at_ms = now_ms
                    self.total_prefetches_issued += 1
                    prefetched_now.append(lease)

        return prefetched_now

    def on_tool_resume(
        self,
        seq_id: str,
        tool_name: str,
        observed_rtt_ms: float,
        now_ms: float,
        token_ids: list[int],
    ) -> ResumeOutcome:
        """Update latency model, evaluate actual KV residency, and compute exact reload/recompute stall."""
        self.pool.advance_dma(now_ms)
        self.latency.observe(tool_name, observed_rtt_ms)

        lease = self._active_leases.pop(seq_id, None)
        action = lease.action if lease is not None else LeaseAction.EVICT_AND_RECOMPUTE

        # Inspect residency BEFORE releasing lease pins so we know what survived
        match = self.pool.match_prefix(token_ids)

        # Compute exposed H2D stall for prefetching or host-resident blocks
        remaining_prefetch_ms = 0.0
        for blk in match.prefetching_blocks:
            remaining_prefetch_ms = max(remaining_prefetch_ms, max(0.0, blk.dma_ready_at_ms - now_ms))

        host_reload_ms = (
            self.hardware.dma_ms(len(match.host_blocks) * self.pool.block_size)
            if match.host_blocks
            else 0.0
        )
        exposed_reload_ms = max(remaining_prefetch_ms, host_reload_ms)

        recompute_tokens = len(match.miss_block_indices) * self.pool.block_size
        recompute_ms = (
            self.hardware.prefill_ms(recompute_tokens, len(token_ids))
            if recompute_tokens > 0
            else 0.0
        )

        prefetch_useful = False
        prefetch_wasted = False
        if lease is not None and lease.prefetch_issued:
            # Prefetch was useful if private blocks landed back in HBM or were actively prefetching
            prefetched_alive = sum(
                1
                for bid in lease.private_block_ids
                if (blk := self.pool.get_block(bid)) is not None
                and (blk.has_valid_hbm or blk.tier == BlockTier.PREFETCHING)
            )
            if prefetched_alive > 0:
                prefetch_useful = True
                self.total_prefetches_useful += 1
            else:
                prefetch_wasted = True
                self.total_prefetches_wasted += 1

        # Release old lease pins (attach_sequence will immediately take HBM_ACTIVE ownership)
        if lease is not None:
            for bid in lease.shared_pinned_block_ids + lease.private_block_ids:
                self.pool.unpin_block_lease(bid, seq_id)

        return ResumeOutcome(
            seq_id=seq_id,
            tool_name=tool_name,
            observed_rtt_ms=observed_rtt_ms,
            hbm_hit_blocks=len(match.hbm_blocks),
            host_reload_blocks=len(match.host_blocks),
            prefetch_in_flight_blocks=len(match.prefetching_blocks),
            recompute_blocks=len(match.miss_block_indices),
            exposed_reload_stall_ms=exposed_reload_ms,
            recompute_stall_ms=recompute_ms,
            prefetch_was_useful=prefetch_useful,
            prefetch_was_wasted=prefetch_wasted,
            decision_action=action,
        )

    def cancel_lease(self, seq_id: str) -> None:
        """Immediately release all pinned/offloaded lease holds when a branch is pruned."""
        lease = self._active_leases.pop(seq_id, None)
        if lease is None:
            return
        for bid in lease.shared_pinned_block_ids + lease.private_block_ids:
            self.pool.unpin_block_lease(bid, seq_id)
