"""Unit tests for ToolLatencyEstimator and Tool-RTT-Aware KVLeaseManager."""

from __future__ import annotations

from kestrel.config import KVPoolConfig, LeasePolicyConfig, LeasePolicyMode
from kestrel.engine.hardware_profile import get_hardware_profile
from kestrel.kv.block import BlockTier
from kestrel.kv.lease_manager import KVLeaseManager, LeaseAction
from kestrel.kv.radix_pool import PagedRadixKVPool
from kestrel.kv.tool_latency import ToolLatencyEstimator


def test_tool_latency_estimator_convergence_and_exposed_reload() -> None:
    est = ToolLatencyEstimator(prior_mean_ms=500.0, prior_strength=2.0)
    for rtt in [950.0, 1020.0, 980.0, 1050.0, 1000.0, 990.0]:
        est.observe("pytest_sandbox", rtt)
    st = est.stats("pytest_sandbox")
    assert st.sample_count == 6
    assert 800.0 < st.mean_ms < 1050.0
    assert st.p50_ms >= 950.0

    # If prefetch triggers 200ms early for a 40ms DMA, exposed reload stall must be ~0ms
    exposed = est.expected_exposed_reload_ms("pytest_sandbox", dma_ms=40.0, prefetch_trigger_elapsed_ms=750.0)
    assert exposed == 0.0
    # If prefetch triggers at 990ms (late), some samples experience exposed reload stall
    exposed_late = est.expected_exposed_reload_ms("pytest_sandbox", dma_ms=40.0, prefetch_trigger_elapsed_ms=990.0)
    assert exposed_late > 5.0


def test_lease_manager_chooses_pin_for_fast_tool_and_offload_prefetch_for_slow_tool() -> None:
    hw = get_hardware_profile("colab-t4-qwen7b")
    pool = PagedRadixKVPool(KVPoolConfig(block_size=16, hbm_blocks=64, host_blocks=256))
    est = ToolLatencyEstimator()
    for _ in range(12):
        est.observe("fast_lookup", 20.0)
        est.observe("slow_sandbox", 1800.0)

    mgr = KVLeaseManager(pool, hw, LeasePolicyConfig(mode=LeasePolicyMode.KESTREL), est)

    # Create moderate HBM pressure (~75%) so HBM opportunity cost is meaningful
    for i in range(4):
        toks = [1000 * i + j for j in range(160)]  # 10 blocks each = 40 blocks active (~62.5% pinned)
        ok, _, _ = pool.attach_sequence(f"bg-{i}", toks, now_ms=0.0)
        assert ok

    # Sequence holding 12 full blocks (192 tokens)
    seq_toks = [9000 + j for j in range(192)]
    ok, _, _ = pool.attach_sequence("agent-fast", seq_toks, now_ms=10.0)
    assert ok
    dec_fast = mgr.on_tool_pause("agent-fast", "fast_lookup", now_ms=20.0)
    assert dec_fast.action == LeaseAction.PIN_HBM

    # Resume fast tool -> 0ms exposed reload stall
    out_fast = mgr.on_tool_resume("agent-fast", "fast_lookup", observed_rtt_ms=22.0, now_ms=42.0, token_ids=seq_toks)
    assert out_fast.hbm_hit_blocks == 12
    assert out_fast.exposed_reload_stall_ms == 0.0

    # Now pause same sequence for slow sandbox (~1800ms) under pressure -> MUST choose OFFLOAD_AND_PREFETCH
    ok2, _, _ = pool.attach_sequence("agent-slow", seq_toks, now_ms=50.0)
    assert ok2
    dec_slow = mgr.on_tool_pause("agent-slow", "slow_sandbox", now_ms=60.0)
    assert dec_slow.action == LeaseAction.OFFLOAD_AND_PREFETCH
    assert dec_slow.prefetch_trigger_at_ms is not None

    # Advance past D2H offload -> blocks should now be HOST_PINNED (HBM freed!)
    mgr.tick(now_ms=200.0)
    host_cnt = sum(
        1 for bid in dec_slow.private_block_ids
        if (b := pool.get_block(bid)) is not None and b.tier == BlockTier.HOST_PINNED
    )
    assert host_cnt == len(dec_slow.private_block_ids)

    # Advance to exact prefetch trigger -> predictive H2D prefetch fires on time!
    fired = mgr.tick(now_ms=dec_slow.prefetch_trigger_at_ms)
    assert len(fired) == 1
    assert dec_slow.prefetch_issued is True

    # Complete H2D prefetch right before tool finishes -> 0ms exposed stall on resume!
    out_slow = mgr.on_tool_resume(
        "agent-slow",
        "slow_sandbox",
        observed_rtt_ms=1800.0,
        now_ms=60.0 + 1800.0,
        token_ids=seq_toks,
    )
    assert out_slow.prefetch_was_useful is True
    assert out_slow.exposed_reload_stall_ms == 0.0
    assert out_slow.recompute_blocks == 0
    pool.verify_invariants()
