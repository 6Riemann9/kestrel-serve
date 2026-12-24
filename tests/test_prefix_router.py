"""Unit tests for Multi-Worker PrefixAffinityRouter (cache affinity & overload break-even)."""

from __future__ import annotations

from kestrel.config import RouterConfig, RoutingStrategy
from kestrel.engine.hardware_profile import get_hardware_profile
from kestrel.kv.block import compute_block_hashes
from kestrel.router.prefix_router import PrefixAffinityRouter, WorkerDirectoryEntry


def test_prefix_router_sticks_to_warm_worker_and_breaks_affinity_on_overload() -> None:
    hw = get_hardware_profile("colab-t4-qwen7b")
    router = PrefixAffinityRouter(
        RouterConfig(
            strategy=RoutingStrategy.KESTREL_PREFIX_AFFINITY,
            overload_hbm_threshold=0.80,
            overload_penalty_ms=800.0,
        )
    )
    for wid in ("w0", "w1", "w2"):
        router.register_worker(WorkerDirectoryEntry(worker_id=wid, hardware=hw, block_size=16))

    prompt = list(range(1024))  # 64 blocks (~245ms prefill on T4)
    hashes = compute_block_hashes(prompt, 16)

    # Place warm HBM prefix on w1 with modest queue (20ms) while w0/w2 are cold (0ms)
    router.update_worker_state(
        "w1",
        prefix_hashes={h: "hbm" for h in hashes},
        estimated_queue_wait_ms=20.0,
        active_seqs=2,
        hbm_utilization=0.45,
        hbm_pressure=0.40,
    )
    dec1 = router.route(prompt)
    assert dec1.selected_worker_id == "w1"
    assert dec1.matched_hbm_blocks == 64
    assert dec1.affinity_broken_due_to_load is False

    # Now overload w1 severely (queue 600ms + pressure 0.96) -> MUST break affinity and route to w0/w2!
    router.update_worker_state(
        "w1",
        prefix_hashes={h: "hbm" for h in hashes},
        estimated_queue_wait_ms=600.0,
        active_seqs=24,
        hbm_utilization=0.96,
        hbm_pressure=0.96,
    )
    dec2 = router.route(prompt)
    assert dec2.selected_worker_id in ("w0", "w2")
    assert dec2.affinity_broken_due_to_load is True
    assert router.total_affinity_breaks == 1
