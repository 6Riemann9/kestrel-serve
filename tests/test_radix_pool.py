"""Rigorous invariant & stress tests for PagedRadixKVPool (CoW, tiering, stale-hash & admission safety)."""

from __future__ import annotations

from kestrel.config import KVPoolConfig
from kestrel.kv.block import BlockTier, compute_block_hashes
from kestrel.kv.radix_pool import PagedRadixKVPool


def test_chained_block_hashing_position_sensitivity() -> None:
    chunk = list(range(16))
    h_double = compute_block_hashes(chunk + chunk, block_size=16)
    assert len(h_double) == 2
    # Identical token payloads at block 0 and block 1 MUST have distinct chained prefix hashes
    assert h_double[0] != h_double[1]


def test_prefix_sharing_cow_fork_and_tail_isolation() -> None:
    pool = PagedRadixKVPool(KVPoolConfig(block_size=4, hbm_blocks=16, host_blocks=16))
    tokens = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]  # 2 full blocks + 2-token partial tail
    ok, match, _ = pool.attach_sequence("seq-a", tokens, now_ms=10.0)
    assert ok
    assert match.hbm_hit_count == 0
    assert pool.hbm_used_blocks == 3  # 2 full + 1 partial

    assert pool.fork_sequence("seq-a", "seq-b", now_ms=12.0)
    # Full blocks are shared (ref_count=2), partial tail is CoW-copied (+1 block)
    assert pool.hbm_used_blocks == 4
    blks_a = pool.get_sequence_blocks("seq-a")
    blks_b = pool.get_sequence_blocks("seq-b")
    assert blks_a[0].block_id == blks_b[0].block_id
    assert blks_a[1].block_id == blks_b[1].block_id
    assert blks_a[0].ref_count == 2
    assert blks_a[2].block_id != blks_b[2].block_id

    # Divergent decode on seq-a and seq-b must never corrupt each other
    assert pool.append_tokens("seq-a", [11, 12], now_ms=15.0)
    assert pool.append_tokens("seq-b", [99, 98], now_ms=16.0)
    assert pool.get_sequence_tokens("seq-a")[-2:] == [11, 12]
    assert pool.get_sequence_tokens("seq-b")[-2:] == [99, 98]
    pool.verify_invariants()


def test_admission_excludes_promoted_evictable_blocks_from_eviction_headroom() -> None:
    """Regression test: matched HBM_EVICTABLE blocks become HBM_ACTIVE and cannot be evicted to fund own misses."""
    pool = PagedRadixKVPool(KVPoolConfig(block_size=4, hbm_blocks=4, host_blocks=8))
    # Fill 2 blocks with seq-1, release so both are HBM_EVICTABLE (2 free + 2 evictable = 4)
    ok, _, _ = pool.attach_sequence("seq-1", [1, 2, 3, 4, 5, 6, 7, 8], now_ms=0.0)
    assert ok
    pool.release_sequence("seq-1", keep_in_radix_cache=True)
    # Pin remaining 2 slots with seq-2 active
    ok2, _, _ = pool.attach_sequence("seq-2", [50, 51, 52, 53, 54, 55, 56, 57], now_ms=1.0)
    assert ok2
    # Now: 0 free, 2 evictable (seq-1 prefix), 2 active (seq-2).
    # Request seq-3 reuses seq-1's 2 evictable blocks AND needs 1 brand-new miss block -> MUST fail admission cleanly!
    ok3, match3, _ = pool.attach_sequence("seq-3", [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], now_ms=2.0)
    assert not ok3
    assert match3.hbm_hit_count == 2
    pool.verify_invariants()


def test_async_offload_and_prefetch_lifecycle_and_stale_hash_cleanup() -> None:
    pool = PagedRadixKVPool(KVPoolConfig(block_size=4, hbm_blocks=6, host_blocks=6))
    toks = [10, 11, 12, 13, 14, 15, 16, 17]
    ok, _, _ = pool.attach_sequence("s1", toks, now_ms=0.0)
    assert ok
    blks = pool.get_sequence_blocks("s1")
    # Detach active via official pool API & offload block 1 to Host DRAM
    pool.detach_active_for_pause("s1")

    assert pool.begin_offload(blks[1].block_id, "s1", now_ms=10.0, dma_duration_ms=25.0)
    assert blks[1].tier == BlockTier.OFFLOADING
    assert blks[1].hbm_slot is not None and blks[1].host_slot is not None

    # Complete D2H offload -> HBM slot freed, Host copy retained
    off, pref = pool.advance_dma(now_ms=40.0)
    assert off == 1 and pref == 0
    assert blks[1].tier == BlockTier.HOST_PINNED
    assert blks[1].hbm_slot is None
    assert blks[1].host_slot is not None

    # Prefix match MUST recognize block 0 in HBM and block 1 in Host DRAM!
    m = pool.match_prefix(toks)
    assert m.hbm_hit_count == 1
    assert len(m.host_blocks) == 1

    # Trigger predictive H2D prefetch -> transitions HOST_PINNED -> PREFETCHING -> HBM_PINNED
    assert pool.begin_prefetch(blks[1].block_id, "s1", now_ms=50.0, dma_duration_ms=20.0)
    assert blks[1].tier == BlockTier.PREFETCHING
    off2, pref2 = pool.advance_dma(now_ms=75.0)
    assert off2 == 0 and pref2 == 1
    assert blks[1].tier == BlockTier.HBM_PINNED
    assert blks[1].hbm_slot is not None
    # Inclusive Tier-2 shadow copy remains cleanly intact in Host DRAM!
    assert blks[1].host_slot is not None

    # Unpin + HBM-only eviction gracefully degrades back to HOST_PINNED (zero recompute!)
    pool.unpin_block_lease(blks[1].block_id, "s1")
    assert pool.force_evict_block(blks[1].block_id, evict_host=False)
    m_shadow = pool.match_prefix(toks)
    assert m_shadow.hbm_hit_count == 1
    assert len(m_shadow.host_blocks) == 1

    # Full eviction (HBM + Host) cleanly unbinds prefix hash (zero stale entries)
    assert pool.force_evict_block(blks[1].block_id, evict_host=True)
    m_after = pool.match_prefix(toks)
    assert m_after.hbm_hit_count == 1
    assert m_after.miss_count == 1
    pool.verify_invariants()


def test_o1_lru_buckets_and_incremental_prefix_deltas_match_full_snapshot_under_stress() -> None:
    """Stress O(1) leaf/internal LRU buckets, incremental counters, and prefix delta stream."""
    pool = PagedRadixKVPool(KVPoolConfig(block_size=4, hbm_blocks=24, host_blocks=48))
    reconstructed_dir: dict[int, str] = {}

    def _apply_deltas() -> None:
        for ph, tier in pool.drain_prefix_deltas().items():
            if tier is None:
                reconstructed_dir.pop(ph, None)
            else:
                reconstructed_dir[ph] = tier

    shared = [1, 2, 3, 4, 5, 6, 7, 8]  # 2 shared blocks
    for step in range(40):
        sid = f"seq-{step}"
        toks = shared + [100 + step * 10 + j for j in range(12)]  # +3 private blocks
        ok, _, _ = pool.attach_sequence(sid, toks, now_ms=float(step * 10), allow_demote_to_host=True)
        assert ok
        pool.verify_invariants()
        _apply_deltas()
        assert reconstructed_dir == pool.prefix_hashes_snapshot()

        if step % 3 == 0:
            full_blks, _ = pool.detach_active_for_pause(sid)
            for b in full_blks[2:]:
                pool.begin_offload(b.block_id, sid, now_ms=float(step * 10 + 1), dma_duration_ms=4.0)
            pool.advance_dma(now_ms=float(step * 10 + 6))
            for b in full_blks[2:]:
                pool.unpin_block_lease(b.block_id, sid)
        else:
            pool.release_sequence(sid, keep_in_radix_cache=True)

        pool.verify_invariants()
        _apply_deltas()
        assert reconstructed_dir == pool.prefix_hashes_snapshot()

