"""Paged Radix KV Pool with O(1) Bucketed LRU Eviction, Incremental Counters & Prefix Deltas.

Design invariants verified by unit/property tests (``verify_invariants()``):
1. Slot exclusivity: No HBM slot or Host DRAM slot is ever assigned to two live blocks.
2. Stale-hash impossibility: Whenever a block's prefix binding is invalidated or evicted
   to EVICTED, it is synchronously removed from ``_prefix_index``, Radix parent links, and
   emitted as a deletion delta (``None``) for the control-plane router.
3. O(1) eviction & accounting: Evictable HBM blocks are partitioned into leaf and internal
   ``OrderedDict`` LRU buckets; Host evictable blocks are partitioned into clean shadow vs
   host-only ``OrderedDict`` buckets; pinned & evictable counts are maintained incrementally
   without full-pool scans.
4. CoW isolation & causal continuity: ``fork_sequence`` shares full blocks via ``ref_count``
   while allocating private copies for partial tails.
"""

from __future__ import annotations

from collections import OrderedDict, deque
from dataclasses import dataclass, field
from typing import Any

from kestrel.config import KVPoolConfig
from kestrel.kv.block import BlockTier, KVBlock, compute_block_hashes, compute_next_block_hash


@dataclass
class PrefixMatchResult:
    """Result of matching a token sequence against the tiered Radix KV tree."""

    total_full_blocks: int
    hbm_blocks: list[KVBlock] = field(default_factory=list)
    prefetching_blocks: list[KVBlock] = field(default_factory=list)
    host_blocks: list[KVBlock] = field(default_factory=list)
    miss_block_indices: list[int] = field(default_factory=list)

    @property
    def matched_blocks(self) -> int:
        return len(self.hbm_blocks) + len(self.prefetching_blocks) + len(self.host_blocks)

    @property
    def hbm_hit_count(self) -> int:
        return len(self.hbm_blocks)

    @property
    def host_hit_count(self) -> int:
        return len(self.host_blocks) + len(self.prefetching_blocks)

    @property
    def miss_count(self) -> int:
        return len(self.miss_block_indices)


class PagedRadixKVPool:
    """Two-tier (HBM + Pinned Host DRAM) Paged KV Pool with O(1) LRU & Incremental Prefix Deltas."""

    def __init__(self, config: KVPoolConfig) -> None:
        self.config = config
        self.block_size = config.block_size
        self.hbm_capacity = config.hbm_blocks
        self.host_capacity = config.host_blocks

        self._free_hbm_slots: deque[int] = deque(range(config.hbm_blocks))
        self._free_host_slots: deque[int] = deque(range(config.host_blocks))

        self._next_block_id = 1
        self._blocks: dict[int, KVBlock] = {}
        self._prefix_index: dict[int, int] = {}  # prefix_hash -> block_id
        self._radix_children: dict[int | None, set[int]] = {None: set()}  # parent_hash -> child hashes

        # O(1) incremental eviction buckets & pinned tracker (eliminating O(N log N) scans!)
        self._hbm_pinned_ids: set[int] = set()
        self._evictable_hbm_leaf: OrderedDict[int, KVBlock] = OrderedDict()
        self._evictable_hbm_internal: OrderedDict[int, KVBlock] = OrderedDict()
        self._evictable_host_shadow: OrderedDict[int, KVBlock] = OrderedDict()
        self._evictable_host_only: OrderedDict[int, KVBlock] = OrderedDict()

        # Incremental control-plane prefix directory event stream: prefix_hash -> 'hbm' | 'host' | None
        self._published_prefix_tier: dict[int, str] = {}
        self._pending_prefix_deltas: dict[int, str | None] = {}

        # Active sequence block tables (ordered list of full + optional partial tail block IDs)
        self._seq_tables: dict[str, list[int]] = {}
        self._seq_tokens: dict[str, list[int]] = {}
        self._dma_in_flight: set[int] = set()

        # Monotonic counters for observability
        self.total_evictions_hbm = 0
        self.total_evictions_host = 0
        self.total_cow_forks = 0
        self.total_offloads_completed = 0
        self.total_prefetches_completed = 0

    # ------------------------------------------------------------------
    # O(1) Incremental Index Maintenance (Single Source of Truth)
    # ------------------------------------------------------------------
    def _is_leaf_radix_block(self, blk: KVBlock) -> bool:
        if blk.prefix_hash is None:
            return True
        return len(self._radix_children.get(blk.prefix_hash, ())) == 0

    def _effective_prefix_tier(self, blk: KVBlock) -> str | None:
        if blk.prefix_hash is None or blk.block_id not in self._blocks:
            return None
        if blk.has_valid_hbm or blk.tier == BlockTier.PREFETCHING:
            return "hbm"
        if blk.has_valid_host:
            return "host"
        return None

    def _emit_prefix_delta(self, prefix_hash: int | None, new_tier: str | None) -> None:
        if prefix_hash is None:
            return
        prev = self._published_prefix_tier.get(prefix_hash)
        if prev == new_tier:
            return
        if new_tier is None:
            self._published_prefix_tier.pop(prefix_hash, None)
            self._pending_prefix_deltas[prefix_hash] = None
        else:
            self._published_prefix_tier[prefix_hash] = new_tier
            self._pending_prefix_deltas[prefix_hash] = new_tier

    def _remove_block_from_indexes(self, block_id: int) -> None:
        self._hbm_pinned_ids.discard(block_id)
        self._evictable_hbm_leaf.pop(block_id, None)
        self._evictable_hbm_internal.pop(block_id, None)
        self._evictable_host_shadow.pop(block_id, None)
        self._evictable_host_only.pop(block_id, None)

    def _sync_block_state(self, blk: KVBlock, *, touch_lru: bool = False) -> None:
        """Synchronize a single block's O(1) eviction buckets, pinned set, and prefix delta."""
        bid = blk.block_id
        if bid not in self._blocks:
            self._remove_block_from_indexes(bid)
            return

        # 1. HBM pinned vs evictable leaf/internal buckets
        if blk.hbm_slot is not None and not blk.is_evictable_from_hbm:
            self._hbm_pinned_ids.add(bid)
            self._evictable_hbm_leaf.pop(bid, None)
            self._evictable_hbm_internal.pop(bid, None)
        elif blk.is_evictable_from_hbm:
            self._hbm_pinned_ids.discard(bid)
            if self._is_leaf_radix_block(blk):
                self._evictable_hbm_internal.pop(bid, None)
                if bid in self._evictable_hbm_leaf:
                    if touch_lru:
                        self._evictable_hbm_leaf.move_to_end(bid)
                else:
                    self._evictable_hbm_leaf[bid] = blk
            else:
                self._evictable_hbm_leaf.pop(bid, None)
                if bid in self._evictable_hbm_internal:
                    if touch_lru:
                        self._evictable_hbm_internal.move_to_end(bid)
                else:
                    self._evictable_hbm_internal[bid] = blk
        else:
            self._hbm_pinned_ids.discard(bid)
            self._evictable_hbm_leaf.pop(bid, None)
            self._evictable_hbm_internal.pop(bid, None)

        # 2. Host shadow vs host-only evictable buckets
        is_host_shadow = (
            blk.host_slot is not None
            and blk.has_valid_hbm
            and blk.tier != BlockTier.OFFLOADING
        )
        is_host_only = blk.host_slot is not None and (not is_host_shadow) and blk.is_evictable_from_host

        if is_host_shadow:
            self._evictable_host_only.pop(bid, None)
            if bid in self._evictable_host_shadow:
                if touch_lru:
                    self._evictable_host_shadow.move_to_end(bid)
            else:
                self._evictable_host_shadow[bid] = blk
        elif is_host_only:
            self._evictable_host_shadow.pop(bid, None)
            if bid in self._evictable_host_only:
                if touch_lru:
                    self._evictable_host_only.move_to_end(bid)
            else:
                self._evictable_host_only[bid] = blk
        else:
            self._evictable_host_shadow.pop(bid, None)
            self._evictable_host_only.pop(bid, None)

        # 3. Incremental router prefix directory delta
        self._emit_prefix_delta(blk.prefix_hash, self._effective_prefix_tier(blk))

    # ------------------------------------------------------------------
    # Pool pressure & introspection (all O(1)!)
    # ------------------------------------------------------------------
    @property
    def hbm_used_blocks(self) -> int:
        return self.hbm_capacity - len(self._free_hbm_slots)

    @property
    def host_used_blocks(self) -> int:
        return self.host_capacity - len(self._free_host_slots)

    @property
    def hbm_utilization(self) -> float:
        return self.hbm_used_blocks / max(self.hbm_capacity, 1)

    @property
    def host_utilization(self) -> float:
        return self.host_used_blocks / max(self.host_capacity, 1)

    @property
    def hbm_pinned_blocks(self) -> int:
        return len(self._hbm_pinned_ids)

    @property
    def hbm_pressure(self) -> float:
        """Effective memory pressure considering both pinned and total HBM occupancy."""
        pinned_ratio = self.hbm_pinned_blocks / max(self.hbm_capacity, 1)
        total_ratio = self.hbm_utilization
        return min(1.0, 0.7 * pinned_ratio + 0.3 * total_ratio)

    def hbm_evictable_count(self) -> int:
        return len(self._evictable_hbm_leaf) + len(self._evictable_hbm_internal)

    def get_block(self, block_id: int) -> KVBlock | None:
        return self._blocks.get(block_id)

    def radix_children_count(self, prefix_hash: int | None) -> int:
        """Return number of distinct child blocks branching off ``prefix_hash`` in the Radix tree."""
        if prefix_hash is None:
            return 0
        return len(self._radix_children.get(prefix_hash, ()))

    def get_sequence_blocks(self, seq_id: str) -> list[KVBlock]:
        ids = self._seq_tables.get(seq_id, [])
        return [self._blocks[bid] for bid in ids if bid in self._blocks]

    def get_sequence_tokens(self, seq_id: str) -> list[int]:
        return list(self._seq_tokens.get(seq_id, []))

    def drain_prefix_deltas(self) -> dict[int, str | None]:
        """Pop O(|delta|) prefix hash additions/tier-updates/deletions since the last drain."""
        if not self._pending_prefix_deltas:
            return {}
        deltas = self._pending_prefix_deltas
        self._pending_prefix_deltas = {}
        return deltas

    def prefix_hashes_snapshot(self) -> dict[int, str]:
        """Return full map of cached prefix_hash -> residency tier ('hbm' | 'host')."""
        return dict(self._published_prefix_tier)

    # ------------------------------------------------------------------
    # Radix Prefix Matching
    # ------------------------------------------------------------------
    def match_prefix(
        self,
        token_ids: list[int] | tuple[int, ...],
        *,
        precomputed_hashes: list[int] | None = None,
    ) -> PrefixMatchResult:
        """Match the longest contiguous causal prefix across HBM and Tier-2 Host DRAM."""
        hashes = (
            precomputed_hashes
            if precomputed_hashes is not None
            else compute_block_hashes(token_ids, self.block_size)
        )
        result = PrefixMatchResult(total_full_blocks=len(hashes))

        causal_broken = False
        for idx, ph in enumerate(hashes):
            if causal_broken:
                result.miss_block_indices.append(idx)
                continue
            bid = self._prefix_index.get(ph)
            if bid is None:
                causal_broken = True
                result.miss_block_indices.append(idx)
                continue
            blk = self._blocks[bid]
            expected_chunk = tuple(token_ids[idx * self.block_size : (idx + 1) * self.block_size])
            if blk.token_ids != expected_chunk:
                causal_broken = True
                result.miss_block_indices.append(idx)
                continue

            if blk.has_valid_hbm:
                result.hbm_blocks.append(blk)
            elif blk.tier == BlockTier.PREFETCHING:
                result.prefetching_blocks.append(blk)
            elif blk.has_valid_host:
                result.host_blocks.append(blk)
            else:
                causal_broken = True
                result.miss_block_indices.append(idx)

        return result

    # ------------------------------------------------------------------
    # O(1) Allocation, Eviction, Sequence Binding & CoW Forking
    # ------------------------------------------------------------------
    def _allocate_hbm_slot(self, now_ms: float, *, allow_demote_to_host: bool = False) -> int | None:
        if self._free_hbm_slots:
            return self._free_hbm_slots.popleft()

        # O(1) LRU eviction: prefer evicting leaf Radix blocks before shared internal prefixes
        victim: KVBlock | None = None
        if self._evictable_hbm_leaf:
            _, victim = self._evictable_hbm_leaf.popitem(last=False)
        elif self._evictable_hbm_internal:
            _, victim = self._evictable_hbm_internal.popitem(last=False)
        if victim is None:
            return None

        slot = victim.hbm_slot
        assert slot is not None

        if allow_demote_to_host and victim.is_full and victim.host_slot is None:
            host_slot = self._allocate_host_slot(now_ms)
            if host_slot is not None:
                victim.host_slot = host_slot

        victim.hbm_slot = None
        self.total_evictions_hbm += 1
        if victim.host_slot is not None:
            victim.tier = BlockTier.HOST_PINNED
            self._sync_block_state(victim, touch_lru=True)
        else:
            victim.tier = BlockTier.EVICTED
            self._unbind_prefix_block(victim)
        return slot

    def _allocate_host_slot(self, now_ms: float) -> int | None:
        if self._free_host_slots:
            return self._free_host_slots.popleft()

        # O(1) Host LRU eviction: reclaim clean redundant shadows first, then LRU HOST_PINNED
        victim: KVBlock | None = None
        if self._evictable_host_shadow:
            _, victim = self._evictable_host_shadow.popitem(last=False)
        elif self._evictable_host_only:
            _, victim = self._evictable_host_only.popitem(last=False)
        if victim is None:
            return None

        slot = victim.host_slot
        assert slot is not None
        victim.host_slot = None
        self.total_evictions_host += 1
        if victim.hbm_slot is None:
            victim.tier = BlockTier.EVICTED
            self._unbind_prefix_block(victim)
        else:
            self._sync_block_state(victim, touch_lru=False)
        return slot

    def _register_prefix_block(self, block: KVBlock) -> None:
        if block.prefix_hash is None:
            return
        self._prefix_index[block.prefix_hash] = block.block_id
        parent_children = self._radix_children.setdefault(block.parent_hash, set())
        parent_was_leaf = len(parent_children) == 0
        parent_children.add(block.prefix_hash)
        self._radix_children.setdefault(block.prefix_hash, set())
        if parent_was_leaf and block.parent_hash is not None:
            pbid = self._prefix_index.get(block.parent_hash)
            if pbid is not None and pbid in self._blocks:
                self._sync_block_state(self._blocks[pbid], touch_lru=False)
        self._sync_block_state(block, touch_lru=False)

    def _unbind_prefix_block(self, block: KVBlock) -> None:
        """Remove a block from the Radix prefix index cleanly to prevent stale hash hits."""
        ph = block.prefix_hash
        self._remove_block_from_indexes(block.block_id)
        self._blocks.pop(block.block_id, None)
        if ph is not None:
            if self._prefix_index.get(ph) == block.block_id:
                del self._prefix_index[ph]
                self._emit_prefix_delta(ph, None)
            parent_children = self._radix_children.get(block.parent_hash)
            if parent_children is not None:
                parent_children.discard(ph)
                if not parent_children and block.parent_hash is not None:
                    pbid = self._prefix_index.get(block.parent_hash)
                    if pbid is not None and pbid in self._blocks:
                        self._sync_block_state(self._blocks[pbid], touch_lru=False)
            if ph in self._radix_children and not self._radix_children[ph]:
                del self._radix_children[ph]

    def can_fit_hbm(self, required_new_blocks: int) -> bool:
        """O(1) check whether ``required_new_blocks`` HBM slots are immediately available or evictable."""
        return (len(self._free_hbm_slots) + self.hbm_evictable_count()) >= required_new_blocks

    def attach_sequence(
        self,
        seq_id: str,
        token_ids: list[int],
        now_ms: float,
        *,
        precomputed_hashes: list[int] | None = None,
        allow_demote_to_host: bool = False,
    ) -> tuple[bool, PrefixMatchResult, list[KVBlock]]:
        """Attach or extend a sequence in the Radix pool, allocating HBM slots for misses."""
        self.advance_dma(now_ms)
        if seq_id in self._seq_tables:
            self._detach_active_only(seq_id)

        hashes = (
            precomputed_hashes
            if precomputed_hashes is not None
            else compute_block_hashes(token_ids, self.block_size)
        )
        match = self.match_prefix(token_ids, precomputed_hashes=hashes)
        rem_tokens = len(token_ids) % self.block_size
        needs_partial = rem_tokens > 0

        needed_hbm = len(match.miss_block_indices) + len(match.host_blocks) + (1 if needs_partial else 0)
        evictable_promoted = sum(1 for blk in match.hbm_blocks if blk.is_evictable_from_hbm)
        available_for_new = len(self._free_hbm_slots) + (self.hbm_evictable_count() - evictable_promoted)
        if available_for_new < needed_hbm:
            return False, match, []

        seq_block_ids: list[int] = []
        newly_allocated: list[KVBlock] = []

        # 1. Bind HBM-hit blocks (sync BEFORE allocating new slots so they cannot be self-evicted!)
        for blk in match.hbm_blocks:
            if blk.tier == BlockTier.OFFLOADING:
                if blk.host_slot is not None:
                    self._free_host_slots.append(blk.host_slot)
                    blk.host_slot = None
                self._dma_in_flight.discard(blk.block_id)
            blk.tier = BlockTier.HBM_ACTIVE
            blk.active_seqs.add(seq_id)
            blk.ref_count += 1
            blk.last_access_ms = now_ms
            blk.reuse_hits += 1
            self._sync_block_state(blk, touch_lru=True)
            seq_block_ids.append(blk.block_id)

        # 2. Bind currently-prefetching blocks
        for blk in match.prefetching_blocks:
            blk.active_seqs.add(seq_id)
            blk.ref_count += 1
            blk.last_access_ms = now_ms
            blk.reuse_hits += 1
            self._sync_block_state(blk, touch_lru=True)
            seq_block_ids.append(blk.block_id)

        # 3. Promote Host-resident blocks into HBM
        for blk in match.host_blocks:
            slot = self._allocate_hbm_slot(now_ms, allow_demote_to_host=allow_demote_to_host)
            assert slot is not None
            blk.hbm_slot = slot
            blk.tier = BlockTier.HBM_ACTIVE
            blk.active_seqs.add(seq_id)
            blk.ref_count += 1
            blk.last_access_ms = now_ms
            blk.reuse_hits += 1
            self._sync_block_state(blk, touch_lru=True)
            seq_block_ids.append(blk.block_id)

        # 4. Allocate fresh HBM blocks for missed full blocks
        for idx in match.miss_block_indices:
            slot = self._allocate_hbm_slot(now_ms, allow_demote_to_host=allow_demote_to_host)
            assert slot is not None
            ph = hashes[idx]
            parent_hash = hashes[idx - 1] if idx > 0 else None
            chunk = tuple(token_ids[idx * self.block_size : (idx + 1) * self.block_size])
            blk = KVBlock(
                block_id=self._next_block_id,
                block_size=self.block_size,
                prefix_hash=ph,
                parent_hash=parent_hash,
                token_ids=chunk,
                tier=BlockTier.HBM_ACTIVE,
                hbm_slot=slot,
                ref_count=1,
                active_seqs={seq_id},
                created_ms=now_ms,
                last_access_ms=now_ms,
            )
            self._next_block_id += 1
            self._blocks[blk.block_id] = blk
            self._register_prefix_block(blk)
            seq_block_ids.append(blk.block_id)
            newly_allocated.append(blk)

        # 5. Allocate private partial tail block if needed
        if needs_partial:
            slot = self._allocate_hbm_slot(now_ms, allow_demote_to_host=allow_demote_to_host)
            assert slot is not None
            tail_start = len(hashes) * self.block_size
            tail_chunk = tuple(token_ids[tail_start:])
            parent_hash = hashes[-1] if hashes else None
            blk = KVBlock(
                block_id=self._next_block_id,
                block_size=self.block_size,
                prefix_hash=None,
                parent_hash=parent_hash,
                token_ids=tail_chunk,
                tier=BlockTier.HBM_ACTIVE,
                hbm_slot=slot,
                ref_count=1,
                active_seqs={seq_id},
                created_ms=now_ms,
                last_access_ms=now_ms,
            )
            self._next_block_id += 1
            self._blocks[blk.block_id] = blk
            self._sync_block_state(blk, touch_lru=True)
            seq_block_ids.append(blk.block_id)
            newly_allocated.append(blk)

        self._seq_tables[seq_id] = seq_block_ids
        self._seq_tokens[seq_id] = list(token_ids)
        return True, match, newly_allocated

    def append_tokens(
        self,
        seq_id: str,
        new_tokens: list[int],
        now_ms: float,
        *,
        allow_demote_to_host: bool = False,
    ) -> bool:
        """Append decoded or jump-forward tokens to an active sequence, sealing full blocks."""
        if not new_tokens:
            return True
        if seq_id not in self._seq_tables:
            ok, _, _ = self.attach_sequence(
                seq_id, new_tokens, now_ms, allow_demote_to_host=allow_demote_to_host
            )
            return ok

        cur_tokens = self._seq_tokens[seq_id]
        block_ids = self._seq_tables[seq_id]

        for tok in new_tokens:
            cur_tokens.append(tok)
            tail = self._blocks[block_ids[-1]] if block_ids else None

            if tail is None or tail.is_full:
                slot = self._allocate_hbm_slot(now_ms, allow_demote_to_host=allow_demote_to_host)
                if slot is None:
                    cur_tokens.pop()
                    return False
                parent_hash = tail.prefix_hash if tail is not None else None
                new_blk = KVBlock(
                    block_id=self._next_block_id,
                    block_size=self.block_size,
                    prefix_hash=None,
                    parent_hash=parent_hash,
                    token_ids=(tok,),
                    tier=BlockTier.HBM_ACTIVE,
                    hbm_slot=slot,
                    ref_count=1,
                    active_seqs={seq_id},
                    created_ms=now_ms,
                    last_access_ms=now_ms,
                )
                self._next_block_id += 1
                self._blocks[new_blk.block_id] = new_blk
                self._sync_block_state(new_blk, touch_lru=True)
                block_ids.append(new_blk.block_id)
                tail = new_blk
            else:
                if tail.ref_count > 1:
                    slot = self._allocate_hbm_slot(now_ms, allow_demote_to_host=allow_demote_to_host)
                    if slot is None:
                        cur_tokens.pop()
                        return False
                    tail.ref_count -= 1
                    tail.active_seqs.discard(seq_id)
                    self._sync_block_state(tail, touch_lru=False)
                    cow_blk = KVBlock(
                        block_id=self._next_block_id,
                        block_size=self.block_size,
                        prefix_hash=None,
                        parent_hash=tail.parent_hash,
                        token_ids=tail.token_ids + (tok,),
                        tier=BlockTier.HBM_ACTIVE,
                        hbm_slot=slot,
                        ref_count=1,
                        active_seqs={seq_id},
                        created_ms=now_ms,
                        last_access_ms=now_ms,
                    )
                    self._next_block_id += 1
                    self._blocks[cow_blk.block_id] = cow_blk
                    self._sync_block_state(cow_blk, touch_lru=True)
                    block_ids[-1] = cow_blk.block_id
                    tail = cow_blk
                else:
                    tail.token_ids = tail.token_ids + (tok,)
                    tail.last_access_ms = now_ms

            if len(tail.token_ids) == self.block_size and tail.prefix_hash is None:
                ph = compute_next_block_hash(tail.parent_hash, tail.token_ids)
                existing_bid = self._prefix_index.get(ph)
                if existing_bid is not None and existing_bid != tail.block_id:
                    existing = self._blocks[existing_bid]
                    if existing.has_valid_hbm and existing.token_ids == tail.token_ids:
                        if tail.hbm_slot is not None:
                            self._free_hbm_slots.append(tail.hbm_slot)
                            tail.hbm_slot = None
                        self._remove_block_from_indexes(tail.block_id)
                        self._blocks.pop(tail.block_id, None)
                        existing.tier = BlockTier.HBM_ACTIVE
                        existing.active_seqs.add(seq_id)
                        existing.ref_count += 1
                        existing.last_access_ms = now_ms
                        self._sync_block_state(existing, touch_lru=True)
                        block_ids[-1] = existing.block_id
                        continue
                tail.prefix_hash = ph
                self._register_prefix_block(tail)

        return True

    def fork_sequence(self, src_seq_id: str, dst_seq_id: str, now_ms: float) -> bool:
        """Zero-copy Copy-on-Write fork for parallel agent branches / Best-of-N trajectories."""
        if src_seq_id not in self._seq_tables:
            return False
        src_ids = self._seq_tables[src_seq_id]
        dst_ids: list[int] = []
        for bid in src_ids:
            blk = self._blocks[bid]
            if blk.is_full:
                blk.ref_count += 1
                blk.active_seqs.add(dst_seq_id)
                blk.last_access_ms = now_ms
                self._sync_block_state(blk, touch_lru=True)
                dst_ids.append(bid)
            else:
                slot = self._allocate_hbm_slot(now_ms)
                if slot is None:
                    for prev_bid in dst_ids:
                        pblk = self._blocks[prev_bid]
                        pblk.ref_count -= 1
                        pblk.active_seqs.discard(dst_seq_id)
                        self._sync_block_state(pblk, touch_lru=False)
                    return False
                cow = KVBlock(
                    block_id=self._next_block_id,
                    block_size=self.block_size,
                    prefix_hash=None,
                    parent_hash=blk.parent_hash,
                    token_ids=blk.token_ids,
                    tier=BlockTier.HBM_ACTIVE,
                    hbm_slot=slot,
                    ref_count=1,
                    active_seqs={dst_seq_id},
                    created_ms=now_ms,
                    last_access_ms=now_ms,
                )
                self._next_block_id += 1
                self._blocks[cow.block_id] = cow
                self._sync_block_state(cow, touch_lru=True)
                dst_ids.append(cow.block_id)

        self._seq_tables[dst_seq_id] = dst_ids
        self._seq_tokens[dst_seq_id] = list(self._seq_tokens[src_seq_id])
        self.total_cow_forks += 1
        return True

    def detach_active_for_pause(self, seq_id: str) -> tuple[list[KVBlock], list[KVBlock]]:
        """Detach active compute ownership when a sequence pauses for tool I/O.

        Updates incremental O(1) eviction buckets cleanly and returns ``(full_blocks, partial_blocks)``.
        """
        blocks = self.get_sequence_blocks(seq_id)
        full_blocks = [b for b in blocks if b.is_full]
        partial_blocks = [b for b in blocks if not b.is_full]

        for b in blocks:
            b.active_seqs.discard(seq_id)
            b.ref_count = max(0, b.ref_count - 1)
            if (
                b.ref_count == 0
                and not b.active_seqs
                and b.hbm_slot is not None
                and b.tier == BlockTier.HBM_ACTIVE
            ):
                b.tier = BlockTier.HBM_PINNED if b.lease_holders else BlockTier.HBM_EVICTABLE
            self._sync_block_state(b, touch_lru=False)

        for pb in partial_blocks:
            if pb.ref_count == 0 and not pb.active_seqs and not pb.lease_holders:
                self.force_evict_block(pb.block_id)

        return full_blocks, partial_blocks

    def _detach_active_only(self, seq_id: str) -> None:
        ids = self._seq_tables.pop(seq_id, [])
        self._seq_tokens.pop(seq_id, None)
        for bid in ids:
            blk = self._blocks.get(bid)
            if blk is None:
                continue
            blk.active_seqs.discard(seq_id)
            blk.ref_count = max(0, blk.ref_count - 1)
            if blk.ref_count == 0 and not blk.active_seqs:
                if blk.lease_holders:
                    if blk.hbm_slot is not None and blk.tier == BlockTier.HBM_ACTIVE:
                        blk.tier = BlockTier.HBM_PINNED
                    self._sync_block_state(blk, touch_lru=False)
                else:
                    if not blk.is_full:
                        if blk.hbm_slot is not None:
                            self._free_hbm_slots.append(blk.hbm_slot)
                            blk.hbm_slot = None
                        if blk.host_slot is not None:
                            self._free_host_slots.append(blk.host_slot)
                            blk.host_slot = None
                        blk.tier = BlockTier.EVICTED
                        self._remove_block_from_indexes(bid)
                        self._blocks.pop(bid, None)
                    else:
                        if blk.hbm_slot is not None and blk.tier == BlockTier.HBM_ACTIVE:
                            blk.tier = BlockTier.HBM_EVICTABLE
                        self._sync_block_state(blk, touch_lru=False)
            else:
                self._sync_block_state(blk, touch_lru=False)

    def release_sequence(
        self,
        seq_id: str,
        *,
        keep_in_radix_cache: bool = True,
        release_leases: bool = True,
    ) -> int:
        """Release sequence ownership of blocks (called on completion or branch pruning)."""
        ids = self._seq_tables.pop(seq_id, [])
        self._seq_tokens.pop(seq_id, None)
        reclaimed = 0
        for bid in ids:
            blk = self._blocks.get(bid)
            if blk is None:
                continue
            blk.active_seqs.discard(seq_id)
            if release_leases:
                blk.lease_holders.discard(seq_id)
            blk.ref_count = max(0, blk.ref_count - 1)
            if blk.ref_count == 0 and not blk.active_seqs and not blk.lease_holders:
                is_shared_radix_node = blk.is_full and (
                    blk.reuse_hits >= 1
                    or bool(self._radix_children.get(blk.prefix_hash))
                )
                if (not keep_in_radix_cache and not is_shared_radix_node) or not blk.is_full:
                    self._dma_in_flight.discard(bid)
                    if blk.hbm_slot is not None:
                        self._free_hbm_slots.append(blk.hbm_slot)
                        blk.hbm_slot = None
                        reclaimed += 1
                    if blk.host_slot is not None:
                        self._free_host_slots.append(blk.host_slot)
                        blk.host_slot = None
                    blk.tier = BlockTier.EVICTED
                    self._unbind_prefix_block(blk)
                else:
                    if blk.hbm_slot is not None and blk.tier in (
                        BlockTier.HBM_ACTIVE,
                        BlockTier.HBM_PINNED,
                    ):
                        blk.tier = BlockTier.HBM_EVICTABLE
                        reclaimed += 1
                    self._sync_block_state(blk, touch_lru=False)
            else:
                self._sync_block_state(blk, touch_lru=False)
        return reclaimed

    # ------------------------------------------------------------------
    # Tier Transitions (Pin / Offload D2H / Prefetch H2D / Force Evict)
    # ------------------------------------------------------------------
    def pin_block_for_lease(self, block_id: int, lease_id: str, now_ms: float) -> bool:
        blk = self._blocks.get(block_id)
        if blk is None or not blk.has_valid_hbm:
            return False
        blk.lease_holders.add(lease_id)
        if blk.tier == BlockTier.HBM_EVICTABLE:
            blk.tier = BlockTier.HBM_PINNED
        blk.last_access_ms = now_ms
        self._sync_block_state(blk, touch_lru=True)
        return True

    def unpin_block_lease(self, block_id: int, lease_id: str) -> None:
        blk = self._blocks.get(block_id)
        if blk is None:
            return
        blk.lease_holders.discard(lease_id)
        if (
            not blk.lease_holders
            and not blk.active_seqs
            and blk.ref_count == 0
            and blk.tier == BlockTier.HBM_PINNED
            and blk.hbm_slot is not None
        ):
            blk.tier = BlockTier.HBM_EVICTABLE
        self._sync_block_state(blk, touch_lru=False)

    def begin_offload(
        self,
        block_id: int,
        lease_id: str,
        now_ms: float,
        dma_duration_ms: float,
    ) -> bool:
        """Start async D2H DMA copy from HBM to Tier-2 Pinned Host DRAM."""
        blk = self._blocks.get(block_id)
        if blk is None or not blk.is_full:
            return False
        if blk.tier in (BlockTier.HOST_PINNED, BlockTier.OFFLOADING):
            blk.lease_holders.add(lease_id)
            self._sync_block_state(blk, touch_lru=False)
            return True
        if not blk.has_valid_hbm or blk.active_seqs:
            return False

        host_slot = blk.host_slot
        if host_slot is None:
            host_slot = self._allocate_host_slot(now_ms)
            if host_slot is None:
                return False
            blk.host_slot = host_slot

        blk.lease_holders.add(lease_id)
        blk.tier = BlockTier.OFFLOADING
        blk.dma_start_ms = now_ms
        blk.dma_ready_at_ms = now_ms + max(0.0, dma_duration_ms)
        blk.last_access_ms = now_ms
        self._dma_in_flight.add(block_id)
        self._sync_block_state(blk, touch_lru=True)
        return True

    def begin_prefetch(
        self,
        block_id: int,
        seq_id: str,
        now_ms: float,
        dma_duration_ms: float,
    ) -> bool:
        """Start async H2D DMA prefetch from Tier-2 Host DRAM back into HBM."""
        blk = self._blocks.get(block_id)
        if blk is None or blk.tier != BlockTier.HOST_PINNED or blk.host_slot is None:
            return False
        hbm_slot = self._allocate_hbm_slot(now_ms)
        if hbm_slot is None:
            return False
        blk.hbm_slot = hbm_slot
        blk.tier = BlockTier.PREFETCHING
        blk.dma_start_ms = now_ms
        blk.dma_ready_at_ms = now_ms + max(0.0, dma_duration_ms)
        blk.prefetched_for_seq = seq_id
        blk.last_access_ms = now_ms
        self._dma_in_flight.add(block_id)
        self._sync_block_state(blk, touch_lru=True)
        return True

    def force_evict_block(self, block_id: int, *, evict_host: bool = False) -> bool:
        """Explicitly evict a block from HBM (and optionally Host DRAM)."""
        blk = self._blocks.get(block_id)
        if blk is None or blk.active_seqs or blk.ref_count > 0:
            return False
        self._dma_in_flight.discard(block_id)
        if blk.hbm_slot is not None:
            self._free_hbm_slots.append(blk.hbm_slot)
            blk.hbm_slot = None
            self.total_evictions_hbm += 1
        if evict_host and blk.host_slot is not None:
            self._free_host_slots.append(blk.host_slot)
            blk.host_slot = None
            self.total_evictions_host += 1
        if blk.host_slot is not None:
            blk.tier = BlockTier.HOST_PINNED
            self._sync_block_state(blk, touch_lru=False)
        else:
            blk.tier = BlockTier.EVICTED
            self._unbind_prefix_block(blk)
        return True

    def advance_dma(self, now_ms: float) -> tuple[int, int]:
        """Complete all in-flight D2H offloads and H2D prefetches ready by ``now_ms``."""
        if not self._dma_in_flight:
            return 0, 0
        completed_offloads = 0
        completed_prefetches = 0
        for bid in list(self._dma_in_flight):
            blk = self._blocks.get(bid)
            if blk is None or blk.tier not in (BlockTier.OFFLOADING, BlockTier.PREFETCHING):
                self._dma_in_flight.discard(bid)
                continue
            if blk.tier == BlockTier.OFFLOADING and now_ms >= blk.dma_ready_at_ms:
                if blk.hbm_slot is not None:
                    self._free_hbm_slots.append(blk.hbm_slot)
                    blk.hbm_slot = None
                blk.tier = BlockTier.HOST_PINNED
                self._dma_in_flight.discard(bid)
                self._sync_block_state(blk, touch_lru=True)
                self.total_offloads_completed += 1
                completed_offloads += 1
            elif blk.tier == BlockTier.PREFETCHING and now_ms >= blk.dma_ready_at_ms:
                if blk.active_seqs:
                    blk.tier = BlockTier.HBM_ACTIVE
                elif blk.lease_holders:
                    blk.tier = BlockTier.HBM_PINNED
                else:
                    blk.tier = BlockTier.HBM_EVICTABLE
                self._dma_in_flight.discard(bid)
                self._sync_block_state(blk, touch_lru=True)
                self.total_prefetches_completed += 1
                completed_prefetches += 1
        return completed_offloads, completed_prefetches

    # ------------------------------------------------------------------
    # Observability Snapshots & Rigorous Invariant Verification
    # ------------------------------------------------------------------
    def tier_breakdown(self) -> dict[str, int]:
        counts = {tier.value: 0 for tier in BlockTier}
        for blk in self._blocks.values():
            counts[blk.tier.value] += 1
        counts["hbm_free"] = len(self._free_hbm_slots)
        counts["host_free"] = len(self._free_host_slots)
        return counts

    def slot_heatmap(self) -> dict[str, list[str]]:
        """Return per-slot residency state arrays for live HBM & Host DRAM heatmaps."""
        hbm_map = ["free"] * self.hbm_capacity
        host_map = ["free"] * self.host_capacity
        for blk in self._blocks.values():
            if blk.hbm_slot is not None and 0 <= blk.hbm_slot < self.hbm_capacity:
                hbm_map[blk.hbm_slot] = blk.tier.value
            if blk.host_slot is not None and 0 <= blk.host_slot < self.host_capacity:
                host_map[blk.host_slot] = blk.tier.value
        return {"hbm": hbm_map, "host": host_map}

    def inspect_radix_tree(self, max_nodes: int = 80) -> list[dict[str, Any]]:
        """Export live Radix Prefix Tree nodes for dashboard visualization."""
        nodes: list[dict[str, Any]] = []
        for ph, bid in list(self._prefix_index.items())[:max_nodes]:
            blk = self._blocks.get(bid)
            if blk is None:
                continue
            nodes.append(
                {
                    "block_id": blk.block_id,
                    "prefix_hash": f"{ph:016x}"[:10],
                    "parent_hash": f"{blk.parent_hash:016x}"[:10] if blk.parent_hash is not None else "ROOT",
                    "tier": blk.tier.value,
                    "ref_count": blk.ref_count,
                    "lease_count": len(blk.lease_holders),
                    "reuse_hits": blk.reuse_hits,
                    "children_count": len(self._radix_children.get(ph, ())),
                }
            )
        return nodes

    def verify_invariants(self) -> None:
        """Assert all physical slot, Radix prefix, O(1) LRU bucket, and incremental counter invariants."""
        seen_hbm: set[int] = set()
        seen_host: set[int] = set()
        expected_pinned: set[int] = set()
        expected_evict_leaf: set[int] = set()
        expected_evict_internal: set[int] = set()
        expected_host_shadow: set[int] = set()
        expected_host_only: set[int] = set()

        for bid, blk in self._blocks.items():
            assert blk.block_id == bid
            if blk.hbm_slot is not None:
                assert blk.hbm_slot not in seen_hbm, f"Duplicate HBM slot {blk.hbm_slot}"
                assert blk.hbm_slot not in self._free_hbm_slots, f"Slot {blk.hbm_slot} both live and free"
                seen_hbm.add(blk.hbm_slot)
                if blk.is_evictable_from_hbm:
                    if self._is_leaf_radix_block(blk):
                        expected_evict_leaf.add(bid)
                    else:
                        expected_evict_internal.add(bid)
                else:
                    expected_pinned.add(bid)
            if blk.host_slot is not None:
                assert blk.host_slot not in seen_host, f"Duplicate Host slot {blk.host_slot}"
                assert blk.host_slot not in self._free_host_slots, f"Host slot {blk.host_slot} both live and free"
                seen_host.add(blk.host_slot)
                if blk.has_valid_hbm and blk.tier != BlockTier.OFFLOADING:
                    expected_host_shadow.add(bid)
                elif blk.is_evictable_from_host:
                    expected_host_only.add(bid)

        assert len(seen_hbm) + len(self._free_hbm_slots) == self.hbm_capacity
        assert len(seen_host) + len(self._free_host_slots) == self.host_capacity
        assert self._hbm_pinned_ids == expected_pinned, "Incremental hbm_pinned_ids drifted!"
        assert set(self._evictable_hbm_leaf.keys()) == expected_evict_leaf, "HBM leaf LRU bucket drifted!"
        assert set(self._evictable_hbm_internal.keys()) == expected_evict_internal, "HBM internal LRU bucket drifted!"
        assert set(self._evictable_host_shadow.keys()) == expected_host_shadow, "Host shadow LRU bucket drifted!"
        assert set(self._evictable_host_only.keys()) == expected_host_only, "Host-only LRU bucket drifted!"

        for ph, bid in self._prefix_index.items():
            assert bid in self._blocks, f"Stale prefix_hash {ph} -> missing block {bid}"
            assert self._blocks[bid].prefix_hash == ph
