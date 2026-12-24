"""Physical KV block descriptors, residency tier state machine, and chained block hashing."""

from __future__ import annotations

import hashlib
import struct
from dataclasses import dataclass, field
from enum import Enum


class BlockTier(str, Enum):
    """Physical residency state of a single paged KV cache block."""

    HBM_ACTIVE = "hbm_active"  # Owned by an actively running prefill/decode sequence
    HBM_PINNED = "hbm_pinned"  # Leased in HBM during a short tool pause or hot shared prefix
    HBM_EVICTABLE = "hbm_evictable"  # Cached in HBM, eligible for LRU eviction or demotion
    OFFLOADING = "offloading"  # Async D2H DMA copy in progress (still valid in HBM until complete)
    HOST_PINNED = "host_pinned"  # Resident in Tier-2 Pinned Host DRAM (HBM slot freed)
    PREFETCHING = "prefetching"  # Async H2D DMA copy in progress (valid in Host DRAM)
    EVICTED = "evicted"  # Dropped from both HBM and Host DRAM; requires recomputation


def compute_next_block_hash(parent_hash: int | None, chunk: list[int] | tuple[int, ...]) -> int:
    """Compute chained 64-bit blake2b prefix hash for a single newly sealed block in O(block_size)."""
    parent_digest = (
        b"\x00" * 8 if parent_hash is None else parent_hash.to_bytes(8, "little")
    )
    h = hashlib.blake2b(digest_size=8)
    h.update(parent_digest)
    h.update(struct.pack(f"<{len(chunk)}q", *chunk))
    return int.from_bytes(h.digest(), "little")


def compute_block_hashes(token_ids: list[int] | tuple[int, ...], block_size: int) -> list[int]:
    """Compute chained 64-bit blake2b prefix hashes for every full block boundary.

    Chaining guarantees that two identical token chunks at different prefix positions
    produce distinct hashes, matching vLLM/SGLang prefix-cache semantics.
    """
    if block_size <= 0:
        raise ValueError("block_size must be positive")
    num_full_blocks = len(token_ids) // block_size
    hashes: list[int] = []
    parent_hash: int | None = None
    for blk_idx in range(num_full_blocks):
        start = blk_idx * block_size
        chunk = token_ids[start : start + block_size]
        ph = compute_next_block_hash(parent_hash, chunk)
        hashes.append(ph)
        parent_hash = ph
    return hashes


@dataclass
class KVBlock:
    """Metadata and state machine for one paged KV cache block."""

    block_id: int
    block_size: int
    prefix_hash: int | None  # None for unsealed partial tail blocks
    parent_hash: int | None
    token_ids: tuple[int, ...]
    tier: BlockTier = BlockTier.HBM_ACTIVE
    hbm_slot: int | None = None
    host_slot: int | None = None
    ref_count: int = 0
    lease_holders: set[str] = field(default_factory=set)
    active_seqs: set[str] = field(default_factory=set)
    created_ms: float = 0.0
    last_access_ms: float = 0.0
    dma_start_ms: float = 0.0
    dma_ready_at_ms: float = 0.0
    reuse_hits: int = 0
    prefetched_for_seq: str | None = None

    @property
    def is_full(self) -> bool:
        return len(self.token_ids) == self.block_size and self.prefix_hash is not None

    @property
    def has_valid_hbm(self) -> bool:
        return self.hbm_slot is not None and self.tier in (
            BlockTier.HBM_ACTIVE,
            BlockTier.HBM_PINNED,
            BlockTier.HBM_EVICTABLE,
            BlockTier.OFFLOADING,
        )

    @property
    def has_valid_host(self) -> bool:
        return self.host_slot is not None and self.tier in (
            BlockTier.HOST_PINNED,
            BlockTier.PREFETCHING,
        )

    @property
    def is_pinned_in_hbm(self) -> bool:
        return bool(self.active_seqs) or bool(self.lease_holders) or self.tier in (
            BlockTier.HBM_ACTIVE,
            BlockTier.HBM_PINNED,
            BlockTier.OFFLOADING,
            BlockTier.PREFETCHING,
        )

    @property
    def is_evictable_from_hbm(self) -> bool:
        return (
            self.hbm_slot is not None
            and self.tier == BlockTier.HBM_EVICTABLE
            and not self.active_seqs
            and not self.lease_holders
            and self.ref_count == 0
        )

    @property
    def is_evictable_from_host(self) -> bool:
        return (
            self.host_slot is not None
            and self.tier == BlockTier.HOST_PINNED
            and not self.lease_holders
            and self.ref_count == 0
        )
