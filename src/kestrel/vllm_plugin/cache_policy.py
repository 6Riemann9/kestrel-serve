"""Out-of-tree vLLM V1 ``CachePolicy`` plugin for Tool-RTT-aware Agent KV Offloading.

Loaded directly by **unmodified official ``vllm serve``** (vLLM >= 0.35.0) via::

    vllm serve Qwen/Qwen2.5-7B-Instruct \\
      --enable-prefix-caching \\
      --kv-transfer-config '{
        "kv_connector": "OffloadingConnector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": {
          "cpu_bytes_to_use": 8589934592,
          "eviction_policy": "KestrelToolAwarePolicy",
          "cache_policy_module_path": "kestrel.vllm_plugin.cache_policy"
        }
      }'

Why this beats vLLM's default ``lru`` / ``arc`` CPU offload policies on multi-tenant Agent traffic:
  1. **Zero-pollution tiering**: One-shot / completed sessions (Class 0: ``ephemeral`` or released
     upon ``finish_reason="stop"``) are always evicted BEFORE active multi-turn Agents waiting on
     external tool calls (Class 2: Tool-RTT lease protected).
  2. **Dynamic TTL Lease Protection (with O(log N) lazy expiry heap)**: Multi-turn Agent chunks
     receive a per-session lease window derived from the proxy's online per-tool RTT quantiles
     (``kv_transfer_params["kestrel_lease_ttl_s"]``). Expired leases automatically demote to
     Class 1 (normal LRU) so crashed/abandoned clients never leak CPU RAM.
  3. **Immediate Dead-Session Reclamation**: When an Agent finishes its final answer, the proxy
     piggybacks ``kv_transfer_params["kestrel_release_sessions"]`` on the next request, immediately
     demoting completed private chunks to Class 0 while keeping shared system-prompt prefixes
     protected if any other live Agent session still holds a lease on them.
  4. **Native ``RetentionLeases`` Compatibility**: Respects vLLM's built-in ``chunk.retained``
     (``cpu.retain`` / ``cpu.release``) alongside Kestrel's HTTP-accessible ``kv_transfer_params``.
"""

from __future__ import annotations

import heapq
import time
from collections import OrderedDict
from collections.abc import Iterable, Sequence
from typing import Any

try:
    from vllm.v1.kv_offload.base import OffloadKey, ReqContext
    from vllm.v1.kv_offload.cpu.policies.base import (
        CachePolicy,
        ChunkStatus,
        order_request_keys,
    )

    HAS_VLLM = True
except ImportError:  # pragma: no cover - local CPU tests without vLLM installed
    HAS_VLLM = False
    OffloadKey = Any  # type: ignore[misc, assignment]
    ReqContext = Any  # type: ignore[misc, assignment]

    class ChunkStatus:  # type: ignore[no-redef]
        """Minimal stand-in matching vLLM's ``ChunkStatus`` for local unit tests."""

        def __init__(self, chunk_id: int) -> None:
            self.ref_cnt: int = -1
            self.lease_cnt: int = 0
            self.chunk_id: int = chunk_id
            self.ready_time: float = 0.0
            self.last_demand_time: float = 0.0
            self.ever_used: bool = False

        @property
        def retained(self) -> bool:
            return self.lease_cnt > 0

        @property
        def is_ready(self) -> bool:
            return self.ref_cnt >= 0

    class CachePolicy:  # type: ignore[no-redef]
        """Minimal stand-in matching vLLM's ``CachePolicy`` ABC for local unit tests."""

        def __init__(self, cache_capacity: int) -> None:
            self.cache_capacity = cache_capacity

    def order_request_keys(
        key_groups: Sequence[Sequence[Any]], req_context: Any
    ) -> list[Any]:
        keys = [key for group in key_groups for key in group]
        positions = {}
        get_pos = getattr(req_context, "get_offload_key_position", None)
        if callable(get_pos):
            for key in keys:
                pos = get_pos(key)
                if pos is not None:
                    positions[key] = pos
        if len(positions) == len(keys):
            keys.sort(key=positions.__getitem__)
        return keys


# Eviction class ordering: 0 is evicted FIRST, 2 is evicted LAST (fallback only).
_CLASS_EPHEMERAL = 0  # One-shot traffic or explicitly released/completed sessions
_CLASS_NORMAL = 1  # Standard LRU (no active lease or expired lease)
_CLASS_LEASED = 2  # Active Tool-RTT-protected Agent session (or native vLLM chunk.retained)

MAX_ACTIVE_SESSIONS = 64_000
MAX_LEASE_TTL_S = 1800.0


class KestrelToolAwarePolicy(CachePolicy):
    """3-tier Tool-RTT lease-aware CPU KV eviction policy for official vLLM V1 ``OffloadingConnector``.

    Strict contract guarantees required by ``CPUOffloadingManager``:
      - Only chunks with ``ref_cnt == 0`` reside in the evictable tier buckets.
      - ``evict(n, protected)`` is 100% atomic: returns ``None`` with zero mutation if fewer than
        ``n`` eligible (non-protected, ``ref_cnt == 0``) chunks exist.
      - Prefix-aware ordering within each tier: when a request finishes, keys are touched in
        reverse prefix order (tail -> head) so shallow/shared prefix blocks stay warmer than
        deep private suffix blocks.
    """

    def __init__(self, cache_capacity: int) -> None:
        super().__init__(cache_capacity)
        self.chunks: dict[OffloadKey, ChunkStatus] = {}
        # key -> current bucket class (0, 1, 2) ONLY while chunk is evictable (ref_cnt == 0)
        self._evictable_class: dict[OffloadKey, int] = {}
        # OrderedDict per eviction class: oldest (LRU / lowest priority) at front -> pop from front
        self._buckets: tuple[OrderedDict[OffloadKey, None], ...] = (
            OrderedDict(),
            OrderedDict(),
            OrderedDict(),
        )
        # Keys explicitly marked ephemeral (one-shot or released dead sessions)
        self._ephemeral_keys: set[OffloadKey] = set()
        # Active Kestrel Tool-RTT leases: session_id -> (expires_at, set of keys)
        self._session_expiry: dict[str, float] = {}
        self._session_keys: dict[str, set[OffloadKey]] = {}
        # Reverse index: key -> set of active session_ids holding a lease on this key
        self._key_sessions: dict[OffloadKey, set[str]] = {}
        # Lazy min-heap of (expires_at, session_id) for O(log S) expiration sweeps
        self._expiry_heap: list[tuple[float, str]] = []

        # Telemetry counters (for verification / diagnostics)
        self.evictions_by_class: list[int] = [0, 0, 0]
        self.sessions_released: int = 0
        self.leases_expired: int = 0

    # ------------------------------------------------------------------
    # Internal tier & lease helpers
    # ------------------------------------------------------------------
    def _now(self) -> float:
        return time.monotonic()

    def _effective_class(self, key: OffloadKey) -> int:
        chunk = self.chunks[key]
        if chunk.retained or key in self._key_sessions:
            return _CLASS_LEASED
        if key in self._ephemeral_keys:
            return _CLASS_EPHEMERAL
        return _CLASS_NORMAL

    def _rebalance_if_evictable(self, key: OffloadKey, *, move_to_end: bool = False) -> None:
        old_cls = self._evictable_class.get(key)
        if old_cls is None:
            return
        new_cls = self._effective_class(key)
        if old_cls != new_cls:
            self._buckets[old_cls].pop(key, None)
            self._buckets[new_cls][key] = None
            self._evictable_class[key] = new_cls
        elif move_to_end:
            self._buckets[old_cls].move_to_end(key)

    def _compact_expiry_heap(self) -> None:
        if len(self._expiry_heap) >= max(64, 2 * len(self._session_expiry)):
            self._expiry_heap = [
                (exp, sid) for sid, exp in self._session_expiry.items()
            ]
            heapq.heapify(self._expiry_heap)

    def _unlink_session(self, session_id: str, *, demote_to_ephemeral: bool) -> None:
        self._session_expiry.pop(session_id, None)
        keys = self._session_keys.pop(session_id, None)
        if not keys:
            return
        for key in keys:
            sids = self._key_sessions.get(key)
            if sids is not None:
                sids.discard(session_id)
                if not sids:
                    del self._key_sessions[key]
                    if demote_to_ephemeral and key in self.chunks:
                        self._ephemeral_keys.add(key)
            if key in self.chunks:
                self._rebalance_if_evictable(key)

    def _sweep_expired(self, now: float | None = None) -> None:
        if not self._expiry_heap:
            return
        now_t = self._now() if now is None else now
        while self._expiry_heap and self._expiry_heap[0][0] <= now_t:
            exp, sid = heapq.heappop(self._expiry_heap)
            cur_exp = self._session_expiry.get(sid)
            if cur_exp is not None and cur_exp == exp:
                self.leases_expired += 1
                self._unlink_session(sid, demote_to_ephemeral=False)

    def _process_releases(self, params: dict[str, Any] | None) -> None:
        if not params:
            return
        released = params.get("kestrel_release_sessions")
        if isinstance(released, list):
            for sid in released:
                if isinstance(sid, str) and sid in self._session_expiry:
                    self.sessions_released += 1
                    self._unlink_session(sid, demote_to_ephemeral=True)
            self._compact_expiry_heap()

    def _apply_request_metadata(
        self,
        keys: Iterable[OffloadKey],
        req_context: ReqContext,
    ) -> None:
        params = getattr(req_context, "kv_transfer_params", None)
        if not isinstance(params, dict):
            return
        self._process_releases(params)

        tier = params.get("kestrel_tier")
        session_id = params.get("kestrel_session_id")
        raw_ttl = params.get("kestrel_lease_ttl_s")

        if tier == "ephemeral":
            for key in keys:
                if key in self.chunks and key not in self._key_sessions:
                    self._ephemeral_keys.add(key)
                    self._rebalance_if_evictable(key)
            return

        if isinstance(session_id, str) and session_id and isinstance(raw_ttl, (int, float)) and raw_ttl > 0:
            ttl_s = min(float(raw_ttl), MAX_LEASE_TTL_S)
            now_t = self._now()
            expires_at = now_t + ttl_s
            is_new = session_id not in self._session_expiry
            if is_new and len(self._session_expiry) >= MAX_ACTIVE_SESSIONS:
                self._sweep_expired(now_t)
            if is_new or expires_at > self._session_expiry.get(session_id, 0.0):
                self._session_expiry[session_id] = expires_at
                heapq.heappush(self._expiry_heap, (expires_at, session_id))
                self._compact_expiry_heap()
            skeys = self._session_keys.setdefault(session_id, set())
            for key in keys:
                if key not in self.chunks:
                    continue
                self._ephemeral_keys.discard(key)
                skeys.add(key)
                self._key_sessions.setdefault(key, set()).add(session_id)
                self._rebalance_if_evictable(key)

    # ------------------------------------------------------------------
    # vLLM V1 CachePolicy ABC Implementation
    # ------------------------------------------------------------------
    def get(self, key: OffloadKey) -> ChunkStatus | None:
        return self.chunks.get(key)

    def insert(
        self, key: OffloadKey, chunk: ChunkStatus, req_context: ReqContext
    ) -> None:
        self._sweep_expired()
        self.chunks[key] = chunk
        self._apply_request_metadata((key,), req_context)
        if chunk.ref_cnt == 0:
            cls_idx = self._effective_class(key)
            self._evictable_class[key] = cls_idx
            self._buckets[cls_idx][key] = None

    def remove(self, key: OffloadKey) -> None:
        self.chunks.pop(key, None)
        old_cls = self._evictable_class.pop(key, None)
        if old_cls is not None:
            self._buckets[old_cls].pop(key, None)
        self._ephemeral_keys.discard(key)
        sids = self._key_sessions.pop(key, None)
        if sids:
            for sid in sids:
                skeys = self._session_keys.get(sid)
                if skeys is not None:
                    skeys.discard(key)

    def on_store_miss(
        self, keys: Iterable[OffloadKey], req_context: ReqContext
    ) -> None:
        params = getattr(req_context, "kv_transfer_params", None)
        if isinstance(params, dict):
            self._process_releases(params)

    def on_request_access(
        self,
        keys: Iterable[OffloadKey],
        req_context: ReqContext,
    ) -> None:
        self._sweep_expired()
        self._apply_request_metadata(keys, req_context)

    def on_request_finished(
        self,
        key_groups: Sequence[Sequence[OffloadKey]],
        insertion_only_keys: set[OffloadKey],
        reused_keys: set[OffloadKey],
        req_context: ReqContext,
    ) -> None:
        del insertion_only_keys, reused_keys
        self._sweep_expired()
        ordered = order_request_keys(key_groups, req_context)
        self._apply_request_metadata(ordered, req_context)
        # Touch in reverse prefix order (tail -> head) so prefix heads remain warmer than tails!
        for key in reversed(ordered):
            if key in self.chunks:
                self._rebalance_if_evictable(key, move_to_end=True)

    def evict(
        self, n: int, protected: set[OffloadKey]
    ) -> list[tuple[OffloadKey, ChunkStatus]] | None:
        if n <= 0:
            return []
        self._sweep_expired()

        selected: list[tuple[int, OffloadKey]] = []
        # Strictly drain Class 0 (ephemeral/completed) -> Class 1 (normal/expired) -> Class 2 (active lease fallback)
        for cls_idx in (_CLASS_EPHEMERAL, _CLASS_NORMAL, _CLASS_LEASED):
            bucket = self._buckets[cls_idx]
            if not bucket:
                continue
            for key in bucket:
                if key in protected:
                    continue
                assert self.chunks[key].ref_cnt == 0
                selected.append((cls_idx, key))
                if len(selected) == n:
                    break
            if len(selected) == n:
                break

        if len(selected) < n:
            return None

        evicted: list[tuple[OffloadKey, ChunkStatus]] = []
        for cls_idx, key in selected:
            chunk = self.chunks.pop(key)
            self._evictable_class.pop(key, None)
            self._buckets[cls_idx].pop(key, None)
            self._ephemeral_keys.discard(key)
            sids = self._key_sessions.pop(key, None)
            if sids:
                for sid in sids:
                    skeys = self._session_keys.get(sid)
                    if skeys is not None:
                        skeys.discard(key)
            self.evictions_by_class[cls_idx] += 1
            evicted.append((key, chunk))
        return evicted

    def clear(self) -> None:
        self.chunks.clear()
        self._evictable_class.clear()
        for bucket in self._buckets:
            bucket.clear()
        self._ephemeral_keys.clear()
        self._session_expiry.clear()
        self._session_keys.clear()
        self._key_sessions.clear()
        self._expiry_heap.clear()

    def on_retention_changed(self, key: OffloadKey, retained: bool) -> None:
        del retained
        if key in self.chunks:
            self._rebalance_if_evictable(key)

    def mark_evictable(self, key: OffloadKey) -> None:
        if key not in self.chunks:
            return
        old_cls = self._evictable_class.pop(key, None)
        if old_cls is not None:
            self._buckets[old_cls].pop(key, None)
        cls_idx = self._effective_class(key)
        self._evictable_class[key] = cls_idx
        self._buckets[cls_idx][key] = None

    def mark_non_evictable(self, key: OffloadKey) -> None:
        old_cls = self._evictable_class.pop(key, None)
        if old_cls is not None:
            self._buckets[old_cls].pop(key, None)
