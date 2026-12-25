"""Transparent OpenAI-compatible Tool-RTT-Aware Agent Proxy & Multi-Backend Router for Official vLLM V1.

Sits in front of one or more unmodified ``vllm serve`` instances (vLLM >= 0.35.0 with
``OffloadingConnector`` + ``KestrelToolAwarePolicy`` + ``--scheduling-policy priority``)
and speaks 100% standard OpenAI ``/v1/chat/completions`` (``tools``, ``tool_calls``, SSE):

  1. **Zero client changes**: Any OpenAI SDK / LangGraph / MCP / coding agent simply
     points ``base_url`` to Kestrel Proxy instead of vLLM directly.
  2. **Multi-Backend Deterministic Rendezvous Session/Prefix Affinity + Failover**:
     - Supports multiple vLLM backends (``vllm_base_urls`` / ``--vllm-urls``).
     - Routes multi-turn Agent sessions via deterministic Rendezvous (HRW) hashing of the
       full-prefix BLAKE2b ``session_id`` so even **multiple stateless Proxy replicas**
       behind Nginx/ALB route Turn 1 and Turn 2 to the **exact same vLLM node**.
     - Automatically breaks hotspot affinity if the primary node's in-flight queue exceeds
       the least-loaded healthy node by ``max_backend_imbalance``, and fails over cleanly
       with cooldown circuit-breaking on connection errors / 502 / 503 / 504.
     - Routes ephemeral 1-shot traffic via least-in-flight load balancing.
  3. **Zero-Prior Online Tool-RTT Profiling & Lease Control**:
     - Inspects ``tool_calls`` in both streaming SSE (with zero-buffering & upstream HTTP
       error passthrough) and JSON responses, learning real per-tool RTT quantiles online
       with no pre-seeded priors.
     - Tags active multi-turn Agents (including non-``tools`` multi-turn chats) with
       dynamic Tool-RTT leases in ``kv_transfer_params``, gates 1-shot D2H writes
       (``max_offload_tokens=0``), sweeps idle/abandoned sessions past ``session_idle_ttl_s``,
       and piggybacks per-backend ``kestrel_release_sessions`` upon completion.
  4. **Predictive GPU KV Pre-Warming & Prometheus Observability**:
     - Schedules low-priority (``priority=10``) ``max_tokens=1`` pre-warms against the
       session's pinned vLLM backend before slow tools return (auto-cancelled on early return).
     - Exposes ``GET /metrics`` (Prometheus 0.0.4) and ``GET /kestrel/stats``.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any

import httpx
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse

from kestrel.kv.tool_latency import ToolLatencyEstimator

logger = logging.getLogger(__name__)


@dataclass
class KestrelProxyConfig:
    """Configuration for the transparent vLLM V1 Tool-RTT Agent Proxy & Router."""

    vllm_base_url: str = "http://127.0.0.1:8000"
    # Optional list of multiple vLLM backend URLs (overrides vllm_base_url when non-empty)
    vllm_base_urls: list[str] = field(default_factory=list)
    enable_predictive_prefetch: bool = True
    # Gate ephemeral non-agent requests from writing to CPU offload (max_offload_tokens=0)
    gate_ephemeral_offload: bool = True
    # Predictively pre-warm GPU KV this many ms BEFORE predicted tool p50 return
    prefetch_lead_ms: float = 220.0
    # Only fire predictive GPU pre-warm if tool p50 >= this threshold (fast tools stay hot in GPU)
    min_prefetch_rtt_ms: float = 350.0
    # Minimum conversation character count (~4 chars/tok -> 4000 chars ~ 1K tok) to bother pre-warming
    min_prefetch_chars: int = 4000
    # Default & bounds for CPU lease TTL (seconds)
    default_lease_ttl_s: float = 30.0
    min_lease_ttl_s: float = 5.0
    max_lease_ttl_s: float = 300.0
    # Bound concurrent background pre-warm requests so they never saturate foreground traffic
    max_concurrent_prefetches: int = 4
    prefetch_priority: int = 10
    # Reclaim abandoned/crashed agent sessions idle longer than this TTL (prevents _sessions leak)
    session_idle_ttl_s: float = 600.0
    # Multi-backend hotspot protection & circuit-breaker cooldown
    max_backend_imbalance: int = 4
    backend_cooldown_s: float = 15.0
    upstream_timeout_s: float = 300.0

    def resolved_backend_urls(self) -> list[str]:
        raw = self.vllm_base_urls if self.vllm_base_urls else [self.vllm_base_url]
        deduped: list[str] = []
        seen: set[str] = set()
        for url in raw:
            clean = url.strip().rstrip("/")
            if clean and clean not in seen:
                seen.add(clean)
                deduped.append(clean)
        return deduped or ["http://127.0.0.1:8000"]


@dataclass
class _BackendNode:
    backend_id: str
    base_url: str
    client: httpx.AsyncClient
    owns_client: bool = True
    inflight: int = 0
    total_requests: int = 0
    errors: int = 0
    unhealthy_until_mono: float = 0.0
    pending_releases: list[str] = field(default_factory=list)

    def is_healthy(self, now: float) -> bool:
        return now >= self.unhealthy_until_mono


@dataclass
class _AgentSession:
    session_id: str
    backend_url: str = ""
    last_active_mono: float = 0.0
    waiting_tool: bool = False
    pending_tools: list[str] = field(default_factory=list)
    pause_started_mono: float = 0.0
    prefetch_task: asyncio.Task[None] | None = None
    prefetch_fired: bool = False
    prefetch_completed: bool = False
    prefetch_duration_ms: float = 0.0
    turns_seen: int = 0


def _has_explicit_session_header(headers: dict[str, str] | Any | None) -> bool:
    if headers is None:
        return False
    val = headers.get("x-kestrel-session-id") or headers.get("X-Kestrel-Session-Id")
    return bool(val and str(val).strip())


def derive_session_id(
    body: dict[str, Any],
    headers: dict[str, str] | Any | None = None,
) -> str:
    """Derive a stable multi-turn session ID without requiring custom client headers.

    Hashes the **full** first system message (if any) and **full** first user message
    incrementally via BLAKE2b so long (>4K char) repo prompts sharing a common boilerplate
    prefix never collide and multiple stateless proxy replicas derive identical IDs.
    """
    if headers is not None:
        explicit = headers.get("x-kestrel-session-id") or headers.get("X-Kestrel-Session-Id")
        if explicit:
            return str(explicit).strip()[:128]
    messages = body.get("messages")
    if isinstance(messages, list) and messages:
        hasher = hashlib.blake2b(digest_size=12)
        anchored = False
        saw_system = False
        for msg in messages:
            if not isinstance(msg, dict):
                continue
            role = str(msg.get("role", ""))
            content = msg.get("content", "")
            if not isinstance(content, str):
                content = json.dumps(content, sort_keys=True, ensure_ascii=False)
            if role == "system" and not saw_system:
                saw_system = True
                anchored = True
                hasher.update(b"system\x00")
                hasher.update(content.encode("utf-8"))
                hasher.update(b"\x1e")
            elif role == "user":
                anchored = True
                hasher.update(b"user\x00")
                hasher.update(content.encode("utf-8"))
                break
        if anchored:
            return f"sess-{hasher.hexdigest()}"
    user_field = body.get("user")
    if isinstance(user_field, str) and user_field.strip():
        return f"user-{user_field.strip()[:64]}"
    return f"anon-{hashlib.blake2b(str(time.monotonic_ns()).encode(), digest_size=6).hexdigest()}"


def _rendezvous_score(session_id: str, backend_url: str) -> int:
    """Highest Random Weight (HRW) score for deterministic multi-replica backend affinity."""
    digest = hashlib.blake2b(
        f"{session_id}@{backend_url}".encode(), digest_size=8
    ).digest()
    return int.from_bytes(digest, "little")


def _estimate_messages_chars(messages: Any) -> int:
    if not isinstance(messages, list):
        return 0
    total = 0
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        c = msg.get("content")
        if isinstance(c, str):
            total += len(c)
        elif c is not None:
            total += len(json.dumps(c, ensure_ascii=False))
        tc = msg.get("tool_calls")
        if tc:
            total += len(json.dumps(tc, ensure_ascii=False))
    return total


class KestrelVLLMProxy:
    """Tool-RTT coordinator, multi-backend affinity router & transparent proxy for official vLLM V1."""

    def __init__(
        self,
        config: KestrelProxyConfig | None = None,
        *,
        http_client: httpx.AsyncClient | None = None,
        http_clients: dict[str, httpx.AsyncClient] | None = None,
    ) -> None:
        self.config = config or KestrelProxyConfig()
        urls = self.config.resolved_backend_urls()
        self.base_url = urls[0]
        self._backends: list[_BackendNode] = []
        self._backend_by_url: dict[str, _BackendNode] = {}

        for idx, url in enumerate(urls):
            if http_clients is not None and url in http_clients:
                client = http_clients[url]
                owns = False
            elif len(urls) == 1 and http_client is not None:
                client = http_client
                owns = False
            else:
                client = httpx.AsyncClient(
                    base_url=url,
                    timeout=httpx.Timeout(self.config.upstream_timeout_s, connect=15.0),
                    limits=httpx.Limits(max_connections=256, max_keepalive_connections=64),
                )
                owns = True
            node = _BackendNode(
                backend_id=f"vllm-{idx}",
                base_url=url,
                client=client,
                owns_client=owns,
            )
            self._backends.append(node)
            self._backend_by_url[url] = node

        # Preserve .client attribute pointing to primary backend for backward compatibility
        self.client = self._backends[0].client
        self.latency = ToolLatencyEstimator()
        self._sessions: dict[str, _AgentSession] = {}
        self._prefetch_sem = asyncio.Semaphore(max(1, self.config.max_concurrent_prefetches))

        # Observable runtime telemetry
        self.total_requests: int = 0
        self.agent_requests: int = 0
        self.ephemeral_requests: int = 0
        self.ephemeral_offloads_gated: int = 0
        self.tool_pauses_detected: int = 0
        self.prefetches_scheduled: int = 0
        self.prefetches_fired: int = 0
        self.prefetches_completed: int = 0
        self.prefetches_failed: int = 0
        self.prefetches_cancelled_early: int = 0
        self.resumes_after_prefetch_ready: int = 0
        self.sessions_released: int = 0
        self.stale_sessions_swept: int = 0
        self.client_disconnects: int = 0
        self.backend_failovers: int = 0
        self.affinity_breaks: int = 0

    async def aclose(self) -> None:
        for sess in self._sessions.values():
            if sess.prefetch_task is not None and not sess.prefetch_task.done():
                sess.prefetch_task.cancel()
        for node in self._backends:
            if node.owns_client:
                await node.client.aclose()

    def _select_backend(
        self,
        *,
        session_id: str,
        is_agent: bool,
        sess: _AgentSession | None,
        now: float,
        exclude_urls: set[str] | None = None,
    ) -> _BackendNode:
        """Select optimal vLLM backend using deterministic HRW session affinity + load & health awareness."""
        excluded = exclude_urls or set()
        candidates = [
            b for b in self._backends if b.base_url not in excluded and b.is_healthy(now)
        ]
        if not candidates:
            # All healthy candidates exhausted -> fall back to any non-excluded backend
            candidates = [b for b in self._backends if b.base_url not in excluded]
        if not candidates:
            candidates = list(self._backends)
        if len(candidates) == 1:
            return candidates[0]

        least_loaded = min(candidates, key=lambda b: (b.inflight, b.total_requests, b.base_url))

        if not is_agent:
            return least_loaded

        # Prefer pinned session backend if still healthy; otherwise deterministic Rendezvous HRW
        # (ensures stateless multi-replica proxies agree on the exact same vLLM node!)
        preferred: _BackendNode | None = None
        if sess is not None and sess.backend_url:
            cand = self._backend_by_url.get(sess.backend_url)
            if cand is not None and cand in candidates:
                preferred = cand
        if preferred is None:
            preferred = max(candidates, key=lambda b: _rendezvous_score(session_id, b.base_url))

        # Hotspot protection: break affinity only when primary node is severely overloaded
        if (
            self.config.max_backend_imbalance > 0
            and preferred.inflight - least_loaded.inflight >= self.config.max_backend_imbalance
        ):
            self.affinity_breaks += 1
            return least_loaded
        return preferred

    def _mark_backend_unhealthy(self, node: _BackendNode) -> None:
        node.errors += 1
        if len(self._backends) > 1 and self.config.backend_cooldown_s > 0:
            node.unhealthy_until_mono = time.monotonic() + self.config.backend_cooldown_s

    def _queue_release(self, session_id: str, backend_url: str) -> None:
        node = self._backend_by_url.get(backend_url) or self._backends[0]
        node.pending_releases.append(session_id)

    def _sweep_stale_sessions(
        self,
        now: float,
        *,
        exclude_session_id: str | None = None,
    ) -> int:
        """Evict idle/abandoned sessions past ``session_idle_ttl_s`` to prevent memory leaks."""
        ttl = self.config.session_idle_ttl_s
        if ttl <= 0.0 or not self._sessions:
            return 0
        stale_ids = [
            sid
            for sid, sess in self._sessions.items()
            if sid != exclude_session_id and (now - sess.last_active_mono) > ttl
        ]
        for sid in stale_ids:
            sess = self._sessions.pop(sid, None)
            if sess is None:
                continue
            if sess.prefetch_task is not None and not sess.prefetch_task.done():
                sess.prefetch_task.cancel()
            self._queue_release(sid, sess.backend_url)
            self.stale_sessions_swept += 1
        return len(stale_ids)

    def _is_agent_request(
        self,
        body: dict[str, Any],
        session_id: str,
        headers: Any | None = None,
    ) -> bool:
        if session_id in self._sessions:
            return True
        if _has_explicit_session_header(headers):
            return True
        if body.get("tools"):
            return True
        messages = body.get("messages")
        if isinstance(messages, list):
            has_assistant = False
            for m in messages:
                if not isinstance(m, dict):
                    continue
                role = m.get("role")
                if role == "tool" or m.get("tool_calls"):
                    return True
                if role == "assistant":
                    has_assistant = True
            # Multi-turn conversations (e.g. text-only ReAct / coding chat) must not be gated as ephemeral
            if has_assistant and len(messages) >= 3:
                return True
        return False

    def _predict_lease_ttl_s(self, tool_names: list[str] | None = None) -> float:
        if not tool_names:
            return self.config.default_lease_ttl_s
        worst_p95_ms = 0.0
        for name in tool_names:
            worst_p95_ms = max(worst_p95_ms, self.latency.quantile(name, 0.95))
        if worst_p95_ms <= 0.0:
            return self.config.default_lease_ttl_s
        ttl_s = (worst_p95_ms * 2.5) / 1000.0
        return max(self.config.min_lease_ttl_s, min(self.config.max_lease_ttl_s, ttl_s))

    def _attach_pending_releases(self, upstream_body: dict[str, Any], node: _BackendNode) -> None:
        if not node.pending_releases:
            return
        kv_params = dict(upstream_body.get("kv_transfer_params") or {})
        existing_rel = list(kv_params.get("kestrel_release_sessions") or [])
        existing_rel.extend(node.pending_releases)
        node.pending_releases.clear()
        kv_params["kestrel_release_sessions"] = existing_rel
        upstream_body["kv_transfer_params"] = kv_params

    def _prepare_upstream_body(
        self,
        body: dict[str, Any],
        headers: Any | None = None,
    ) -> tuple[dict[str, Any], str, bool, _BackendNode]:
        """Enrich incoming OpenAI request with Kestrel ``kv_transfer_params``, select backend, and update RTT."""
        self.total_requests += 1
        session_id = derive_session_id(body, headers)
        now = time.monotonic()
        self._sweep_stale_sessions(now, exclude_session_id=session_id)

        # Check if this request resumes an agent session that was paused waiting on a tool!
        sess = self._sessions.get(session_id)
        if sess is not None and sess.waiting_tool:
            observed_rtt_ms = max(1.0, (now - sess.pause_started_mono) * 1000.0)
            for tname in sess.pending_tools:
                self.latency.observe(tname, observed_rtt_ms)
            if sess.prefetch_task is not None and not sess.prefetch_task.done():
                sess.prefetch_task.cancel()
                if not sess.prefetch_fired:
                    self.prefetches_cancelled_early += 1
            if sess.prefetch_completed:
                self.resumes_after_prefetch_ready += 1
            sess.waiting_tool = False
            sess.pending_tools = []
            sess.prefetch_task = None
            sess.prefetch_fired = False
            sess.prefetch_completed = False

        is_agent = self._is_agent_request(body, session_id, headers)
        backend = self._select_backend(
            session_id=session_id,
            is_agent=is_agent,
            sess=sess,
            now=now,
        )

        upstream = dict(body)
        kv_params = dict(upstream.get("kv_transfer_params") or {})

        if is_agent:
            self.agent_requests += 1
            if sess is None:
                sess = _AgentSession(session_id=session_id, backend_url=backend.base_url)
                self._sessions[session_id] = sess
            sess.backend_url = backend.base_url
            sess.last_active_mono = now
            sess.turns_seen += 1
            kv_params.setdefault("kestrel_session_id", session_id)
            kv_params.setdefault("kestrel_tier", "agent_lease")
            kv_params.setdefault("kestrel_lease_ttl_s", self._predict_lease_ttl_s())
        else:
            self.ephemeral_requests += 1
            kv_params.setdefault("kestrel_tier", "ephemeral")
            if self.config.gate_ephemeral_offload and "max_offload_tokens" not in kv_params:
                kv_params["max_offload_tokens"] = 0
                self.ephemeral_offloads_gated += 1

        upstream["kv_transfer_params"] = kv_params
        self._attach_pending_releases(upstream, backend)
        return upstream, session_id, is_agent, backend

    def _on_response_completed(
        self,
        *,
        session_id: str,
        is_agent: bool,
        req_body: dict[str, Any],
        finish_reason: str | None,
        assistant_message: dict[str, Any] | None,
        tool_names: list[str],
    ) -> None:
        """Process response outcome: schedule predictive GPU pre-warm on tool_calls or release lease on stop."""
        if not is_agent:
            return
        sess = self._sessions.get(session_id)
        if sess is None:
            return

        if tool_names or finish_reason == "tool_calls":
            self.tool_pauses_detected += 1
            sess.waiting_tool = True
            sess.pending_tools = list(tool_names) or ["unknown_tool"]
            sess.pause_started_mono = time.monotonic()
            sess.prefetch_fired = False
            sess.prefetch_completed = False

            if self.config.enable_predictive_prefetch:
                self._maybe_schedule_prefetch(sess, req_body, assistant_message)
        elif finish_reason in ("stop", "length"):
            if sess.prefetch_task is not None and not sess.prefetch_task.done():
                sess.prefetch_task.cancel()
            self._sessions.pop(session_id, None)
            self._queue_release(session_id, sess.backend_url)
            self.sessions_released += 1

    def _maybe_schedule_prefetch(
        self,
        sess: _AgentSession,
        req_body: dict[str, Any],
        assistant_message: dict[str, Any] | None,
    ) -> None:
        base_messages = req_body.get("messages")
        if not isinstance(base_messages, list):
            return
        warm_messages = list(base_messages)
        if assistant_message is not None:
            warm_messages.append(assistant_message)
        if _estimate_messages_chars(warm_messages) < self.config.min_prefetch_chars:
            return

        # Cold-start guard: rely on CPU lease protection until at least one real RTT sample
        # (or explicit prior) has been recorded for one of the pending tools.
        profiled_tools = [t for t in sess.pending_tools if self.latency.has_profile(t)]
        if not profiled_tools:
            return
        pred_p50_ms = 0.0
        for tname in profiled_tools:
            st = self.latency.stats(tname)
            pred_p50_ms = max(pred_p50_ms, st.p50_ms)

        if pred_p50_ms < self.config.min_prefetch_rtt_ms:
            return

        target_node = self._backend_by_url.get(sess.backend_url) or self._backends[0]
        delay_s = max(0.0, (pred_p50_ms - self.config.prefetch_lead_ms) / 1000.0)
        lease_ttl_s = self._predict_lease_ttl_s(sess.pending_tools)
        warm_payload: dict[str, Any] = {
            "model": req_body.get("model", ""),
            "messages": warm_messages,
            "max_tokens": 1,
            "temperature": 0.0,
            "stream": False,
            "priority": self.config.prefetch_priority,
            "kv_transfer_params": {
                "kestrel_session_id": sess.session_id,
                "kestrel_tier": "agent_lease",
                "kestrel_lease_ttl_s": lease_ttl_s,
                "kestrel_is_prefetch": True,
                "max_offload_tokens": 0,
            },
        }
        if req_body.get("tools"):
            warm_payload["tools"] = req_body["tools"]

        async def _prefetch_worker() -> None:
            try:
                if delay_s > 0.0:
                    await asyncio.sleep(delay_s)
                if not sess.waiting_tool:
                    return
                async with self._prefetch_sem:
                    if not sess.waiting_tool:
                        return
                    sess.prefetch_fired = True
                    self.prefetches_fired += 1
                    t0 = time.perf_counter()
                    resp = await target_node.client.post("/v1/chat/completions", json=warm_payload)
                    sess.prefetch_duration_ms = (time.perf_counter() - t0) * 1000.0
                    if resp.status_code == 200:
                        sess.prefetch_completed = True
                        self.prefetches_completed += 1
                    else:
                        self.prefetches_failed += 1
            except asyncio.CancelledError:
                raise
            except (httpx.HTTPError, OSError, RuntimeError) as exc:
                logger.debug("Predictive pre-warm failed for %s: %s", sess.session_id, exc)
                self.prefetches_failed += 1

        if sess.prefetch_task is not None and not sess.prefetch_task.done():
            sess.prefetch_task.cancel()
        sess.prefetch_task = asyncio.create_task(_prefetch_worker())
        self.prefetches_scheduled += 1

    # ------------------------------------------------------------------
    # HTTP Handlers (Non-Streaming & Zero-Delay Streaming SSE + Failover)
    # ------------------------------------------------------------------
    async def _send_with_failover(
        self,
        *,
        primary: _BackendNode,
        upstream_body: dict[str, Any],
        session_id: str,
        is_agent: bool,
        stream: bool,
    ) -> tuple[httpx.Response, _BackendNode]:
        """Dispatch request to primary backend, failing over once to a healthy peer on 502/503/504 or transport error."""
        tried: set[str] = set()
        node = primary
        last_exc: Exception | None = None
        last_resp: httpx.Response | None = None

        max_attempts = min(2, len(self._backends))
        for attempt in range(max_attempts):
            tried.add(node.base_url)
            node.inflight += 1
            node.total_requests += 1
            try:
                if stream:
                    req = node.client.build_request("POST", "/v1/chat/completions", json=upstream_body)
                    resp = await node.client.send(req, stream=True)
                else:
                    resp = await node.client.post("/v1/chat/completions", json=upstream_body)
            except (httpx.HTTPError, OSError) as exc:
                node.inflight = max(0, node.inflight - 1)
                self._mark_backend_unhealthy(node)
                last_exc = exc
                if attempt + 1 < max_attempts:
                    self.backend_failovers += 1
                    node = self._select_backend(
                        session_id=session_id,
                        is_agent=is_agent,
                        sess=None,
                        now=time.monotonic(),
                        exclude_urls=tried,
                    )
                    self._attach_pending_releases(upstream_body, node)
                    continue
                raise

            # Non-streaming completes immediately here; streaming decrements inflight in stream finally!
            if not stream or resp.status_code != 200:
                node.inflight = max(0, node.inflight - 1)

            if resp.status_code in (502, 503, 504) and attempt + 1 < max_attempts:
                if stream:
                    await resp.aclose()
                self._mark_backend_unhealthy(node)
                self.backend_failovers += 1
                last_resp = resp
                node = self._select_backend(
                    session_id=session_id,
                    is_agent=is_agent,
                    sess=None,
                    now=time.monotonic(),
                    exclude_urls=tried,
                )
                if is_agent and session_id in self._sessions:
                    self._sessions[session_id].backend_url = node.base_url
                self._attach_pending_releases(upstream_body, node)
                continue

            if is_agent and session_id in self._sessions:
                self._sessions[session_id].backend_url = node.base_url
            return resp, node

        if last_resp is not None:
            return last_resp, node
        assert last_exc is not None
        raise last_exc

    async def handle_chat_completions(
        self,
        body: dict[str, Any],
        headers: Any | None = None,
        *,
        request: Request | None = None,
    ) -> Response:
        upstream_body, session_id, is_agent, primary = self._prepare_upstream_body(body, headers)
        is_stream = bool(upstream_body.get("stream", False))

        resp, backend = await self._send_with_failover(
            primary=primary,
            upstream_body=upstream_body,
            session_id=session_id,
            is_agent=is_agent,
            stream=is_stream,
        )

        extra_headers = {"X-Kestrel-Backend": backend.backend_id}

        if not is_stream:
            if resp.status_code == 200:
                try:
                    data = resp.json()
                    choices = data.get("choices") or []
                    if choices:
                        ch0 = choices[0]
                        finish_reason = ch0.get("finish_reason")
                        msg = ch0.get("message") or {}
                        tcs = msg.get("tool_calls") or []
                        tool_names = [
                            str(tc.get("function", {}).get("name", ""))
                            for tc in tcs
                            if isinstance(tc, dict) and tc.get("function")
                        ]
                        self._on_response_completed(
                            session_id=session_id,
                            is_agent=is_agent,
                            req_body=body,
                            finish_reason=finish_reason,
                            assistant_message=msg,
                            tool_names=[n for n in tool_names if n],
                        )
                except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
                    logger.debug("Skipping non-JSON upstream payload inspection: %s", exc)
            return Response(
                content=resp.content,
                status_code=resp.status_code,
                media_type=resp.headers.get("content-type", "application/json"),
                headers=extra_headers,
            )

        if resp.status_code != 200:
            try:
                err_content = await resp.aread()
            finally:
                await resp.aclose()
            return Response(
                content=err_content,
                status_code=resp.status_code,
                media_type=resp.headers.get("content-type", "application/json"),
                headers=extra_headers,
            )

        async def _stream_passthrough() -> AsyncIterator[bytes]:
            finish_reason: str | None = None
            content_parts: list[str] = []
            tool_calls_by_idx: dict[int, dict[str, Any]] = {}
            buf = ""
            disconnected = False

            try:
                async for raw_chunk in resp.aiter_bytes():
                    if request is not None and await request.is_disconnected():
                        disconnected = True
                        self.client_disconnects += 1
                        break
                    yield raw_chunk
                    try:
                        buf += raw_chunk.decode("utf-8", errors="ignore")
                        while "\n" in buf:
                            line, buf = buf.split("\n", 1)
                            line = line.strip()
                            if not line.startswith("data:"):
                                continue
                            payload_str = line[5:].strip()
                            if not payload_str or payload_str == "[DONE]":
                                continue
                            obj = json.loads(payload_str)
                            choices = obj.get("choices") or []
                            if not choices:
                                continue
                            ch0 = choices[0]
                            if ch0.get("finish_reason"):
                                finish_reason = ch0["finish_reason"]
                            delta = ch0.get("delta") or {}
                            if delta.get("content"):
                                content_parts.append(str(delta["content"]))
                            for tc in delta.get("tool_calls") or ():
                                idx = int(tc.get("index", 0))
                                entry = tool_calls_by_idx.setdefault(
                                    idx,
                                    {
                                        "id": tc.get("id", f"call_{idx}"),
                                        "type": tc.get("type", "function"),
                                        "function": {"name": "", "arguments": ""},
                                    },
                                )
                                if tc.get("id"):
                                    entry["id"] = tc["id"]
                                fn = tc.get("function") or {}
                                if fn.get("name"):
                                    entry["function"]["name"] += str(fn["name"])
                                if fn.get("arguments"):
                                    entry["function"]["arguments"] += str(fn["arguments"])
                    except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
                        logger.debug("Skipping malformed SSE chunk inspection: %s", exc)
            finally:
                backend.inflight = max(0, backend.inflight - 1)
                await resp.aclose()

            if disconnected and finish_reason is None:
                return

            ordered_tcs = [tool_calls_by_idx[i] for i in sorted(tool_calls_by_idx)]
            tool_names = [
                tc["function"]["name"] for tc in ordered_tcs if tc["function"].get("name")
            ]
            assistant_msg: dict[str, Any] = {
                "role": "assistant",
                "content": "".join(content_parts) if content_parts else None,
            }
            if ordered_tcs:
                assistant_msg["tool_calls"] = ordered_tcs

            self._on_response_completed(
                session_id=session_id,
                is_agent=is_agent,
                req_body=body,
                finish_reason=finish_reason,
                assistant_message=assistant_msg,
                tool_names=tool_names,
            )

        return StreamingResponse(
            _stream_passthrough(),
            status_code=resp.status_code,
            media_type=resp.headers.get("content-type", "text/event-stream"),
            headers=extra_headers,
        )

    def stats_snapshot(self) -> dict[str, Any]:
        now = time.monotonic()
        return {
            "vllm_base_url": self.base_url,
            "vllm_backends": [
                {
                    "backend_id": b.backend_id,
                    "base_url": b.base_url,
                    "healthy": b.is_healthy(now),
                    "inflight": b.inflight,
                    "total_requests": b.total_requests,
                    "errors": b.errors,
                }
                for b in self._backends
            ],
            "enable_predictive_prefetch": self.config.enable_predictive_prefetch,
            "gate_ephemeral_offload": self.config.gate_ephemeral_offload,
            "total_requests": self.total_requests,
            "agent_requests": self.agent_requests,
            "ephemeral_requests": self.ephemeral_requests,
            "ephemeral_offloads_gated": self.ephemeral_offloads_gated,
            "active_sessions": len(self._sessions),
            "waiting_tool_sessions": sum(1 for s in self._sessions.values() if s.waiting_tool),
            "tool_pauses_detected": self.tool_pauses_detected,
            "prefetches_scheduled": self.prefetches_scheduled,
            "prefetches_fired": self.prefetches_fired,
            "prefetches_completed": self.prefetches_completed,
            "prefetches_failed": self.prefetches_failed,
            "prefetches_cancelled_early": self.prefetches_cancelled_early,
            "resumes_after_prefetch_ready": self.resumes_after_prefetch_ready,
            "sessions_released": self.sessions_released,
            "stale_sessions_swept": self.stale_sessions_swept,
            "client_disconnects": self.client_disconnects,
            "backend_failovers": self.backend_failovers,
            "affinity_breaks": self.affinity_breaks,
            "tool_latency_profiles": self.latency.snapshot(),
        }

    def render_prometheus_metrics(self) -> str:
        """Render Prometheus exposition format (0.0.4) for production observability."""
        now = time.monotonic()
        lines = [
            "# HELP kestrel_proxy_requests_total Total OpenAI chat completion requests handled by Kestrel Proxy.",
            "# TYPE kestrel_proxy_requests_total counter",
            f'kestrel_proxy_requests_total{{tier="agent"}} {self.agent_requests}',
            f'kestrel_proxy_requests_total{{tier="ephemeral"}} {self.ephemeral_requests}',
            "# HELP kestrel_proxy_ephemeral_offloads_gated_total Ephemeral requests gated with max_offload_tokens=0.",
            "# TYPE kestrel_proxy_ephemeral_offloads_gated_total counter",
            f"kestrel_proxy_ephemeral_offloads_gated_total {self.ephemeral_offloads_gated}",
            "# HELP kestrel_proxy_active_sessions Current tracked active multi-turn agent sessions.",
            "# TYPE kestrel_proxy_active_sessions gauge",
            f"kestrel_proxy_active_sessions {len(self._sessions)}",
            "# HELP kestrel_proxy_waiting_tool_sessions Current agent sessions paused awaiting tool outputs.",
            "# TYPE kestrel_proxy_waiting_tool_sessions gauge",
            f"kestrel_proxy_waiting_tool_sessions {sum(1 for s in self._sessions.values() if s.waiting_tool)}",
            "# HELP kestrel_proxy_tool_pauses_detected_total Total tool_calls pauses detected.",
            "# TYPE kestrel_proxy_tool_pauses_detected_total counter",
            f"kestrel_proxy_tool_pauses_detected_total {self.tool_pauses_detected}",
            "# HELP kestrel_proxy_prefetches_scheduled_total Predictive GPU pre-warms scheduled.",
            "# TYPE kestrel_proxy_prefetches_scheduled_total counter",
            f"kestrel_proxy_prefetches_scheduled_total {self.prefetches_scheduled}",
            "# HELP kestrel_proxy_prefetches_fired_total Predictive GPU pre-warms sent to vLLM.",
            "# TYPE kestrel_proxy_prefetches_fired_total counter",
            f"kestrel_proxy_prefetches_fired_total {self.prefetches_fired}",
            "# HELP kestrel_proxy_prefetches_completed_total Predictive GPU pre-warms succeeded.",
            "# TYPE kestrel_proxy_prefetches_completed_total counter",
            f"kestrel_proxy_prefetches_completed_total {self.prefetches_completed}",
            "# HELP kestrel_proxy_prefetches_failed_total Predictive GPU pre-warms failed.",
            "# TYPE kestrel_proxy_prefetches_failed_total counter",
            f"kestrel_proxy_prefetches_failed_total {self.prefetches_failed}",
            "# HELP kestrel_proxy_prefetches_cancelled_early_total Scheduled pre-warms cancelled on early tool return.",
            "# TYPE kestrel_proxy_prefetches_cancelled_early_total counter",
            f"kestrel_proxy_prefetches_cancelled_early_total {self.prefetches_cancelled_early}",
            "# HELP kestrel_proxy_resumes_after_prefetch_ready_total Agent resumes hitting a completed pre-warm.",
            "# TYPE kestrel_proxy_resumes_after_prefetch_ready_total counter",
            f"kestrel_proxy_resumes_after_prefetch_ready_total {self.resumes_after_prefetch_ready}",
            "# HELP kestrel_proxy_sessions_released_total Completed agent sessions queued for CPU lease release.",
            "# TYPE kestrel_proxy_sessions_released_total counter",
            f"kestrel_proxy_sessions_released_total {self.sessions_released}",
            "# HELP kestrel_proxy_stale_sessions_swept_total Idle/abandoned agent sessions reclaimed by TTL sweep.",
            "# TYPE kestrel_proxy_stale_sessions_swept_total counter",
            f"kestrel_proxy_stale_sessions_swept_total {self.stale_sessions_swept}",
            "# HELP kestrel_proxy_client_disconnects_total Streaming SSE requests aborted by client disconnect.",
            "# TYPE kestrel_proxy_client_disconnects_total counter",
            f"kestrel_proxy_client_disconnects_total {self.client_disconnects}",
            "# HELP kestrel_proxy_backend_failovers_total Multi-backend failover retries triggered.",
            "# TYPE kestrel_proxy_backend_failovers_total counter",
            f"kestrel_proxy_backend_failovers_total {self.backend_failovers}",
            "# HELP kestrel_proxy_affinity_breaks_total Affinity breaks triggered by hotspot load imbalance.",
            "# TYPE kestrel_proxy_affinity_breaks_total counter",
            f"kestrel_proxy_affinity_breaks_total {self.affinity_breaks}",
            "# HELP kestrel_proxy_backend_requests_total Requests routed to each vLLM backend.",
            "# TYPE kestrel_proxy_backend_requests_total counter",
            "# HELP kestrel_proxy_backend_inflight Current in-flight requests per vLLM backend.",
            "# TYPE kestrel_proxy_backend_inflight gauge",
            "# HELP kestrel_proxy_backend_healthy Whether each vLLM backend is healthy (1) or cooling down (0).",
            "# TYPE kestrel_proxy_backend_healthy gauge",
        ]
        for b in self._backends:
            lines.append(f'kestrel_proxy_backend_requests_total{{backend="{b.backend_id}"}} {b.total_requests}')
            lines.append(f'kestrel_proxy_backend_inflight{{backend="{b.backend_id}"}} {b.inflight}')
            lines.append(f'kestrel_proxy_backend_healthy{{backend="{b.backend_id}"}} {1 if b.is_healthy(now) else 0}')

        profiles = self.latency.snapshot()
        if profiles:
            lines.extend(
                [
                    "# HELP kestrel_proxy_tool_rtt_p50_ms Online empirical p50 tool RTT in milliseconds.",
                    "# TYPE kestrel_proxy_tool_rtt_p50_ms gauge",
                    "# HELP kestrel_proxy_tool_rtt_p90_ms Online empirical p90 tool RTT in milliseconds.",
                    "# TYPE kestrel_proxy_tool_rtt_p90_ms gauge",
                ]
            )
            for tname, st in profiles.items():
                safe_name = tname.replace("\\", "\\\\").replace('"', '\\"')
                lines.append(f'kestrel_proxy_tool_rtt_p50_ms{{tool="{safe_name}"}} {st["p50_ms"]}')
                lines.append(f'kestrel_proxy_tool_rtt_p90_ms{{tool="{safe_name}"}} {st["p90_ms"]}')
        return "\n".join(lines) + "\n"


def create_proxy_app(
    config: KestrelProxyConfig | None = None,
    *,
    proxy: KestrelVLLMProxy | None = None,
) -> FastAPI:
    """Create the transparent FastAPI OpenAI Proxy & Multi-Backend Router for official vLLM V1."""
    kproxy = proxy or KestrelVLLMProxy(config)

    @asynccontextmanager
    async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            await kproxy.aclose()

    app = FastAPI(
        title="Kestrel vLLM V1 Tool-RTT Agent Proxy",
        version="0.3.0",
        description="Transparent OpenAI-compatible Tool-RTT Lease, Multi-Backend Router & Predictive Prefetch Proxy for vLLM V1",
        lifespan=_lifespan,
    )
    app.state.proxy = kproxy

    @app.get("/health")
    @app.get("/healthz")
    async def health() -> JSONResponse:
        backend_status: dict[str, bool] = {}
        for b in kproxy._backends:
            try:
                r = await b.client.get("/health", timeout=5.0)
                backend_status[b.backend_id] = r.status_code == 200
            except (httpx.HTTPError, OSError):
                backend_status[b.backend_id] = False
        any_ok = any(backend_status.values())
        return JSONResponse(
            {
                "status": "ok" if any_ok else "degraded",
                "upstream_vllm_ok": any_ok,
                "backends": backend_status,
            },
            status_code=200 if any_ok else 503,
        )

    @app.get("/kestrel/stats")
    async def kestrel_stats() -> dict[str, Any]:
        return kproxy.stats_snapshot()

    @app.get("/metrics")
    async def prometheus_metrics() -> Response:
        return Response(
            content=kproxy.render_prometheus_metrics(),
            media_type="text/plain; version=0.0.4; charset=utf-8",
        )

    @app.get("/v1/models")
    async def list_models() -> Response:
        now = time.monotonic()
        healthy = [b for b in kproxy._backends if b.is_healthy(now)] or kproxy._backends
        r = await healthy[0].client.get("/v1/models")
        return Response(
            content=r.content,
            status_code=r.status_code,
            media_type=r.headers.get("content-type", "application/json"),
        )

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request) -> Response:
        body = await request.json()
        return await kproxy.handle_chat_completions(body, request.headers, request=request)

    return app
