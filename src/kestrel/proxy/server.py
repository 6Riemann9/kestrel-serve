"""Transparent OpenAI-compatible Tool-RTT-Aware Agent Proxy for Official vLLM V1.

Sits in front of an unmodified ``vllm serve`` instance (vLLM >= 0.35.0 with
``OffloadingConnector`` + ``KestrelToolAwarePolicy``) and speaks 100% standard
OpenAI ``/v1/chat/completions`` (``tools``, ``tool_calls``, streaming SSE, ``usage``):

  1. **Zero client changes**: Any OpenAI SDK / LangGraph / MCP / coding agent simply
     points ``base_url`` to Kestrel Proxy instead of vLLM directly.
  2. **Automatic Tool-RTT Profiling**: Inspects ``tool_calls`` in both streaming SSE and
     non-streaming responses, measures real wall-clock RTT when the ``role="tool"`` turn
     returns, and updates online per-tool quantile distributions (``ToolLatencyEstimator``).
  3. **Lease Injection & Anti-Pollution Gating**:
     - Tags active multi-turn Agent sessions with ``kv_transfer_params``
       (``kestrel_session_id``, ``kestrel_tier="agent_lease"``, dynamic ``kestrel_lease_ttl_s``)
       for ``KestrelToolAwarePolicy`` inside vLLM's CPU OffloadingManager.
     - Tags 1-shot non-agent requests as ``ephemeral`` (and optionally sets
       ``max_offload_tokens=0``) so background traffic never pollutes the CPU offload cache
       or wastes PCIe D2H bandwidth.
     - Piggybacks ``kestrel_release_sessions`` upon ``finish_reason="stop"`` to immediately
       reclaim completed sessions from CPU cache.
  4. **Predictive GPU KV Pre-Warming**: For slow tool pauses whose predicted RTT exceeds
     ``min_prefetch_rtt_ms``, schedules a low-priority (``priority=10``) ``max_tokens=1``
     pre-warm against vLLM ``prefetch_lead_ms`` before expected tool return, pulling the
     agent's evicted multi-thousand-token KV back from CPU RAM into vLLM's live GPU Prefix
     Cache BEFORE Turn t+1 arrives (cancelled automatically if the tool returns early).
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
    """Configuration for the transparent vLLM V1 Tool-RTT Agent Proxy."""

    vllm_base_url: str = "http://127.0.0.1:8000"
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
    upstream_timeout_s: float = 300.0


@dataclass
class _AgentSession:
    session_id: str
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
    prefix never collide.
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
    """Stateful Tool-RTT coordinator & transparent proxy targeting official vLLM V1."""

    def __init__(
        self,
        config: KestrelProxyConfig | None = None,
        *,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.config = config or KestrelProxyConfig()
        self.base_url = self.config.vllm_base_url.rstrip("/")
        self._owns_client = http_client is None
        self.client = http_client or httpx.AsyncClient(
            base_url=self.base_url,
            timeout=httpx.Timeout(self.config.upstream_timeout_s, connect=15.0),
            limits=httpx.Limits(max_connections=256, max_keepalive_connections=64),
        )
        self.latency = ToolLatencyEstimator()
        self._sessions: dict[str, _AgentSession] = {}
        self._pending_releases: list[str] = []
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

    async def aclose(self) -> None:
        for sess in self._sessions.values():
            if sess.prefetch_task is not None and not sess.prefetch_task.done():
                sess.prefetch_task.cancel()
        if self._owns_client:
            await self.client.aclose()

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
            self._pending_releases.append(sid)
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

    def _prepare_upstream_body(
        self,
        body: dict[str, Any],
        headers: Any | None = None,
    ) -> tuple[dict[str, Any], str, bool]:
        """Enrich incoming OpenAI request with Kestrel ``kv_transfer_params`` and update RTT stats."""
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
        upstream = dict(body)
        kv_params = dict(upstream.get("kv_transfer_params") or {})

        # Drain any completed dead sessions so KestrelToolAwarePolicy demotes them immediately
        if self._pending_releases:
            existing_rel = list(kv_params.get("kestrel_release_sessions") or [])
            existing_rel.extend(self._pending_releases)
            self._pending_releases.clear()
            kv_params["kestrel_release_sessions"] = existing_rel

        if is_agent:
            self.agent_requests += 1
            if sess is None:
                sess = _AgentSession(session_id=session_id)
                self._sessions[session_id] = sess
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
        return upstream, session_id, is_agent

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
            # Agent completed its task -> queue CPU lease release & clean up session state
            if sess.prefetch_task is not None and not sess.prefetch_task.done():
                sess.prefetch_task.cancel()
            self._sessions.pop(session_id, None)
            self._pending_releases.append(session_id)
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

        # Pick slowest profiled tool's predicted p50 RTT (parallel tool calls join on the slowest!).
        # Cold-start guard: if no tool in this pause has any observed sample or explicit prior yet,
        # rely on CPU lease protection first and observe its true RTT instead of guessing prematurely.
        profiled_tools = [t for t in sess.pending_tools if self.latency.has_profile(t)]
        if not profiled_tools:
            return
        pred_p50_ms = 0.0
        for tname in profiled_tools:
            st = self.latency.stats(tname)
            pred_p50_ms = max(pred_p50_ms, st.p50_ms)

        if pred_p50_ms < self.config.min_prefetch_rtt_ms:
            return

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
                # Pre-warm only loads CPU->GPU; no need to re-store its 1 dummy output token!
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
                    resp = await self.client.post("/v1/chat/completions", json=warm_payload)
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
    # HTTP Handlers (Non-Streaming & Zero-Delay Streaming SSE Passthrough)
    # ------------------------------------------------------------------
    async def handle_chat_completions(
        self,
        body: dict[str, Any],
        headers: Any | None = None,
        *,
        request: Request | None = None,
    ) -> Response:
        upstream_body, session_id, is_agent = self._prepare_upstream_body(body, headers)
        is_stream = bool(upstream_body.get("stream", False))

        if not is_stream:
            resp = await self.client.post("/v1/chat/completions", json=upstream_body)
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
            )

        # Open upstream stream BEFORE returning StreamingResponse so non-200 HTTP errors
        # (400 / 422 / 500 / 503) propagate cleanly with their exact upstream status & body!
        req = self.client.build_request("POST", "/v1/chat/completions", json=upstream_body)
        resp = await self.client.send(req, stream=True)
        if resp.status_code != 200:
            try:
                err_content = await resp.aread()
            finally:
                await resp.aclose()
            return Response(
                content=err_content,
                status_code=resp.status_code,
                media_type=resp.headers.get("content-type", "application/json"),
            )

        # Streaming SSE passthrough with zero-buffering chunk yield + incremental tool_calls sniff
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
        )

    def stats_snapshot(self) -> dict[str, Any]:
        return {
            "vllm_base_url": self.base_url,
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
            "tool_latency_profiles": self.latency.snapshot(),
        }

    def render_prometheus_metrics(self) -> str:
        """Render Prometheus exposition format (0.0.4) for production observability."""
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
        ]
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
    """Create the transparent FastAPI OpenAI Proxy for official vLLM V1."""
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
        description="Transparent OpenAI-compatible Tool-RTT Lease & Predictive Prefetch Proxy for vLLM V1",
        lifespan=_lifespan,
    )
    app.state.proxy = kproxy

    @app.get("/health")
    @app.get("/healthz")
    async def health() -> JSONResponse:
        try:
            r = await kproxy.client.get("/health", timeout=5.0)
            upstream_ok = r.status_code == 200
        except (httpx.HTTPError, OSError):
            upstream_ok = False
        return JSONResponse(
            {"status": "ok" if upstream_ok else "degraded", "upstream_vllm_ok": upstream_ok},
            status_code=200 if upstream_ok else 503,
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
        r = await kproxy.client.get("/v1/models")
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
