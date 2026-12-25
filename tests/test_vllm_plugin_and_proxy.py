"""Real integration tests for Kestrel's out-of-tree vLLM V1 CachePolicy & OpenAI Tool-RTT Proxy."""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, field
from typing import Any

import httpx
import pytest

from kestrel.proxy.server import KestrelProxyConfig, KestrelVLLMProxy, create_proxy_app
from kestrel.vllm_plugin.cache_policy import ChunkStatus, KestrelToolAwarePolicy


@dataclass
class _FakeReqContext:
    req_id: str
    kv_transfer_params: dict[str, Any] | None = None
    positions: dict[Any, int] = field(default_factory=dict)

    def get_offload_key_position(self, key: Any) -> int | None:
        return self.positions.get(key)


def _insert_ready(
    policy: KestrelToolAwarePolicy,
    key: str,
    chunk_id: int,
    ctx: _FakeReqContext,
) -> ChunkStatus:
    ch = ChunkStatus(chunk_id)
    policy.insert(key, ch, ctx)
    # Simulate CPUOffloadingManager.complete_store(): ref_cnt -1 -> 0, mark_evictable
    ch.ref_cnt = 0
    policy.mark_evictable(key)
    return ch


def test_kestrel_policy_evicts_ephemeral_and_released_before_active_tool_leases():
    policy = KestrelToolAwarePolicy(cache_capacity=8)

    # 1. Agent A (waiting on a slow tool) stores 3 chunks with a 20s lease
    agent_a_ctx = _FakeReqContext(
        req_id="req-a",
        kv_transfer_params={
            "kestrel_session_id": "sess-agent-a",
            "kestrel_tier": "agent_lease",
            "kestrel_lease_ttl_s": 20.0,
        },
        positions={"shared-0": 16, "a-1": 32, "a-2": 48},
    )
    for idx, k in enumerate(["shared-0", "a-1", "a-2"]):
        _insert_ready(policy, k, idx, agent_a_ctx)
    policy.on_request_finished(
        [["shared-0", "a-1", "a-2"]], {"shared-0", "a-1", "a-2"}, set(), agent_a_ctx
    )

    # 2. Agent B shares "shared-0" and finishes with its own private chunk "b-1"
    agent_b_ctx = _FakeReqContext(
        req_id="req-b",
        kv_transfer_params={
            "kestrel_session_id": "sess-agent-b",
            "kestrel_tier": "agent_lease",
            "kestrel_lease_ttl_s": 20.0,
        },
        positions={"shared-0": 16, "b-1": 32},
    )
    policy.on_request_access(["shared-0"], agent_b_ctx)
    _insert_ready(policy, "b-1", 3, agent_b_ctx)
    policy.on_request_finished([["shared-0", "b-1"]], {"b-1"}, {"shared-0"}, agent_b_ctx)

    # 3. Ephemeral 1-shot noise traffic arrives AFTER agents (would sit at MRU head in plain LRU!)
    noise_ctx = _FakeReqContext(
        req_id="req-noise",
        kv_transfer_params={"kestrel_tier": "ephemeral"},
    )
    _insert_ready(policy, "noise-0", 4, noise_ctx)
    _insert_ready(policy, "noise-1", 5, noise_ctx)

    # 4. Agent B completes ("stop") -> proxy piggybacks release of sess-agent-b!
    #    "b-1" must demote to ephemeral (Class 0), while "shared-0" MUST stay leased via Agent A!
    rel_ctx = _FakeReqContext(
        req_id="req-rel",
        kv_transfer_params={"kestrel_release_sessions": ["sess-agent-b"]},
    )
    policy.on_store_miss([], rel_ctx)

    # 5. Request eviction of 3 chunks -> MUST evict noise-0, noise-1, and dead b-1!
    evicted = policy.evict(3, protected=set())
    assert evicted is not None
    evicted_keys = [k for k, _ in evicted]
    assert set(evicted_keys) == {"noise-0", "noise-1", "b-1"}
    assert policy.evictions_by_class[0] == 3
    # Agent A's active tool-wait chunks + shared prefix remain 100% intact!
    assert policy.get("shared-0") is not None
    assert policy.get("a-1") is not None
    assert policy.get("a-2") is not None


def test_kestrel_policy_atomic_eviction_and_ttl_expiry():
    policy = KestrelToolAwarePolicy(cache_capacity=4)
    ctx_short = _FakeReqContext(
        req_id="req-short",
        kv_transfer_params={
            "kestrel_session_id": "sess-short",
            "kestrel_tier": "agent_lease",
            "kestrel_lease_ttl_s": 0.05,
        },
    )
    ctx_long = _FakeReqContext(
        req_id="req-long",
        kv_transfer_params={
            "kestrel_session_id": "sess-long",
            "kestrel_tier": "agent_lease",
            "kestrel_lease_ttl_s": 30.0,
        },
    )
    _insert_ready(policy, "short-0", 0, ctx_short)
    _insert_ready(policy, "long-0", 1, ctx_long)

    # Atomic failure: asking for 2 chunks when 1 is protected must return None & mutate nothing!
    assert policy.evict(2, protected={"long-0"}) is None
    assert policy.get("short-0") is not None
    assert policy.get("long-0") is not None

    # After short-0's TTL expires, it demotes to Class 1 (normal) and is evicted before long-0!
    time.sleep(0.08)
    evicted = policy.evict(1, protected=set())
    assert evicted is not None
    assert [k for k, _ in evicted] == ["short-0"]
    assert policy.leases_expired >= 1
    assert policy.get("long-0") is not None


@pytest.mark.asyncio
async def test_kestrel_proxy_transparent_tool_calls_prefetch_and_release():
    """Verify transparent OpenAI proxy end-to-end against an in-process mock vLLM HTTP transport."""
    recorded_upstream: list[dict[str, Any]] = []

    def _mock_vllm_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        body = json.loads(request.content.decode("utf-8"))
        recorded_upstream.append(body)
        kvp = body.get("kv_transfer_params") or {}

        # Background predictive pre-warm request
        if kvp.get("kestrel_is_prefetch"):
            return httpx.Response(
                200,
                json={
                    "id": "cmpl-pw",
                    "object": "chat.completion",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "."}, "finish_reason": "length"}],
                },
            )

        msgs = body.get("messages") or []
        has_tool_result = any(m.get("role") == "tool" for m in msgs)
        if body.get("tools") and not has_tool_result:
            # Turn 1: model emits a real OpenAI tool_call!
            return httpx.Response(
                200,
                json={
                    "id": "cmpl-t1",
                    "object": "chat.completion",
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "call_1",
                                        "type": "function",
                                        "function": {
                                            "name": "pytest_sandbox",
                                            "arguments": '{"target":"tests/"}',
                                        },
                                    }
                                ],
                            },
                            "finish_reason": "tool_calls",
                        }
                    ],
                },
            )

        # Streaming SSE final turn OR non-streaming ephemeral turn
        if body.get("stream"):
            sse = (
                'data: {"id":"cmpl-s","choices":[{"index":0,"delta":{"content":"All 40 tests passed."},"finish_reason":null}]}\n\n'
                'data: {"id":"cmpl-s","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n'
                "data: [DONE]\n\n"
            )
            return httpx.Response(200, content=sse.encode("utf-8"), headers={"content-type": "text/event-stream"})

        return httpx.Response(
            200,
            json={
                "id": "cmpl-final",
                "object": "chat.completion",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "Done."}, "finish_reason": "stop"}],
            },
        )

    transport = httpx.MockTransport(_mock_vllm_handler)
    async_client = httpx.AsyncClient(base_url="http://mock-vllm", transport=transport)
    cfg = KestrelProxyConfig(
        vllm_base_url="http://mock-vllm",
        enable_predictive_prefetch=True,
        gate_ephemeral_offload=True,
        prefetch_lead_ms=120.0,
        min_prefetch_rtt_ms=100.0,
        min_prefetch_chars=20,
    )
    proxy = KestrelVLLMProxy(cfg, http_client=async_client)
    proxy.latency.seed_prior("pytest_sandbox", 200.0, 20.0)
    app = create_proxy_app(proxy=proxy)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://kestrel-proxy"
    ) as client:
        # 1) Ephemeral 1-shot request -> gated with max_offload_tokens=0 and tier=ephemeral
        r0 = await client.post(
            "/v1/chat/completions",
            json={"model": "qwen", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert r0.status_code == 200
        assert recorded_upstream[-1]["kv_transfer_params"]["kestrel_tier"] == "ephemeral"
        assert recorded_upstream[-1]["kv_transfer_params"]["max_offload_tokens"] == 0

        # 2) Agent Turn 1 (standard OpenAI tools protocol, zero custom headers!)
        base_msgs = [
            {"role": "system", "content": "You are a coding agent."},
            {"role": "user", "content": "Run pytest_sandbox on tests/ and summarize."},
        ]
        tools = [{"type": "function", "function": {"name": "pytest_sandbox", "parameters": {}}}]
        r1 = await client.post(
            "/v1/chat/completions",
            json={"model": "qwen", "messages": base_msgs, "tools": tools},
        )
        assert r1.status_code == 200
        t1_data = r1.json()
        assert t1_data["choices"][0]["finish_reason"] == "tool_calls"
        agent_sid = recorded_upstream[-1]["kv_transfer_params"]["kestrel_session_id"]
        assert recorded_upstream[-1]["kv_transfer_params"]["kestrel_tier"] == "agent_lease"

        # Wait ~180ms simulating real pytest_sandbox execution -> predictive pre-warm fires at ~80ms!
        await asyncio.sleep(0.18)
        assert proxy.prefetches_completed == 1
        assert any((r.get("kv_transfer_params") or {}).get("kestrel_is_prefetch") for r in recorded_upstream)

        # 3) Agent Turn 2 (streaming SSE with tool output -> triggers finish_reason="stop" release!)
        t2_msgs = [
            *base_msgs,
            t1_data["choices"][0]["message"],
            {"role": "tool", "tool_call_id": "call_1", "content": "40 passed in 0.18s"},
        ]
        chunks: list[str] = []
        async with client.stream(
            "POST",
            "/v1/chat/completions",
            json={"model": "qwen", "messages": t2_msgs, "tools": tools, "stream": True},
        ) as r2:
            assert r2.status_code == 200
            async for line in r2.aiter_lines():
                if line:
                    chunks.append(line)
        assert any("All 40 tests passed." in c for c in chunks)
        assert proxy.resumes_after_prefetch_ready == 1
        assert proxy.sessions_released == 1
        assert proxy.latency.stats("pytest_sandbox").sample_count == 1

        # 4) Next request piggybacks kestrel_release_sessions=[agent_sid] to free CPU lease!
        await client.post(
            "/v1/chat/completions",
            json={"model": "qwen", "messages": [{"role": "user", "content": "another one-shot"}]},
        )
        assert agent_sid in recorded_upstream[-1]["kv_transfer_params"]["kestrel_release_sessions"]

    await proxy.aclose()


def test_kestrel_policy_class2_anti_starvation_quota_and_edf_eviction():
    """Verify Class 2 >85% quota sheds excess in EDF order without starving Class 1 normal traffic."""
    # capacity=10, max_leased_ratio=0.80 -> leased_cap=8 (guarantees >=2 slots headroom for Class 1)
    policy = KestrelToolAwarePolicy(cache_capacity=10, max_leased_ratio=0.80)

    # Insert 2 normal (Class 1) chunks
    norm_ctx = _FakeReqContext(req_id="req-norm")
    _insert_ready(policy, "norm-0", 0, norm_ctx)
    _insert_ready(policy, "norm-1", 1, norm_ctx)

    # Insert 10 leased (Class 2) chunks with staggered TTLs:
    # soonest-expiring are "leased-0" (2s), "leased-1" (4s), then longer ones (20s..100s)
    ttls = [60.0, 2.0, 80.0, 4.0, 40.0, 50.0, 70.0, 90.0, 100.0, 110.0]
    for idx, ttl in enumerate(ttls):
        ctx = _FakeReqContext(
            req_id=f"req-l-{idx}",
            kv_transfer_params={
                "kestrel_session_id": f"sess-{idx}",
                "kestrel_tier": "agent_lease",
                "kestrel_lease_ttl_s": ttl,
            },
        )
        _insert_ready(policy, f"leased-{idx}", 10 + idx, ctx)

    # Class 2 holds 10 > cap(8) -> excess=2. Requesting evict(2) MUST shed the 2 soonest-expiring
    # leased chunks (leased-1 @ 2s, leased-3 @ 4s) via EDF and keep BOTH normal chunks intact!
    evicted = policy.evict(2, protected=set())
    assert evicted is not None
    assert [k for k, _ in evicted] == ["leased-1", "leased-3"]
    assert policy.quota_evictions == 2
    assert policy.get("norm-0") is not None
    assert policy.get("norm-1") is not None

    # Now Class 2 is at 8 <= cap(8). Next evict(2) drains Class 1 normal chunks.
    evicted_norm = policy.evict(2, protected=set())
    assert evicted_norm is not None
    assert {k for k, _ in evicted_norm} == {"norm-0", "norm-1"}

    # Fallback eviction when only Class 2 remains MUST still follow EDF (leased-4 @ 40s first!).
    evicted_fb = policy.evict(1, protected=set())
    assert evicted_fb is not None
    assert [k for k, _ in evicted_fb] == ["leased-4"]


@pytest.mark.asyncio
async def test_kestrel_proxy_sse_error_passthrough_and_prometheus_metrics():
    """Verify streaming SSE propagates non-200 HTTP errors cleanly and /metrics exposes Prometheus."""
    from kestrel.proxy.server import derive_session_id

    def _error_or_ok_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        body = json.loads(request.content.decode("utf-8"))
        prompt = str((body.get("messages") or [{}])[-1].get("content", ""))
        if "TRIGGER_400" in prompt:
            return httpx.Response(
                400,
                json={"error": {"message": "context_length_exceeded", "type": "BadRequestError"}},
            )
        if "TRIGGER_503" in prompt:
            return httpx.Response(503, json={"error": {"message": "engine_overloaded"}})
        return httpx.Response(
            200,
            json={
                "id": "cmpl-ok",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
            },
        )

    transport = httpx.MockTransport(_error_or_ok_handler)
    async_client = httpx.AsyncClient(base_url="http://mock-vllm", transport=transport)
    proxy = KestrelVLLMProxy(KestrelProxyConfig(vllm_base_url="http://mock-vllm"), http_client=async_client)
    app = create_proxy_app(proxy=proxy)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://kestrel-proxy"
    ) as client:
        # 1) Streaming request receiving upstream 400 MUST return HTTP 400 JSON (NOT 200 SSE!)
        r400 = await client.post(
            "/v1/chat/completions",
            json={"model": "qwen", "stream": True, "messages": [{"role": "user", "content": "TRIGGER_400"}]},
        )
        assert r400.status_code == 400
        assert "context_length_exceeded" in r400.text

        # 2) Streaming request receiving upstream 503 MUST return HTTP 503
        r503 = await client.post(
            "/v1/chat/completions",
            json={"model": "qwen", "stream": True, "messages": [{"role": "user", "content": "TRIGGER_503"}]},
        )
        assert r503.status_code == 503

        # 3) Prometheus /metrics endpoint
        proxy.latency.observe("web_search", 1450.0)
        rm = await client.get("/metrics")
        assert rm.status_code == 200
        assert "text/plain" in rm.headers.get("content-type", "")
        assert 'kestrel_proxy_requests_total{tier="ephemeral"}' in rm.text
        assert 'kestrel_proxy_tool_rtt_p50_ms{tool="web_search"} 1450.0' in rm.text

    # 4) Full-prefix hashing: >4K prompts sharing identical 5K boilerplate must NOT collide!
    shared_boiler = "A" * 5000
    sid_a = derive_session_id({"messages": [{"role": "user", "content": shared_boiler + "repo_alpha"}]})
    sid_b = derive_session_id({"messages": [{"role": "user", "content": shared_boiler + "repo_beta"}]})
    assert sid_a != sid_b

    await proxy.aclose()


@pytest.mark.asyncio
async def test_kestrel_proxy_zombie_ttl_multiturn_protection_and_zero_prior_learning():
    """Verify idle session TTL sweep, non-tools multi-turn protection, and zero-prior online prefetch."""
    recorded: list[dict[str, Any]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        body = json.loads(request.content.decode("utf-8"))
        recorded.append(body)
        kvp = body.get("kv_transfer_params") or {}
        if kvp.get("kestrel_is_prefetch"):
            return httpx.Response(
                200,
                json={"choices": [{"index": 0, "message": {"role": "assistant", "content": "."}, "finish_reason": "length"}]},
            )
        msgs = body.get("messages") or []
        tool_rounds = sum(1 for m in msgs if m.get("role") == "tool")
        if body.get("tools") and tool_rounds < 2:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": f"call_{tool_rounds}",
                                        "type": "function",
                                        "function": {"name": "cold_tool", "arguments": "{}"},
                                    }
                                ],
                            },
                            "finish_reason": "tool_calls",
                        }
                    ]
                },
            )
        return httpx.Response(
            200,
            json={"choices": [{"index": 0, "message": {"role": "assistant", "content": "done"}, "finish_reason": "stop"}]},
        )

    transport = httpx.MockTransport(_handler)
    async_client = httpx.AsyncClient(base_url="http://mock-vllm", transport=transport)
    cfg = KestrelProxyConfig(
        vllm_base_url="http://mock-vllm",
        enable_predictive_prefetch=True,
        gate_ephemeral_offload=True,
        prefetch_lead_ms=100.0,
        min_prefetch_rtt_ms=120.0,
        min_prefetch_chars=20,
        session_idle_ttl_s=0.25,
    )
    # Note: ZERO seed_prior calls — pure online cold-start learning!
    proxy = KestrelVLLMProxy(cfg, http_client=async_client)
    app = create_proxy_app(proxy=proxy)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://kestrel-proxy"
    ) as client:
        # 1) Plain multi-turn chat WITHOUT OpenAI `tools` must NOT be gated as ephemeral!
        await client.post(
            "/v1/chat/completions",
            json={
                "model": "qwen",
                "messages": [
                    {"role": "system", "content": "You are a tutor."},
                    {"role": "user", "content": "Explain KV cache."},
                    {"role": "assistant", "content": "KV cache stores key/value tensors."},
                    {"role": "user", "content": "How does offloading work?"},
                ],
            },
        )
        assert recorded[-1]["kv_transfer_params"]["kestrel_tier"] == "agent_lease"
        assert "max_offload_tokens" not in recorded[-1]["kv_transfer_params"]

        # 2) Zero-prior online learning across 2 tool pauses of "cold_tool":
        #    Pause 1: cold_tool has NO prior -> skips guessing pre-warm, observes real ~180ms RTT.
        #    Pause 2: cold_tool now has empirical sample ~180ms >= 120ms -> fires pre-warm automatically!
        tools = [{"type": "function", "function": {"name": "cold_tool", "parameters": {}}}]
        msgs: list[dict[str, Any]] = [
            {"role": "system", "content": "You are a coding agent."},
            {"role": "user", "content": "Run cold_tool twice on this codebase."},
        ]
        r1 = await client.post("/v1/chat/completions", json={"model": "qwen", "messages": msgs, "tools": tools})
        assert r1.status_code == 200
        assert proxy.prefetches_scheduled == 0  # Cold-start guard: no blind guess on unknown tool!

        await asyncio.sleep(0.18)
        msgs.append(r1.json()["choices"][0]["message"])
        msgs.append({"role": "tool", "tool_call_id": "call_0", "content": "ok-1"})
        r2 = await client.post("/v1/chat/completions", json={"model": "qwen", "messages": msgs, "tools": tools})
        assert r2.status_code == 200
        assert proxy.latency.stats("cold_tool").sample_count == 1
        assert proxy.prefetches_scheduled == 1  # Online-learned RTT triggered predictive pre-warm!

        await asyncio.sleep(0.18)
        assert proxy.prefetches_completed == 1

        # 3) Abandon that waiting session past session_idle_ttl_s (0.25s) -> next request sweeps it!
        abandoned_sid = recorded[-2]["kv_transfer_params"]["kestrel_session_id"]
        await asyncio.sleep(0.28)
        await client.post(
            "/v1/chat/completions",
            json={"model": "qwen", "messages": [{"role": "user", "content": "ping"}]},
        )
        assert proxy.stale_sessions_swept >= 1
        assert abandoned_sid in (recorded[-1]["kv_transfer_params"].get("kestrel_release_sessions") or [])

    await proxy.aclose()


@pytest.mark.asyncio
async def test_kestrel_proxy_multi_backend_stateless_replicas_and_failover():
    """Verify multi-backend deterministic HRW affinity across 2 stateless proxies + automatic failover."""
    from pathlib import Path

    hits_a: list[dict[str, Any]] = []
    hits_b: list[dict[str, Any]] = []
    fail_a = {"enabled": False}

    def _make_backend_handler(bucket: list[dict[str, Any]], *, can_fail: bool = False):
        def _handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/health":
                return httpx.Response(503 if (can_fail and fail_a["enabled"]) else 200, json={"status": "ok"})
            if can_fail and fail_a["enabled"]:
                return httpx.Response(503, json={"error": {"message": "backend_a_overloaded"}})
            body = json.loads(request.content.decode("utf-8"))
            bucket.append(body)
            return httpx.Response(
                200,
                json={
                    "id": "cmpl-multi",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                },
            )

        return _handler

    urls = ["http://vllm-a:8000", "http://vllm-b:8000"]
    clients_1 = {
        urls[0]: httpx.AsyncClient(base_url=urls[0], transport=httpx.MockTransport(_make_backend_handler(hits_a, can_fail=True))),
        urls[1]: httpx.AsyncClient(base_url=urls[1], transport=httpx.MockTransport(_make_backend_handler(hits_b))),
    }
    clients_2 = {
        urls[0]: httpx.AsyncClient(base_url=urls[0], transport=httpx.MockTransport(_make_backend_handler(hits_a, can_fail=True))),
        urls[1]: httpx.AsyncClient(base_url=urls[1], transport=httpx.MockTransport(_make_backend_handler(hits_b))),
    }

    # Two completely independent stateless Proxy replicas sharing ZERO memory!
    proxy_1 = KestrelVLLMProxy(KestrelProxyConfig(vllm_base_urls=urls, backend_cooldown_s=30.0), http_clients=clients_1)
    proxy_2 = KestrelVLLMProxy(KestrelProxyConfig(vllm_base_urls=urls, backend_cooldown_s=30.0), http_clients=clients_2)
    app_1 = create_proxy_app(proxy=proxy_1)
    app_2 = create_proxy_app(proxy=proxy_2)

    tools = [{"type": "function", "function": {"name": "pytest_sandbox", "parameters": {}}}]
    base_msgs = [
        {"role": "system", "content": "You are a multi-replica coding agent."},
        {"role": "user", "content": "Inspect kestrel multi-backend HRW session routing."},
    ]

    async with (
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app_1), base_url="http://proxy-1") as c1,
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app_2), base_url="http://proxy-2") as c2,
    ):
        # Turn 1 hits Proxy Replica 1; Turn 2 hits Proxy Replica 2 -> MUST land on the SAME vLLM backend
        # with the EXACT SAME kestrel_session_id!
        r1 = await c1.post("/v1/chat/completions", json={"model": "qwen", "messages": base_msgs, "tools": tools})
        r2 = await c2.post(
            "/v1/chat/completions",
            json={
                "model": "qwen",
                "messages": [*base_msgs, {"role": "assistant", "content": "working"}, {"role": "user", "content": "turn 2"}],
                "tools": tools,
            },
        )
        assert r1.status_code == 200 and r2.status_code == 200
        assert r1.headers["x-kestrel-backend"] == r2.headers["x-kestrel-backend"]
        chosen_bucket = hits_a if r1.headers["x-kestrel-backend"] == "vllm-0" else hits_b
        assert len(chosen_bucket) == 2
        assert (
            chosen_bucket[0]["kv_transfer_params"]["kestrel_session_id"]
            == chosen_bucket[1]["kv_transfer_params"]["kestrel_session_id"]
        )

        # Simulate backend A returning 503 -> Proxy 1 MUST fail over cleanly to backend B!
        fail_a["enabled"] = True
        # Send enough distinct sessions to guarantee at least one hashes to backend A and fails over
        for k in range(6):
            rf = await c1.post(
                "/v1/chat/completions",
                json={
                    "model": "qwen",
                    "messages": [{"role": "user", "content": f"failover-probe-session-{k}"}],
                    "tools": tools,
                },
            )
            assert rf.status_code == 200
            assert rf.headers["x-kestrel-backend"] == "vllm-1"
        assert proxy_1.backend_failovers >= 1

        # Verify /metrics exposes per-backend telemetry
        rm = await c1.get("/metrics")
        assert rm.status_code == 200
        assert 'kestrel_proxy_backend_requests_total{backend="vllm-1"}' in rm.text
        assert "kestrel_proxy_backend_failovers_total" in rm.text

    # Verify deploy artifacts exist and contain valid production wiring (zero extra test deps)
    repo_root = Path(__file__).resolve().parent.parent
    compose_txt = (repo_root / "deploy" / "docker-compose.yml").read_text(encoding="utf-8")
    assert "KestrelToolAwarePolicy" in compose_txt and "kestrel-proxy:" in compose_txt
    assert "--scheduling-policy priority" in compose_txt and "--max-num-batched-tokens 512" in compose_txt
    prom_txt = (repo_root / "deploy" / "prometheus.yml").read_text(encoding="utf-8")
    assert "kestrel-proxy:8080" in prom_txt and "vllm:8000" in prom_txt
    graf = json.loads((repo_root / "deploy" / "grafana-dashboard.json").read_text(encoding="utf-8"))
    assert len(graf["panels"]) == 4
    dockerfile_txt = (repo_root / "Dockerfile").read_text(encoding="utf-8")
    assert 'ENTRYPOINT ["kestrel", "proxy"]' in dockerfile_txt

    await proxy_1.aclose()
    await proxy_2.aclose()
    for cl in (*clients_1.values(), *clients_2.values()):
        await cl.aclose()
