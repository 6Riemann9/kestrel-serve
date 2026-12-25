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
