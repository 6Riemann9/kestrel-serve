"""End-to-end FastAPI tests: OpenAI sync/SSE chat, live Agent runs, Traces, Prometheus & Ablation."""

from __future__ import annotations

import json

from fastapi.testclient import TestClient

from kestrel.server.app import create_app


def test_fastapi_endpoints_end_to_end() -> None:
    app = create_app(num_workers=3, hbm_blocks_per_worker=64, simulated_io_scale=0.01)
    client = TestClient(app)

    # 1. Dashboard & health
    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "KESTREL" in r_home.text

    r_health = client.get("/healthz")
    assert r_health.status_code == 200
    assert r_health.json()["workers"] == 3

    # 2. OpenAI Chat Completions (sync + JSON Schema constrained decoding)
    schema = {
        "type": "object",
        "properties": {
            "tool": {"type": "string", "enum": ["sql_query", "doc_search"]},
            "limit": {"type": "integer"},
        },
        "required": ["tool", "limit"],
    }
    r_chat = client.post(
        "/v1/chat/completions",
        json={
            "model": "kestrel-qwen2.5-7b",
            "messages": [{"role": "user", "content": "Query GPU profiles"}],
            "json_schema": schema,
            "stream": False,
        },
    )
    assert r_chat.status_code == 200
    body = r_chat.json()
    parsed = json.loads(body["choices"][0]["message"]["content"])
    assert parsed["tool"] in ("sql_query", "doc_search")
    assert isinstance(parsed["limit"], int)
    assert body["kestrel"]["jump_forward_steps_saved"] > 0

    # 3. OpenAI Chat Completions SSE Streaming
    r_stream = client.post(
        "/v1/chat/completions",
        json={
            "messages": [{"role": "user", "content": "Explain Kestrel KV leasing"}],
            "stream": True,
        },
    )
    assert r_stream.status_code == 200
    assert "text/event-stream" in r_stream.headers["content-type"]
    assert "data: [DONE]" in r_stream.text

    # 4. Live Agent Run + Trace Waterfall + Chrome Trace Export
    r_agent = client.post(
        "/v1/agent/run",
        json={"prompt": "Analyze T4 vs L4 sql_query and run sandbox_test", "mode": "bon_pruned", "num_branches": 3},
    )
    assert r_agent.status_code == 200
    job_id = r_agent.json()["job_id"]
    assert len(r_agent.json()["steps"]) >= 3

    r_tr = client.get(f"/v1/traces?job_id={job_id}")
    assert r_tr.status_code == 200
    assert len(r_tr.json()["spans"]) > 0

    r_chrome = client.get(f"/v1/traces/{job_id}/chrome")
    assert r_chrome.status_code == 200
    assert len(r_chrome.json()["traceEvents"]) > 0

    # 5. Live 5-Policy Ablation API
    r_bench = client.post("/v1/benchmark/run", json={"scale": "fast", "hbm_blocks": 128})
    assert r_bench.status_code == 200
    bench_data = r_bench.json()
    assert len(bench_data["policies"]) == 5
    evict_p95 = bench_data["policies"][0]["jct_p95_ms"]
    kestrel_p95 = bench_data["policies"][-1]["jct_p95_ms"]
    assert kestrel_p95 < evict_p95

    # 6. Cluster Status & Prometheus /metrics
    r_status = client.get("/v1/cluster/status")
    assert r_status.status_code == 200
    assert len(r_status.json()["workers"]) == 3

    r_prom = client.get("/metrics")
    assert r_prom.status_code == 200
    assert "kestrel_kv_reuse_rate" in r_prom.text
