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
    assert r_health.json()["execution_mode"] == "simulator"

    # 2. OpenAI Chat Completions (sync + JSON Schema constrained decoding in simulator mode)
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
    assert body["execution_mode"] == "simulator"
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
    assert r_agent.json()["execution_mode"] == "simulator"
    job_id = r_agent.json()["job_id"]
    assert len(r_agent.json()["steps"]) >= 3

    r_tr = client.get(f"/v1/traces?job_id={job_id}")
    assert r_tr.status_code == 200
    assert len(r_tr.json()["spans"]) > 0

    r_chrome = client.get(f"/v1/traces/{job_id}/chrome")
    assert r_chrome.status_code == 200
    assert len(r_chrome.json()["traceEvents"]) > 0

    # 5. Live 5-Policy Ablation API
    r_bench = client.post("/v1/benchmark/run", json={"scale": "fast", "hbm_blocks": 512})
    assert r_bench.status_code == 200
    bench_data = r_bench.json()
    assert bench_data["execution_mode"] == "simulator"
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


def test_fastapi_hf_paged_backend_real_qwen2_chat_and_agent_loop() -> None:
    """End-to-end HTTP test of `--backend hf` with genuine Qwen2ForCausalLM weights & async offload."""
    import jsonschema
    import torch
    from transformers import Qwen2Config, Qwen2ForCausalLM

    from kestrel.decoding.tokenizer import SimpleSubwordTokenizer
    from kestrel.engine.live_runtime import LiveHFPagedRuntime
    from kestrel.engine.paged_qwen import KestrelPagedQwenEngine

    torch.manual_seed(11)
    tok = SimpleSubwordTokenizer()
    cfg = Qwen2Config(
        vocab_size=tok.vocab_size,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=2048,
        tie_word_embeddings=False,
    )
    hf_model = Qwen2ForCausalLM(cfg)
    engine = KestrelPagedQwenEngine(
        hf_model, num_hbm_blocks=160, num_host_blocks=256, block_size=8, device="cpu", dtype=torch.float32
    )
    live_rt = LiveHFPagedRuntime(
        engine, tok, model_id="Qwen/Qwen2.5-Test-Micro", simulated_io_scale=0.01
    )

    app = create_app(backend="hf", hf_runtime=live_rt)
    client = TestClient(app)

    # 1. Health reports genuine hf_paged_runtime mode
    h = client.get("/healthz").json()
    assert h["execution_mode"] == "hf_paged_runtime"
    assert h["model_id"] == "Qwen/Qwen2.5-Test-Micro"

    # 2. Real model constrained JSON generation through /v1/chat/completions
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
            "model": "Qwen/Qwen2.5-Test-Micro",
            "messages": [{"role": "user", "content": "Query GPU profiles"}],
            "json_schema": schema,
            "max_tokens": 48,
            "stream": False,
        },
    )
    assert r_chat.status_code == 200
    body = r_chat.json()
    assert body["execution_mode"] == "hf_paged_runtime"
    parsed = json.loads(body["choices"][0]["message"]["content"])
    jsonschema.validate(instance=parsed, schema=schema)
    assert body["kestrel"]["model_forward_calls"] >= 1
    assert body["kestrel"]["jump_forward_events"] >= 1

    # 3. Real model free-form SSE streaming
    r_sse = client.post(
        "/v1/chat/completions",
        json={
            "messages": [{"role": "user", "content": "Hello Kestrel"}],
            "max_tokens": 8,
            "stream": True,
        },
    )
    assert r_sse.status_code == 200
    assert "data: [DONE]" in r_sse.text
    assert "hf_paged_runtime" in r_sse.text

    # 4. Real model multi-turn Agent run with sandbox tool execution & physical HBM offload
    r_agent = client.post(
        "/v1/agent/run",
        json={"prompt": "Inspect GPU specs and verify tests", "mode": "react"},
    )
    assert r_agent.status_code == 200
    ag = r_agent.json()
    assert ag["execution_mode"] == "hf_paged_runtime"
    assert len(ag["steps"]) >= 1
    # Verify physical slot invariants (zero leaks after chat + SSE + agent run!)
    engine.verify_slot_invariants()
    assert engine.free_hbm_blocks == 160
    assert engine.free_host_blocks == 256

