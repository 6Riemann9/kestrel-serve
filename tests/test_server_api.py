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
    assert engine.active_hbm_blocks == 0
    assert engine.allocatable_hbm_blocks == 160
    assert engine.free_host_blocks == 256


async def test_live_hf_runtime_true_continuous_batching_streaming_and_multi_branch() -> None:
    """Real concurrent integration test proving decode_batch>1, true streaming, KV lease & CoW pruning."""
    import asyncio
    import time

    import torch
    from transformers import Qwen2Config, Qwen2ForCausalLM

    from kestrel.decoding.tokenizer import SimpleSubwordTokenizer
    from kestrel.engine.live_runtime import LiveHFPagedRuntime
    from kestrel.engine.paged_qwen import KestrelPagedQwenEngine

    torch.manual_seed(23)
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
        hf_model, num_hbm_blocks=256, num_host_blocks=256, block_size=8, device="cpu", dtype=torch.float32
    )
    rt = LiveHFPagedRuntime(
        engine, tok, model_id="Qwen/Qwen2.5-Test-Micro", simulated_io_scale=0.02
    )

    # 1. Submit 4 concurrent chat completions -> MUST truly batch into decode_batch (batch_size >= 2)!
    shared_sys = "System: You are Kestrel AI Infra assistant answering concisely.\n"
    res_list = await asyncio.gather(
        *[
            rt.chat_completion(
                messages=[
                    {"role": "system", "content": shared_sys},
                    {"role": "user", "content": f"Question {i}: check paged KV slots"},
                ],
                max_tokens=10,
            )
            for i in range(4)
        ]
    )
    assert len(res_list) == 4
    assert rt.max_decode_batch_size >= 2, (
        f"Expected true continuous batching (batch_size>=2), got {rt.max_decode_batch_size}"
    )
    assert rt.engine.prefix_cache_hits_blocks >= 1, "Expected real cross-request physical Radix prefix hit!"

    # 2. Verify true token-by-token SSE streaming (first chunk arrives before final chunk completes)
    chunk_times: list[float] = []
    async for raw_sse in rt.stream_chat_completion(
        messages=[{"role": "user", "content": "Stream tokens incrementally"}],
        max_tokens=8,
    ):
        if raw_sse.startswith("data: {"):
            chunk_times.append(time.perf_counter())
    assert len(chunk_times) >= 3
    assert chunk_times[-1] > chunk_times[0]

    # 3. Verify real multi-branch CoW fork + Verifier pruning (bon_pruned) & parallel_dag
    dag_res = await rt.run_agent("Compare T4 and L4 specs", mode="parallel_dag", num_branches=2)
    assert len(dag_res.steps) >= 3

    bon_res = await rt.run_agent("Verify best branch for sql_query", mode="bon_pruned", num_branches=3)
    assert len(bon_res.pruned_branches) >= 1
    assert bon_res.kv_blocks_reclaimed_by_pruning > 0
    assert sum(rt.lease_decisions_count.values()) >= 1

    # Ensure zero HBM/Host leaks after all concurrent chat, streaming, DAG & BoN workloads
    engine.verify_slot_invariants()
    assert engine.active_hbm_blocks == 0
    assert engine.allocatable_hbm_blocks == 256
    assert engine.free_host_blocks == 256


async def test_live_hf_runtime_tight_hbm_admission_headroom_prevents_decode_boundary_oom() -> None:
    """Reproduce tight-HBM decode block-boundary OOM hazard: 6 concurrent sessions on 2-session HBM pool."""
    import asyncio

    import torch
    from transformers import Qwen2Config, Qwen2ForCausalLM

    from kestrel.decoding.tokenizer import SimpleSubwordTokenizer
    from kestrel.engine.live_runtime import LiveHFPagedRuntime
    from kestrel.engine.paged_qwen import KestrelPagedQwenEngine

    torch.manual_seed(99)
    tok = SimpleSubwordTokenizer()
    cfg = Qwen2Config(
        vocab_size=tok.vocab_size,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=512,
        tie_word_embeddings=False,
    )
    hf_model = Qwen2ForCausalLM(cfg)
    # Tight pool: 18 blocks of size 8 (144 tokens total). Each request uses ~6 blocks (48 tok) + decode crosses boundary!
    engine = KestrelPagedQwenEngine(
        hf_model, num_hbm_blocks=18, num_host_blocks=64, block_size=8, device="cpu", dtype=torch.float32
    )
    rt = LiveHFPagedRuntime(engine, tok, model_id="Qwen/TightPool-Micro", simulated_io_scale=0.01)

    # 6 concurrent sessions whose initial prompts end right on a block boundary (40 toks = 5 full blocks)
    # and decode 12 tokens crossing 2 more block boundaries -> would OOM without headroom reservation!
    async def _run_one(i: int) -> None:
        prompt_ids = [10 + ((i * 7 + j) % 100) for j in range(40)]
        await rt._submit_generation(
            seq_id=f"tight-{i}",
            prompt_ids=prompt_ids,
            max_new_tokens=12,
            temperature=0.0,
            use_prefix_cache=False,
        )

    await asyncio.gather(*[_run_one(i) for i in range(6)])
    engine.verify_slot_invariants()
    assert engine.active_hbm_blocks == 0


async def test_live_hf_cluster_runtime_routes_shared_prefixes_to_warm_real_replica() -> None:
    """Verify O(|delta|) PrefixAffinityRouter routes real Qwen2 requests to the warm physical HBM replica."""
    import torch
    from transformers import Qwen2Config, Qwen2ForCausalLM

    from kestrel.decoding.tokenizer import SimpleSubwordTokenizer
    from kestrel.engine.live_runtime import LiveHFClusterRuntime, LiveHFPagedRuntime
    from kestrel.engine.paged_qwen import KestrelPagedQwenEngine

    torch.manual_seed(303)
    tok = SimpleSubwordTokenizer()
    cfg = Qwen2Config(
        vocab_size=tok.vocab_size,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=512,
        tie_word_embeddings=False,
    )
    m0 = Qwen2ForCausalLM(cfg)
    m1 = Qwen2ForCausalLM(cfg)
    m1.load_state_dict(m0.state_dict())

    e0 = KestrelPagedQwenEngine(m0, num_hbm_blocks=64, num_host_blocks=64, block_size=8, device="cpu", dtype=torch.float32)
    e1 = KestrelPagedQwenEngine(m1, num_hbm_blocks=64, num_host_blocks=64, block_size=8, device="cpu", dtype=torch.float32)
    rt0 = LiveHFPagedRuntime(e0, tok, model_id="Qwen/Cluster-Micro")
    rt1 = LiveHFPagedRuntime(e1, tok, model_id="Qwen/Cluster-Micro")
    cluster = LiveHFClusterRuntime({"gpu-0": rt0, "gpu-1": rt1})

    shared_sys = "System: Kestrel distributed prefix routing verification prompt with shared blocks. " * 3
    # Warm replica gpu-0 directly with shared_sys prefix via first routed request
    r1 = await cluster.chat_completion(
        messages=[{"role": "system", "content": shared_sys}, {"role": "user", "content": "Query A"}],
        max_tokens=4,
    )
    first_worker = r1["kestrel"]["worker_id"]

    # Subsequent requests sharing the same system prefix MUST stick to the warm replica and hit HBM Radix cache!
    r2 = await cluster.chat_completion(
        messages=[{"role": "system", "content": shared_sys}, {"role": "user", "content": "Query B"}],
        max_tokens=4,
    )
    assert r2["kestrel"]["worker_id"] == first_worker
    assert r2["kestrel"]["routing"]["matched_hbm_blocks"] >= 2
    assert r2["kestrel"]["prefix_hit_blocks"] >= 2
    assert cluster.router.total_affinity_hits >= 1
    e0.verify_slot_invariants()
    e1.verify_slot_invariants()

