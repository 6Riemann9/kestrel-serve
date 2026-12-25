"""FastAPI Production Serving Gateway for Kestrel.

Exposes:
- ``GET /``: Interactive Mission-Control Telemetry & Agent Playground Dashboard
- ``GET /healthz``: Liveness probe
- ``POST /v1/chat/completions``: OpenAI-compatible Chat Completions (sync & SSE streaming,
  optional JSON Schema constrained decoding with Jump-Forward!)
- ``POST /v1/agent/run``: Execute live ReAct / Parallel DAG / Best-of-N Pruned Agent jobs
- ``POST /v1/benchmark/run``: Execute live 5-Policy Ablation matrix and return comparison stats
- ``GET /v1/cluster/status``: Live workers, router metrics, HBM/Host slot heatmaps, Radix tree
- ``GET /v1/traces`` & ``GET /v1/traces/{job_id}/chrome``: Waterfall & Chrome Trace JSON
- ``GET /metrics``: Standard Prometheus 0.0.4 metrics endpoint
"""

from __future__ import annotations

import asyncio
import copy
import json
import time
import uuid
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse, PlainTextResponse, StreamingResponse
from pydantic import BaseModel, Field

from kestrel.agent.dag_runtime import AgentClusterRuntime, _make_guided_logit_fn
from kestrel.config import (
    EngineConfig,
    KVPoolConfig,
    LeasePolicyConfig,
    LeasePolicyMode,
    SchedulerConfig,
    SchedulerPolicy,
)
from kestrel.decoding.constrained_decoder import ConstrainedDecoder
from kestrel.engine.continuous_batch import KestrelWorkerEngine
from kestrel.engine.hardware_profile import get_hardware_profile
from kestrel.kv.tool_latency import ToolLatencyEstimator

STATIC_DIR = Path(__file__).parent / "static"


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: str = "kestrel-qwen2.5-7b"
    messages: list[ChatMessage]
    max_tokens: int = Field(default=128, ge=1, le=2048)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    stream: bool = False
    json_schema: dict[str, Any] | None = None
    enable_jump_forward: bool = True
    session_id: str | None = None


class AgentRunRequest(BaseModel):
    prompt: str = Field(
        default="Analyze T4 vs L4 PCIe KV offload latency and run pytest_sandbox verification."
    )
    mode: str = Field(default="react", pattern="^(react|parallel_dag|bon_pruned)$")
    num_branches: int = Field(default=3, ge=2, le=5)


class BenchmarkRunRequest(BaseModel):
    scale: str = Field(default="fast", pattern="^(fast|standard)$")
    hardware_profile: str = "colab-t4-qwen7b"
    hbm_blocks: int = Field(default=640, ge=64, le=4096)
    host_blocks: int = Field(default=4096, ge=256, le=16384)


def run_policy_ablation_matrix(
    *,
    scale: str = "fast",
    hardware_name: str = "colab-t4-qwen7b",
    hbm_blocks: int = 640,
    host_blocks: int = 4096,
    seed: int = 42,
) -> dict[str, Any]:
    """Run the 5-policy apples-to-apples ablation benchmark on identical Agentic workloads."""
    # Lazy import keeps benchmarks module optional at package import time
    from kestrel.workloads import generate_mixed_agent_workload

    hw = get_hardware_profile(hardware_name)
    jobs = generate_mixed_agent_workload(scale=scale, seed=seed)

    policies: list[tuple[str, LeasePolicyMode, SchedulerPolicy, bool, bool]] = [
        ("EVICT + FCFS", LeasePolicyMode.EVICT, SchedulerPolicy.FCFS, False, False),
        ("PIN_ALL + FCFS", LeasePolicyMode.PIN_ALL, SchedulerPolicy.FCFS, False, False),
        ("LRU_OFFLOAD + FCFS", LeasePolicyMode.LRU_OFFLOAD, SchedulerPolicy.FCFS, False, False),
        (
            "KESTREL (Lease Only)",
            LeasePolicyMode.KESTREL_NO_PREFETCH,
            SchedulerPolicy.PREFIX_LOCALITY,
            False,
            False,
        ),
        (
            "KESTREL (Full)",
            LeasePolicyMode.KESTREL,
            SchedulerPolicy.CRITICAL_PATH_DAG,
            True,
            True,
        ),
    ]

    results: list[dict[str, Any]] = []
    for label, lease_mode, sched_policy, jf_en, prune_en in policies:
        cfg = EngineConfig(
            hardware=hw,
            kv_pool=KVPoolConfig(
                block_size=16,
                hbm_blocks=hbm_blocks,
                host_blocks=host_blocks,
                kv_bytes_per_token=hw.kv_bytes_per_token,
            ),
            lease=LeasePolicyConfig(
                mode=lease_mode,
                enable_predictive_prefetch=(lease_mode == LeasePolicyMode.KESTREL),
            ),
            scheduler=SchedulerConfig(policy=sched_policy, max_batch_tokens=4096, max_batch_seqs=24),
            enable_jump_forward=jf_en,
            enable_branch_pruning=prune_en,
            seed=seed,
        )
        est = ToolLatencyEstimator()
        est.seed_prior("ast_lookup", 45.0, 10.0)
        est.seed_prior("doc_search", 900.0, 140.0)
        est.seed_prior("pytest_sandbox", 2200.0, 350.0)

        eng = KestrelWorkerEngine("bench-worker-0", cfg, latency_estimator=est)
        for job in copy.deepcopy(jobs):
            eng.submit_job(job)
        summary = eng.run_until_idle()
        m = summary["metrics"]
        jct = m["histograms"].get("agent_jct_ms", {"p50": 0, "p95": 0, "mean": 0})
        ttft = m["histograms"].get("ttft_ms", {"p50": 0, "p95": 0, "mean": 0})
        reload_st = m["histograms"].get("exposed_reload_stall_ms", {"mean": 0, "p95": 0})
        counters = m["counters"]
        derived = m["derived"]
        results.append(
            {
                "label": label,
                "policy_mode": lease_mode.value,
                "scheduler": sched_policy.value,
                "jobs_completed": summary["jobs_completed"],
                "total_clock_ms": summary["total_clock_ms"],
                "jct_mean_ms": jct["mean"],
                "jct_p50_ms": jct["p50"],
                "jct_p95_ms": jct["p95"],
                "ttft_p50_ms": ttft["p50"],
                "ttft_p95_ms": ttft["p95"],
                "exposed_reload_mean_ms": reload_st["mean"],
                "kv_reuse_rate": derived["kv_reuse_rate"],
                "hbm_hit_rate": derived["hbm_hit_rate"],
                "prefetch_accuracy": derived["prefetch_accuracy"],
                "kv_blocks_recomputed": int(counters.get("kv_blocks_recomputed", 0)),
                "kv_blocks_hit_hbm": int(counters.get("kv_blocks_hit_hbm", 0)),
                "kv_blocks_hit_host": int(counters.get("kv_blocks_hit_host", 0)),
                "jump_forward_steps_saved": int(counters.get("jump_forward_steps_saved", 0)),
                "branches_pruned": int(counters.get("branches_pruned", 0)),
                "lease_decisions": summary["lease_decisions"],
            }
        )

    baseline = results[0]
    kestrel_full = results[-1]
    jct_speedup = baseline["jct_p95_ms"] / max(kestrel_full["jct_p95_ms"], 1.0)
    ttft_speedup = baseline["ttft_p95_ms"] / max(kestrel_full["ttft_p95_ms"], 1.0)
    recompute_reduction = (
        1.0 - kestrel_full["kv_blocks_recomputed"] / max(baseline["kv_blocks_recomputed"], 1)
    )

    return {
        "hardware_profile": hardware_name,
        "scale": scale,
        "hbm_blocks": hbm_blocks,
        "num_jobs": len(jobs),
        "policies": results,
        "highlights": {
            "p95_jct_speedup_vs_evict": round(jct_speedup, 2),
            "p95_ttft_speedup_vs_evict": round(ttft_speedup, 2),
            "kv_recompute_reduction_pct": round(max(0.0, recompute_reduction * 100.0), 1),
        },
    }


def _deterministic_schema_example(schema: dict[str, Any]) -> Any:
    """Build a deterministic, readable valid instance for simulator-mode schema previews (no random noise!)."""
    if schema.get("enum"):
        return schema["enum"][0]
    stype = schema.get("type", "string")
    if stype == "object":
        props = schema.get("properties", {})
        required = list(schema.get("required", []))
        keys = list(required) + [k for k in props if k not in required]
        return {k: _deterministic_schema_example(props[k]) for k in keys if k in props}
    if stype == "string":
        max_len = int(schema.get("maxLength", 16))
        return "kestrel_query"[: max(1, max_len)]
    if stype == "integer":
        return 10
    if stype == "number":
        return 0.95
    if stype == "boolean":
        return True
    if stype == "array":
        item_schema = schema.get("items", {"type": "string"})
        return [_deterministic_schema_example(item_schema)]
    return None


def create_app(
    *,
    num_workers: int = 3,
    hardware_name: str = "colab-t4-qwen7b",
    hbm_blocks_per_worker: int = 96,
    simulated_io_scale: float = 0.35,
    backend: str = "sim",
    model_id: str | None = None,
    device: str = "auto",
    dtype: str = "auto",
    host_blocks: int = 2048,
    enable_cuda_graphs: bool = False,
    hf_runtime: Any | None = None,
) -> FastAPI:
    """Create configured Kestrel FastAPI application instance.

    Supports two explicitly-labeled execution modes:
    - ``backend="hf"``: Real PyTorch/HuggingFace PagedAttention runtime (``KestrelPagedQwenEngine``)
      serving genuine ``Qwen2.5`` weights on GPU/CPU with real async KV offload & constrained decoding.
    - ``backend="sim"``: Multi-worker discrete-event simulator & playground for CPU CI / scheduling demos.
    """
    if backend not in ("sim", "hf"):
        raise ValueError(f"Unsupported backend {backend!r}; expected 'sim' or 'hf'")

    hw = get_hardware_profile(hardware_name)
    cfg = EngineConfig(
        hardware=hw,
        kv_pool=KVPoolConfig(
            block_size=16,
            hbm_blocks=hbm_blocks_per_worker,
            host_blocks=max(host_blocks, hbm_blocks_per_worker * 4),
            kv_bytes_per_token=hw.kv_bytes_per_token,
        ),
        lease=LeasePolicyConfig(mode=LeasePolicyMode.KESTREL),
        scheduler=SchedulerConfig(policy=SchedulerPolicy.CRITICAL_PATH_DAG),
    )
    cluster = AgentClusterRuntime(
        num_workers=num_workers,
        config=cfg,
        simulated_io_scale=simulated_io_scale,
    )

    live_hf: Any | None = hf_runtime
    if backend == "hf" and live_hf is None:
        from kestrel.engine.live_runtime import LiveHFPagedRuntime

        live_hf = LiveHFPagedRuntime.from_pretrained(
            model_id or "Qwen/Qwen2.5-1.5B-Instruct",
            num_hbm_blocks=hbm_blocks_per_worker,
            num_host_blocks=host_blocks,
            device=device,
            dtype=dtype,
            simulated_io_scale=simulated_io_scale,
            enable_cuda_graphs=enable_cuda_graphs,
        )

    execution_mode = "hf_paged_runtime" if live_hf is not None else "simulator"

    app = FastAPI(
        title="Kestrel Agentic Inference Runtime",
        version="0.2.0",
        description="Tool-RTT-Aware Tiered KV Offload & PagedAttention Runtime (+ Multi-Worker Scheduling Simulator)",
    )
    app.state.cluster = cluster
    app.state.hf_runtime = live_hf
    app.state.execution_mode = execution_mode

    @app.get("/", response_class=HTMLResponse)
    async def dashboard_index() -> HTMLResponse:
        index_path = STATIC_DIR / "index.html"
        if not index_path.exists():
            return HTMLResponse("<h1>Kestrel Dashboard static file missing</h1>", status_code=500)
        return HTMLResponse(index_path.read_text(encoding="utf-8"))

    @app.get("/healthz")
    async def healthz() -> dict[str, Any]:
        payload: dict[str, Any] = {
            "status": "ok",
            "execution_mode": execution_mode,
            "workers": 1 if live_hf is not None else len(cluster.workers),
            "hardware": hw.name,
            "version": "0.2.0",
        }
        if live_hf is not None:
            payload["model_id"] = live_hf.model_id
            payload["device"] = str(live_hf.engine.device)
            payload["used_triton"] = live_hf.engine.use_triton
            payload["cuda_graphs_enabled"] = live_hf.engine.cuda_graphs_enabled
        return payload

    @app.get("/metrics", response_class=PlainTextResponse)
    async def prometheus_metrics() -> PlainTextResponse:
        if live_hf is not None:
            return PlainTextResponse(
                content=live_hf.metrics.render_prometheus(),
                media_type="text/plain; version=0.0.4",
            )
        cluster.sync_router_directory()
        return PlainTextResponse(
            content=cluster.metrics.render_prometheus(),
            media_type="text/plain; version=0.0.4",
        )

    @app.get("/v1/cluster/status")
    async def cluster_status() -> dict[str, Any]:
        if live_hf is not None:
            return live_hf.status_snapshot()
        snap = cluster.cluster_status()
        snap["execution_mode"] = "simulator"
        return snap

    @app.get("/v1/traces")
    async def list_traces(
        job_id: str | None = Query(default=None),
        limit: int = Query(default=300, ge=1, le=2000),
    ) -> dict[str, Any]:
        tracer = live_hf.tracer if live_hf is not None else cluster.tracer
        return {
            "execution_mode": execution_mode,
            "jobs": tracer.recent_jobs(limit=25),
            "spans": tracer.get_spans(job_id=job_id, limit=limit),
        }

    @app.get("/v1/traces/{job_id}/chrome")
    async def export_chrome_trace(job_id: str) -> dict[str, Any]:
        tracer = live_hf.tracer if live_hf is not None else cluster.tracer
        trace = tracer.export_chrome_trace(job_id=job_id)
        if not trace["traceEvents"]:
            raise HTTPException(status_code=404, detail=f"No trace spans found for job {job_id!r}")
        return trace

    @app.post("/v1/agent/run")
    async def run_agent_endpoint(req: AgentRunRequest) -> dict[str, Any]:
        if live_hf is not None:
            result = await live_hf.run_agent(
                req.prompt,
                mode=req.mode,
                num_branches=req.num_branches,
            )
            out = result.to_dict()
            out["execution_mode"] = "hf_paged_runtime"
            out["model_id"] = live_hf.model_id
            return out
        result = await cluster.run_agent(
            req.prompt,
            mode=req.mode,
            num_branches=req.num_branches,
        )
        out = result.to_dict()
        out["execution_mode"] = "simulator"
        return out

    @app.post("/v1/benchmark/run")
    async def run_benchmark_endpoint(req: BenchmarkRunRequest) -> dict[str, Any]:
        res = await asyncio.to_thread(
            run_policy_ablation_matrix,
            scale=req.scale,
            hardware_name=req.hardware_profile,
            hbm_blocks=req.hbm_blocks,
            host_blocks=req.host_blocks,
        )
        res["execution_mode"] = "simulator"
        return res

    @app.post("/v1/chat/completions")
    async def chat_completions(req: ChatCompletionRequest) -> Any:
        if live_hf is not None:
            msg_dicts = [{"role": m.role, "content": m.content} for m in req.messages]
            if req.stream:
                return StreamingResponse(
                    live_hf.stream_chat_completion(
                        messages=msg_dicts,
                        max_tokens=req.max_tokens,
                        temperature=req.temperature,
                        json_schema=req.json_schema,
                        enable_jump_forward=req.enable_jump_forward,
                        session_id=req.session_id,
                    ),
                    media_type="text/event-stream",
                )
            return await live_hf.chat_completion(
                messages=msg_dicts,
                max_tokens=req.max_tokens,
                temperature=req.temperature,
                json_schema=req.json_schema,
                enable_jump_forward=req.enable_jump_forward,
                session_id=req.session_id,
            )

        prompt_text = "\n".join(f"{m.role}: {m.content}" for m in req.messages)
        prompt_tokens = cluster.tokenizer.encode(prompt_text)
        session_key = req.session_id or f"chat-{uuid.uuid4().hex[:8]}"
        cluster.sync_router_directory()
        routing = cluster.router.route(prompt_tokens, session_key=session_key)
        worker = cluster.workers[routing.selected_worker_id]

        t0 = cluster._now_ms()
        ok, match, _ = worker.pool.attach_sequence(session_key, prompt_tokens, t0)
        if not ok:
            worker.lease_manager.tick(t0)
            worker.pool.attach_sequence(session_key, prompt_tokens, t0)

        jf_saved = 0
        if req.json_schema is not None:
            decoder = ConstrainedDecoder(req.json_schema, cluster.tokenizer)
            # Honest deterministic simulator preview (never Gaussian random noise!).
            # For real LLM constrained logits, launch with `kestrel serve --backend hf --model ...`.
            target_json = json.dumps(_deterministic_schema_example(req.json_schema), ensure_ascii=True)
            stats = decoder.generate(
                _make_guided_logit_fn(cluster.tokenizer, target_json),
                max_tokens=req.max_tokens,
                enable_jump_forward=req.enable_jump_forward,
            )
            reply_text = stats.output_text
            completion_tokens = stats.token_ids
            jf_saved = stats.jump_forward_tokens
        else:
            reply_text = (
                f"[Kestrel Simulator/{worker.worker_id}] Routed via {routing.strategy.value} "
                f"(HBM prefix hits: {match.hbm_hit_count} blocks, Host hits: {match.host_hit_count}, "
                f"misses: {match.miss_count}). Prompt processed ({len(prompt_tokens)} tokens). "
                "Start with `--backend hf --model Qwen/Qwen2.5-1.5B-Instruct` for real LLM inference."
            )
            completion_tokens = cluster.tokenizer.encode(reply_text)[: req.max_tokens]

        worker.pool.append_tokens(session_key, completion_tokens, cluster._now_ms())
        worker.pool.release_sequence(session_key, keep_in_radix_cache=True)
        cluster.metrics.inc("kv_blocks_hit_hbm", float(match.hbm_hit_count))
        cluster.metrics.inc("kv_blocks_hit_host", float(match.host_hit_count))
        cluster.metrics.inc("kv_blocks_recomputed", float(match.miss_count))
        if jf_saved:
            cluster.metrics.inc("jump_forward_steps_saved", float(jf_saved))
        cluster.sync_router_directory()

        completion_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        created = int(time.time())

        if req.stream:
            async def _sse_stream() -> AsyncIterator[str]:
                words = reply_text.split(" ")
                for idx, word in enumerate(words):
                    delta = word + ("" if idx == len(words) - 1 else " ")
                    chunk = {
                        "id": completion_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": req.model,
                        "execution_mode": "simulator",
                        "choices": [{"index": 0, "delta": {"content": delta}, "finish_reason": None}],
                    }
                    yield f"data: {json.dumps(chunk)}\n\n"
                    await asyncio.sleep(0.005)
                final_chunk = {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": req.model,
                    "execution_mode": "simulator",
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    "kestrel": {
                        "execution_mode": "simulator",
                        "worker_id": worker.worker_id,
                        "hbm_hit_blocks": match.hbm_hit_count,
                        "jump_forward_steps_saved": jf_saved,
                    },
                }
                yield f"data: {json.dumps(final_chunk)}\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(_sse_stream(), media_type="text/event-stream")

        return {
            "id": completion_id,
            "object": "chat.completion",
            "created": created,
            "model": req.model,
            "execution_mode": "simulator",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": reply_text},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": len(prompt_tokens),
                "completion_tokens": len(completion_tokens),
                "total_tokens": len(prompt_tokens) + len(completion_tokens),
            },
            "kestrel": {
                "execution_mode": "simulator",
                "worker_id": worker.worker_id,
                "routing": routing.to_dict(),
                "hbm_hit_blocks": match.hbm_hit_count,
                "host_hit_blocks": match.host_hit_count,
                "recompute_blocks": match.miss_count,
                "jump_forward_steps_saved": jf_saved,
            },
        }

    return app
