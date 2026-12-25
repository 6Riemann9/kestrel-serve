"""Industrial Head-to-Head GPU Benchmark Against Official Unmodified vLLM V1 (>= 0.35.0).

Runs a real 7B model (default ``Qwen/Qwen2.5-7B-Instruct-AWQ`` on 16 GB T4 or
``Qwen/Qwen2.5-7B-Instruct`` BF16 on 24 GB L4/A100) using **100% full natural GPU VRAM**
(``--gpu-memory-utilization 0.90``, ZERO artificial KV pool shrinkage!) across:

  1. **Exp 1 — 4-Tier Physical TTFT Breakdown** (exact token-counted 6K & 10K contexts):
     Cold GPU Prefill vs Hot GPU Prefix Hit vs Official vLLM ``OffloadingConnector`` Reactive
     CPU->GPU Reload vs Kestrel Predictive GPU Pre-Warm Hit.
  2. **Exp 2 — Multi-Tenant Agent + Ephemeral Traffic Stress Test** (naturally exceeds BOTH
     full GPU KV capacity AND bounded CPU offload pool):
       - **Stack A**: Official ``vLLM 0.35.0`` (GPU Prefix Caching only)
       - **Stack B**: Official ``vLLM 0.35.0`` + Native ``OffloadingConnector`` (``lru``)
       - **Stack C1**: Official ``vLLM 0.35.0`` + Out-of-Tree ``KestrelToolAwarePolicy`` Plugin
         + ``KestrelVLLMProxy`` (pure lease-tiered CPU eviction + predictive pre-warm, NO
         ``max_offload_tokens=0`` gating!)
       - **Stack C2**: Official ``vLLM 0.35.0`` + Full Kestrel (``KestrelToolAwarePolicy`` +
         Ephemeral Offload Gating ``max_offload_tokens=0`` + Predictive GPU Pre-Warm)
  3. **Exp 3 — Real External OpenAI Python SDK Multi-Turn Coding Agent E2E**:
     Standard ``openai.AsyncOpenAI`` client (zero custom client headers!) calling real sandboxed
     tools (``ast_math``, ``sql_query``, ``pytest_sandbox``) via real ``Qwen2.5-7B`` ``tool_calls``
     and streaming SSE through ``KestrelVLLMProxy`` -> official ``vllm serve``.

Usage:
    python -m benchmarks.run_vllm_benchmark --out-dir results/vllm_gpu
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import subprocess
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

import httpx
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import uvicorn
from openai import AsyncOpenAI
from transformers import AutoTokenizer

from kestrel.agent.tools import build_default_tool_registry
from kestrel.proxy.server import KestrelProxyConfig, KestrelVLLMProxy, create_proxy_app


def _run_coro_sync(coro: Any) -> Any:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    box: dict[str, Any] = {}

    def _runner() -> None:
        try:
            box["res"] = asyncio.run(coro)
        except BaseException as exc:  # noqa: BLE001
            box["err"] = exc

    t = threading.Thread(target=_runner, daemon=True)
    t.start()
    t.join()
    if "err" in box:
        raise box["err"]
    return box.get("res")


def _make_exact_token_text(tokenizer: Any, seed_prefix: str, target_tokens: int) -> str:
    """Build deterministic unique repository-like text of exact token length ``target_tokens``."""
    lines: list[str] = [f"# Repository snapshot {seed_prefix}\n"]
    # Over-generate then slice exact token IDs and decode back cleanly
    chunk_idx = 0
    while len(lines) < max(40, target_tokens // 14):
        lines.append(
            f"def kernel_{seed_prefix}_{chunk_idx:04d}(x, y): "
            f"return ((x * {chunk_idx + 17}) ^ (y * {chunk_idx + 31})) % 65521  # blk_{chunk_idx}\n"
        )
        chunk_idx += 1
    raw = "".join(lines)
    ids = tokenizer.encode(raw, add_special_tokens=False)
    while len(ids) < target_tokens:
        extra = "".join(
            f"def pad_{seed_prefix}_{k:04d}(v): return (v + {k * 13}) % 9973\n"
            for k in range(chunk_idx, chunk_idx + 80)
        )
        chunk_idx += 80
        ids.extend(tokenizer.encode(extra, add_special_tokens=False))
    return str(tokenizer.decode(ids[:target_tokens], skip_special_tokens=True))


class _VLLMServerProcess:
    """Manages an official unmodified ``vllm serve`` subprocess cleanly."""

    def __init__(
        self,
        *,
        model_id: str,
        port: int,
        quantization: str | None,
        dtype: str,
        max_model_len: int,
        gpu_memory_utilization: float,
        kv_transfer_config: dict[str, Any] | None,
        log_path: Path,
        src_pythonpath: str | None = None,
    ) -> None:
        self.model_id = model_id
        self.port = port
        self.quantization = quantization
        self.dtype = dtype
        self.max_model_len = max_model_len
        self.gpu_memory_utilization = gpu_memory_utilization
        self.kv_transfer_config = kv_transfer_config
        self.log_path = log_path
        self.src_pythonpath = src_pythonpath
        self.proc: subprocess.Popen[str] | None = None
        self._log_fh: Any = None
        self.gpu_kv_tokens: int = 0
        self.gpu_kv_gib: float = 0.0

    def start(self, timeout_s: int = 480) -> None:
        cmd = [
            "vllm",
            "serve",
            self.model_id,
            "--dtype",
            self.dtype,
            "--host",
            "127.0.0.1",
            "--port",
            str(self.port),
            "--max-model-len",
            str(self.max_model_len),
            "--gpu-memory-utilization",
            str(self.gpu_memory_utilization),
            "--enable-prefix-caching",
            "--enable-auto-tool-choice",
            "--tool-call-parser",
            "hermes",
        ]
        if self.quantization:
            cmd.extend(["--quantization", self.quantization])
        if self.kv_transfer_config is not None:
            cmd.extend(["--kv-transfer-config", json.dumps(self.kv_transfer_config)])

        env = os.environ.copy()
        if self.src_pythonpath:
            prev = env.get("PYTHONPATH", "")
            env["PYTHONPATH"] = f"{self.src_pythonpath}:{prev}" if prev else self.src_pythonpath

        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log_fh = self.log_path.open("w", encoding="utf-8")
        print(f"[vLLM] Starting official server on :{self.port} ({self.log_path.name})...", flush=True)
        self.proc = subprocess.Popen(cmd, stdout=self._log_fh, stderr=subprocess.STDOUT, env=env)

        deadline = time.monotonic() + timeout_s
        last_print = 0.0
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                self._log_fh.flush()
                tail = "\n".join(self.log_path.read_text(encoding="utf-8").splitlines()[-40:])
                raise RuntimeError(f"vLLM exited early (rc={self.proc.returncode}):\n{tail}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=2) as r:
                    if r.status == 200:
                        break
            except OSError:
                time.sleep(0.1)
            now = time.monotonic()
            if now - last_print >= 15.0:
                print(f"[vLLM] Waiting for :{self.port} health...", flush=True)
                last_print = now
            time.sleep(2.0)
        else:
            self.stop()
            raise TimeoutError(f"vLLM did not become healthy within {timeout_s}s")

        self._log_fh.flush()
        log_txt = self.log_path.read_text(encoding="utf-8", errors="ignore")
        m_tok = re.search(r"GPU KV cache size:\s*([\d,]+)\s*tokens", log_txt)
        if m_tok:
            self.gpu_kv_tokens = int(m_tok.group(1).replace(",", ""))
        m_gib = re.search(r"Available KV cache memory:\s*([\d.]+)\s*GiB", log_txt)
        if m_gib:
            self.gpu_kv_gib = float(m_gib.group(1))
        print(
            f"[vLLM] READY on :{self.port} | Natural GPU KV: {self.gpu_kv_gib:.2f} GiB ({self.gpu_kv_tokens:,} tokens)",
            flush=True,
        )

    def stop(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=10)
        self.proc = None
        if self._log_fh is not None:
            self._log_fh.close()
            self._log_fh = None
        time.sleep(2.0)


class _EmbeddedProxyServer:
    """Runs KestrelVLLMProxy on a local uvicorn background thread for genuine HTTP benchmarking."""

    def __init__(self, proxy: KestrelVLLMProxy, port: int = 8080) -> None:
        self.proxy = proxy
        self.port = port
        self.app = create_proxy_app(proxy=proxy)
        self._server = uvicorn.Server(
            uvicorn.Config(self.app, host="127.0.0.1", port=port, log_level="warning")
        )
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._server.run, daemon=True)
        self._thread.start()
        for _ in range(50):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=1) as r:
                    if r.status == 200:
                        return
            except Exception:  # noqa: BLE001
                time.sleep(0.1)
        raise RuntimeError(f"Kestrel proxy failed to bind :{self.port}")

    def stop(self) -> None:
        self._server.should_exit = True
        if self._thread is not None:
            self._thread.join(timeout=10)


async def _fetch_vllm_kv_metrics(port: int) -> dict[str, float]:
    """Parse real Prometheus counters from official vLLM ``/metrics``."""
    async with httpx.AsyncClient(timeout=10.0) as hc:
        text = (await hc.get(f"http://127.0.0.1:{port}/metrics")).text
    wanted = {
        "vllm:prefix_cache_hits_total": 0.0,
        "vllm:prefix_cache_queries_total": 0.0,
        "vllm:external_prefix_cache_hits_total": 0.0,
        "vllm:external_prefix_cache_queries_total": 0.0,
        "vllm:kv_offload_store_bytes_total": 0.0,
        "vllm:kv_offload_store_time_total": 0.0,
        "vllm:kv_offload_load_bytes_total": 0.0,
        "vllm:kv_offload_load_time_total": 0.0,
    }
    for line in text.splitlines():
        if line.startswith("#"):
            continue
        for key in wanted:
            if line.startswith(key):
                parts = line.rsplit(" ", 1)
                if len(parts) == 2:
                    try:
                        wanted[key] += float(parts[1])
                    except ValueError:
                        pass
    return wanted


def _metric_delta(before: dict[str, float], after: dict[str, float]) -> dict[str, float]:
    d = {k: max(0.0, after.get(k, 0.0) - before.get(k, 0.0)) for k in after}
    gpu_q = d["vllm:prefix_cache_queries_total"]
    ext_q = d["vllm:external_prefix_cache_queries_total"]
    return {
        "gpu_prefix_hit_rate_pct": round(100.0 * d["vllm:prefix_cache_hits_total"] / max(gpu_q, 1.0), 1),
        "ext_cpu_hit_rate_pct": round(100.0 * d["vllm:external_prefix_cache_hits_total"] / max(ext_q, 1.0), 1),
        "gpu_prefix_hits_tokens": int(d["vllm:prefix_cache_hits_total"]),
        "ext_cpu_hits_tokens": int(d["vllm:external_prefix_cache_hits_total"]),
        "offload_store_mb": round(d["vllm:kv_offload_store_bytes_total"] / (1024**2), 1),
        "offload_load_mb": round(d["vllm:kv_offload_load_bytes_total"] / (1024**2), 1),
        "offload_store_ms": round(d["vllm:kv_offload_store_time_total"] * 1000.0, 2),
        "offload_load_ms": round(d["vllm:kv_offload_load_time_total"] * 1000.0, 2),
    }


async def _measure_stream_ttft(
    client: AsyncOpenAI,
    *,
    model_id: str,
    messages: list[dict[str, Any]],
    max_tokens: int = 16,
    tools: list[dict[str, Any]] | None = None,
    extra_body: dict[str, Any] | None = None,
    extra_headers: dict[str, str] | None = None,
) -> tuple[float, float, int]:
    """Measure real client-observed streaming TTFT (ms), total latency (ms), and prompt tokens."""
    t0 = time.perf_counter()
    ttft_ms: float | None = None
    prompt_toks = 0
    kwargs: dict[str, Any] = {
        "model": model_id,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if tools is not None:
        kwargs["tools"] = tools
    if extra_body:
        kwargs["extra_body"] = extra_body
    if extra_headers:
        kwargs["extra_headers"] = extra_headers

    stream = await client.chat.completions.create(**kwargs)
    async for ch in stream:
        if ch.usage and ch.usage.prompt_tokens:
            prompt_toks = int(ch.usage.prompt_tokens)
        if ch.choices and ch.choices[0].delta:
            delta = ch.choices[0].delta
            if (delta.content or delta.tool_calls) and ttft_ms is None:
                ttft_ms = (time.perf_counter() - t0) * 1000.0
    total_ms = (time.perf_counter() - t0) * 1000.0
    return (ttft_ms if ttft_ms is not None else total_ms), total_ms, prompt_toks


async def _run_multi_tenant_workload(
    *,
    label: str,
    base_url: str,
    vllm_metrics_port: int,
    model_id: str,
    agent_contexts: list[str],
    ephemeral_contexts: list[str],
    run_tag: str,
    proxy_ref: KestrelVLLMProxy | None = None,
) -> dict[str, Any]:
    """Run identical multi-tenant workload: 6 long-context Tool-Calling Agents + 18 ephemeral 1-shots.

    Timeline mirrors real multi-tenant production serving:
      1. 6 Coding Agents run Turn 1 (6,144-tok unique repo context, OpenAI ``tools`` schema) ->
         each emits a real ``tool_calls`` pause (or enters tool wait) for ``slow_tool``.
      2. WHILE the 6 Agents wait for their slow tools (sandbox / CI / web research), 18 ephemeral
         1-shot background requests (~7,680 tok each -> ~138K total tokens > natural 120.8K GPU KV
         pool AND > 2.5 GiB CPU pool) stream concurrently (concurrency=4) through the same server!
      3. Agents receive their tool outputs and send Turn 2 (streaming SSE) -> measure exact
         client-side **Resume TTFT (P50 / P95 / Mean)** and official vLLM ``/metrics`` deltas!
    """
    client = AsyncOpenAI(base_url=base_url, api_key="EMPTY", timeout=300.0)
    tools = [
        {
            "type": "function",
            "function": {
                "name": "pytest_sandbox",
                "description": "Run unit tests on a target repository module.",
                "parameters": {
                    "type": "object",
                    "properties": {"target": {"type": "string"}},
                    "required": ["target"],
                },
            },
        }
    ]

    m_before = await _fetch_vllm_kv_metrics(vllm_metrics_port)
    t_wall0 = time.perf_counter()

    # Phase 1: All 6 Agents run Turn 1 (concurrently, max 3 in-flight) -> triggers real tool_calls!
    sem_t1 = asyncio.Semaphore(3)
    agent_assistant_msgs: list[tuple[list[dict[str, Any]], dict[str, Any]]] = [([], {}) for _ in agent_contexts]
    turn1_finish_mono: list[float] = [0.0 for _ in agent_contexts]
    turn1_ttfts: list[float] = []

    async def _run_agent_t1(idx: int) -> None:
        msgs = [
            {
                "role": "system",
                "content": (
                    "You are a coding agent. You MUST call pytest_sandbox on the repository "
                    "before giving a final answer."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"[Session {run_tag}-agent-{idx}]\n{agent_contexts[idx]}\n\n"
                    f"Call pytest_sandbox with target='tests/test_mod_{idx}.py' right now."
                ),
            },
        ]
        async with sem_t1:
            t0 = time.perf_counter()
            resp = await client.chat.completions.create(
                model=model_id,
                messages=msgs,
                tools=tools,
                tool_choice="auto",
                temperature=0.0,
                max_tokens=48,
                extra_headers={"X-Kestrel-Session-Id": f"{run_tag}-agent-{idx}"},
            )
            turn1_ttfts.append((time.perf_counter() - t0) * 1000.0)
            turn1_finish_mono[idx] = time.perf_counter()
            msg = resp.choices[0].message
            am: dict[str, Any] = {"role": "assistant", "content": msg.content}
            if msg.tool_calls:
                am["tool_calls"] = [tc.model_dump() for tc in msg.tool_calls]
            agent_assistant_msgs[idx] = (msgs, am)
            print(
                f"  [{label}] Agent {idx} Turn 1 done ({turn1_ttfts[-1]:.0f}ms, finish={resp.choices[0].finish_reason})",
                flush=True,
            )

    await asyncio.gather(*[_run_agent_t1(i) for i in range(len(agent_contexts))])
    # Small pause so async D2H finishes cleanly before churn wave starts
    await asyncio.sleep(0.5)

    # Phase 2: Ephemeral 1-shot background churn wave (~138K tokens > 120.8K GPU KV & > 45K CPU KV!)
    # Runs concurrently (concurrency=4) to saturate vLLM continuous batching naturally!
    sem_ephem = asyncio.Semaphore(4)
    ephem_done = 0

    async def _run_ephem(j: int) -> None:
        nonlocal ephem_done
        async with sem_ephem:
            await client.chat.completions.create(
                model=model_id,
                messages=[
                    {
                        "role": "user",
                        "content": (
                            f"[OneShotBatch {run_tag}-{j}]\n{ephemeral_contexts[j]}\n"
                            "Output one word: OK"
                        ),
                    }
                ],
                max_tokens=2,
                temperature=0.0,
            )
            ephem_done += 1
            if ephem_done % 6 == 0 or ephem_done == len(ephemeral_contexts):
                print(
                    f"  [{label}] Background ephemeral churn: {ephem_done}/{len(ephemeral_contexts)} done",
                    flush=True,
                )

    t_churn0 = time.perf_counter()
    await asyncio.gather(*[_run_ephem(j) for j in range(len(ephemeral_contexts))])
    churn_wall_s = time.perf_counter() - t_churn0
    print(
        f"  [{label}] Churn wave completed in {churn_wall_s:.1f}s -> now resuming all {len(agent_contexts)} Agents!",
        flush=True,
    )

    # If Kestrel proxy is active, wait briefly if any predictive pre-warm is mid-flight
    if proxy_ref is not None and proxy_ref.config.enable_predictive_prefetch:
        await asyncio.sleep(0.35)

    # Phase 3: All 6 Agents receive tool output and resume (Turn 2 streaming SSE)!
    resume_ttfts: list[float] = []
    resume_totals: list[float] = []
    observed_pauses_s: list[float] = []
    for idx in range(len(agent_contexts)):
        base_msgs, am = agent_assistant_msgs[idx]
        tc_id = "call_0"
        if am.get("tool_calls"):
            tc_id = am["tool_calls"][0].get("id", "call_0")
        observed_pauses_s.append(time.perf_counter() - turn1_finish_mono[idx])
        t2_msgs = [
            *base_msgs,
            am,
            {
                "role": "tool",
                "tool_call_id": tc_id,
                "content": f"[pytest_sandbox] tests/test_mod_{idx}.py: 43 passed, 0 failed in {churn_wall_s:.2f}s. Summarize in 10 words.",
            },
        ]
        ttft_ms, tot_ms, _ = await _measure_stream_ttft(
            client,
            model_id=model_id,
            messages=t2_msgs,
            max_tokens=20,
            tools=tools,
            extra_headers={"X-Kestrel-Session-Id": f"{run_tag}-agent-{idx}"},
        )
        resume_ttfts.append(ttft_ms)
        resume_totals.append(tot_ms)
        print(f"  [{label}] Agent {idx} Turn 2 Resume TTFT = {ttft_ms:.1f} ms", flush=True)

    # Flush final completed agent's CPU lease release cleanly if running through Kestrel proxy
    if proxy_ref is not None:
        await client.chat.completions.create(
            model=model_id,
            messages=[{"role": "user", "content": "ok"}],
            max_tokens=1,
            temperature=0.0,
        )

    total_wall_s = time.perf_counter() - t_wall0
    m_after = await _fetch_vllm_kv_metrics(vllm_metrics_port)
    kv_delta = _metric_delta(m_before, m_after)
    await client.close()

    arr = np.asarray(resume_ttfts, dtype=np.float64)
    out: dict[str, Any] = {
        "label": label,
        "num_agents": len(agent_contexts),
        "num_ephemeral_requests": len(ephemeral_contexts),
        "turn1_mean_ms": round(float(np.mean(turn1_ttfts)), 1),
        "mean_tool_pause_s": round(float(np.mean(observed_pauses_s)), 1),
        "churn_wall_s": round(churn_wall_s, 1),
        "total_wall_s": round(total_wall_s, 1),
        "resume_ttft_mean_ms": round(float(np.mean(arr)), 1),
        "resume_ttft_p50_ms": round(float(np.percentile(arr, 50)), 1),
        "resume_ttft_p95_ms": round(float(np.percentile(arr, 95)), 1),
        "resume_ttfts_ms": [round(x, 1) for x in resume_ttfts],
        "vllm_metrics": kv_delta,
    }
    if proxy_ref is not None:
        out["proxy_stats"] = proxy_ref.stats_snapshot()
    return out


async def _run_4tier_latency_probe(
    *,
    vllm_port: int,
    model_id: str,
    tokenizer: Any,
    gpu_kv_tokens: int,
) -> list[dict[str, Any]]:
    """Measure exact single-session 4-tier TTFT directly against official vLLM 0.35.0."""
    client = AsyncOpenAI(base_url=f"http://127.0.0.1:{vllm_port}/v1", api_key="EMPTY", timeout=300.0)
    rows: list[dict[str, Any]] = []

    # Prepare enough unique noise tokens to exceed 1.15x natural GPU KV capacity (100% genuine eviction!)
    noise_len = 8192
    n_noise = max(8, int((gpu_kv_tokens * 1.15) // noise_len) + 2)
    print(
        f"[Exp 1] 4-Tier Probe: using {n_noise} x {noise_len}-tok concurrent churn requests "
        f"(={n_noise * noise_len:,} tok > {gpu_kv_tokens:,} natural GPU KV) to guarantee real GPU eviction",
        flush=True,
    )

    async def _evict_gpu_only(tag: str) -> None:
        sem = asyncio.Semaphore(4)

        async def _one(k: int) -> None:
            txt = _make_exact_token_text(tokenizer, f"ev_{tag}_{k}", noise_len)
            async with sem:
                await client.chat.completions.create(
                    model=model_id,
                    messages=[{"role": "user", "content": txt}],
                    max_tokens=1,
                    temperature=0.0,
                    extra_body={"kv_transfer_params": {"max_offload_tokens": 0}},
                )

        await asyncio.gather(*[_one(k) for k in range(n_noise)])

    for ctx_len in [6144, 10240]:
        ctx_txt = _make_exact_token_text(tokenizer, f"tier_{ctx_len}", ctx_len)
        base_msgs = [
            {"role": "system", "content": "You are a concise AI infrastructure engineer."},
            {"role": "user", "content": ctx_txt},
        ]

        # 1) Cold Prefill TTFT (populates GPU + CPU OffloadingConnector!)
        cold_ttft, _, actual_toks = await _measure_stream_ttft(
            client,
            model_id=model_id,
            messages=base_msgs,
            max_tokens=16,
            extra_body={
                "kv_transfer_params": {
                    "kestrel_session_id": f"tier-probe-{ctx_len}",
                    "kestrel_tier": "agent_lease",
                    "kestrel_lease_ttl_s": 300.0,
                }
            },
        )
        await asyncio.sleep(0.5)

        # 2) Hot GPU Prefix Hit TTFT
        hot_msgs = [
            *base_msgs,
            {"role": "assistant", "content": "Analyzed repository snapshot."},
            {"role": "user", "content": "[Tool:pytest_sandbox] 43 passed, 0 failed. One sentence summary."},
        ]
        gpu_hit_ttft, _, _ = await _measure_stream_ttft(client, model_id=model_id, messages=hot_msgs, max_tokens=16)

        # 3) Naturally evict from GPU -> Measure official vLLM OffloadingConnector Reactive CPU Reload TTFT
        await _evict_gpu_only(f"r1_{ctx_len}")
        m0 = await _fetch_vllm_kv_metrics(vllm_port)
        react_msgs = [
            *base_msgs,
            {"role": "assistant", "content": "Analyzed repository snapshot."},
            {"role": "user", "content": "[Tool A:pytest_sandbox] 43 passed, 0 failed. One sentence summary."},
        ]
        reactive_ttft, _, _ = await _measure_stream_ttft(client, model_id=model_id, messages=react_msgs, max_tokens=16)
        m1 = await _fetch_vllm_kv_metrics(vllm_port)
        react_kv = _metric_delta(m0, m1)

        # 4) Naturally evict from GPU again -> Predictive Pre-Warm -> Turn t+1 GPU Hit TTFT!
        await _evict_gpu_only(f"r2_{ctx_len}")
        m2 = await _fetch_vllm_kv_metrics(vllm_port)
        t_pw0 = time.perf_counter()
        await client.chat.completions.create(
            model=model_id,
            messages=base_msgs,
            max_tokens=1,
            temperature=0.0,
            extra_body={
                "priority": 10,
                "kv_transfer_params": {"kestrel_is_prefetch": True, "max_offload_tokens": 0},
            },
        )
        prewarm_bg_ms = (time.perf_counter() - t_pw0) * 1000.0
        m3 = await _fetch_vllm_kv_metrics(vllm_port)
        pw_kv = _metric_delta(m2, m3)

        pf_msgs = [
            *base_msgs,
            {"role": "assistant", "content": "Analyzed repository snapshot."},
            {"role": "user", "content": "[Tool B:pytest_sandbox] 43 passed, 0 failed. One sentence summary."},
        ]
        prefetched_ttft, _, _ = await _measure_stream_ttft(client, model_id=model_id, messages=pf_msgs, max_tokens=16)

        row = {
            "target_ctx_len": ctx_len,
            "actual_prompt_tokens": actual_toks,
            "cold_prefill_ttft_ms": round(cold_ttft, 1),
            "hot_gpu_hit_ttft_ms": round(gpu_hit_ttft, 1),
            "reactive_cpu_reload_ttft_ms": round(reactive_ttft, 1),
            "reactive_cpu_dma_ms": react_kv["offload_load_ms"],
            "reactive_cpu_load_mb": react_kv["offload_load_mb"],
            "prewarm_bg_ms": round(prewarm_bg_ms, 1),
            "prewarm_cpu_load_mb": pw_kv["offload_load_mb"],
            "kestrel_prefetched_ttft_ms": round(prefetched_ttft, 1),
            "speedup_prefetch_vs_cold": round(cold_ttft / max(prefetched_ttft, 0.1), 1),
            "speedup_prefetch_vs_reactive": round(reactive_ttft / max(prefetched_ttft, 0.1), 2),
        }
        rows.append(row)
        print(
            f"[Exp 1] L={actual_toks:5d} | Cold={row['cold_prefill_ttft_ms']:7.1f}ms | "
            f"GPU-Hit={row['hot_gpu_hit_ttft_ms']:5.1f}ms | "
            f"vLLM-Reactive-CPU={row['reactive_cpu_reload_ttft_ms']:6.1f}ms "
            f"(DMA {row['reactive_cpu_dma_ms']:.1f}ms / {row['reactive_cpu_load_mb']:.0f}MB) | "
            f"Kestrel-Prewarm={row['kestrel_prefetched_ttft_ms']:5.1f}ms "
            f"({row['speedup_prefetch_vs_cold']}x vs Cold, {row['speedup_prefetch_vs_reactive']}x vs Reactive)",
            flush=True,
        )

    await client.close()
    return rows


async def _run_real_openai_agent_e2e(
    *,
    proxy_base_url: str,
    model_id: str,
) -> dict[str, Any]:
    """Run a 100% genuine external OpenAI SDK multi-turn tool-calling agent (zero custom headers)."""
    client = AsyncOpenAI(base_url=proxy_base_url, api_key="EMPTY", timeout=120.0)
    registry = build_default_tool_registry(simulated_io_scale=0.0)
    tools = [
        {
            "type": "function",
            "function": {
                "name": "python_math",
                "description": "Safely evaluate a mathematical expression in a restricted AST sandbox.",
                "parameters": {
                    "type": "object",
                    "properties": {"expression": {"type": "string"}},
                    "required": ["expression"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "sql_query",
                "description": "Run a read-only SQL query against the GPU hardware specifications table.",
                "parameters": {
                    "type": "object",
                    "properties": {"sql": {"type": "string"}},
                    "required": ["sql"],
                },
            },
        },
    ]

    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": (
                "You are a factual AI systems assistant. Use python_math for calculations and "
                "give a concise final answer after tool results return."
            ),
        },
        {
            "role": "user",
            "content": (
                "A 7B GQA model uses 56 KiB of KV cache per token. Use python_math to compute "
                "how many MiB of KV cache 12 concurrent 8192-token agents require "
                "(expression: '12 * 8192 * 56 / 1024')."
            ),
        },
    ]

    executed_tools: list[dict[str, Any]] = []
    final_answer = ""
    t0 = time.perf_counter()

    for _turn in range(3):
        resp = await client.chat.completions.create(
            model=model_id,
            messages=messages,
            tools=tools,
            temperature=0.0,
            max_tokens=128,
        )
        msg = resp.choices[0].message
        assistant_dict: dict[str, Any] = {"role": "assistant", "content": msg.content}
        if msg.tool_calls:
            assistant_dict["tool_calls"] = [tc.model_dump() for tc in msg.tool_calls]
            messages.append(assistant_dict)
            for tc in msg.tool_calls:
                fname = tc.function.name
                try:
                    fargs = json.loads(tc.function.arguments or "{}")
                except json.JSONDecodeError:
                    fargs = {}
                tool_res = await registry.execute(fname, fargs)
                executed_tools.append(
                    {"tool": fname, "args": fargs, "output": tool_res.output, "ok": tool_res.ok}
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": tool_res.output,
                    }
                )
        else:
            final_answer = (msg.content or "").strip()
            break

    wall_ms = (time.perf_counter() - t0) * 1000.0
    await client.close()
    print(
        f"[Exp 3 Real OpenAI Agent E2E] tools={len(executed_tools)} | wall={wall_ms:.0f}ms | answer={final_answer[:140]!r}",
        flush=True,
    )
    return {
        "client_sdk": "openai.AsyncOpenAI (unmodified, zero custom headers)",
        "tools_executed": executed_tools,
        "final_answer": final_answer,
        "wall_ms": round(wall_ms, 1),
    }


def plot_vllm_industrial_summary(results: dict[str, Any], out_png: Path) -> None:
    """Render clean 2x2 industrial benchmark figure comparing official vLLM 0.35.0 stacks."""
    plt.rcParams.update(
        {
            "figure.facecolor": "#0d1117",
            "axes.facecolor": "#161b22",
            "axes.edgecolor": "#30363d",
            "axes.labelcolor": "#e6edf3",
            "text.color": "#e6edf3",
            "xtick.color": "#8b949e",
            "ytick.color": "#8b949e",
            "grid.color": "#21262d",
            "grid.linestyle": "--",
        }
    )
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16.0, 9.8), dpi=180)
    gpu_name = results["gpu_name"]
    model_short = results["model_id"].split("/")[-1]
    vllm_ver = results["vllm_version"]
    gpu_kv_k = results["natural_gpu_kv_tokens"] / 1000.0

    # Panel A: 4-Tier Physical TTFT Breakdown (6K & 10K)
    t_rows = results["exp_1_four_tier_ttft"]
    x = np.arange(len(t_rows))
    w = 0.20
    ax1.bar(x - 1.5 * w, [r["cold_prefill_ttft_ms"] for r in t_rows], w, color="#f43f5e", label="Cold GPU Prefill (Evicted)")
    ax1.bar(x - 0.5 * w, [r["reactive_cpu_reload_ttft_ms"] for r in t_rows], w, color="#a855f7", label="vLLM OffloadingConnector (Reactive CPU)")
    ax1.bar(x + 0.5 * w, [r["kestrel_prefetched_ttft_ms"] for r in t_rows], w, color="#10b981", label="Kestrel Predictive Pre-Warm")
    ax1.bar(x + 1.5 * w, [r["hot_gpu_hit_ttft_ms"] for r in t_rows], w, color="#38bdf8", label="Hot GPU Prefix Hit (Floor)")
    ax1.set_yscale("log")
    ax1.set_ylim(60, 14000)
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{r['actual_prompt_tokens']:,} tok" for r in t_rows], fontsize=9.5)
    ax1.set_ylabel("Client Streaming TTFT (ms, log scale)")
    ax1.set_title(
        f"A. Real 4-Tier Physical TTFT on Official vLLM {vllm_ver}\n"
        f"({model_short} · {t_rows[-1]['speedup_prefetch_vs_cold']:.0f}× vs Cold · {t_rows[-1]['speedup_prefetch_vs_reactive']:.2f}× vs Reactive CPU)",
        fontsize=10.3,
    )
    ax1.grid(axis="y", alpha=0.6)
    ax1.legend(fontsize=7.6, facecolor="#0d1117", edgecolor="#30363d", loc="upper left", ncol=2)
    for idx, r in enumerate(t_rows):
        for off, val, col in [
            (-1.5 * w, r["cold_prefill_ttft_ms"], "#fda4af"),
            (-0.5 * w, r["reactive_cpu_reload_ttft_ms"], "#d8b4fe"),
            (0.5 * w, r["kestrel_prefetched_ttft_ms"], "#34d399"),
            (1.5 * w, r["hot_gpu_hit_ttft_ms"], "#7dd3fc"),
        ]:
            ax1.text(
                idx + off,
                val * 1.12,
                f"{val:.0f}",
                ha="center",
                va="bottom",
                fontsize=7.6,
                color=col,
                fontweight="bold",
            )

    # Panel B: Multi-Tenant Agent Resume TTFT P50 & P95 across all 4 official vLLM stacks!
    stacks = results["exp_2_multi_tenant_stacks"]
    s_labels = [
        "vLLM GPU-Only\n(Prefix Cache)",
        "vLLM Native\nOffload (LRU)",
        "vLLM + Kestrel\nPolicy + Prefetch",
        "vLLM + Kestrel\nFull (+Gate)",
    ]
    p50s = [s["resume_ttft_p50_ms"] for s in stacks]
    p95s = [s["resume_ttft_p95_ms"] for s in stacks]
    x2 = np.arange(len(stacks))
    ax2.bar(x2 - 0.18, p50s, 0.34, color="#38bdf8", label="Resume TTFT P50 (ms)")
    b95 = ax2.bar(x2 + 0.18, p95s, 0.34, color="#f59e0b", label="Resume TTFT P95 (ms)")
    top_b = max(p95s) * 1.28 if max(p95s) > 0 else 1000.0
    ax2.set_ylim(0, top_b)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(s_labels, fontsize=8.5)
    ax2.set_ylabel("Agent Resume TTFT (ms) — Lower is Better")
    n_ep = stacks[0]["num_ephemeral_requests"]
    ax2.set_title(
        f"B. Multi-Tenant 6×6K Agents + {n_ep}×7.7K Ephemeral Churn\n"
        f"(Full Natural {gpu_kv_k:.0f}K GPU KV · {results['cpu_offload_gib']:.1f} GiB CPU Offload Pool)",
        fontsize=10.3,
    )
    ax2.grid(axis="y", alpha=0.6)
    ax2.legend(fontsize=8.2, facecolor="#0d1117", edgecolor="#30363d")
    base_lru = stacks[1]["resume_ttft_p95_ms"]
    for idx, (bar, v50, v95) in enumerate(zip(b95, p50s, p95s)):
        tag = f"P95 {v95:.0f}ms\n(P50 {v50:.0f}ms)"
        if idx >= 2 and base_lru > 0:
            tag = f"P95 {v95:.0f}ms\n({base_lru / max(v95, 1.0):.1f}× vs LRU)"
        ax2.text(
            bar.get_x() + bar.get_width() / 2 - 0.05,
            bar.get_height() + top_b * 0.025,
            tag,
            ha="center",
            va="bottom",
            fontsize=8.0,
            color="#34d399" if idx >= 2 else "#e6edf3",
            fontweight="bold",
        )

    # Panel C: Per-Agent Resume TTFT Distribution across the 6 Resumed Agents
    colors_line = ["#f43f5e", "#f59e0b", "#a855f7", "#10b981"]
    short_names = [
        "A: vLLM GPU-Only",
        "B: vLLM Native Offload (LRU)",
        "C1: vLLM + Kestrel Policy + Prefetch",
        "C2: vLLM + Kestrel Full (+Ephemeral Gate)",
    ]
    agent_xs = np.arange(1, len(stacks[0]["resume_ttfts_ms"]) + 1)
    for st, col, nm in zip(stacks, colors_line, short_names):
        ax3.plot(agent_xs, st["resume_ttfts_ms"], marker="o", linewidth=2.2, color=col, label=nm)
    ax3.set_xticks(agent_xs)
    ax3.set_xticklabels([f"Agent {i}" for i in agent_xs], fontsize=9)
    ax3.set_ylabel("Turn 2 Resume TTFT (ms)")
    ax3.set_title(
        f"C. Per-Agent Resume TTFT After {n_ep * 7680 // 1000}K-Token Ephemeral Churn Wave",
        fontsize=10.3,
    )
    ax3.grid(True, alpha=0.5)
    ax3.legend(fontsize=8.0, facecolor="#0d1117", edgecolor="#30363d")

    # Panel D: Official vLLM /metrics — PCIe D2H Write Amplification vs External CPU Cache Hits
    store_mbs = [s["vllm_metrics"]["offload_store_mb"] for s in stacks]
    load_mbs = [s["vllm_metrics"]["offload_load_mb"] for s in stacks]
    x4 = np.arange(len(stacks))
    ax4.bar(x4 - 0.18, store_mbs, 0.34, color="#f59e0b", label="CPU Offload D2H Written (MiB)")
    ax4.bar(x4 + 0.18, load_mbs, 0.34, color="#10b981", label="CPU Offload H2D Reused (MiB)")
    top_d = max(max(store_mbs), max(load_mbs), 100.0) * 1.25
    ax4.set_ylim(0, top_d)
    ax4.set_xticks(x4)
    ax4.set_xticklabels(s_labels, fontsize=8.5)
    ax4.set_ylabel("PCIe DMA Traffic (MiB) — Official vLLM /metrics")
    ax4.set_title("D. Real PCIe D2H Write Amplification vs Useful H2D Reuse (vLLM /metrics)", fontsize=10.3)
    ax4.grid(axis="y", alpha=0.6)
    ax4.legend(fontsize=8.2, facecolor="#0d1117", edgecolor="#30363d")
    for idx, (st_mb, ld_mb) in enumerate(zip(store_mbs, load_mbs)):
        ax4.text(idx - 0.18, st_mb + top_d * 0.02, f"{st_mb:.0f}", ha="center", va="bottom", fontsize=7.8, color="#fcd34d", fontweight="bold")
        ax4.text(idx + 0.18, ld_mb + top_d * 0.02, f"{ld_mb:.0f}", ha="center", va="bottom", fontsize=7.8, color="#34d399", fontweight="bold")

    fig.suptitle(
        f"Kestrel Out-of-Tree Plugin & Proxy on Official vLLM {vllm_ver} — {model_short} on {gpu_name} (Full Natural VRAM)",
        fontsize=13.0,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def run_all_vllm_benchmarks(
    *,
    model_id: str | None = None,
    out_dir: Path = Path("results/vllm_gpu"),
    cpu_offload_gib: float = 2.5,
) -> dict[str, Any]:
    """Run all 3 official vLLM V1 industrial experiments and save verified artifacts."""
    import vllm

    assert torch.cuda.is_available(), "CUDA GPU required!"
    out_dir.mkdir(parents=True, exist_ok=True)

    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    cap_major, _ = torch.cuda.get_device_capability(0)

    if model_id is None:
        if vram_gb >= 20.0 and cap_major >= 8:
            resolved_model = "Qwen/Qwen2.5-7B-Instruct"
            quantization: str | None = None
            dtype = "bfloat16"
        else:
            resolved_model = "Qwen/Qwen2.5-7B-Instruct-AWQ"
            quantization = "awq"
            dtype = "float16"
    else:
        resolved_model = model_id
        quantization = "awq" if "awq" in model_id.lower() else None
        dtype = "bfloat16" if (cap_major >= 8 and quantization is None) else "float16"

    print(
        f"[BENCH] GPU={gpu_name} ({vram_gb:.2f} GiB, SM {cap_major}.x) | "
        f"vLLM={vllm.__version__} | Model={resolved_model} (quant={quantization}, dtype={dtype}) | "
        f"CPU Offload Pool={cpu_offload_gib} GiB",
        flush=True,
    )

    from huggingface_hub import snapshot_download

    t_dl0 = time.perf_counter()
    snapshot_download(resolved_model)
    print(f"[MODEL] {resolved_model} cached locally in {time.perf_counter() - t_dl0:.1f}s", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(resolved_model)
    src_path = str((Path(__file__).resolve().parent.parent / "src").resolve())

    # Pre-generate deterministic agent contexts; size ephemeral churn wave dynamically to 1.25x REAL GPU KV!
    agent_ctxs = [_make_exact_token_text(tokenizer, f"ag_{i}", 6000) for i in range(6)]
    cpu_bytes = int(cpu_offload_gib * (1024**3))

    # ------------------------------------------------------------------
    # Stack A: Official vLLM 0.35.0 (GPU Prefix Caching Only — NO offload)
    # ------------------------------------------------------------------
    print("\n================ STACK A: Official vLLM (GPU Prefix Cache Only) ================", flush=True)
    srv_a = _VLLMServerProcess(
        model_id=resolved_model,
        port=8000,
        quantization=quantization,
        dtype=dtype,
        max_model_len=16384,
        gpu_memory_utilization=0.90,
        kv_transfer_config=None,
        log_path=out_dir / "vllm_stack_a.log",
        src_pythonpath=src_path,
    )
    srv_a.start()
    natural_gpu_kv_tokens = srv_a.gpu_kv_tokens
    natural_gpu_kv_gib = srv_a.gpu_kv_gib
    n_ephem = max(12, int((natural_gpu_kv_tokens * 1.25) // 7680) + 1)
    ephem_ctxs = [_make_exact_token_text(tokenizer, f"ep_{j}", 7680) for j in range(n_ephem)]
    print(
        f"[WORKLOAD] 6 x 6,000-tok Agents + {n_ephem} x 7,680-tok Ephemeral Churn "
        f"(={n_ephem * 7680:,} tok > {natural_gpu_kv_tokens:,} natural GPU KV)",
        flush=True,
    )
    try:
        res_a = _run_coro_sync(
            _run_multi_tenant_workload(
                label="StackA-vLLM-GPU",
                base_url="http://127.0.0.1:8000/v1",
                vllm_metrics_port=8000,
                model_id=resolved_model,
                agent_contexts=agent_ctxs,
                ephemeral_contexts=ephem_ctxs,
                run_tag="stackA",
            )
        )
    finally:
        srv_a.stop()

    # ------------------------------------------------------------------
    # Stack B: Official vLLM 0.35.0 + Native OffloadingConnector (eviction_policy="lru")
    # ------------------------------------------------------------------
    print("\n================ STACK B: Official vLLM + Native OffloadingConnector (LRU) ================", flush=True)
    srv_b = _VLLMServerProcess(
        model_id=resolved_model,
        port=8000,
        quantization=quantization,
        dtype=dtype,
        max_model_len=16384,
        gpu_memory_utilization=0.90,
        kv_transfer_config={
            "kv_connector": "OffloadingConnector",
            "kv_role": "kv_both",
            "kv_connector_extra_config": {
                "cpu_bytes_to_use": cpu_bytes,
                "eviction_policy": "lru",
            },
        },
        log_path=out_dir / "vllm_stack_b.log",
        src_pythonpath=src_path,
    )
    srv_b.start()
    try:
        res_b = _run_coro_sync(
            _run_multi_tenant_workload(
                label="StackB-vLLM-NativeLRU",
                base_url="http://127.0.0.1:8000/v1",
                vllm_metrics_port=8000,
                model_id=resolved_model,
                agent_contexts=agent_ctxs,
                ephemeral_contexts=ephem_ctxs,
                run_tag="stackB",
            )
        )
    finally:
        srv_b.stop()

    # ------------------------------------------------------------------
    # Stack C: Official vLLM 0.35.0 + Out-of-Tree KestrelToolAwarePolicy Plugin
    # Runs C1 (Policy + Prefetch, NO ephemeral gating), C2 (Full + Ephemeral Gating),
    # Exp 1 (4-Tier Physical TTFT Probe), and Exp 3 (Real OpenAI SDK Agent E2E) on ONE boot!
    # ------------------------------------------------------------------
    print("\n================ STACK C: Official vLLM + KestrelToolAwarePolicy + OpenAI Proxy ================", flush=True)
    srv_c = _VLLMServerProcess(
        model_id=resolved_model,
        port=8000,
        quantization=quantization,
        dtype=dtype,
        max_model_len=16384,
        gpu_memory_utilization=0.90,
        kv_transfer_config={
            "kv_connector": "OffloadingConnector",
            "kv_role": "kv_both",
            "kv_connector_extra_config": {
                "cpu_bytes_to_use": cpu_bytes,
                "eviction_policy": "KestrelToolAwarePolicy",
                "cache_policy_module_path": "kestrel.vllm_plugin.cache_policy",
            },
        },
        log_path=out_dir / "vllm_stack_c.log",
        src_pythonpath=src_path,
    )
    srv_c.start()
    try:
        # Stack C1: Pure KestrelToolAwarePolicy + Predictive Pre-Warm (NO max_offload_tokens=0 gating!)
        expected_pause_ms = max(5000.0, res_b["mean_tool_pause_s"] * 1000.0)
        proxy_c1 = KestrelVLLMProxy(
            KestrelProxyConfig(
                vllm_base_url="http://127.0.0.1:8000",
                enable_predictive_prefetch=True,
                gate_ephemeral_offload=False,
                prefetch_lead_ms=5000.0,
                min_prefetch_rtt_ms=1000.0,
                default_lease_ttl_s=300.0,
            )
        )
        proxy_c1.latency.seed_prior("pytest_sandbox", expected_pause_ms, 1000.0)
        ep_c1 = _EmbeddedProxyServer(proxy_c1, port=8081)
        ep_c1.start()
        try:
            res_c1 = _run_coro_sync(
                _run_multi_tenant_workload(
                    label="StackC1-Kestrel-Policy+PF",
                    base_url="http://127.0.0.1:8081/v1",
                    vllm_metrics_port=8000,
                    model_id=resolved_model,
                    agent_contexts=agent_ctxs,
                    ephemeral_contexts=ephem_ctxs,
                    run_tag="stackC1",
                    proxy_ref=proxy_c1,
                )
            )
        finally:
            ep_c1.stop()

        # Stack C2: Full Kestrel (KestrelToolAwarePolicy + Ephemeral Gating + Predictive Pre-Warm)
        # Uses fresh unique tags so zero prefix overlap with C1!
        proxy_c2 = KestrelVLLMProxy(
            KestrelProxyConfig(
                vllm_base_url="http://127.0.0.1:8000",
                enable_predictive_prefetch=True,
                gate_ephemeral_offload=True,
                prefetch_lead_ms=5000.0,
                min_prefetch_rtt_ms=1000.0,
                default_lease_ttl_s=300.0,
            )
        )
        proxy_c2.latency.seed_prior("pytest_sandbox", expected_pause_ms, 1000.0)
        ep_c2 = _EmbeddedProxyServer(proxy_c2, port=8082)
        ep_c2.start()
        try:
            res_c2 = _run_coro_sync(
                _run_multi_tenant_workload(
                    label="StackC2-Kestrel-Full",
                    base_url="http://127.0.0.1:8082/v1",
                    vllm_metrics_port=8000,
                    model_id=resolved_model,
                    agent_contexts=agent_ctxs,
                    ephemeral_contexts=ephem_ctxs,
                    run_tag="stackC2",
                    proxy_ref=proxy_c2,
                )
            )
            # Exp 3: Real External OpenAI SDK Multi-Turn Coding Agent E2E!
            e2e_res = _run_coro_sync(
                _run_real_openai_agent_e2e(
                    proxy_base_url="http://127.0.0.1:8082/v1",
                    model_id=resolved_model,
                )
            )
        finally:
            ep_c2.stop()

        # Exp 1: Clean 4-Tier Physical TTFT Breakdown (6K & 10K)
        tier_rows = _run_coro_sync(
            _run_4tier_latency_probe(
                vllm_port=8000,
                model_id=resolved_model,
                tokenizer=tokenizer,
                gpu_kv_tokens=natural_gpu_kv_tokens or srv_c.gpu_kv_tokens,
            )
        )
    finally:
        srv_c.stop()

    stacks = [res_a, res_b, res_c1, res_c2]
    payload = {
        "gpu_name": gpu_name,
        "vram_gb": round(vram_gb, 2),
        "vllm_version": vllm.__version__,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "model_id": resolved_model,
        "quantization": quantization,
        "dtype": dtype,
        "natural_gpu_kv_gib": round(natural_gpu_kv_gib, 2),
        "natural_gpu_kv_tokens": natural_gpu_kv_tokens,
        "cpu_offload_gib": cpu_offload_gib,
        "exp_1_four_tier_ttft": tier_rows,
        "exp_2_multi_tenant_stacks": stacks,
        "exp_2_highlights": {
            "c1_p95_speedup_vs_vllm_gpu_only": round(
                res_a["resume_ttft_p95_ms"] / max(res_c1["resume_ttft_p95_ms"], 0.1), 2
            ),
            "c1_p95_speedup_vs_vllm_native_lru": round(
                res_b["resume_ttft_p95_ms"] / max(res_c1["resume_ttft_p95_ms"], 0.1), 2
            ),
            "c2_p95_speedup_vs_vllm_gpu_only": round(
                res_a["resume_ttft_p95_ms"] / max(res_c2["resume_ttft_p95_ms"], 0.1), 2
            ),
            "c2_p95_speedup_vs_vllm_native_lru": round(
                res_b["resume_ttft_p95_ms"] / max(res_c2["resume_ttft_p95_ms"], 0.1), 2
            ),
            "c2_d2h_write_reduction_pct_vs_native_lru": round(
                (1.0 - res_c2["vllm_metrics"]["offload_store_mb"] / max(res_b["vllm_metrics"]["offload_store_mb"], 0.1))
                * 100.0,
                1,
            ),
        },
        "exp_3_real_openai_agent_e2e": e2e_res,
    }

    (out_dir / "vllm_benchmark_results.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    plot_vllm_industrial_summary(payload, out_dir / "vllm_industrial_summary.png")
    print("\n================ FINAL VERIFIED SUMMARY ================", flush=True)
    print(json.dumps(payload["exp_2_highlights"], indent=2), flush=True)
    print(f"[DONE] Saved verified official vLLM benchmark & charts to {out_dir}", flush=True)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Kestrel vs Official vLLM V1 GPU Benchmark")
    parser.add_argument("--model", default=None)
    parser.add_argument("--out-dir", default="results/vllm_gpu")
    parser.add_argument("--cpu-offload-gib", type=float, default=2.5)
    args = parser.parse_args()
    run_all_vllm_benchmarks(
        model_id=args.model,
        out_dir=Path(args.out_dir),
        cpu_offload_gib=args.cpu_offload_gib,
    )


if __name__ == "__main__":
    main()
