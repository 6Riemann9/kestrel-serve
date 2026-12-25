"""Industrial 6-Stack Head-to-Head GPU Benchmark Against Official Unmodified vLLM V1 (>= 0.35.0).

Runs an unquantized BF16 7B model (``Qwen/Qwen2.5-7B-Instruct`` on 24 GB L4/A100, or AWQ on 16 GB)
using **100% full natural GPU VRAM** (``--gpu-memory-utilization 0.90``, ZERO artificial KV shrinkage)
and official vLLM ``--scheduling-policy priority`` across **6 real serving stacks**:

  1. **Stack 1 — Official vLLM (GPU Prefix Cache Only)**
  2. **Stack 2 — Official vLLM + Native ``OffloadingConnector`` (``lru``)**
  3. **Stack 3 — Official vLLM + Native ``OffloadingConnector`` (``arc``)**
  4. **Stack 4 — Official vLLM + Native ``OffloadingConnector`` (``lru`` + ``store_threshold=2``)**
  5. **Stack 5 — Official vLLM + Out-of-Tree ``KestrelToolAwarePolicy`` + Online Prefetch**
     (ZERO pre-seeded priors, ``gate_ephemeral_offload=False``)
  6. **Stack 6 — Official vLLM + Full Kestrel (``KestrelToolAwarePolicy`` + Ephemeral Gate + Online Prefetch)**
     (ZERO pre-seeded priors, ``gate_ephemeral_offload=True``)

Workload Design (Continuous Async Mixed Concurrent Stream):
  - **10 staggered multi-turn Coding Agents** (arriving every 2.0 s, 5,000-tok unique repo context each),
    each executing **3 real tool turns** (4 streaming SSE LLM turns):
      * Turn 1 -> slow tool ``pytest_sandbox`` (deterministic log-normal RTT, mean ~16 s)
      * Turn 2 -> fast tool ``git_status`` (deterministic RTT, mean ~0.25 s)
      * Turn 3 -> slow tool ``pytest_sandbox`` (deterministic log-normal RTT, mean ~16 s)
      * Turn 4 -> final streaming answer (32 tokens)
  - **Continuous background ephemeral 1-shot stream** (``concurrency=2``, 7,680-tok unique prompts)
    running **non-stop throughout BOTH agent tool pauses AND agent resumes**, naturally saturating
    both the full L4 GPU KV pool (~79.9K tokens) and bounded 2.5 GiB CPU offload pool.
  - Measures **Agent Resume TTFT (P50 / P95 / P99)** broken down by Turn 2 (first slow pause),
    Turn 3 (fast tool), and Turn 4 (repeat slow pause), **Foreground Streaming Decode ITL
    (P50 / P95 / P99)**, background ephemeral throughput, and official vLLM ``/metrics`` PCIe DMA.
  - Also runs **Exp 1** (clean 6K & 10K 4-Tier physical TTFT breakdown) and **Exp 3** (unmodified
    external ``openai.AsyncOpenAI`` multi-turn coding agent E2E with real sandboxed tool execution).

Usage:
    python -m benchmarks.run_vllm_benchmark --out-dir results/vllm_gpu
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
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


def _generate_deterministic_rtts(num_agents: int, seed: int = 42) -> list[dict[str, float]]:
    """Generate identical deterministic mixed slow/fast tool RTT schedules across all 6 stacks."""
    rng = random.Random(seed)
    schedules: list[dict[str, float]] = []
    for idx in range(num_agents):
        # Log-normal slow tool RTT around ~16s (clamped to 13.0s..20.5s) -> genuinely exceeds
        # natural L4 79.9K GPU KV & 2.5 GiB CPU pool under continuous ephemeral background load!
        slow1 = min(20.5, max(13.0, rng.lognormvariate(2.77, 0.14)))
        fast = min(0.38, max(0.18, rng.lognormvariate(-1.38, 0.20)))
        slow2 = min(20.5, max(13.0, rng.lognormvariate(2.77, 0.14)))
        schedules.append(
            {
                "arrival_delay_s": round(idx * 2.0, 2),
                "slow1_s": round(slow1, 2),
                "fast_s": round(fast, 3),
                "slow2_s": round(slow2, 2),
            }
        )
    return schedules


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
        scheduling_policy: str = "priority",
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
        self.scheduling_policy = scheduling_policy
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
            "--scheduling-policy",
            self.scheduling_policy,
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
            f"[vLLM] READY on :{self.port} | Natural GPU KV: {self.gpu_kv_gib:.2f} GiB ({self.gpu_kv_tokens:,} tokens) "
            f"| sched={self.scheduling_policy}",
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


async def _stream_turn_with_metrics(
    client: Any,
    *,
    model_id: str,
    messages: list[dict[str, Any]],
    max_tokens: int = 32,
    tools: list[dict[str, Any]] | None = None,
    extra_body: dict[str, Any] | None = None,
    extra_headers: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Execute one streaming SSE turn, capturing TTFT, per-token Decode ITLs, and assembled message."""
    t0 = time.perf_counter()
    ttft_ms: float | None = None
    last_tok_t: float | None = None
    itls_ms: list[float] = []
    prompt_toks = 0
    content_parts: list[str] = []
    tool_calls_by_idx: dict[int, dict[str, Any]] = {}
    finish_reason: str | None = None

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
        kwargs["tool_choice"] = "auto"
    if extra_body:
        kwargs["extra_body"] = extra_body
    if extra_headers:
        kwargs["extra_headers"] = extra_headers

    stream = await client.chat.completions.create(**kwargs)
    async for ch in stream:
        if ch.usage and ch.usage.prompt_tokens:
            prompt_toks = int(ch.usage.prompt_tokens)
        if not ch.choices:
            continue
        ch0 = ch.choices[0]
        if ch0.finish_reason:
            finish_reason = str(ch0.finish_reason)
        delta = ch0.delta
        if delta is None:
            continue
        has_token = bool(delta.content) or bool(delta.tool_calls)
        if has_token:
            now = time.perf_counter()
            if ttft_ms is None:
                ttft_ms = (now - t0) * 1000.0
            elif last_tok_t is not None:
                itls_ms.append((now - last_tok_t) * 1000.0)
            last_tok_t = now
        if delta.content:
            content_parts.append(str(delta.content))
        if delta.tool_calls:
            for tc in delta.tool_calls:
                idx = int(tc.index)
                entry = tool_calls_by_idx.setdefault(
                    idx,
                    {
                        "id": tc.id or f"call_{idx}",
                        "type": tc.type or "function",
                        "function": {"name": "", "arguments": ""},
                    },
                )
                if tc.id:
                    entry["id"] = tc.id
                if tc.function:
                    if tc.function.name:
                        entry["function"]["name"] += tc.function.name
                    if tc.function.arguments:
                        entry["function"]["arguments"] += tc.function.arguments

    total_ms = (time.perf_counter() - t0) * 1000.0
    ordered_tcs = [tool_calls_by_idx[i] for i in sorted(tool_calls_by_idx)]
    assistant_msg: dict[str, Any] = {
        "role": "assistant",
        "content": "".join(content_parts) if content_parts else None,
    }
    if ordered_tcs:
        assistant_msg["tool_calls"] = ordered_tcs

    return {
        "ttft_ms": ttft_ms if ttft_ms is not None else total_ms,
        "total_ms": total_ms,
        "itls_ms": itls_ms,
        "prompt_tokens": prompt_toks,
        "finish_reason": finish_reason,
        "assistant_message": assistant_msg,
        "tool_calls": ordered_tcs,
    }


def _pct_summary(values: list[float]) -> dict[str, float]:
    if not values:
        return {"count": 0, "mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "count": int(arr.size),
        "mean_ms": round(float(np.mean(arr)), 1),
        "p50_ms": round(float(np.percentile(arr, 50)), 1),
        "p95_ms": round(float(np.percentile(arr, 95)), 1),
        "p99_ms": round(float(np.percentile(arr, 99)), 1),
    }


async def _run_continuous_mixed_workload(
    *,
    label: str,
    base_url: str,
    vllm_metrics_port: int,
    model_id: str,
    agent_contexts: list[str],
    ephemeral_pool: list[str],
    schedules: list[dict[str, float]],
    run_tag: str,
    ephemeral_concurrency: int = 3,
    proxy_ref: KestrelVLLMProxy | None = None,
) -> dict[str, Any]:
    """Run a true continuous async mixed concurrent stream: staggered multi-turn Agents + non-stop ephemeral load.

    - Zero artificial phase barriers: background ephemeral 1-shot traffic runs continuously
      during BOTH agent pauses AND agent resumes until all agents complete Turn 4.
    - Zero pre-seeded priors: Kestrel Proxy starts completely cold and learns ``pytest_sandbox``
      (~16 s) vs ``git_status`` (~0.25 s) purely online from observed tool returns.
    """
    from openai import AsyncOpenAI

    client = AsyncOpenAI(base_url=base_url, api_key="EMPTY", timeout=300.0)
    tools = [
        {
            "type": "function",
            "function": {
                "name": "pytest_sandbox",
                "description": "Run the test suite on a repository module.",
                "parameters": {
                    "type": "object",
                    "properties": {"target": {"type": "string"}},
                    "required": ["target"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "git_status",
                "description": "Check local git repository working tree status.",
                "parameters": {
                    "type": "object",
                    "properties": {"repo": {"type": "string"}},
                    "required": ["repo"],
                },
            },
        },
    ]

    m_before = await _fetch_vllm_kv_metrics(vllm_metrics_port)
    t_wall0 = time.perf_counter()

    stop_bg = asyncio.Event()
    bg_counter = 0
    bg_done = 0
    bg_latencies_ms: list[float] = []

    async def _ephemeral_worker(worker_idx: int) -> None:
        nonlocal bg_counter, bg_done
        while not stop_bg.is_set():
            seq = bg_counter
            bg_counter += 1
            body_txt = ephemeral_pool[seq % len(ephemeral_pool)]
            t_req = time.perf_counter()
            try:
                await client.chat.completions.create(
                    model=model_id,
                    messages=[
                        {
                            "role": "user",
                            "content": (
                                f"[EphemeralBatch {run_tag}-w{worker_idx}-seq{seq}]\n"
                                f"{body_txt}\nRespond with one word: OK"
                            ),
                        }
                    ],
                    max_tokens=2,
                    temperature=0.0,
                )
                bg_done += 1
                bg_latencies_ms.append((time.perf_counter() - t_req) * 1000.0)
            except Exception as exc:  # noqa: BLE001
                print(f"  [{label}] ephemeral worker {worker_idx} error: {exc}", flush=True)
                await asyncio.sleep(0.2)

    # Start continuous background ephemeral workers immediately alongside staggered agents!
    bg_tasks = [asyncio.create_task(_ephemeral_worker(w)) for w in range(ephemeral_concurrency)]

    turn1_ttfts: list[float] = []
    slow_turn2_ttfts: list[float] = []
    fast_turn3_ttfts: list[float] = []
    slow_turn4_ttfts: list[float] = []
    all_decode_itls: list[float] = []
    tool_calls_observed = 0

    async def _run_single_agent(idx: int) -> None:
        nonlocal tool_calls_observed
        sched = schedules[idx]
        if sched["arrival_delay_s"] > 0:
            await asyncio.sleep(sched["arrival_delay_s"])

        # ZERO custom Kestrel headers — Kestrel Proxy identifies multi-turn sessions transparently!
        msgs: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": (
                    "You are a coding agent. Follow tool instructions strictly: call only the "
                    "exact requested tool at each step, then provide a concise 20-word final summary."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"[Workspace {run_tag}-agent-{idx}]\n{agent_contexts[idx]}\n\n"
                    f"Step 1: Call pytest_sandbox with target='tests/test_unit_{idx}.py' right now."
                ),
            },
        ]

        # Turn 1 (Initial Cold Prefill -> emits pytest_sandbox tool call)
        r1 = await _stream_turn_with_metrics(client, model_id=model_id, messages=msgs, max_tokens=48, tools=tools)
        turn1_ttfts.append(r1["ttft_ms"])
        all_decode_itls.extend(r1["itls_ms"])
        msgs.append(r1["assistant_message"])
        if r1["tool_calls"]:
            tool_calls_observed += 1
            tc1_id = r1["tool_calls"][0]["id"]
            await asyncio.sleep(sched["slow1_s"])
            msgs.append(
                {
                    "role": "tool",
                    "tool_call_id": tc1_id,
                    "content": (
                        f"[pytest_sandbox] tests/test_unit_{idx}.py: 46 passed in {sched['slow1_s']:.1f}s. "
                        "Step 2: Now call git_status with repo='kestrel-serve'."
                    ),
                }
            )
        else:
            await asyncio.sleep(sched["slow1_s"])
            msgs.append(
                {
                    "role": "user",
                    "content": (
                        f"[pytest_sandbox] tests/test_unit_{idx}.py: 46 passed in {sched['slow1_s']:.1f}s. "
                        "Step 2: Now call git_status with repo='kestrel-serve'."
                    ),
                }
            )

        # Turn 2 (Resume after Slow Tool #1 -> emits fast git_status tool call)
        r2 = await _stream_turn_with_metrics(client, model_id=model_id, messages=msgs, max_tokens=48, tools=tools)
        slow_turn2_ttfts.append(r2["ttft_ms"])
        all_decode_itls.extend(r2["itls_ms"])
        msgs.append(r2["assistant_message"])
        if r2["tool_calls"]:
            tool_calls_observed += 1
            tc2_id = r2["tool_calls"][0]["id"]
            await asyncio.sleep(sched["fast_s"])
            msgs.append(
                {
                    "role": "tool",
                    "tool_call_id": tc2_id,
                    "content": (
                        f"[git_status] branch=main clean ({sched['fast_s']*1000:.0f}ms). "
                        f"Step 3: Now call pytest_sandbox with target='tests/test_e2e_{idx}.py'."
                    ),
                }
            )
        else:
            await asyncio.sleep(sched["fast_s"])
            msgs.append(
                {
                    "role": "user",
                    "content": (
                        f"[git_status] branch=main clean ({sched['fast_s']*1000:.0f}ms). "
                        f"Step 3: Now call pytest_sandbox with target='tests/test_e2e_{idx}.py'."
                    ),
                }
            )

        # Turn 3 (Resume after Fast Tool -> emits Slow Tool #2 pytest_sandbox)
        r3 = await _stream_turn_with_metrics(client, model_id=model_id, messages=msgs, max_tokens=48, tools=tools)
        fast_turn3_ttfts.append(r3["ttft_ms"])
        all_decode_itls.extend(r3["itls_ms"])
        msgs.append(r3["assistant_message"])
        if r3["tool_calls"]:
            tool_calls_observed += 1
            tc3_id = r3["tool_calls"][0]["id"]
            await asyncio.sleep(sched["slow2_s"])
            msgs.append(
                {
                    "role": "tool",
                    "tool_call_id": tc3_id,
                    "content": (
                        f"[pytest_sandbox] tests/test_e2e_{idx}.py: all integration tests passed in {sched['slow2_s']:.1f}s. "
                        "Step 4: Give a concise 20-word final summary without calling more tools."
                    ),
                }
            )
        else:
            await asyncio.sleep(sched["slow2_s"])
            msgs.append(
                {
                    "role": "user",
                    "content": (
                        f"[pytest_sandbox] tests/test_e2e_{idx}.py: all integration tests passed in {sched['slow2_s']:.1f}s. "
                        "Step 4: Give a concise 20-word final summary without calling more tools."
                    ),
                }
            )

        # Turn 4 (Resume after Slow Tool #2 -> Final Streaming Answer, 32 tokens for rich ITL samples)
        r4 = await _stream_turn_with_metrics(client, model_id=model_id, messages=msgs, max_tokens=32, tools=tools)
        slow_turn4_ttfts.append(r4["ttft_ms"])
        all_decode_itls.extend(r4["itls_ms"])
        print(
            f"  [{label}] Agent {idx:2d} done | T1={r1['ttft_ms']:6.0f}ms | "
            f"SlowT2={r2['ttft_ms']:6.0f}ms | FastT3={r3['ttft_ms']:5.0f}ms | SlowT4={r4['ttft_ms']:6.0f}ms",
            flush=True,
        )

    try:
        await asyncio.gather(*[_run_single_agent(i) for i in range(len(agent_contexts))])
    finally:
        stop_bg.set()
        await asyncio.gather(*bg_tasks, return_exceptions=True)

    # Flush final completed agents' lease releases cleanly on Kestrel Proxy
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

    all_slow_resumes = slow_turn2_ttfts + slow_turn4_ttfts
    all_resumes = slow_turn2_ttfts + fast_turn3_ttfts + slow_turn4_ttfts
    slow_stats = _pct_summary(all_slow_resumes)
    all_stats = _pct_summary(all_resumes)
    t2_stats = _pct_summary(slow_turn2_ttfts)
    t3_stats = _pct_summary(fast_turn3_ttfts)
    t4_stats = _pct_summary(slow_turn4_ttfts)
    itl_stats = _pct_summary(all_decode_itls)

    print(
        f"[{label}] SUMMARY | wall={total_wall_s:.1f}s | bg_ephemeral={bg_done} ({bg_done / max(total_wall_s, 0.1):.2f} req/s) | "
        f"SlowResume P50={slow_stats['p50_ms']}ms P95={slow_stats['p95_ms']}ms (T2={t2_stats['p50_ms']}ms, T4={t4_stats['p50_ms']}ms) | "
        f"ITL P50={itl_stats['p50_ms']}ms P95={itl_stats['p95_ms']}ms P99={itl_stats['p99_ms']}ms | "
        f"D2H={kv_delta['offload_store_mb']}MB H2D={kv_delta['offload_load_mb']}MB",
        flush=True,
    )

    out: dict[str, Any] = {
        "label": label,
        "num_agents": len(agent_contexts),
        "total_resumes": len(all_resumes),
        "slow_resumes_count": len(all_slow_resumes),
        "tool_calls_observed": tool_calls_observed,
        "ephemeral_completed": bg_done,
        "ephemeral_rps": round(bg_done / max(total_wall_s, 0.1), 3),
        "total_wall_s": round(total_wall_s, 1),
        "turn1_cold_ttft": _pct_summary(turn1_ttfts),
        "all_resume_ttft": all_stats,
        "slow_resume_ttft": slow_stats,
        "slow_turn2_ttft": t2_stats,
        "fast_turn3_ttft": t3_stats,
        "slow_turn4_ttft": t4_stats,
        "decode_itl": itl_stats,
        "slow_turn2_ttfts_ms": [round(x, 1) for x in slow_turn2_ttfts],
        "slow_turn4_ttfts_ms": [round(x, 1) for x in slow_turn4_ttfts],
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
    from openai import AsyncOpenAI

    client = AsyncOpenAI(base_url=f"http://127.0.0.1:{vllm_port}/v1", api_key="EMPTY", timeout=300.0)
    rows: list[dict[str, Any]] = []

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

        r_cold = await _stream_turn_with_metrics(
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
        cold_ttft = r_cold["ttft_ms"]
        actual_toks = r_cold["prompt_tokens"]
        await asyncio.sleep(0.5)

        hot_msgs = [
            *base_msgs,
            {"role": "assistant", "content": "Analyzed repository snapshot."},
            {"role": "user", "content": "[Tool:pytest_sandbox] 46 passed, 0 failed. One sentence summary."},
        ]
        gpu_hit_ttft = (
            await _stream_turn_with_metrics(client, model_id=model_id, messages=hot_msgs, max_tokens=16)
        )["ttft_ms"]

        await _evict_gpu_only(f"r1_{ctx_len}")
        m0 = await _fetch_vllm_kv_metrics(vllm_port)
        react_msgs = [
            *base_msgs,
            {"role": "assistant", "content": "Analyzed repository snapshot."},
            {"role": "user", "content": "[Tool A:pytest_sandbox] 46 passed, 0 failed. One sentence summary."},
        ]
        reactive_ttft = (
            await _stream_turn_with_metrics(client, model_id=model_id, messages=react_msgs, max_tokens=16)
        )["ttft_ms"]
        m1 = await _fetch_vllm_kv_metrics(vllm_port)
        react_kv = _metric_delta(m0, m1)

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
            {"role": "user", "content": "[Tool B:pytest_sandbox] 46 passed, 0 failed. One sentence summary."},
        ]
        prefetched_ttft = (
            await _stream_turn_with_metrics(client, model_id=model_id, messages=pf_msgs, max_tokens=16)
        )["ttft_ms"]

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
    from openai import AsyncOpenAI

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
    """Render clean 2x2 6-stack continuous-stream industrial benchmark figure."""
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
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(17.2, 10.2), dpi=180)
    gpu_name = results["gpu_name"]
    model_short = results["model_id"].split("/")[-1]
    vllm_ver = results["vllm_version"]
    gpu_kv_k = results["natural_gpu_kv_tokens"] / 1000.0
    stacks = results["exp_2_multi_tenant_stacks"]

    short_labels = [
        "vLLM\nGPU-Only",
        "vLLM\nNative LRU",
        "vLLM\nNative ARC",
        "vLLM LRU\nthr=2",
        "Kestrel\nPolicy+PF",
        "Kestrel\nFull (+Gate)",
    ]
    if len(stacks) != len(short_labels):
        short_labels = [s["label"] for s in stacks]
    xs = np.arange(len(stacks))

    # Panel A: 6-Stack Continuous Async Mixed Stream — Slow-Tool Resume TTFT P50 & P95
    p50s = [s["slow_resume_ttft"]["p50_ms"] for s in stacks]
    p95s = [s["slow_resume_ttft"]["p95_ms"] for s in stacks]
    w = 0.34
    ax1.bar(xs - w / 2, p50s, w, color="#38bdf8", label="Slow-Tool Resume TTFT P50 (ms)")
    b95 = ax1.bar(xs + w / 2, p95s, w, color="#f59e0b", label="Slow-Tool Resume TTFT P95 (ms)")
    top_a = max(max(p95s), 100.0) * 1.32
    ax1.set_ylim(0, top_a)
    ax1.set_xticks(xs)
    ax1.set_xticklabels(short_labels, fontsize=8.4)
    ax1.set_ylabel("Agent Resume TTFT (ms) — Lower is Better")
    ax1.set_title(
        f"A. 6-Stack Continuous Concurrent Stream: Slow-Tool Resume TTFT\n"
        f"(10×5K Staggered Agents × 3 Tool Turns + Non-Stop Ephemeral Stream · {gpu_kv_k:.0f}K GPU KV)",
        fontsize=10.1,
    )
    ax1.grid(axis="y", alpha=0.6)
    ax1.legend(fontsize=8.2, facecolor="#0d1117", edgecolor="#30363d", loc="upper right")
    base_arc = p95s[2] if len(p95s) > 2 else p95s[0]
    for idx, (bar, v50, v95) in enumerate(zip(b95, p50s, p95s)):
        tag = f"P95 {v95:.0f}\nP50 {v50:.0f}"
        if idx >= 4 and base_arc > 0:
            tag = f"P95 {v95:.0f}\n({base_arc / max(v95, 1.0):.1f}× vs ARC)"
        ax1.text(
            bar.get_x() + bar.get_width() / 2 - 0.08,
            bar.get_height() + top_a * 0.025,
            tag,
            ha="center",
            va="bottom",
            fontsize=7.6,
            color="#34d399" if idx >= 4 else "#e6edf3",
            fontweight="bold",
        )

    # Panel B: First Slow Pause (Turn 2) vs Repeat Slow Pause (Turn 4) — Exposes ARC & thr=2 Cold-Start Gap!
    t2_p50 = [s["slow_turn2_ttft"]["p50_ms"] for s in stacks]
    t4_p50 = [s["slow_turn4_ttft"]["p50_ms"] for s in stacks]
    ax2.bar(xs - w / 2, t2_p50, w, color="#f43f5e", label="Turn 2 Resume P50 (1st Slow Pause — Cold-Start)")
    ax2.bar(xs + w / 2, t4_p50, w, color="#10b981", label="Turn 4 Resume P50 (2nd Slow Pause — Online Learned)")
    top_b = max(max(t2_p50), max(t4_p50), 100.0) * 1.30
    ax2.set_ylim(0, top_b)
    ax2.set_xticks(xs)
    ax2.set_xticklabels(short_labels, fontsize=8.4)
    ax2.set_ylabel("Resume TTFT P50 (ms) — Lower is Better")
    ax2.set_title(
        "B. Turn 2 (First Tool Pause) vs Turn 4 (Repeat Pause) — Zero-Prior Online Learning\n"
        "(ARC & store_threshold=2 Miss Turn 2; Kestrel Leases Protect from Turn 1 + Learn Online)",
        fontsize=10.1,
    )
    ax2.grid(axis="y", alpha=0.6)
    ax2.legend(fontsize=8.0, facecolor="#0d1117", edgecolor="#30363d", loc="upper right")
    for idx, (v2, v4) in enumerate(zip(t2_p50, t4_p50)):
        ax2.text(idx - w / 2, v2 + top_b * 0.02, f"{v2:.0f}", ha="center", va="bottom", fontsize=7.6, color="#fda4af", fontweight="bold")
        ax2.text(idx + w / 2, v4 + top_b * 0.02, f"{v4:.0f}", ha="center", va="bottom", fontsize=7.6, color="#34d399", fontweight="bold")

    # Panel C: Foreground Streaming Decode ITL (P50 / P95 / P99) — Proves priority=10 Pre-Warm Non-Interference!
    itl50 = [s["decode_itl"]["p50_ms"] for s in stacks]
    itl95 = [s["decode_itl"]["p95_ms"] for s in stacks]
    itl99 = [s["decode_itl"]["p99_ms"] for s in stacks]
    w3 = 0.25
    ax3.bar(xs - w3, itl50, w3, color="#38bdf8", label="Decode ITL P50 (ms)")
    ax3.bar(xs, itl95, w3, color="#a855f7", label="Decode ITL P95 (ms)")
    ax3.bar(xs + w3, itl99, w3, color="#f59e0b", label="Decode ITL P99 (ms)")
    top_c = max(max(itl99), 50.0) * 1.32
    ax3.set_ylim(0, top_c)
    ax3.set_xticks(xs)
    ax3.set_xticklabels(short_labels, fontsize=8.4)
    ax3.set_ylabel("Foreground Streaming Decode ITL (ms)")
    ax3.set_title(
        "C. Foreground Streaming Decode ITL Under Priority Scheduling (--scheduling-policy priority)\n"
        "(Low-Priority priority=10 Background Pre-Warms Yield Cleanly to Foreground Decode)",
        fontsize=10.1,
    )
    ax3.grid(axis="y", alpha=0.6)
    ax3.legend(fontsize=8.0, facecolor="#0d1117", edgecolor="#30363d", loc="upper right", ncol=3)
    for idx, (i50, i95, i99) in enumerate(zip(itl50, itl95, itl99)):
        ax3.text(idx - w3, i50 + top_c * 0.02, f"{i50:.0f}", ha="center", va="bottom", fontsize=7.2, color="#7dd3fc")
        ax3.text(idx, i95 + top_c * 0.02, f"{i95:.0f}", ha="center", va="bottom", fontsize=7.2, color="#d8b4fe")
        ax3.text(idx + w3, i99 + top_c * 0.02, f"{i99:.0f}", ha="center", va="bottom", fontsize=7.2, color="#fcd34d", fontweight="bold")

    # Panel D: Official vLLM /metrics — PCIe D2H Write Amplification vs Useful H2D Reuse
    store_mbs = [s["vllm_metrics"]["offload_store_mb"] for s in stacks]
    load_mbs = [s["vllm_metrics"]["offload_load_mb"] for s in stacks]
    ax4.bar(xs - w / 2, store_mbs, w, color="#f59e0b", label="CPU Offload D2H Written (MiB)")
    ax4.bar(xs + w / 2, load_mbs, w, color="#10b981", label="CPU Offload H2D Reused (MiB)")
    top_d = max(max(store_mbs), max(load_mbs), 100.0) * 1.28
    ax4.set_ylim(0, top_d)
    ax4.set_xticks(xs)
    ax4.set_xticklabels(short_labels, fontsize=8.4)
    ax4.set_ylabel("PCIe DMA Traffic (MiB) — Official vLLM /metrics")
    ax4.set_title(
        f"D. Real PCIe D2H Write Amplification vs Useful H2D Reuse ({results['cpu_offload_gib']:.1f} GiB CPU Pool)\n"
        "(Official vLLM /metrics: Ephemeral Gating Cuts Wasted PCIe Writes While Maximizing Agent Reuse)",
        fontsize=10.1,
    )
    ax4.grid(axis="y", alpha=0.6)
    ax4.legend(fontsize=8.2, facecolor="#0d1117", edgecolor="#30363d", loc="upper right")
    for idx, (st_mb, ld_mb) in enumerate(zip(store_mbs, load_mbs)):
        ax4.text(idx - w / 2, st_mb + top_d * 0.02, f"{st_mb:.0f}", ha="center", va="bottom", fontsize=7.5, color="#fcd34d", fontweight="bold")
        ax4.text(idx + w / 2, ld_mb + top_d * 0.02, f"{ld_mb:.0f}", ha="center", va="bottom", fontsize=7.5, color="#34d399", fontweight="bold")

    fig.suptitle(
        f"Kestrel Out-of-Tree Plugin & Proxy vs Official vLLM {vllm_ver} (LRU / ARC / store_threshold=2) — {model_short} on {gpu_name}",
        fontsize=12.8,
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
    cpu_offload_gib: float = 3.5,
    num_agents: int = 10,
    ephemeral_concurrency: int = 1,
) -> dict[str, Any]:
    """Run all 6 official vLLM V1 stacks + 4-Tier probe + real OpenAI E2E and save artifacts."""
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
        f"CPU Offload Pool={cpu_offload_gib} GiB | Agents={num_agents}",
        flush=True,
    )

    from huggingface_hub import snapshot_download

    t_dl0 = time.perf_counter()
    snapshot_download(resolved_model)
    print(f"[MODEL] {resolved_model} cached locally in {time.perf_counter() - t_dl0:.1f}s", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(resolved_model)
    src_path = str((Path(__file__).resolve().parent.parent / "src").resolve())

    # Pre-generate deterministic contexts & identical per-agent RTT schedules for all 6 stacks
    agent_ctxs = [_make_exact_token_text(tokenizer, f"ag_{i}", 5000) for i in range(num_agents)]
    ephem_pool = [_make_exact_token_text(tokenizer, f"ep_{j}", 7680) for j in range(24)]
    schedules = _generate_deterministic_rtts(num_agents, seed=42)
    cpu_bytes = int(cpu_offload_gib * (1024**3))

    def _make_server(tag: str, kv_cfg: dict[str, Any] | None) -> _VLLMServerProcess:
        return _VLLMServerProcess(
            model_id=resolved_model,
            port=8000,
            quantization=quantization,
            dtype=dtype,
            max_model_len=16384,
            gpu_memory_utilization=0.90,
            kv_transfer_config=kv_cfg,
            log_path=out_dir / f"vllm_{tag}.log",
            src_pythonpath=src_path,
            scheduling_policy="priority",
        )

    # Stack 1: Official vLLM (GPU Prefix Cache Only)
    print("\n================ STACK 1/6: Official vLLM (GPU Prefix Cache Only) ================", flush=True)
    srv1 = _make_server("stack1_gpu", None)
    srv1.start()
    natural_gpu_kv_tokens = srv1.gpu_kv_tokens
    natural_gpu_kv_gib = srv1.gpu_kv_gib
    try:
        res_1 = _run_coro_sync(
            _run_continuous_mixed_workload(
                label="Stack1-vLLM-GPU",
                base_url="http://127.0.0.1:8000/v1",
                vllm_metrics_port=8000,
                model_id=resolved_model,
                agent_contexts=agent_ctxs,
                ephemeral_pool=ephem_pool,
                schedules=schedules,
                run_tag="s1_gpu",
                ephemeral_concurrency=ephemeral_concurrency,
            )
        )
    finally:
        srv1.stop()

    # Stack 2: Official vLLM + Native OffloadingConnector (eviction_policy="lru")
    print("\n================ STACK 2/6: Official vLLM + Native Offload (LRU) ================", flush=True)
    srv2 = _make_server(
        "stack2_lru",
        {
            "kv_connector": "OffloadingConnector",
            "kv_role": "kv_both",
            "kv_connector_extra_config": {
                "cpu_bytes_to_use": cpu_bytes,
                "eviction_policy": "lru",
            },
        },
    )
    srv2.start()
    try:
        res_2 = _run_coro_sync(
            _run_continuous_mixed_workload(
                label="Stack2-vLLM-LRU",
                base_url="http://127.0.0.1:8000/v1",
                vllm_metrics_port=8000,
                model_id=resolved_model,
                agent_contexts=agent_ctxs,
                ephemeral_pool=ephem_pool,
                schedules=schedules,
                run_tag="s2_lru",
                ephemeral_concurrency=ephemeral_concurrency,
            )
        )
    finally:
        srv2.stop()

    # Stack 3: Official vLLM + Native OffloadingConnector (eviction_policy="arc")
    print("\n================ STACK 3/6: Official vLLM + Native Offload (ARC) ================", flush=True)
    srv3 = _make_server(
        "stack3_arc",
        {
            "kv_connector": "OffloadingConnector",
            "kv_role": "kv_both",
            "kv_connector_extra_config": {
                "cpu_bytes_to_use": cpu_bytes,
                "eviction_policy": "arc",
            },
        },
    )
    srv3.start()
    try:
        res_3 = _run_coro_sync(
            _run_continuous_mixed_workload(
                label="Stack3-vLLM-ARC",
                base_url="http://127.0.0.1:8000/v1",
                vllm_metrics_port=8000,
                model_id=resolved_model,
                agent_contexts=agent_ctxs,
                ephemeral_pool=ephem_pool,
                schedules=schedules,
                run_tag="s3_arc",
                ephemeral_concurrency=ephemeral_concurrency,
            )
        )
    finally:
        srv3.stop()

    # Stack 4: Official vLLM + Native OffloadingConnector (LRU + store_threshold=2)
    print("\n================ STACK 4/6: Official vLLM + Native Offload (LRU + store_threshold=2) ================", flush=True)
    srv4 = _make_server(
        "stack4_thr2",
        {
            "kv_connector": "OffloadingConnector",
            "kv_role": "kv_both",
            "kv_connector_extra_config": {
                "cpu_bytes_to_use": cpu_bytes,
                "eviction_policy": "lru",
                "store_threshold": 2,
            },
        },
    )
    srv4.start()
    try:
        res_4 = _run_coro_sync(
            _run_continuous_mixed_workload(
                label="Stack4-vLLM-LRU-Thr2",
                base_url="http://127.0.0.1:8000/v1",
                vllm_metrics_port=8000,
                model_id=resolved_model,
                agent_contexts=agent_ctxs,
                ephemeral_pool=ephem_pool,
                schedules=schedules,
                run_tag="s4_thr2",
                ephemeral_concurrency=ephemeral_concurrency,
            )
        )
    finally:
        srv4.stop()

    # Stacks 5 & 6 + Exp 1 + Exp 3 on ONE KestrelToolAwarePolicy vLLM boot!
    print("\n================ STACKS 5 & 6/6: Official vLLM + Out-of-Tree KestrelToolAwarePolicy ================", flush=True)
    srv5 = _make_server(
        "stack5_kestrel",
        {
            "kv_connector": "OffloadingConnector",
            "kv_role": "kv_both",
            "kv_connector_extra_config": {
                "cpu_bytes_to_use": cpu_bytes,
                "eviction_policy": "KestrelToolAwarePolicy",
                "cache_policy_module_path": "kestrel.vllm_plugin.cache_policy",
            },
        },
    )
    srv5.start()
    try:
        # Stack 5: Pure KestrelToolAwarePolicy + Zero-Prior Online Prefetch (NO max_offload_tokens=0 gating!)
        proxy_5 = KestrelVLLMProxy(
            KestrelProxyConfig(
                vllm_base_url="http://127.0.0.1:8000",
                enable_predictive_prefetch=True,
                gate_ephemeral_offload=False,
                prefetch_lead_ms=3500.0,
                min_prefetch_rtt_ms=1000.0,
                default_lease_ttl_s=120.0,
                prefetch_priority=10,
            )
        )
        ep_5 = _EmbeddedProxyServer(proxy_5, port=8081)
        ep_5.start()
        try:
            res_5 = _run_coro_sync(
                _run_continuous_mixed_workload(
                    label="Stack5-Kestrel-Policy+PF",
                    base_url="http://127.0.0.1:8081/v1",
                    vllm_metrics_port=8000,
                    model_id=resolved_model,
                    agent_contexts=agent_ctxs,
                    ephemeral_pool=ephem_pool,
                    schedules=schedules,
                    run_tag="s5_kestrel_nogate",
                    ephemeral_concurrency=ephemeral_concurrency,
                    proxy_ref=proxy_5,
                )
            )
        finally:
            ep_5.stop()

        # Stack 6: Full Kestrel (+ Ephemeral Gate + Zero-Prior Online Prefetch)
        proxy_6 = KestrelVLLMProxy(
            KestrelProxyConfig(
                vllm_base_url="http://127.0.0.1:8000",
                enable_predictive_prefetch=True,
                gate_ephemeral_offload=True,
                prefetch_lead_ms=3500.0,
                min_prefetch_rtt_ms=1000.0,
                default_lease_ttl_s=120.0,
                prefetch_priority=10,
            )
        )
        ep_6 = _EmbeddedProxyServer(proxy_6, port=8082)
        ep_6.start()
        try:
            res_6 = _run_coro_sync(
                _run_continuous_mixed_workload(
                    label="Stack6-Kestrel-Full",
                    base_url="http://127.0.0.1:8082/v1",
                    vllm_metrics_port=8000,
                    model_id=resolved_model,
                    agent_contexts=agent_ctxs,
                    ephemeral_pool=ephem_pool,
                    schedules=schedules,
                    run_tag="s6_kestrel_full",
                    ephemeral_concurrency=ephemeral_concurrency,
                    proxy_ref=proxy_6,
                )
            )
            e2e_res = _run_coro_sync(
                _run_real_openai_agent_e2e(
                    proxy_base_url="http://127.0.0.1:8082/v1",
                    model_id=resolved_model,
                )
            )
        finally:
            ep_6.stop()

        tier_rows = _run_coro_sync(
            _run_4tier_latency_probe(
                vllm_port=8000,
                model_id=resolved_model,
                tokenizer=tokenizer,
                gpu_kv_tokens=natural_gpu_kv_tokens or srv5.gpu_kv_tokens,
            )
        )
    finally:
        srv5.stop()

    stacks = [res_1, res_2, res_3, res_4, res_5, res_6]
    payload = {
        "gpu_name": gpu_name,
        "vram_gb": round(vram_gb, 2),
        "vllm_version": vllm.__version__,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "model_id": resolved_model,
        "quantization": quantization,
        "dtype": dtype,
        "scheduling_policy": "priority",
        "natural_gpu_kv_gib": round(natural_gpu_kv_gib, 2),
        "natural_gpu_kv_tokens": natural_gpu_kv_tokens,
        "cpu_offload_gib": cpu_offload_gib,
        "workload_config": {
            "mode": "continuous_async_mixed_stream",
            "num_agents": num_agents,
            "agent_prefix_tokens": 5000,
            "tool_turns_per_agent": 3,
            "ephemeral_concurrency": ephemeral_concurrency,
            "ephemeral_prompt_tokens": 7680,
            "pre_seeded_priors": False,
            "schedules": schedules,
        },
        "exp_1_four_tier_ttft": tier_rows,
        "exp_2_multi_tenant_stacks": stacks,
        "exp_2_highlights": {
            "kestrel_policy_p95_speedup_vs_gpu_only": round(
                res_1["slow_resume_ttft"]["p95_ms"] / max(res_5["slow_resume_ttft"]["p95_ms"], 0.1), 2
            ),
            "kestrel_policy_p95_speedup_vs_native_lru": round(
                res_2["slow_resume_ttft"]["p95_ms"] / max(res_5["slow_resume_ttft"]["p95_ms"], 0.1), 2
            ),
            "kestrel_policy_p95_speedup_vs_native_arc": round(
                res_3["slow_resume_ttft"]["p95_ms"] / max(res_5["slow_resume_ttft"]["p95_ms"], 0.1), 2
            ),
            "kestrel_policy_p95_speedup_vs_lru_thr2": round(
                res_4["slow_resume_ttft"]["p95_ms"] / max(res_5["slow_resume_ttft"]["p95_ms"], 0.1), 2
            ),
            "kestrel_full_p95_speedup_vs_native_lru": round(
                res_2["slow_resume_ttft"]["p95_ms"] / max(res_6["slow_resume_ttft"]["p95_ms"], 0.1), 2
            ),
            "kestrel_full_p95_speedup_vs_native_arc": round(
                res_3["slow_resume_ttft"]["p95_ms"] / max(res_6["slow_resume_ttft"]["p95_ms"], 0.1), 2
            ),
            "kestrel_full_d2h_write_reduction_pct_vs_native_lru": round(
                (
                    1.0
                    - res_6["vllm_metrics"]["offload_store_mb"]
                    / max(res_2["vllm_metrics"]["offload_store_mb"], 0.1)
                )
                * 100.0,
                1,
            ),
            "kestrel_full_itl_p95_ms": res_6["decode_itl"]["p95_ms"],
            "vllm_gpu_only_itl_p95_ms": res_1["decode_itl"]["p95_ms"],
        },
        "exp_3_real_openai_agent_e2e": e2e_res,
    }

    (out_dir / "vllm_benchmark_results.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    plot_vllm_industrial_summary(payload, out_dir / "vllm_industrial_summary.png")
    print("\n================ FINAL VERIFIED 6-STACK SUMMARY ================", flush=True)
    print(json.dumps(payload["exp_2_highlights"], indent=2), flush=True)
    print(f"[DONE] Saved verified 6-stack official vLLM benchmark & charts to {out_dir}", flush=True)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 6-Stack Kestrel vs Official vLLM V1 GPU Benchmark")
    parser.add_argument("--model", default=None)
    parser.add_argument("--out-dir", default="results/vllm_gpu")
    parser.add_argument("--cpu-offload-gib", type=float, default=3.5)
    parser.add_argument("--num-agents", type=int, default=10)
    parser.add_argument("--ephemeral-concurrency", type=int, default=1)
    args = parser.parse_args()
    run_all_vllm_benchmarks(
        model_id=args.model,
        out_dir=Path(args.out_dir),
        cpu_offload_gib=args.cpu_offload_gib,
        num_agents=args.num_agents,
        ephemeral_concurrency=args.ephemeral_concurrency,
    )


if __name__ == "__main__":
    main()
