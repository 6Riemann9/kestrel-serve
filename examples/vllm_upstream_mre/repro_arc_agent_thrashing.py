"""Standalone Minimal Reproducible Example (MRE) for Upstream vLLM V1 OffloadingConnector.

ZERO Kestrel dependency required — runs purely against official unmodified ``vllm serve``
(vLLM >= 0.35.0) to independently reproduce why built-in CPU offload policies (``lru`` and
``arc``) suffer near-0% H2D reuse and severe PCIe D2H write amplification under multi-tenant
Tool-Calling Agent + 1-shot traffic, and why ``store_threshold=2`` still misses Turn 1 -> Turn 2.

Intended for upstream vLLM RFC #53421 (KV Hint Envelope) and PR #68333 (/v1/chat/completions kv_hints).

Usage (on any 24 GB+ CUDA GPU with official vLLM >= 0.35.0):
    1. Start official vLLM with native ARC (or LRU / store_threshold=2):
         vllm serve Qwen/Qwen2.5-7B-Instruct \\
           --dtype bfloat16 --max-model-len 16384 --max-num-batched-tokens 512 \\
           --gpu-memory-utilization 0.90 --enable-prefix-caching --port 8000 \\
           --kv-transfer-config '{
             "kv_connector": "OffloadingConnector",
             "kv_role": "kv_both",
             "kv_connector_extra_config": {
               "cpu_bytes_to_use": 3221225472,
               "eviction_policy": "arc"
             }
           }'
    2. Run this MRE:
         python examples/vllm_upstream_mre/repro_arc_agent_thrashing.py --policy-label native-arc
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from typing import Any

import httpx


async def _fetch_metrics(base_url: str) -> dict[str, float]:
    async with httpx.AsyncClient(timeout=10.0) as hc:
        text = (await hc.get(f"{base_url}/metrics")).text
    keys = {
        "vllm:kv_offload_store_bytes_total": 0.0,
        "vllm:kv_offload_load_bytes_total": 0.0,
        "vllm:external_prefix_cache_hits_total": 0.0,
        "vllm:prefix_cache_hits_total": 0.0,
    }
    for line in text.splitlines():
        if line.startswith("#"):
            continue
        for k in keys:
            if line.startswith(k):
                parts = line.rsplit(" ", 1)
                if len(parts) == 2:
                    try:
                        keys[k] += float(parts[1])
                    except ValueError:
                        pass
    return keys


def _make_prompt(tag: str, approx_tokens: int) -> str:
    # ~10 tokens per line -> deterministic unique prefix per session/request
    lines = [f"# Session {tag}\n"]
    for i in range(max(20, approx_tokens // 12)):
        lines.append(f"def step_{tag}_{i:04d}(state): return (state + {i * 7}) % 99991\n")
    return "".join(lines)


async def _chat_ttft_ms(
    client: httpx.AsyncClient,
    *,
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int = 16,
) -> float:
    t0 = time.perf_counter()
    ttft: float | None = None
    async with client.stream(
        "POST",
        "/v1/chat/completions",
        json={
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "stream": True,
        },
    ) as resp:
        resp.raise_for_status()
        async for line in resp.aiter_lines():
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if not payload or payload == "[DONE]":
                continue
            obj = json.loads(payload)
            choices = obj.get("choices") or []
            if choices and (choices[0].get("delta") or {}).get("content") and ttft is None:
                ttft = (time.perf_counter() - t0) * 1000.0
    return ttft if ttft is not None else (time.perf_counter() - t0) * 1000.0


async def run_mre(
    *,
    base_url: str,
    model: str,
    policy_label: str,
    num_agents: int,
    pause_s: float,
    ephemeral_interval_s: float,
) -> dict[str, Any]:
    client = httpx.AsyncClient(base_url=base_url, timeout=180.0)
    before = await _fetch_metrics(base_url)
    stop_bg = asyncio.Event()
    bg_sent = 0

    async def _bg_oneshot_stream() -> None:
        nonlocal bg_sent
        next_t = time.perf_counter()
        while not stop_bg.is_set():
            now = time.perf_counter()
            if now < next_t:
                await asyncio.sleep(min(0.1, next_t - now))
                continue
            seq = bg_sent
            bg_sent += 1
            next_t = time.perf_counter() + ephemeral_interval_s
            await client.post(
                "/v1/chat/completions",
                json={
                    "model": model,
                    "messages": [{"role": "user", "content": _make_prompt(f"oneshot_{policy_label}_{seq}", 6144)}],
                    "max_tokens": 2,
                    "temperature": 0.0,
                },
            )

    bg_task = asyncio.create_task(_bg_oneshot_stream())
    t2_ttfts: list[float] = []
    t3_ttfts: list[float] = []

    async def _agent(idx: int) -> None:
        if idx > 0:
            await asyncio.sleep(idx * 4.0)
        base = [
            {"role": "system", "content": "You are a concise coding assistant."},
            {"role": "user", "content": _make_prompt(f"agent_{policy_label}_{idx}", 5000)},
        ]
        # Turn 1: initial prefill enters GPU + CPU ARC T1
        await _chat_ttft_ms(client, model=model, messages=base)
        await asyncio.sleep(pause_s)
        # Turn 2: after slow tool pause — misses T1 in ARC & misses store_threshold=2!
        turn2 = [*base, {"role": "assistant", "content": "Calling test suite."}, {"role": "user", "content": "Tests passed. Next step?"}]
        t2_ttfts.append(await _chat_ttft_ms(client, model=model, messages=turn2))
        await asyncio.sleep(pause_s)
        # Turn 3: second slow tool pause — in ARC, Turn 2 missed so chunks STILL never promoted to T2!
        turn3 = [*turn2, {"role": "assistant", "content": "Running integration checks."}, {"role": "user", "content": "All green. Final summary."}]
        t3_ttfts.append(await _chat_ttft_ms(client, model=model, messages=turn3))

    try:
        await asyncio.gather(*[_agent(i) for i in range(num_agents)])
    finally:
        stop_bg.set()
        await asyncio.gather(bg_task, return_exceptions=True)

    after = await _fetch_metrics(base_url)
    await client.aclose()
    d2h_mb = (after["vllm:kv_offload_store_bytes_total"] - before["vllm:kv_offload_store_bytes_total"]) / (1024**2)
    h2d_mb = (after["vllm:kv_offload_load_bytes_total"] - before["vllm:kv_offload_load_bytes_total"]) / (1024**2)
    t2_sorted = sorted(t2_ttfts)
    t3_sorted = sorted(t3_ttfts)
    summary = {
        "policy_label": policy_label,
        "num_agents": num_agents,
        "oneshot_requests_sent": bg_sent,
        "turn2_p50_ms": round(t2_sorted[len(t2_sorted) // 2], 1),
        "turn3_p50_ms": round(t3_sorted[len(t3_sorted) // 2], 1),
        "vllm_offload_d2h_mib": round(d2h_mb, 1),
        "vllm_offload_h2d_mib": round(h2d_mb, 1),
        "reuse_to_write_ratio": round(h2d_mb / max(d2h_mb, 0.1), 4),
    }
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Standalone MRE for vLLM V1 OffloadingConnector multi-tenant Agent thrashing")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--policy-label", default="native-arc")
    parser.add_argument("--num-agents", type=int, default=8)
    parser.add_argument("--pause-s", type=float, default=22.0)
    parser.add_argument("--ephemeral-interval-s", type=float, default=2.5)
    args = parser.parse_args()
    asyncio.run(
        run_mre(
            base_url=args.base_url.rstrip("/"),
            model=args.model,
            policy_label=args.policy_label,
            num_agents=args.num_agents,
            pause_s=args.pause_s,
            ephemeral_interval_s=args.ephemeral_interval_s,
        )
    )


if __name__ == "__main__":
    main()
