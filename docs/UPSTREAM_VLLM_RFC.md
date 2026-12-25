# Upstream vLLM Empirical Study & RFC Input: Multi-Tenant Tool-Calling Agent CPU KV Offload Thrashing

> **Target Upstream Threads**:
> - `vllm-project/vllm#53421` — *\[RFC\]: First-Class, Orchestrator-Agnostic KV Hint Envelope for Agentic Workloads*
> - `vllm-project/vllm#68333` — *\[Frontend\] Accept `kv_hints` on `/v1/completions` and `/v1/chat/completions`*
> - `vllm-project/vllm#74140` — *\[RFC\]: \[KV Offload\] Tree-Aware Prefix Pinning and Fast Abort Drain*
>
> **Standalone Zero-Dependency Reproducer**: [`examples/vllm_upstream_mre/repro_arc_agent_thrashing.py`](../examples/vllm_upstream_mre/repro_arc_agent_thrashing.py)

---

## 1. Empirical Problem Statement (Reproduced on Official Unmodified `vLLM 0.35.0`)

`vLLM 0.35.0`'s `OffloadingConnector` ships three built-in CPU cache management mechanisms:
1. `LRUCachePolicy` (`eviction_policy="lru"`)
2. `ARCCachePolicy` (`eviction_policy="arc"`)
3. Frequency admission filtering (`store_threshold=2`)

And internally implements `RetentionLeases` (`chunk.retained`) — **however**, because PR `#68333` is not yet merged, OpenAI HTTP clients hitting `/v1/chat/completions` currently cannot pass `kv_hints` (only `kv_transfer_params` is forwarded to `ReqContext`).

We benchmarked **all three built-in policies** against a minimal out-of-tree `CachePolicy` (`KestrelToolAwarePolicy`, loaded cleanly via `cache_policy_module_path`) on **official unmodified `vLLM 0.35.0`** (`NVIDIA L4 22.03 GiB`, unquantized BF16 `Qwen/Qwen2.5-7B-Instruct`, `--gpu-memory-utilization 0.90`, `--max-num-batched-tokens 512`, `--scheduling-policy priority`, `3.0 GiB` CPU offload pool):

- **Workload**: 8 staggered real-codebase Coding Agents (`5,000`-tok contexts from real repo + Python stdlib) executing **real OS subprocess tools** (`pytest` + AST audit ~24 s, `git log` ~3 ms, zero `asyncio.sleep`) concurrently with an open-loop `6,144`-tok 1-shot code-audit stream (1 req every `2.5 s`).

### Verified L4 Measurements (Steady-State Open-Loop, Real Subprocess Tools)

| Policy (`vLLM 0.35.0`, `3.0 GiB` CPU Pool) | Turn 2 P50 *(1st Pause)* | Turn 4 P50 *(2nd Pause)* | Slow Resume P50 | Slow Resume P95 | PCIe D2H Written | CPU H2D Reused | Reuse / Write Ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| GPU-Only (no offload) | `4,465 ms` | `3,556 ms` | `3,967 ms` | `6,338 ms` | `0 MiB` | `0 MiB` | — |
| Native `lru` | `5,053 ms` | `3,404 ms` | `3,756 ms` | `6,461 ms` | `18,967 MiB` | **`0 MiB`** | `0.00×` |
| Native `arc` | `4,497 ms` | `1,739 ms` | `3,661 ms` | `5,150 ms` | `18,592 MiB` | `1,383 MiB` | `0.07×` |
| Native `lru` + `store_threshold=2` | **`4,213 ms`** | `1,180 ms` | `2,803 ms` | `4,989 ms` | `2,307 MiB` | `2,240 MiB` | `0.97×` |
| Out-of-Tree Lease Policy (`KestrelToolAwarePolicy`, no gating) | `3,028 ms` | `1,161 ms` | `2,026 ms` | `3,553 ms` | `17,147 MiB` | **`4,991 MiB`** | `0.29×` |
| Out-of-Tree Lease Policy + Ephemeral Gate (`max_offload_tokens=0`) | **`2,788 ms`** | **`570 ms`** | **`1,690 ms`** | `3,789 ms` | **`2,352 MiB`** | **`4,701 MiB`** | **`2.00×`** |

*(Under heavier closed-loop churn — 10 agents + continuous background stream, `results/vllm_gpu/vllm_benchmark_overload_c3.json` — native `arc` degraded all the way to **`0.0 MiB` H2D reuse** while burning **`32.3 GiB`** of PCIe D2H traffic.)*

---

## 2. Root Cause Analysis of Built-In Policy Failures

1. **Why `ARCCachePolicy` Fails Multi-Turn Tool-Calling Agents**:
   - An Agent's Turn 1 inserts its 5K-token prefix into ARC's recency list `T1` (`insert()` always places new chunks in `T1`).
   - While the Agent pauses 15–30 s for a real external tool (`pytest`, CI, SQL), ephemeral 1-shot prompts continuously enter `T1` and push the Agent's chunks into ghost list `B1`.
   - When Turn 2 arrives, the Agent misses CPU cache (`reused_keys` is empty), recomputes from scratch, and re-enters `T1` — **never receiving an in-cache hit to promote into `T2`**! Even under moderate open-loop load, Turn 2 misses 100% and overall reuse/write efficiency is only `0.07×` (`1.38 GiB` reused out of `18.59 GiB` written).
2. **Why `store_threshold=2` Has an Unavoidable First-Pause Penalty**:
   - Requiring 2 offers before storing cleanly eliminates 1-shot D2H write amplification (`2.31 GiB`), **but also refuses to offload every Agent's Turn 1**. Every brand-new Agent session therefore pays a full cold recomputation on Turn 2 (`4,213 ms` P50), only benefiting from Turn 3 onward.

---

## 3. Concrete Recommendations for Upstream vLLM (`#53421` / `#68333`)

1. **Merge HTTP `kv_hints` forwarding (`#68333`) with first-class `session_id`, `ttl_s`, and `ephemeral` semantics**:
   - Allowing orchestrators/proxies to attach `ephemeral=true` (or `max_offload_tokens=0`) and `ttl_s` leases directly on `/v1/chat/completions` eliminates the Turn 1→Turn 2 cold-start gap without relying on custom `kv_transfer_params` conventions.
2. **Add an anti-starvation lease quota + EDF fallback to `CachePolicy` / `RetentionLeases`**:
   - Hard-pinning leased chunks without an upper quota risks starving non-leased traffic under bursty Agent concurrency. Capping lease priority at e.g. `max_leased_ratio=0.85` and shedding excess leased chunks in **Earliest-Deadline-First (EDF)** order protects active Tool-Wait Agents from Turn 1 while guaranteeing >=15% headroom for normal traffic.
3. **Support dead-session release piggybacking (`finish_reason="stop"`)**:
   - Explicitly demoting completed Agent sessions to Class 0 immediately reclaims CPU RAM rather than waiting for TTL expiration.
