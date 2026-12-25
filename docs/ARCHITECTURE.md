# Kestrel Architecture

> **Kestrel** is designed around **real industrial LLM serving on official unmodified vLLM V1 (`>= 0.35.0`)**: an out-of-tree `CachePolicy` plugin (`KestrelToolAwarePolicy`) plus a transparent OpenAI-compatible Tool-RTT proxy (`kestrel proxy`) that eliminates multi-tenant CPU offload thrashing and hides reactive CPU→GPU reload latency for Tool-Calling Agents without forking vLLM or modifying client code.

---

## 1. Production Architecture: Kestrel for Official vLLM V1

```mermaid
flowchart TB
    Client["Unmodified OpenAI SDK / LangGraph / MCP Agent\n(Standard /v1/chat/completions · tools · tool_calls · SSE)"] --> Proxy["Kestrel Transparent Proxy\n(src/kestrel/proxy/server.py · /metrics · /kestrel/stats)"]
    OneShot["Background 1-Shot / Batch Traffic"] --> Proxy

    subgraph Proxy["Kestrel Tool-RTT Control Plane"]
        direction LR
        Session["Session & Protocol Sniffer\n(X-Kestrel-Session-Id or full-prefix BLAKE2b\nSSE error passthrough · idle TTL sweep)"]
        RTT["ToolLatencyEstimator\n(Zero-prior online per-tool p25/p50/p90 + EWMA)"]
        LeaseTag["kv_transfer_params Injector\n(kestrel_tier · kestrel_lease_ttl_s\nkestrel_release_sessions · max_offload_tokens)"]
        Prewarm["Predictive GPU Pre-Warmer\n(delay = p50 - lead_ms · priority=10\nmax_tokens=1 · Early-Return Cancel)"]
        Session --> RTT --> Prewarm
        Session --> LeaseTag
    end

    Proxy -- "Standard OpenAI HTTP + kv_transfer_params" --> VLLM["Official Unmodified vLLM V1 (>= 0.35.0)\n(vllm serve --scheduling-policy priority --kv-transfer-config ...)"]

    subgraph VLLM["vLLM V1 EngineCore"]
        direction LR
        GPU["GPU HBM Paged KV Cache\n(Full Natural VRAM)"] <--> Conn["OffloadingConnector\n(CPUOffloadingSpec · Async CUDA DMA\nSharedOffloadRegion)"]
        Conn <--> Policy["Out-of-Tree Plugin:\nKestrelToolAwarePolicy\n(cache_policy_module_path)"]
    end
```

---

## 2. Out-of-Tree vLLM V1 `CachePolicy` Plugin (`src/kestrel/vllm_plugin/cache_policy.py`)

Official `vLLM 0.35.0` loads external CPU KV eviction policies without modifying vLLM via `CachePolicyFactory.get_cache_policy_cls(eviction_policy, cache_policy_module_path)`.

### 2.1 Why Built-In `LRU`, `ARC`, and `store_threshold=2` Fall Short on Multi-Tenant Agent Traffic

In vLLM 0.35.0's `OffloadingConnector`:
- `OnComputeStoreHandler` writes newly computed KV chunks to CPU RAM indiscriminately unless filtered by `store_threshold` or per-request `max_offload_tokens`.
- While vLLM 0.35.0 implements internal `RetentionLeases` (`cpu.retain` / `cpu.release`), `ChatCompletionRequest` in the OpenAI HTTP entrypoint currently exposes `kv_transfer_params` rather than `kv_hints`.
- In our 6-stack continuous concurrent stream benchmark on NVIDIA L4 (`Qwen/Qwen2.5-7B-Instruct` BF16, `3.5 GiB` CPU pool):
  - **Built-in `LRU`**: Ephemeral 1-shot chunks enter at the MRU head and evict paused Agents (`23.1 GiB` wasted D2H, only `242 MiB` reused, `10,903 ms` P95 — worse than GPU-only!).
  - **Built-in `ARC`**: Turn 1 of every Agent is a single-access entry in `T1`; 1-shot churn evicts it before Turn 2 arrives, so Turn 2 misses and **never promotes to `T2`** (`23.7 GiB` wasted D2H, **`0 MiB` reused**!).
  - **Built-in `LRU + store_threshold=2`**: Eliminates 1-shot D2H write amplification (`2.85 GiB`), but **misses 100% of Turn 1 → Turn 2 pauses** (`7,546 ms` Turn 2 P50) because Turn 1 has only been offered once.

### 2.2 `KestrelToolAwarePolicy` Design & Invariants

`KestrelToolAwarePolicy` subclasses `vllm.v1.kv_offload.cpu.policies.base.CachePolicy` and inspects `req_context.kv_transfer_params` in `insert`, `on_store_miss`, `on_request_access`, and `on_request_finished`:

| Eviction Class | Order | Membership | Behavior |
|---:|---:|---|---|
| **Class 0** | Evicted **1st** | `kestrel_tier == "ephemeral"` OR sessions freed by `kestrel_release_sessions` (`finish_reason == "stop"`) | Cached opportunistically when CPU RAM is free; immediately reclaimed first under capacity pressure. |
| **Class 2 Excess** | Evicted **2nd** *(quota guard)* | Class 2 chunks exceeding `max_leased_ratio` (default `85%`) of `cache_capacity` | Sheds excess leased chunks in **Earliest-Deadline-First (EDF)** order (`_key_max_expiry`) so a burst of leased agents can never starve Class 1 normal traffic. |
| **Class 1** | Evicted **3rd** | Unclassified requests OR Agent sessions whose dynamic Tool-RTT lease has expired | Lazy O(log S) min-heap (`_expiry_heap`) automatically demotes expired leases so crashed clients never leak CPU RAM. |
| **Class 2** | Evicted **Last** *(EDF fallback)* | Active Tool-Wait Agents (`kestrel_session_id` + `kestrel_lease_ttl_s > 0`) OR native vLLM `chunk.retained` (`+inf` expiry) | Protected from Turn 1 across tool pauses; multi-session shared prefix tracking (`_key_sessions`) keeps shared prompts protected until the last active holder finishes or expires. |

**Strict `CPUOffloadingManager` Contract Invariants**:
1. Only chunks with `ref_cnt == 0` live in `_buckets[0..2]` (maintained strictly via `mark_evictable` / `mark_non_evictable`).
2. `evict(n, protected)` is **100% atomic**: if fewer than `n` non-protected evictable chunks exist across all tiers, returns `None` with zero state mutation.
3. Within each tier, `on_request_finished` touches keys in reverse prefix order (tail → head) so shallow/shared prefix blocks stay warmer than deep private suffix blocks.

---

## 3. Transparent Multi-Backend OpenAI Tool-RTT Proxy (`src/kestrel/proxy/server.py`)

Sits cleanly in front of one or more `vllm serve --scheduling-policy priority --max-num-batched-tokens 512` instances (`--vllm-urls`) and exposes standard `/v1/chat/completions`, `/v1/models`, `/health`, `/kestrel/stats`, and Prometheus **`/metrics`**:

1. **Multi-Backend Rendezvous (HRW) Affinity, Stateless Replicas & Circuit-Breaker Failover**:
   - Uses `X-Kestrel-Session-Id` if supplied; otherwise incrementally hashes the **full** first `system` message and **full** first `user` message via `blake2b(digest_size=12)` (preventing truncation collisions).
   - Routes multi-turn Agent sessions via deterministic Rendezvous hashing `blake2b(f"{session_id}@{backend_url}")` so **multiple stateless Proxy replicas** behind Nginx/ALB deterministically agree on the exact same vLLM node without requiring shared sticky memory.
   - Breaks hotspot affinity only if the primary node's in-flight queue exceeds the least-loaded healthy peer by `max_backend_imbalance` (default `4`), routes 1-shot ephemeral traffic via least-in-flight load balancing, maintains per-backend `pending_releases` queues, and triggers cooldown failover on transport errors or HTTP `502/503/504`.
   - Multi-turn conversations without OpenAI `tools` (`len(messages) >= 3` with an `assistant` turn) and requests with explicit session headers are preserved as `agent_lease` rather than misclassified as `ephemeral`.
2. **Production SSE Handling, Error Passthrough & Zombie Sweep**:
   - Opens the upstream stream via `client.build_request` + `client.send(stream=True)` **before** returning `StreamingResponse`: non-200 errors (`400`/`422`/`500`/`503`) propagate with their exact upstream HTTP status and body instead of wrapping errors in `200 text/event-stream`.
   - Checks `request.is_disconnected()` during streaming, closes upstream handles in `finally`, and avoids triggering prefetches on aborted streams.
   - `_sweep_stale_sessions(now, exclude_session_id=session_id)` evicts abandoned sessions idle beyond `session_idle_ttl_s` (default `600 s`), cancels any pending prefetch task, and queues `kestrel_release_sessions` to free CPU RAM.
3. **Zero-Prior Online Tool-RTT Profiling & Predictive Pre-Warming**:
   - Cold-start guard (`ToolLatencyEstimator.has_profile`): never blindly guesses pre-warm timings on an unseen tool; relies on CPU lease protection during the first observed call, then automatically schedules `priority=10, max_tokens=1, max_offload_tokens=0` pre-warms against the session's pinned vLLM backend for slow tools (`p50 >= min_prefetch_rtt_ms`) while skipping fast tools (`git_status` ~10.5 ms).
   - Verified on L4 with `--scheduling-policy priority --max-num-batched-tokens 512`: achieved `11/11` (`100%`) pre-warm readiness before real `pytest` subprocesses returned, cutting Turn 4 P50 to `570 ms` (`3.05×` vs ARC, `5.98×` vs LRU, `2.07×` vs `store_threshold=2`) and cutting `10,260`-tok single-session TTFT from `174.4 ms` reactive CPU reload down to `117.4 ms` (matching the `117.7 ms` hot GPU floor).
4. **Ephemeral Write-Amplification Gating**:
   - Single-turn 1-shot requests are tagged `kestrel_tier="ephemeral"` and (when `gate_ephemeral_offload=True`) assigned `kv_transfer_params["max_offload_tokens"] = 0` — verified on L4 to cut PCIe D2H write volume by **`87.6%`** (`18,967 MiB → 2,352 MiB`) while delivering `4,701 MiB` useful H2D reuse (`2.00×` reuse/write ratio vs `0.07×` on native ARC).

---

## 4. Reference Standalone Engine & Cluster Simulator

The repository also retains our reference standalone implementations for low-level GPU kernel study and multi-worker scheduling experiments:

- **Standalone Triton PagedAttention & CUDA Graph Qwen2 Engine** (`src/kestrel/engine/paged_attention.py`, `paged_qwen.py`, `live_runtime.py`, `src/kestrel/kv/cuda_offload.py`):
  - Fused SDPA cold full prefill + 2-stage Split-KV FlashDecoding Triton kernels + bucketed `torch.cuda.CUDAGraph` decode with 4-slot pinned host staging ring and RoPE cache invalidation.
  - Coalesced 3-stream async DMA (`Compute ∥ d2h_stream ∥ h2d_stream`, `99.32%` verified overlap across `18,880` GPU events on Tesla T4), physical HBM Radix prefix cache, zero-copy CoW `fork_sequence`, and live in-flight D2H early-return cancel (`bit_diff == 0.0`, `0` leaked slots).
- **Single-Source KV Lease Cost Model & Discrete-Event Simulator** (`src/kestrel/kv/lease_manager.py`, `src/kestrel/engine/continuous_batch.py`, `src/kestrel/router/prefix_router.py`):
  - 3-way cost model (`evaluate_lease_costs`) balancing HBM opportunity cost, PCIe DMA + expected uncovered reload stall, and prefill recomputation; O(1) bucketed LRU `PagedRadixKVPool`; `O(|delta|)` `PrefixAffinityRouter`; Critical-Path DAG scheduler; and GPU-side index-select Jump-Forward FSM decoder.
