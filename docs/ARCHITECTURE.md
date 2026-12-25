# Kestrel Architecture

> **Kestrel** is designed around **real industrial LLM serving on official unmodified vLLM V1 (`>= 0.35.0`)**: an out-of-tree `CachePolicy` plugin (`KestrelToolAwarePolicy`) plus a transparent OpenAI-compatible Tool-RTT proxy (`kestrel proxy`) that eliminates multi-tenant CPU offload thrashing and hides reactive CPU→GPU reload latency for Tool-Calling Agents without forking vLLM or modifying client code.

---

## 1. Production Architecture: Kestrel for Official vLLM V1

```mermaid
flowchart TB
    Client["Unmodified OpenAI SDK / LangGraph / MCP Agent\n(Standard /v1/chat/completions · tools · tool_calls · SSE)"] --> Proxy["Kestrel Transparent Proxy\n(src/kestrel/proxy/server.py)"]
    OneShot["Background 1-Shot / Batch Traffic"] --> Proxy

    subgraph Proxy["Kestrel Tool-RTT Control Plane"]
        direction LR
        Session["Session & Protocol Sniffer\n(X-Kestrel-Session-Id or blake2b(sys+user0)\nParses JSON & streaming SSE tool_calls)"]
        RTT["ToolLatencyEstimator\n(Online per-tool p25/p50/p90 + EWMA)"]
        LeaseTag["kv_transfer_params Injector\n(kestrel_tier · kestrel_lease_ttl_s\nkestrel_release_sessions · max_offload_tokens)"]
        Prewarm["Predictive GPU Pre-Warmer\n(delay = p50 - lead_ms · priority=10\nmax_tokens=1 · Early-Return Cancel)"]
        Session --> RTT --> Prewarm
        Session --> LeaseTag
    end

    Proxy -- "Standard OpenAI HTTP + kv_transfer_params" --> VLLM["Official Unmodified vLLM V1 (>= 0.35.0)\n(vllm serve --kv-transfer-config ...)"]

    subgraph VLLM["vLLM V1 EngineCore"]
        direction LR
        GPU["GPU HBM Paged KV Cache\n(Full Natural VRAM)"] <--> Conn["OffloadingConnector\n(CPUOffloadingSpec · Async CUDA DMA\nSharedOffloadRegion)"]
        Conn <--> Policy["Out-of-Tree Plugin:\nKestrelToolAwarePolicy\n(cache_policy_module_path)"]
    end
```

---

## 2. Out-of-Tree vLLM V1 `CachePolicy` Plugin (`src/kestrel/vllm_plugin/cache_policy.py`)

Official `vLLM 0.35.0` loads external CPU KV eviction policies without modifying vLLM via `CachePolicyFactory.get_cache_policy_cls(eviction_policy, cache_policy_module_path)`.

### 2.1 Why vLLM's Built-In `LRUCachePolicy` Thrashes Under Multi-Tenant Agent Traffic

In vLLM 0.35.0's `OffloadingConnector`:
- `OnComputeStoreHandler` writes newly computed KV chunks to CPU RAM indiscriminately.
- While vLLM 0.35.0 implements internal `RetentionLeases` (`cpu.retain` / `cpu.release`), `ChatCompletionRequest` in the OpenAI HTTP entrypoint currently exposes `kv_transfer_params` rather than `kv_hints`.
- Consequently, when ephemeral 1-shot traffic streams through a shared vLLM server with a bounded CPU offload pool, plain LRU places 1-shot chunks at the MRU head and evicts paused multi-turn Agents waiting on 1–30 s external tools — turning CPU offloading into pure PCIe D2H write overhead with `0%` reuse (verified in our L4 benchmark: `1,920.8 ms` P95 TTFT vs `1,805.1 ms` GPU-only, `9,884 MiB` wasted D2H writes).

### 2.2 `KestrelToolAwarePolicy` Design & Invariants

`KestrelToolAwarePolicy` subclasses `vllm.v1.kv_offload.cpu.policies.base.CachePolicy` and inspects `req_context.kv_transfer_params` in `insert`, `on_store_miss`, `on_request_access`, and `on_request_finished`:

| Eviction Class | Order | Membership | Behavior |
|---:|---:|---|---|
| **Class 0** | Evicted **1st** | `kestrel_tier == "ephemeral"` OR sessions freed by `kestrel_release_sessions` (`finish_reason == "stop"`) | Cached opportunistically when CPU RAM is free; immediately reclaimed first under capacity pressure. |
| **Class 1** | Evicted **2nd** | Unclassified requests OR Agent sessions whose dynamic Tool-RTT lease has expired | Lazy O(log S) min-heap (`_expiry_heap`) automatically demotes expired leases so crashed clients never leak CPU RAM. |
| **Class 2** | Evicted **Last** | Active Tool-Wait Agents (`kestrel_session_id` + `kestrel_lease_ttl_s > 0`) OR native vLLM `chunk.retained` | Protected across tool execution pauses; multi-session shared prefix tracking (`_key_sessions`) keeps shared prompts protected until the last active holder finishes or expires. |

**Strict `CPUOffloadingManager` Contract Invariants**:
1. Only chunks with `ref_cnt == 0` live in `_buckets[0..2]` (maintained strictly via `mark_evictable` / `mark_non_evictable`).
2. `evict(n, protected)` is **100% atomic**: if fewer than `n` non-protected evictable chunks exist across all 3 tiers, returns `None` with zero state mutation.
3. Within each tier, `on_request_finished` touches keys in reverse prefix order (tail → head) so shallow/shared prefix blocks stay warmer than deep private suffix blocks.

---

## 3. Transparent OpenAI Tool-RTT Proxy (`src/kestrel/proxy/server.py`)

Sits cleanly in front of `vllm serve` and exposes standard `/v1/chat/completions`, `/v1/models`, `/health`, and `/kestrel/stats`:

1. **Zero-Header Automatic Session Derivation**: Uses `X-Kestrel-Session-Id` if supplied, otherwise deterministically hashes the leading `(system, first_user)` messages via `blake2b` so standard `openai.AsyncOpenAI` multi-turn conversations map stably to one `session_id` across tool loops without any client modifications.
2. **Dual-Path `tool_calls` Interception (JSON & Streaming SSE)**:
   - Streaming responses yield every raw byte chunk immediately with zero buffering while incrementally assembling `delta.tool_calls` and `finish_reason`.
   - When `finish_reason == "tool_calls"` (or non-empty `tool_calls`), starts the session's tool-wait timer; when the next turn arrives, observes true wall-clock RTT into `ToolLatencyEstimator` (`p25/p50/p90` + Bayesian cold-start shrinkage).
   - When `finish_reason == "stop"`, queues `session_id` into `_pending_releases` and piggybacks `kestrel_release_sessions` onto the next upstream request to immediately demote dead KV chunks to Class 0.
3. **Ephemeral Write-Amplification Gating**: Requests without `tools`, `role="tool"`, or an active session are tagged `kestrel_tier="ephemeral"` and (when `gate_ephemeral_offload=True`) assigned `kv_transfer_params["max_offload_tokens"] = 0` — verified on L4 to cut PCIe D2H write volume by **`79.6%`** (`9,884 MiB → 2,016 MiB`).
4. **Predictive GPU KV Pre-Warming**: For long contexts (`>= min_prefetch_chars`) calling slow tools (`p50 >= min_prefetch_rtt_ms`), schedules an async background pre-warm at `delay = max(0, p50 - prefetch_lead_ms)` sending `max_tokens=1, priority=10, max_offload_tokens=0` (bounded by `max_concurrent_prefetches`). On L4 (`Qwen2.5-7B` BF16, `10,261` tok), this hides `100%` of the reactive `50.7 ms` CPU→GPU reload stall (`157.9 ms → 102.3 ms`, matching the `103.6 ms` hot GPU floor). If the tool returns early, the pending timer is immediately cancelled.

---

## 4. Reference Standalone Engine & Cluster Simulator

The repository also retains our reference standalone implementations for low-level GPU kernel study and multi-worker scheduling experiments:

- **Standalone Triton PagedAttention & CUDA Graph Qwen2 Engine** (`src/kestrel/engine/paged_attention.py`, `paged_qwen.py`, `live_runtime.py`, `src/kestrel/kv/cuda_offload.py`):
  - Fused SDPA cold full prefill + 2-stage Split-KV FlashDecoding Triton kernels + bucketed `torch.cuda.CUDAGraph` decode with 4-slot pinned host staging ring and RoPE cache invalidation.
  - Coalesced 3-stream async DMA (`Compute ∥ d2h_stream ∥ h2d_stream`, `99.32%` verified overlap across `18,880` GPU events on Tesla T4), physical HBM Radix prefix cache, zero-copy CoW `fork_sequence`, and live in-flight D2H early-return cancel (`bit_diff == 0.0`, `0` leaked slots).
- **Single-Source KV Lease Cost Model & Discrete-Event Simulator** (`src/kestrel/kv/lease_manager.py`, `src/kestrel/engine/continuous_batch.py`, `src/kestrel/router/prefix_router.py`):
  - 3-way cost model (`evaluate_lease_costs`) balancing HBM opportunity cost, PCIe DMA + expected uncovered reload stall, and prefill recomputation; O(1) bucketed LRU `PagedRadixKVPool`; `O(|delta|)` `PrefixAffinityRouter`; Critical-Path DAG scheduler; and GPU-side index-select Jump-Forward FSM decoder.
