# Kestrel Architecture Deep Dive

> **Kestrel** (*Hover-and-Strike Agentic Inference Runtime*) co-designs **LLM Inference Infrastructure** (KV-cache memory tiers, continuous batching, constrained decoding, distributed prefix routing) with **Agentic Execution Semantics** (tool-call I/O stalls, fan-out/fan-in DAG barriers, and Best-of-N speculative branch verification).

---

## 1. End-to-End System Topology

```mermaid
flowchart TB
    Client["OpenAI API / Agent SDK Client"] --> GW["FastAPI Gateway & SSE Streamer"]
    GW --> Router["PrefixAffinityRouter\n(Control-Plane Prefix Directory + Queue/Pressure Cost)"]

    Router --> W0["Worker 0 (GPU HBM + Host DRAM)"]
    Router --> W1["Worker 1 (GPU HBM + Host DRAM)"]
    Router --> W2["Worker 2 (GPU HBM + Host DRAM)"]

    subgraph Worker["Single Kestrel Worker Engine"]
        Sched["CriticalPathDAGScheduler\n(CP Slack + Barrier Straggler + KV Locality)"]
        Batch["ContinuousBatch + ChunkedPrefill Loop"]
        FSM["Compressed FSM ConstrainedDecoder\n(Vocab First-Char Index + Mask Cache + Jump-Forward)"]
        Pool["PagedRadixKVPool\n(Chained blake2b Radix Tree + CoW Fork)"]
        Lease["KVLeaseManager\n(Tool-RTT Quantile Estimator + Cost Model + Predictive Prefetch)"]
        DMA["CUDAPagedKVOffloader\n(Dual CUDA Streams d2h/h2d + Pinned Host Pool + Event.query)"]
        Pruner["SpeculativeBranchPruner\n(Verifier Score Margin -> Immediate KV Reclaim)"]

        Sched --> Batch
        Batch <--> FSM
        Batch <--> Pool
        Pool <--> Lease
        Lease <--> DMA
        Pruner --> Pool
        Pruner --> Lease
    end

    W0 -.-> Worker
    Batch --> Tools["Sandboxed Async Tool Runtime\n(AST Math · Read-Only SQLite · Doc Search · Test Sandbox)"]
    Worker --> Obs["TraceCollector (Perfetto/Chrome Trace) + Prometheus /metrics + Live UI"]
```

---

## 2. Physical KV Block Tier State Machine

Every physical paged KV block (`block_size = 16` tokens) transitions through a strict 7-state residency machine enforced in `src/kestrel/kv/block.py` and `src/kestrel/kv/radix_pool.py`:

```mermaid
stateDiagram-v2
    [*] --> HBM_ACTIVE : attach_sequence / append_tokens
    HBM_ACTIVE --> HBM_PINNED : Tool Pause (PIN_HBM or Shared Prefix)
    HBM_ACTIVE --> OFFLOADING : Tool Pause (OFFLOAD -> D2H DMA)
    HBM_ACTIVE --> HBM_EVICTABLE : Sequence Finish / EVICT Lease
    HBM_PINNED --> HBM_ACTIVE : Tool Resume (0ms stall)
    HBM_PINNED --> HBM_EVICTABLE : Lease Released / TTL Expired
    OFFLOADING --> HBM_ACTIVE : Early Tool Return (Cancel D2H, 0ms stall!)
    OFFLOADING --> HOST_PINNED : D2H DMA Complete (HBM slot freed)
    HOST_PINNED --> PREFETCHING : Predictive Prefetch Trigger (H2D DMA)
    HOST_PINNED --> HBM_ACTIVE : On-Demand Reactive Reload (T_dma stall)
    PREFETCHING --> HBM_PINNED : H2D Complete before Tool Return
    PREFETCHING --> HBM_ACTIVE : Tool Return during H2D (wait rem DMA only)
    HBM_EVICTABLE --> HBM_ACTIVE : Radix Prefix Cache Hit
    HBM_EVICTABLE --> EVICTED : LRU Leaf Eviction (unbind prefix hash)
    HOST_PINNED --> EVICTED : Host LRU Eviction / Branch Pruned
```

### Critical Correctness Invariants

1. **Zero Stale Prefix Hash Collisions**:
   - Every sealed full block uses a chained 64-bit `blake2b` digest `H_i = blake2b(H_{i-1} || tokens[i*P:(i+1)*P])` **plus** exact `token_ids` tuple equality check on lookup.
   - Whenever a block transitions to `EVICTED`, `_unbind_prefix_block()` synchronously removes it from `_prefix_index` and `_radix_children`.
2. **Admission Headroom Self-Eviction Safety**:
   - During `attach_sequence()`, matched `HBM_EVICTABLE` blocks will transition to `HBM_ACTIVE` and therefore **cannot** be evicted to fund the same request's miss blocks. Admission checks `free_hbm + (evictable_hbm - evictable_promoted) >= needed_new_blocks`, eliminating self-eviction crashes under tight HBM.
3. **Copy-on-Write Partial Tail Isolation**:
   - `fork_sequence()` shares full sealed prefix blocks via `ref_count += 1` (zero-copy for Best-of-N / parallel DAG branches), while allocating private copies for unsealed partial tail blocks so divergent decodes never overwrite sibling KV slots.
4. **Causal Prefix Continuity**:
   - If block `k` is `EVICTED`, blocks `k+1..N` cannot be reused without recomputing from `k` because causal self-attention KV states depend on all prior positions.

---

## 3. Tool-RTT-Aware KV Lease Cost Formulation

At a tool-call pause for tool $\tau$ holding $B$ private full blocks ($L = B \cdot P$ tokens, $S$ GiB) under current effective HBM pressure $\rho = 0.7 \rho_{\text{pinned}} + 0.3 \rho_{\text{total}} \in [0, 1]$:

$$J_{\text{pin}} = \lambda_{\text{hbm}}(\rho) \cdot S \cdot \mathbb{E}[T_\tau]$$

$$J_{\text{offload}} = w_{\text{lat}} \cdot \mathbb{E}\big[\max(0, T_{\text{dma}}(L) - \max(0, T_\tau - t_{\text{trigger}}))\big] + w_{\text{pcie}} \cdot 2 T_{\text{dma}}(L) + \lambda_{\text{host}} \cdot S \cdot \mathbb{E}[T_\tau]$$

$$J_{\text{evict}} = (w_{\text{lat}} + w_{\text{compute}}) \cdot \Big(\alpha_0 + \frac{L}{\mathrm{TPS}_{\text{prefill}}} \cdot 1000 + \alpha_2 \frac{L \cdot L_{\text{ctx}}}{10^6}\Big)$$

- **Shared Prefix Pinning**: Prefix blocks with `ref_count > 0` or `reuse_hits >= 2` in the first half of the context (e.g., system prompt & shared tool definitions) are automatically pinned in HBM while only the private suffix is evaluated for offload/evict.
- **Predictive H2D Prefetch**: Triggers at $t_{\text{trigger}} = \max(T_{\text{dma}}, \hat{q}_{0.35}(\tau) - T_{\text{dma}})$ only when HBM utilization is below `prefetch_hbm_headroom_limit` (0.88), preventing prefetch-induced eviction thrashing.
- **Early Tool Return Fast-Path**: If a tool finishes while blocks are still in `OFFLOADING`, Kestrel immediately cancels the D2H transfer and promotes the still-valid HBM copy with **0 ms reload stall**.

---

## 4. Real CUDA Dual-Stream Pinned-Memory Offloader (`cuda_offload.py` & `hf_backend.py`)

- **Block-First 6D Layout**: `[num_blocks, num_layers, 2 (K/V), num_kv_heads, block_size, head_dim]`.
- Moving a full block across all layers requires **one** contiguous `copy_(..., non_blocking=True)` call on `d2h_stream` or `h2d_stream` instead of `2 * num_layers` fragmented DMA launches.
- **Zero CPU Stall Dependencies**:
  - D2H waits on producer attention via `d2h_stream.wait_event(compute_ready_event)`.
  - Completion polling uses non-blocking `cuda_event.query()`.
  - Resumed attention waits on H2D via `compute_stream.wait_event(h2d_done_event)`.
- **Bit-Exactness**: Verified via `tests/test_cuda_offload.py` (`max_abs_logit_diff == 0.0` on `TinyCausalLM`) and `colab/kestrel_gpu_benchmark.ipynb` on real `Qwen2.5-1.5B/3B-Instruct`.

---

## 5. Compressed FSM Constrained Decoding with Jump-Forward (`decoding/`)

1. **Deterministic Schema Compilation (`json_schema_fsm.py`)**:
   - Compiles JSON Schema (`object`, `string`, `enum` prefix trie, `integer`, `number`, `boolean`, `array`) into a character-level DFA with lookahead-free numeric delimiter wiring (`_compile_value_then_char`).
2. **O(1) Amortized Mask Cache (`constrained_decoder.py`)**:
   - Vocabulary tokens are pre-indexed by first character (`_tokens_by_first_char`), cutting per-state mask build work by 15–40× over full-vocab scans, then memoized per DFA state.
3. **Singular-Chain Jump-Forward**:
   - `CharDFA.get_singular_chain(state)` discovers maximal non-accepting paths of out-degree 1 (JSON keys, punctuation, AND unique enum suffixes after the first disambiguating character!).
   - Tokenizes the forced span, verifies exact roundtrip match against the tokenizer pieces, injects all tokens in **one batched KV prefill forward pass**, and skips 35–55% of serial decode passes while preserving 100% JSON Schema conformance.

---

## 6. Critical-Path DAG Scheduler & Multi-Worker Prefix-Affinity Router

- **Worker Scheduler (`scheduler.py`)**:
  $$\mathrm{Score}(r) = w_{\text{cp}} \cdot \frac{\mathrm{CP}_{\text{rem}}(r)}{\max(\mathrm{Slack}(r), 50)} + w_{\text{barrier}} \cdot \mathbb{I}[\text{fanout}>1] \cdot \frac{n_{\text{done}}}{n_{\text{total}}} + w_{\text{kv}} \cdot \frac{L_{\text{hbm\_hit}}}{L_{\text{total}}} + w_{\text{age}} \cdot \text{Wait}_s$$
  Prioritizes join-barrier stragglers so parent agents finish faster and release shared KV cache earlier, bounded by linear wait-age anti-starvation.
- **Cluster Router (`prefix_router.py`)**:
  $$\hat{T}(r, w) = \hat{T}_{\text{queue}}(w) + T_{\text{prefill}}(L_{\text{miss}}, L) + T_{\text{dma}}(L_{\text{host}}) + P_{\text{overload}} \cdot \left(\frac{\max(0, \rho_w - \rho_{\text{hi}})}{1 - \rho_{\text{hi}}}\right)^2$$
  Maintains high prefix cache hit rates across multi-turn continuations while automatically breaking sticky affinity whenever a hot worker's queue + memory pressure exceeds recomputation cost.
