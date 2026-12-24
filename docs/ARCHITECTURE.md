# Kestrel Architecture Deep Dive

> **Kestrel** splits cleanly into two explicit layers: (1) a **Core GPU Runtime** executing real HuggingFace `Qwen2.5` weights directly on a physical Paged KV HBM pool with Triton PagedAttention kernels and 3-stream async Pinned-Host DMA (`--backend hf`), and (2) a **Discrete-Event Cluster & Scheduling Simulator** evaluating multi-worker routing, KV leasing, DAG scheduling, and Best-of-N pruning policies (`--backend sim`).

---

## 1. Two-Layer System Topology

```mermaid
flowchart TB
    Client["OpenAI API / Agent Client"] --> GW["FastAPI Gateway & SSE Streamer\n(execution_mode: hf_paged_runtime | simulator)"]

    GW -- "--backend hf" --> Live["Layer 1: LiveHFPagedRuntime (Real GPU / CPU Weights)"]
    GW -- "--backend sim" --> Router["Layer 2: PrefixAffinityRouter\n(Incremental O(|delta|) Prefix Directory)"]

    subgraph Live["Core GPU Runtime"]
        Qwen["KestrelPagedQwenEngine\n(Zero-Copy Qwen2ForCausalLM Weight Binding)"]
        Triton["Triton PagedAttention Kernels\n(_store_kv_paged · decode · prefill)"]
        DMA["CUDAPagedKVOffloader\n(6D Block-First Pool · Coalesced Run DMA\nPer-Seq last_compute_event · d2h/h2d Streams)"]
        FSM["ConstrainedDecoder\n(Cached 152K Vocab Index · Jump-Forward\nOptional xgrammar Backend)"]
        Qwen <--> Triton
        Qwen <--> DMA
        Qwen <--> FSM
    end

    Router --> W0["KestrelWorkerEngine 0"]
    Router --> W1["KestrelWorkerEngine 1"]
    Router --> W2["KestrelWorkerEngine 2"]

    subgraph SimWorker["Single Simulator Worker Engine"]
        Sched["CriticalPathDAGScheduler\n(CP Slack + Barrier Straggler + KV Locality)"]
        Batch["ChunkedPrefill + ContinuousBatch Loop"]
        Pool["PagedRadixKVPool\n(O(1) Bucketed LRU + CoW Fork + Prefix Deltas)"]
        Lease["KVLeaseManager\n(Tool-RTT Quantiles -> PIN / OFFLOAD / EVICT)"]
        Pruner["SpeculativeBranchPruner\n(Explicit Verifier Forward Cost + KV Reclaim)"]
        Sched --> Batch
        Batch <--> Pool
        Pool <--> Lease
        Pruner --> Pool
    end

    W0 -.-> SimWorker
    Live --> Tools["Sandboxed Async Tools (AST Math · Read-Only SQLite · Doc Search)"]
    SimWorker --> Obs["Perfetto/Chrome Trace + Prometheus /metrics + Live Dashboard"]
```

---

## 2. Core GPU Runtime: Triton PagedAttention & Zero-Copy Physical KV Pool

### 2.1 Zero-Duplicate-HBM Block-First Memory Layout (`cuda_offload.py` & `paged_attention.py`)

A common pitfall when adding KV offloading onto HuggingFace `transformers` is pre-allocating a GPU pool while also keeping HuggingFace's `DynamicCache` alive—doubling peak HBM usage and triggering thousands of tiny per-layer copies. Kestrel eliminates this in two paths:

1. **Primary Paged Path (`KestrelPagedQwenEngine` + `paged_attention.py`)**:
   - Pre-allocates a single 6D physical GPU KV tensor and matching page-locked (`pin_memory=True`) Host DRAM tensor:
     `[num_blocks, num_layers, 2 (K/V), num_kv_heads, block_size, head_dim]`
   - Binds directly to any HuggingFace `Qwen2ForCausalLM` weight tensors without duplicating weights.
   - Each transformer layer accesses zero-copy strided views `k_cache = hbm_pool[:, layer_idx, 0]` and `v_cache = hbm_pool[:, layer_idx, 1]`.
   - Custom CUDA Triton kernels (`_store_kv_paged_kernel`, `_paged_attention_prefill_kernel`, `_paged_attention_decode_kernel`) read and write directly through `block_tables[seq, logical_block] -> physical_hbm_slot` with native GQA head-group mapping (`kv_head = q_head // num_kv_groups`).
   - Offloading frees the actual physical HBM slot indices back to the free list so other concurrent sessions can immediately reuse them; prefetching can reload into **any arbitrary free physical HBM slot** and updates `block_table` transparently (**bit-exact `max_abs_logit_diff == 0.0`** verified on CPU and Tesla T4).
2. **Generic HuggingFace Path (`PinnedHostKVPool` + `KestrelOffloadableCache` in `hf_backend.py`)**:
   - For arbitrary non-Qwen `transformers` models, pre-allocates pinned buffers **only on Host DRAM** (zero duplicate GPU pool) and asynchronously copies each layer's `(K, V)` directly from the HF cache on `d2h_stream`, dropping GPU references once `cuda.Event` completes.

### 2.2 Achieving 99.2% True 3-Stream CUDA Overlap (`Compute || D2H || H2D`)

Real `torch.profiler` runs on NVIDIA Tesla T4 exposed two subtle synchronization traps that initially collapsed overlap to `0.0%`:

1. **Per-Layer `.item()` Sync Bubbles**: Calling `int(query_lens.max().item())` inside every layer's `paged_attention_prefill` forced 28 host-device stalls per forward pass, preventing CPU dispatch from racing ahead to launch DMA streams while the GPU remained busy. Passing Python `max_q_len` explicitly removes all per-layer GPU→CPU syncs.
2. **Per-Sequence CUDA Event Tracking**: Waiting `d2h_stream.wait_event(global_compute_stream_event)` serialized sequence A's offload behind sequence B's newly queued prefill. Recording a dedicated `seq.last_compute_event` on the Compute Stream at the end of each sequence's forward pass allows `d2h_stream` to wait **only** on the offloaded sequence's own producer kernels, while `h2d_stream` runs full-duplex in parallel beneath unrelated Compute Stream kernels.
3. **Contiguous-Run DMA Coalescing**: `_coalesce_slot_runs()` merges contiguous `(src, dst)` block pairs so a 128-block (`56 MB`) sequence moves across all 28 layers in just a handful of large pinned DMA transactions (`10.82 GB/s` D2H, `10.26 GB/s` H2D on Tesla T4) rather than thousands of per-layer launches.

---

## 3. Physical KV Block Tier State Machine & O(1) Radix Pool (`radix_pool.py`)

Every logical KV block (`block_size = 16` tokens) transitions through a 7-state residency machine enforced in `src/kestrel/kv/block.py` and `src/kestrel/kv/radix_pool.py`:

```mermaid
stateDiagram-v2
    [*] --> HBM_ACTIVE : attach_sequence / append_tokens
    HBM_ACTIVE --> HBM_PINNED : Tool Pause (PIN_HBM or Shared Prefix)
    HBM_ACTIVE --> OFFLOADING : Tool Pause (OFFLOAD -> D2H DMA)
    HBM_ACTIVE --> HBM_EVICTABLE : Sequence Finish / EVICT Lease
    HBM_PINNED --> HBM_ACTIVE : Tool Resume (0ms stall)
    HBM_PINNED --> HBM_EVICTABLE : Lease Released / TTL Expired
    OFFLOADING --> HBM_ACTIVE : Early Tool Return (Cancel D2H, 0ms stall)
    OFFLOADING --> HOST_PINNED : D2H DMA Complete (HBM slot freed)
    HOST_PINNED --> PREFETCHING : Predictive Prefetch Trigger (H2D DMA)
    HOST_PINNED --> HBM_ACTIVE : On-Demand Reactive Reload (T_dma stall)
    PREFETCHING --> HBM_PINNED : H2D Complete before Tool Return
    PREFETCHING --> HBM_ACTIVE : Tool Return during H2D (wait rem DMA only)
    HBM_EVICTABLE --> HBM_ACTIVE : Radix Prefix Cache Hit
    HBM_EVICTABLE --> EVICTED : O(1) LRU Leaf Eviction (unbind prefix hash)
    HOST_PINNED --> EVICTED : Host LRU Eviction / Branch Pruned
```

### Data Structure Complexity & Correctness Invariants

- **O(1) Bucketed LRU Eviction & Accounting**:
  - `PagedRadixKVPool` maintains four `OrderedDict` LRU buckets (`_hbm_evict_leaves`, `_hbm_evict_internal`, `_host_evict_shadows`, `_host_evict_only`) plus an O(1) `_hbm_pinned_ids` set.
  - `_allocate_hbm_slot()` pops directly from the leaf-first `OrderedDict` in **O(1)** amortized time instead of scanning/sorting the block table (`O(N log N)`), and `hbm_pinned_blocks` / `hbm_evictable_count` read in **O(1)**.
- **Incremental Prefix Directory Sync (`O(|delta|)`)**:
  - Prefix block inserts/evictions record changed hashes into `_dirty_added_hashes` / `_dirty_removed_hashes`; `PrefixAffinityRouter.apply_worker_delta()` consumes `drain_prefix_deltas()` incrementally rather than deep-copying the full prefix table before every route decision.
- **Zero Stale Prefix Hash Collisions & Self-Eviction Guard**:
  - Chained 64-bit `blake2b` digests `H_i = blake2b(H_{i-1} || tokens[i*P:(i+1)*P])` are verified against exact `token_ids` tuples; evicted blocks synchronously unbind from `_prefix_index` and `_radix_children`.
  - Admission verifies `free_hbm + (evictable_hbm - evictable_promoted) >= needed_new_blocks` so promoted prefix blocks are never self-evicted to fund the same request's miss blocks.
  - `fork_sequence()` shares sealed full prefix blocks via `ref_count += 1` (zero-copy CoW) while isolating partial tail blocks.

---

## 4. Tool-RTT-Aware KV Lease Cost Formulation (`lease_manager.py`)

At a tool-call pause for tool $\tau$ holding $B$ private full blocks ($L = B \cdot P$ tokens, HBM fraction $s_{\text{hbm}} = B / C_{\text{hbm}}$, size $S$ GiB) under effective HBM pressure $\rho = 0.7 \rho_{\text{pinned}} + 0.3 \rho_{\text{total}} \in [0, 1]$:

$$J_{\text{pin}} = \lambda_{\text{hbm}}(\rho) \cdot s_{\text{hbm}} \cdot \mathbb{E}[T_\tau]$$

$$J_{\text{offload}} = w_{\text{lat}} \cdot \mathbb{E}\big[\max(0, T_{\text{dma}}(L) - \max(0, T_\tau - t_{\text{trigger}}))\big] + w_{\text{pcie}} \cdot 2 T_{\text{dma}}(L) + \lambda_{\text{host}} \cdot S \cdot \mathbb{E}[T_\tau]$$

$$J_{\text{evict}} = (w_{\text{lat}} + w_{\text{compute}}) \cdot \Big(\alpha_0 + \frac{L}{\mathrm{TPS}_{\text{prefill}}} \cdot 1000 + \alpha_2 \frac{L \cdot L_{\text{ctx}}}{10^6}\Big)$$

- **Topology-Based Shared Prefix Pinning**: Only prefix blocks actively shared in the live Radix tree (`ref_count > 0` after detaching the pausing sequence, or branched shared Radix ancestors) are pinned in HBM; private suffix blocks are evaluated purely by the 3-way cost model.
- **Predictive H2D Prefetch Safety Valve**: Triggers at $t_{\text{trigger}} = \max(T_{\text{dma}}, \hat{q}_{0.35}(\tau) - T_{\text{dma}})$ only while `pinned_ratio < prefetch_hbm_headroom_limit`, allowing prefetches to reclaim idle evictable cache cleanly without causing pin deadlock.
- **Early Tool Return Fast-Path**: If a tool finishes while blocks are still `OFFLOADING`, D2H is cancelled and the intact HBM copy resumes with `0 ms` stall.

---

## 5. Fast Cached Tokenizer & Compressed FSM Jump-Forward (`decoding/`)

1. **Fast Disk-Cached `HFTokenizerAdapter` (`tokenizer.py`)**:
   - Instead of invoking `hf_tokenizer.decode([tid])` 151,665 times on startup, Kestrel inspects `get_vocab()` once and decodes Byte-Level BPE (`Ġ`/`Ċ` byte table) or SentencePiece (`▁`) tokens in bulk, persisting the compiled piece table + first-character index atomically to `~/.cache/kestrel/tokenizer_index/`.
   - On `Qwen2.5-1.5B-Instruct` (`151,665` tokens): **`403.4 ms` cold build**, **`217.8 ms` warm cache load**.
2. **Compressed CharDFA & Jump-Forward (`json_schema_fsm.py` & `constrained_decoder.py`)**:
   - Compiles JSON Schema (`object`, `string`, `enum` trie, `integer`, `number`, `boolean`, `array`) to a deterministic `CharDFA`.
   - `get_singular_chain(state)` compresses out-degree-1 forced spans (JSON keys, delimiters, unambiguous enum suffixes) and injects all tokens in **one batched KV prefill forward pass**, cutting `Qwen2.5-1.5B-Instruct` GPU wall-clock time by **`2.31×–2.66×`** while maintaining 100% `jsonschema` validity.
   - Supports `backend="xgrammar"` as an optional production grammar backend when `xgrammar` is installed.

---

## 6. Critical-Path DAG Scheduler & Multi-Worker Prefix-Affinity Router

- **Worker Scheduler (`scheduler.py`)**:
  $$\mathrm{Score}(r) = w_{\text{cp}} \cdot \frac{\mathrm{CP}_{\text{rem}}(r)}{\max(\mathrm{Slack}(r), 50)} + w_{\text{barrier}} \cdot \mathbb{I}[\text{fanout}>1] \cdot \frac{n_{\text{done}}}{n_{\text{total}}} + w_{\text{kv}} \cdot \frac{L_{\text{hbm\_hit}}}{L_{\text{total}}} + w_{\text{age}} \cdot \text{Wait}_s$$
- **Cluster Router (`prefix_router.py`)**:
  $$\hat{T}(r, w) = \hat{T}_{\text{queue}}(w) + T_{\text{prefill}}(L_{\text{miss}}, L) + T_{\text{dma}}(L_{\text{host}}) + P_{\text{overload}} \cdot \left(\frac{\max(0, \rho_w - \rho_{\text{hi}})}{1 - \rho_{\text{hi}}}\right)^2$$
  Maintains `85.6%` prefix hit rate across 4 real worker replicas while keeping load imbalance at `1.86×` (vs `87.0×` hotspot spike under prefix Consistent-Hash).
