# Kestrel Architecture Deep Dive

> **Kestrel** splits cleanly into two layers sharing one single-source-of-truth KV lease cost formulation (`evaluate_lease_costs`) and incremental `O(|delta|)` `PrefixAffinityRouter`: (1) a **Core GPU Runtime** executing real HuggingFace `Qwen2.5` weights directly on a physical Paged KV HBM pool with fused SDPA full prefill, 2-stage Split-KV Triton FlashDecoding, bucketed static `torch.cuda.CUDAGraph` decode, physical Radix prefix caching, CoW fork, continuous batching (`decode_batch`), multi-replica `LiveHFClusterRuntime`, and 3-stream async Pinned-Host DMA (`--backend hf --cuda-graphs`), and (2) a **Discrete-Event Cluster & Scheduling Simulator** (`--backend sim`).

---

## 1. Two-Layer System Topology

```mermaid
flowchart TB
    Client["OpenAI API / Agent Client"] --> GW["FastAPI Gateway & True SSE Streamer\n(execution_mode: hf_paged_runtime | simulator)"]

    GW -- "--backend hf" --> Live["Layer 1: LiveHFPagedRuntime (Real GPU)"]
    GW -- "--backend sim" --> Router["Layer 2: PrefixAffinityRouter\n(Incremental O(|delta|) Prefix Directory)"]

    subgraph Live["Core GPU Runtime"]
        BatchLoop["Continuous Batching Loop\n(Decode-Headroom Admission · Resume Priority\nNon-Blocking Event.query Poll · decode_batch)"]
        Qwen["KestrelPagedQwenEngine\n(Zero-Copy Qwen2ForCausalLM · Physical Radix Cache · CoW Fork)"]
        Attn["Hybrid Attention Engine\n(Fused SDPA Cold Prefill + 2-Stage Split-KV Triton PagedAttn)"]
        DMA["CUDAPagedKVOffloader\n(6D Block-First Pool · Coalesced Run DMA\nPer-Seq last_compute_event · d2h/h2d Streams)"]
        FSM["ConstrainedDecoder\n(GPU Index-Select Mask · Jump-Forward · Optional xgrammar)"]
        LeaseShared["evaluate_lease_costs()\n(Shared 3-Way Cost Model)"]
        BatchLoop --> Qwen
        BatchLoop <--> LeaseShared
        Qwen <--> Attn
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
        Lease["KVLeaseManager -> evaluate_lease_costs()"]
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

## 2. Core GPU Runtime (`paged_attention.py`, `paged_qwen.py`, `live_runtime.py`)

### 2.1 Hybrid Attention: Fused SDPA Full Prefill + 2-Stage Split-KV Triton + Bucketed CUDA Graphs

Running a naive single-stage `16×16` tiled Triton kernel for cold 4K full prefill leaves significant Tensor Core throughput on the table (`~1,704 tok/s` vs `~5,063 tok/s` native SDPA on Tesla T4), and launching ~280 eager Python/CUDA kernels per decode step across 28 Qwen2.5 layers stalls the GPU behind CPU dispatch (`~35.5 ms/step` eager vs `~10 ms` 320 GB/s HBM roofline). Kestrel mirrors modern serving engines (vLLM / FlashInfer) by routing each regime to the optimal execution path while keeping KV exclusively in the single physical `hbm_pool`:

1. **Cold Full Prefill (`past_len == 0`)**: Writes K/V into `hbm_pool` via `_store_kv_paged_kernel`, then immediately invokes fused `F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)` on the contiguous `(q, k, v)` tensors — reaching **`5,708 tok/s`** on Tesla T4 (`11.3%` faster than HF's `5,063 tok/s` due to zero DynamicCache concatenation overhead).
2. **Bucketed Static `torch.cuda.CUDAGraph` Paged Decode (`q_len == 1`)**: Precomputes a static device RoPE `(cos, sin)` cache and captures static-shape Split-KV decode buckets (`batch_sizes = [1, 2, 4, 8, 12, 16]`, shared `graph_pool_handle()`, padding rows use `slot_mapping = -1` for zero KV side effects) backed by a **4-slot pinned host staging ring** (`_GraphHostStage` + per-slot `cuda.Event`) to prevent back-to-back async H2D overwrite races, plus automatic graph invalidation if `_ensure_rope_cache` ever reallocates. On Tesla T4, this drops 4K FP16 decode from `35.51 ms` (Eager) / `34.93 ms` (HF Native SDPA) to **`20.47 ms`** (`156.5 GB/s`, **`1.71×` faster than HF Native**, **`0.0` max abs diff vs Eager**) and accelerates `B=8` batched decode from `48.05 ms` to **`21.32 ms`** (`375.2 tok/s`, **`2.25×`**).
3. **Incremental Resume / Jump-Forward (`past_len > 0`)**: Dispatches 2-stage **Split-KV FlashDecoding Triton kernels** (`_paged_attention_prefill_splitk_stage1` + `_paged_attention_decode_splitk_stage2`) partitioning long KV caches across `8–16` parallel CTA splits per head with exact log-sum-exp reduction.

### 2.2 Physical HBM Radix Prefix Cache, CoW Fork, Live D2H Cancel & Multi-Replica `LiveHFClusterRuntime`

`KestrelPagedQwenEngine` maintains a live physical prefix table (`_prefix_entries` keyed by chained 64-bit `blake2b` `compute_next_block_hash`) backed by an O(1) `_prefix_lru: OrderedDict[int, int]` for unreferenced (`ref_count == 0`) blocks, plus dirty add/remove sets drained in `O(|delta|)` via `drain_prefix_deltas()`:
- **Zero-Recompute Prefix Hits**: Matching leading sealed full blocks increments `ref_count`, removes them from `_prefix_lru` before allocating miss blocks (preventing self-eviction), and prefills only the suffix (`191.6 ms → 61.5 ms` on Tesla T4 for a `1024`-tok shared system prompt, `3.12×`).
- **Multi-Replica `LiveHFClusterRuntime`**: Connects `PrefixAffinityRouter` directly to multiple real `LiveHFPagedRuntime` workers by syncing each engine's `drain_prefix_deltas()` into `router.apply_worker_delta()` before routing, sending shared system prefixes to the warm HBM Radix replica without full-table snapshots.
- **Zero-Copy CoW `fork_sequence()`**: Parallel DAG and Best-of-N branches share all sealed full prefix blocks via `ref_count += 1` while allocating private copies only for an unsealed partial tail block (at most 1 block).
- **Shared-Prefix Protection on Tool Offload**: `offload_sequence_async(seq_id, keep_shared_prefix=True)` keeps leading blocks with `ref_count > 1` pinned in HBM and transfers only private suffix blocks via coalesced contiguous-run DMA (`12.20 GB/s` D2H, `11.46 GB/s` H2D on Tesla T4).
- **Verified Early-Return Cancel Fast-Path**: If a tool finishes while D2H is still in flight on `d2h_stream`, `cancel_offload_and_resume()` retains intact HBM blocks (`0 ms` H2D stall) and defers host slot recycling via `_orphaned_d2h` until `cuda_event.query()` confirms DMA completion — verified on Tesla T4 (`4096` tok / `112 MB` in-flight D2H: `d2h_was_in_flight=True`, `bit_diff=0.0`, `0` leaked host slots after poll).

### 2.3 Continuous Batching, Decode-Headroom Admission & Non-Blocking Reclamation

`LiveHFPagedRuntime` schedules all concurrent `/v1/chat/completions` (sync & true token-by-token SSE) and `/v1/agent/run` (`react`, `parallel_dag`, `bon_pruned`) requests in one asynchronous step loop:
1. **Non-Blocking Offload Reclamation**: Every tick calls `engine.poll_background_transfers()` (`cuda_event.query()`) to return completed D2H HBM slots with zero CPU/GPU stall.
2. **Decode-Headroom Admission Reservation & Resume Priority**: Before admitting a waiting prefill/resume, the scheduler computes `_estimate_needed_hbm_blocks(req)` + `_reserved_decode_headroom_blocks()` (the exact upper bound required by all active decodes to finish without OOMing across 16-token block boundaries). In-flight `continue_existing` resumes are prioritized ahead of cold prefills to prevent Banker's-algorithm deadlocks under tight KV budgets.
3. **True Batched Decode (`decode_batch`) & Live SSE**: Active sequences execute together in a single `engine.decode_batch(batch_sids, batch_tids)` call (reaching `max_decode_batch_size = 10` in the 12-session T4 benchmark), pushing each decoded piece immediately to per-request `asyncio.Queue` streams.

### 2.4 Sustained 3-Stream CUDA Overlap (`Compute || D2H || H2D`)

- Eliminating per-layer `query_lens.max().item()` CPU-GPU sync bubbles and recording per-sequence `last_compute_event` allows `d2h_stream` to wait only on the offloaded sequence's producer kernels while `h2d_stream` prefetches full-duplex in parallel beneath unrelated Compute Stream kernels (`99.32%` sustained overlap across 4 rounds / 92 DMA ops / 18,880 GPU events on Tesla T4 with CUDA Graph `decode_batch(B=3)` active).

---

## 3. Single-Source-of-Truth Tool-RTT KV Lease Formulation (`lease_manager.py`)

Both the GPU runtime (`LiveHFPagedRuntime`) and the cluster simulator (`KVLeaseManager`) call the exact same `evaluate_lease_costs()` function for a sequence holding $B$ private blocks (HBM pool share $s_{\text{hbm}} = B / C_{\text{hbm}}$, tokens $L = B \cdot P$) pausing for tool $\tau$ under HBM pressure $\rho \in [0, 1]$:

$$J_{\text{pin}} = \lambda_{\text{hbm}}(\rho) \cdot s_{\text{hbm}} \cdot \frac{\mathbb{E}[T_\tau]}{1000}$$

$$J_{\text{offload}} = c_{\text{ctrl}} + w_{\text{lat}} \cdot \mathbb{E}\big[\max(0, T_{\text{dma}}(L) - \max(0, T_\tau - t_{\text{trigger}}))\big] + w_{\text{pcie}} \cdot 2 T_{\text{dma}}(L) + \lambda_{\text{host}} \cdot s_{\text{host}} \cdot \frac{\mathbb{E}[T_\tau]}{1000}$$

$$J_{\text{evict}} = (w_{\text{lat}} + w_{\text{compute}}) \cdot T_{\text{prefill}}(L, L_{\text{ctx}})$$

- **Little's Law Calibration**: $\lambda_{\text{hbm}}(\rho)$ scales in `ms` per HBM-pool-share-second (`base = 110`, convex pressure gain `+420` above `hbm_high_watermark = 0.72`), reflecting the real serving capacity forfeited when locking HBM across long tool pauses, while $c_{\text{ctrl}} = 3.0\text{ ms}$ accounts for round-trip stream/event/slot-rebind overhead so fast tools (`~20–50 ms`) cleanly choose `PIN_HBM` and long tools (`> 300 ms`) choose `OFFLOAD_AND_PREFETCH`.
- **Operating Regimes**: Under severe queueing saturation (15–20s queue wait), DMA savings are smaller than queueing jitter and gains come primarily from HBM freeing + DAG scheduling + Jump-Forward + Branch Pruning; under moderate load with large KV caches (32B-scale `~1 GB` KV, `~42 ms` DMA) or tight HBM concurrency, `Lease + Predictive Prefetch` directly cuts exposed reload stalls by `43–53%` and P95 resume latency by `24%` over passive `LRU_OFFLOAD`.

---

## 4. GPU-Side Constrained Decoding & Jump-Forward (`decoding/`)

1. **Fast Disk-Cached `HFTokenizerAdapter` (`tokenizer.py`)**: Bulk-decodes Byte-Level BPE / SentencePiece vocabularies once from `get_vocab()` and atomically persists the first-character index to `~/.cache/kestrel/tokenizer_index/`.
2. **GPU Index-Select Logit Masking (`constrained_decoder.py`)**: `select_next_token_torch(logits_1d, state)` caches per-state `LongTensor` allowed token indices on GPU, gathers only valid logits via `index_select`, computes `argmax` on device, and transfers a **single 4-byte integer** to CPU (zero 152K-vocab D2H copies).
3. **Singular-Chain Jump-Forward**: `CharDFA.get_singular_chain(state)` injects forced multi-token spans via batched `append_and_prefill`, yielding genuine de-inflated GPU wall-clock speedups of **`1.25×–1.46×`** on `Qwen2.5-1.5B-Instruct` even against `19.1 ms/step` CUDA Graph decode (`690 ms → 473 ms`, `100%` JSON Schema validity). Optional `backend="xgrammar"` is supported when `xgrammar` is installed.

---

## 5. Simulator Radix Pool, DAG Scheduler & Multi-Worker Router

- **O(1) Bucketed LRU Radix Pool (`radix_pool.py`)**: Four `OrderedDict` LRU buckets (leaf/internal HBM, shadow/host-only Host) + O(1) `_hbm_pinned_ids` + `drain_prefix_deltas()`.
- **O(|delta|) Prefix-Affinity Router (`prefix_router.py`)**: Consumes incremental block add/remove deltas from workers and balances prefix locality against convex overload spill (`85.6%` hit rate at `1.86×` imbalance vs `87.0×` hotspot spike for prefix Consistent-Hash).
- **Critical-Path DAG Scheduler (`scheduler.py`)**: Prioritizes join-barrier stragglers and high-KV-locality resumes with linear wait-age anti-starvation.
