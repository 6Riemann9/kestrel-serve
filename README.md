# Kestrel — Tool-RTT-Aware Tiered KV Offload & PagedAttention Runtime for Multi-Turn Agents

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch + Triton](https://img.shields.io/badge/CUDA-Triton%20PagedAttention-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](src/kestrel/engine/paged_attention.py)
[![FastAPI OpenAI-Compat](https://img.shields.io/badge/API-OpenAI%20%2B%20SSE%20%2B%20Prometheus-009688?style=flat-square)](src/kestrel/server/app.py)
[![Tests](https://img.shields.io/badge/Tests-33%2F33%20Passing-10B981?style=flat-square)](tests/)
[![Open In Colab](https://img.shields.io/badge/Open%20in%20Colab-T4%20%2F%20L4%20%2F%20A100%20GPU-F9AB00?style=flat-square&logo=googlecolab&logoColor=black)](https://colab.research.google.com/github/6Riemann9/kestrel-serve/blob/main/colab/kestrel_gpu_benchmark.ipynb)

**Kestrel** focuses on a concrete serving bottleneck in multi-turn LLM Agents: **tool-call I/O stalls (0.2s–30s)** that force standard engines to choose between pinning idle KV cache in HBM (causing concurrency OOM) or evicting it (causing expensive quadratic prefill recomputation on tool return).

To keep the engineering scope transparent and verifiable, the repository is strictly split into **two layers**:

| Layer | CLI Mode | What Actually Runs |
|---|---|---|
| **1. Core GPU Runtime** *(Real PyTorch + Triton)* | `kestrel serve --backend hf` | Real HuggingFace `Qwen2.5` weights bound zero-copy to custom **Triton PagedAttention** kernels operating directly on a pre-allocated physical `hbm_pool`, **3-stream async Pinned-Host D2H/H2D KV offload & predictive prefetch**, fast disk-cached 152K `HFTokenizerAdapter`, and real Jump-Forward constrained JSON decoding (plus optional `xgrammar` backend). |
| **2. Cluster & Scheduling Simulator** *(Discrete-Event)* | `kestrel serve --backend sim` | Explicitly labeled discrete-event simulator (`"execution_mode": "simulator"`) for multi-worker routing, KV lease policies, Critical-Path DAG scheduling, and Best-of-N pruning studies without requiring a multi-GPU cluster. |

---

## Real GPU Results (`Qwen/Qwen2.5-1.5B-Instruct` on NVIDIA Tesla T4)

All numbers and traces below were executed directly on an **NVIDIA Tesla T4 (14.56 GB VRAM, PyTorch 2.14.1+cu130, CUDA 13.0, Triton 3.8.0)** via [`benchmarks/run_gpu_benchmark.py`](benchmarks/run_gpu_benchmark.py) and [`colab/kestrel_gpu_benchmark.ipynb`](colab/kestrel_gpu_benchmark.ipynb). Raw JSON outputs and the real Kineto/Perfetto CUDA trace are checked in under [`results/gpu/`](results/gpu/).

### 1. Real `torch.profiler` 3-Stream Overlap (Compute ∥ Async D2H ∥ Async H2D)

![Real CUDA 3-Stream Overlap Timeline on Tesla T4](docs/assets/cuda_dual_stream_timeline.png)

* **Verifiable Raw Trace**: Open [`results/gpu/kestrel_cuda_dual_stream_trace.json.gz`](results/gpu/kestrel_cuda_dual_stream_trace.json.gz) (`5,833` real CUDA GPU events) directly in [ui.perfetto.dev](https://ui.perfetto.dev/).
* **Measured Concurrency**: Compute Stream 7 active **`338.97 ms`** | Async DMA Streams 13 (D2H) + 17 (H2D) active **`5.85 ms`** | **True wall-clock Compute ∥ DMA overlap: `5.80 ms` (`99.2%`)**, with full-duplex D2H (`73.36–78.71 ms`) and H2D (`73.89–79.22 ms`) running simultaneously beneath Qwen2.5 GEMM/MLP and Triton PagedAttention kernels.
* **Key Profiling Fix (`0.0% → 99.2%` overlap)**: The initial profiler capture showed `0.0%` overlap because (1) `paged_attention_prefill` called `query_lens.max().item()` inside every transformer layer (inserting 28 implicit CPU-GPU sync bubbles per forward pass), and (2) `offload_sequence_async` waited on the global compute stream rather than the target sequence's own `last_compute_event`. Eliminating both sync hazards immediately unlocked 99.2% 3-stream concurrency.

### 2. Anti-OOM Concurrency, Resume TTFT & Real GPU Jump-Forward

![Tesla T4 GPU Benchmark Summary](docs/assets/gpu_benchmark_summary.png)

#### Exp A — Triton PagedAttention Exactness & Coalesced PCIe DMA (`block_size = 16`, `448 KiB/block`)

| Metric | Measured Value (Tesla T4, FP16) |
|---|---|
| `KestrelPagedQwenEngine` Triton kernel active | `True` (zero-copy views `hbm_pool[:, layer, 0/1]`) |
| Max abs logit diff vs HuggingFace `Qwen2ForCausalLM` (FP16) | `0.03516` *(normal FP16 accumulation tolerance)* |
| Offload → Poison HBM Slot → Relocate to New HBM Slot → Prefetch | **`0.0` (`bit_exact = True`)** |
| Coalesced Pinned PCIe DMA Bandwidth (`d2h_stream` / `h2d_stream`) | **`10.82 GB/s` D2H** (`0.0395 ms/blk`) · **`10.26 GB/s` H2D** (`0.0416 ms/blk`) |
| `HFTokenizerAdapter` (`151,665` vocab) startup | **`403.4 ms` cold build** · **`217.8 ms` warm disk-cache load** |

#### Exp B1 — Tool-Return Resume TTFT Sweep (`Qwen2.5-1.5B-Instruct`, `250 ms` Tool Pause)

| Context Length | Physical HBM Freed | Evict + Full Recompute | Reactive H2D Reload | **Kestrel Predictive Prefetch** | Speedup vs Evict | Speedup vs Reactive |
|---:|---:|---:|---:|---:|---:|---:|
| `512 tok` | `14.0 MB` (32 blk) | `118.3 ms` | `38.2 ms` | **`38.7 ms`** | `3.06×` | `0.99×` |
| `1024 tok` | `28.0 MB` (64 blk) | `271.6 ms` | `39.3 ms` | **`36.2 ms`** | `7.50×` | `1.09×` |
| `2048 tok` | `56.0 MB` (128 blk) | `743.2 ms` | `55.7 ms` | **`48.6 ms`** | **`15.29×`** | `1.15×` |
| `4096 tok` | `112.0 MB` (256 blk) | `2,453.3 ms` | `84.8 ms` | **`74.5 ms`** | **`32.93×`** | `1.14×` |

#### Exp B2 — 12× Concurrent `2048`-Token Agents on a Tight `512`-Block (`224 MB`) HBM KV Pool

| Policy | Completed Sessions | OOM Status | Mean Resume TTFT | Speedup vs Evict |
|---|---:|---|---:|---:|
| `PIN_ALL` | `4 / 12` | **Fails with `KestrelOOMError` at session #5** | — | — |
| `EVICT + Recompute` | `12 / 12` | `0 OOM` | `760.57 ms` | `1.00×` |
| **`Kestrel Paged Offload + Prefetch`** | **`12 / 12`** | **`0 OOM`** *(all 512 HBM slots freed during pause)* | **`48.25 ms`** | **`15.76×`** |

#### Exp D — Real `Qwen2.5-1.5B-Instruct` Jump-Forward Constrained Decoding (GPU Wall-Clock, 100% JSON Schema Valid)

| JSON Schema | Standard Calls → JF Calls | Forward Reduction | Standard GPU Wall Time → JF Wall Time | Real Wall-Clock Speedup |
|---|---:|---:|---:|---:|
| `agent_tool_call` | `36 → 18` | `-50.0%` | `2,150.8 ms → 807.7 ms` | **`2.66×`** |
| `verifier_decision` | `36 → 16` | `-55.6%` | `1,614.2 ms → 698.5 ms` | **`2.31×`** |

---

## System Architecture

```mermaid
flowchart TB
    Client["OpenAI API / Agent Client"] --> GW["FastAPI Gateway\n(/v1/chat/completions · /v1/agent/run · /metrics)\nExplicit execution_mode tagging"]

    GW -- "--backend hf" --> Live["Layer 1: LiveHFPagedRuntime (Real GPU)"]
    GW -- "--backend sim" --> Router["Layer 2: PrefixAffinityRouter (Cluster Simulator)"]

    subgraph Live["Core GPU Runtime (Single-Node Real PyTorch + Triton)"]
        direction LR
        Qwen["KestrelPagedQwenEngine\n(Zero-Copy Qwen2.5 Weights)"] <--> Triton["Triton PagedAttention Kernels\n(Direct read/write on hbm_pool)"]
        Qwen <--> DMA["CUDAPagedKVOffloader\n(Coalesced Run DMA · Per-Seq Events\nStreams: Compute || d2h || h2d)"]
        Qwen <--> FSM["ConstrainedDecoder\n(Cached 152K Vocab Index · Jump-Forward\nOptional xgrammar backend)"]
    end

    subgraph Sim["Cluster & Scheduling Simulator (Discrete-Event)"]
        direction LR
        Router --> W["N × KestrelWorkerEngine\n(O(1) Bucketed LRU Radix Pool + KVLeaseManager\n+ CriticalPathDAGScheduler + Verifier Pruner)"]
        W -- "O(|delta|) prefix sync" --> Router
    end
```

Full invariants, cost equations, and complexity bounds are documented in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

---

## Discrete-Event Cluster Simulator Benchmarks (`--backend sim`)

> **Methodology & Zero-Cheat Guarantees**: The experiments below evaluate multi-tenant scheduling and 4-worker cluster routing in the discrete-event simulator (`colab-t4-qwen7b` roofline profile, 2K–4K token agent contexts, 0.5s–4s tool RTTs, [`results/ablation_results.json`](results/ablation_results.json)). Jump-Forward tokens explicitly pay batched prefill compute (`hardware.prefill_ms(saved_toks, total_ctx)`) using single-path DFA sampling; Best-of-N pruning pays explicit Step Verifier forward-pass latency (`verifier_overhead_ms`); exposed reload latency is tracked separately from mutable execution counters; and Exp 3 runs **4 real `KestrelWorkerEngine` instances** with fair prefix-hashed `Consistent-Hash (Prefix)`.

### 1. 5-Policy Matrix & HBM Capacity Pressure Sweep (`23` Mixed Multi-Turn Agent Jobs)

![Kestrel 5-Policy Ablation Overview](docs/assets/ablation_overview.png)

| Policy (`HBM = 640 blocks`) | P95 Agent JCT (ms) | Speedup vs EVICT | P95 TTFT (ms) | KV Reuse | Recomputed Blocks | Exposed Reload (ms) | Verifier Overhead (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `EVICT + FCFS` | `77,943.5` | `1.00×` | `28,562.7` | `48.6%` | `11,730` | `0.0` | `0.0` |
| `PIN_ALL + FCFS` | `88,217.9` | `0.88×` *(HBM starvation)* | `34,658.6` | `50.5%` | `11,284` | `0.0` | `0.0` |
| `LRU_OFFLOAD + FCFS` | `52,745.6` | `1.48×` | `18,892.8` | `77.7%` | `5,092` | `7.1` | `0.0` |
| `KESTREL (Lease Only)` | `53,316.5` | `1.46×` | `18,124.3` | `77.2%` | `5,192` | `6.3` | `0.0` |
| **`KESTREL (Full)`** | **`38,440.4`** | **`2.03×`** *(2.30× vs Pin)* | **`12,687.9`** | **`76.3%`** | **`4,526` (-61.4%)** | **`4.0`** | **`1,455.7`** |

Across the full HBM sweep (`512 → 640 → 768 → 1024` blocks), `KESTREL (Full)` reduces P95 Agent JCT by **`1.93×–2.03×`** vs `EVICT + FCFS` and **`2.06×–2.30×`** vs `PIN_ALL + FCFS`.

### 2. Incremental Component Attribution & Local CPU Engine Microbenchmark

![Incremental Component Attribution](docs/assets/component_attribution.png)

| Incremental Stage (`Mixed Workload, 640 HBM blocks`) | P95 Agent JCT (ms) | Cumulative Delta | P95 TTFT (ms) | KV Reuse |
|---|---:|---:|---:|---:|
| `0. Baseline (EVICT + FCFS)` | `77,943.5` | — | `28,562.7` | `48.6%` |
| `1. + Tiered KV Lease` | `53,445.3` | **`-31.4%`** | `17,203.1` | `77.7%` |
| `2. + Predictive Prefetch` *(under saturated FCFS)* | `54,632.8` | `-29.9%` | `18,076.4` | `77.4%` |
| `3. + Critical-Path DAG Sched` | `53,771.9` | `-31.0%` | `16,391.1` | `77.6%` |
| `4. + Jump-Forward FSM` *(prefill cost charged)* | `45,691.7` | **`-41.4%`** | `14,049.0` | `77.0%` |
| **`5. + Verifier Branch Prune (Full)`** *(verifier cost charged)* | **`38,440.4`** | **`-50.7%`** | **`12,687.9`** | **`76.3%`** |

*Note on Stage 2*: Under saturated FCFS queueing alone, prefetching ahead of a deep queue briefly increases HBM occupancy before the turn is admitted (`+1.5%` JCT), whereas pairing prefetch with Critical-Path DAG scheduling cuts P95 TTFT from `18.1s` to `16.4s` and exposed reload latency from `6.5 ms` to `4.0 ms` in the full configuration.

### 3. 4 Real `KestrelWorkerEngine` Replicas Routing Benchmark (`120` Skewed Turns)

![4-Worker Prefix-Affinity Router Comparison](docs/assets/router_comparison.png)

| Routing Strategy | Mean Turn Latency (ms) | P95 Turn Latency (ms) | Prefix Hit Rate | Load Imbalance (`max/min`) | Affinity Breaks |
|---|---:|---:|---:|---:|---:|
| `Round-Robin` | `911.6` | `1,494.7` | `67.7%` | `1.00×` | `86` |
| `Least-Loaded` | `940.2` | `1,590.9` | `68.4%` | `1.14×` | `81` |
| `Consistent-Hash (Prefix)` | `1,004.7` | `2,245.4` *(hotspot queue)* | `89.0%` | `87.0×` | `0` |
| **`Kestrel Prefix-Affinity`** | **`713.2`** | **`1,435.5`** *(1.56× vs CH)* | **`85.6%`** | **`1.86×`** | **`7`** |

---

## Quick Start

### 1. Install

```bash
git clone https://github.com/6Riemann9/kestrel-serve.git
cd kestrel-serve
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -e ".[dev]"
# Install PyTorch (CUDA for real GPU runtime, or CPU wheel for local dev/simulator)
uv pip install --python .venv/bin/python torch
```

### 2. Run Real GPU Serving (`--backend hf`)

Serves real `Qwen2.5` weights through `KestrelPagedQwenEngine` + Triton PagedAttention + async KV offload during real sandboxed tool execution (`python_math`, `sql_query`, `doc_search`):

```bash
kestrel serve --backend hf \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --device cuda --dtype float16 \
  --hbm-blocks 512 --host-blocks 2048 \
  --port 8080
```

Structured OpenAI-compatible request (uses real model logits + Jump-Forward constrained decoding):

```bash
curl -s http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen2.5-1.5B-Instruct",
    "messages": [{"role": "user", "content": "Query 5 GPU specs using sql_query"}],
    "json_schema": {
      "type": "object",
      "properties": {
        "tool": {"type": "string", "enum": ["sql_query", "doc_search", "python_math"]},
        "limit": {"type": "integer"}
      },
      "required": ["tool", "limit"]
    }
  }' | jq .
```

### 3. Run Simulator Dashboard, GPU Benchmark Suite & Test Suite

```bash
# Multi-worker simulator + Mission-Control Telemetry Dashboard (no GPU required)
kestrel serve --backend sim --workers 3 --port 8080

# Reproduce real GPU benchmarks + torch.profiler 3-stream trace (requires NVIDIA GPU)
python -m benchmarks.run_gpu_benchmark --model Qwen/Qwen2.5-1.5B-Instruct --out-dir results/gpu

# Reproduce all 4 simulator & CPU microbenchmarks + regenerate charts
python -m benchmarks.run_ablation --output results/ablation_results.json
python -m benchmarks.plot_results --input results/ablation_results.json --out-dir docs/assets

# Run full invariant, Triton/PagedAttention, API & simulator test suite
pytest tests/ -v
```

---

## Repository Structure

```text
kestrel-serve/
├── src/kestrel/
│   ├── engine/
│   │   ├── paged_attention.py       # Triton CUDA kernels (_store_kv_paged, decode, prefill) + PyTorch fallback
│   │   ├── paged_qwen.py            # KestrelPagedQwenEngine (zero-copy Qwen2.5 + physical hbm_pool/host_pool)
│   │   ├── live_runtime.py          # LiveHFPagedRuntime powering `kestrel serve --backend hf`
│   │   ├── hf_backend.py            # Generic HF PinnedHostKVPool + KestrelOffloadableCache (zero duplicate HBM)
│   │   ├── continuous_batch.py      # Discrete-event simulator worker (honest prefill/verifier costing)
│   │   ├── scheduler.py             # CriticalPathDAGScheduler (CP slack + join-barrier straggler + KV locality)
│   │   └── hardware_profile.py      # Calibrated GPU roofline profiles + JSON loader
│   ├── kv/
│   │   ├── cuda_offload.py          # Coalesced multi-block async DMA (d2h_stream / h2d_stream + pinned pool)
│   │   ├── radix_pool.py            # O(1) bucketed LRU PagedRadixKVPool + CoW fork + incremental prefix deltas
│   │   ├── lease_manager.py         # Tool-RTT quantile estimator + 3-way cost model (PIN / OFFLOAD / EVICT)
│   │   ├── tool_latency.py          # Online per-tool RTT quantile + EWMA estimator with cold-start shrinkage
│   │   └── block.py                 # 7-state BlockTier FSM + chained blake2b prefix hashing
│   ├── decoding/
│   │   ├── tokenizer.py             # Disk-cached fast HFTokenizerAdapter (152K vocab in ~218ms) + local tokenizer
│   │   ├── json_schema_fsm.py       # JSON Schema -> CharDFA with singular-chain compression
│   │   └── constrained_decoder.py   # First-char index, O(1) mask cache, Jump-Forward + optional xgrammar backend
│   ├── router/prefix_router.py      # O(|delta|) incremental multi-worker PrefixAffinityRouter
│   ├── agent/                       # Sandboxed tools (AST math, read-only SQLite, doc search), verifier & DAG runtime
│   ├── server/                      # FastAPI gateway (`--backend hf | sim`), SSE streaming, Prometheus & static UI
│   └── telemetry/                   # Perfetto/Chrome Trace exporter & Prometheus 0.0.4 metrics
├── benchmarks/                      # `run_gpu_benchmark.py`, `run_ablation.py`, `plot_results.py`
├── colab/                           # 1-click Google Colab T4/L4/A100 benchmark notebook
├── results/gpu/                     # Verified Tesla T4 JSON results, calibrated profile & Perfetto .json.gz trace
├── docs/                            # ARCHITECTURE.md and verified GPU & simulator charts
└── tests/                           # 33 invariant, bit-exact PagedAttention, API, fuzzing & security tests
```

---

## License

Apache-2.0 — see [`LICENSE`](LICENSE).
