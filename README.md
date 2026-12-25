# Kestrel — Tool-RTT-Aware Tiered KV Offload & PagedAttention Runtime for Multi-Turn Agents

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch + Triton](https://img.shields.io/badge/CUDA-SDPA%20%2B%20Split--KV%20Triton-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](src/kestrel/engine/paged_attention.py)
[![FastAPI OpenAI-Compat](https://img.shields.io/badge/API-OpenAI%20%2B%20True%20SSE%20%2B%20Prometheus-009688?style=flat-square)](src/kestrel/server/app.py)
[![Tests](https://img.shields.io/badge/Tests-38%2F38%20Passing-10B981?style=flat-square)](tests/)
[![Open In Colab](https://img.shields.io/badge/Open%20in%20Colab-T4%20%2F%20L4%20%2F%20A100%20GPU-F9AB00?style=flat-square&logo=googlecolab&logoColor=black)](https://colab.research.google.com/github/6Riemann9/kestrel-serve/blob/main/colab/kestrel_gpu_benchmark.ipynb)

**Kestrel** targets a core serving bottleneck in multi-turn LLM Agents: **tool-call I/O pauses (30 ms – 30 s)** that force inference servers to trade off HBM concurrency (`PIN_ALL` OOMs) against resume latency (`EVICT` triggers full prefill recomputation).

To keep the scope transparent and verifiable, the repository is cleanly divided into **two explicit layers** sharing a single-source-of-truth KV lease cost model (`evaluate_lease_costs`):

| Layer | CLI Mode | What Actually Runs |
|---|---|---|
| **1. Core GPU Runtime** *(Real PyTorch + Triton)* | `kestrel serve --backend hf` | Zero-copy HuggingFace `Qwen2.5` weights running **fused SDPA cold prefills** + **2-stage Split-KV FlashDecoding Triton PagedAttention** directly on a single physical `hbm_pool`, **physical HBM Radix prefix caching & CoW `fork_sequence`**, true **Continuous Batching (`decode_batch`)** with decode-headroom admission control, **token-by-token SSE streaming**, **3-stream non-blocking Pinned-Host D2H/H2D offload/prefetch** driven by `evaluate_lease_costs()`, and **GPU-side logit-masked Jump-Forward decoding** (plus optional `xgrammar`). |
| **2. Cluster & Scheduling Simulator** *(Discrete-Event)* | `kestrel serve --backend sim` | Explicitly labeled discrete-event simulator (`"execution_mode": "simulator"`) for multi-worker routing, KV lease policy ablations, Critical-Path DAG scheduling, and Best-of-N pruning studies without requiring a multi-GPU cluster. |

---

## Real GPU Benchmarks vs Native HuggingFace SDPA (`Qwen/Qwen2.5-1.5B-Instruct` on NVIDIA Tesla T4)

All measurements and traces below were executed on an **NVIDIA Tesla T4 (14.56 GB VRAM, PyTorch 2.14.1+cu130, CUDA 13.0, Triton 3.8.0)** via [`benchmarks/run_gpu_benchmark.py`](benchmarks/run_gpu_benchmark.py) and [`colab/kestrel_gpu_benchmark.ipynb`](colab/kestrel_gpu_benchmark.ipynb). Every baseline compares directly against **native HuggingFace `attn_implementation="sdpa"`** (never a slow self-handicapped baseline), and raw artifacts are checked in under [`results/gpu/`](results/gpu/).

### 1. Sustained Multi-Round 3-Stream CUDA Overlap (`torch.profiler`)

![Sustained CUDA 3-Stream Overlap Timeline on Tesla T4](docs/assets/cuda_dual_stream_timeline.png)

* **Verifiable Raw Trace**: Open [`results/gpu/kestrel_cuda_dual_stream_trace.json.gz`](results/gpu/kestrel_cuda_dual_stream_trace.json.gz) (`18,984` real GPU kernel & DMA events) directly in [ui.perfetto.dev](https://ui.perfetto.dev/).
* **Sustained Workload**: 4 consecutive interleaved rounds of `1024`-token prefill + `3× decode_batch(B=3)` on Compute Stream 7 running concurrently with `4×` Async D2H Offloads (Stream 13) and `4×` Async H2D Prefetches (Stream 17).
* **Measured Overlap**: Compute Active **`849.55 ms`** | Async DMA **`7.38 ms`** across **`80` DMA ops** | **True Compute ∥ DMA Overlap: `7.30 ms` (`99.0%`)**.

### 2. Kernel Parity, Resume TTFT vs Native HF SDPA, 12-Session Async Concurrency & GPU-Mask Jump-Forward

![Tesla T4 GPU Benchmarks vs Native HF SDPA](docs/assets/gpu_benchmark_summary.png)

#### Exp A — Kernel Parity vs Native HF SDPA, Physical Radix Prefix Cache & Bit-Exact Relocation

| Benchmark (`Qwen2.5-1.5B-Instruct`, FP16, `block_size = 16`, `448 KiB/block`) | Measured (Tesla T4) |
|---|---|
| **4096-tok Prefill**: Native HF SDPA vs Kestrel (`sdpa_full_prefill` + `store_kv_paged`) | `808.3 ms` (`5,067 tok/s`) vs **`725.2 ms` (`5,648 tok/s`)** *(10.3% faster than HF)* |
| **4096-tok Single-Step Decode**: Native HF SDPA vs Kestrel Split-KV Triton | `40.4 ms` vs `44.3 ms` *(near parity on SM 7.5 Turing)* |
| **Physical HBM Radix Prefix Hit** (`1024`-tok shared system prompt + `64`-tok query) | `184.7 ms` cold → **`56.7 ms`** warm (`64` blocks hit, **`3.26×` speedup**) |
| Max abs logit diff vs Native HF `Qwen2ForCausalLM` (FP16) | `0.03906` |
| Offload → Overwrite HBM Slot → Relocate to New Slot → Prefetch | **`0.0` (`bit_exact = True`)** |
| Coalesced Pinned PCIe DMA Bandwidth (`d2h_stream` / `h2d_stream`) | **`11.76 GB/s` D2H** · **`11.01 GB/s` H2D** |
| `HFTokenizerAdapter` (`151,665` vocab) startup | `563.7 ms` cold build · `315.7 ms` warm disk-cache load |

#### Exp B1 — Tool-Return Resume TTFT Directly Against Native HF SDPA Evict Baseline (`250 ms` Tool Pause)

| Context Length | Physical HBM Freed | **HF Native SDPA (Evict)** | Kestrel (Evict) | Reactive H2D Reload | **Kestrel Predictive Prefetch** | Speedup vs **HF SDPA** | Speedup vs Reactive |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `512 tok` | `14.0 MB` (32 blk) | `121.8 ms` | `112.0 ms` | `40.0 ms` | **`37.8 ms`** | **`3.22×`** | `1.06×` |
| `1024 tok` | `28.0 MB` (64 blk) | `218.4 ms` | `199.8 ms` | `44.9 ms` | **`38.4 ms`** | **`5.69×`** | `1.17×` |
| `2048 tok` | `56.0 MB` (128 blk) | `423.6 ms` | `388.3 ms` | `55.2 ms` | **`50.5 ms`** | **`8.39×`** | `1.09×` |
| `4096 tok` | `112.0 MB` (256 blk) | `897.4 ms` | `799.8 ms` | `75.8 ms` | **`59.4 ms`** | **`15.11×`** | **`1.28×`** |

#### Exp B2 — True Async Dynamic 12-Session Concurrency (`224 MB` / `512`-Block Constrained KV Budget)

12 concurrent `asyncio` agent coroutines (`1024`-tok shared system prompt + `960`-tok private context = `1984` tok/session) running 2 turns each with mixed fast (`~35 ms`) and stochastic **log-normal slow (`median 450 ms, σ = 0.45`)** tool waits through `LiveHFPagedRuntime`'s continuous-batching scheduler. The `224 MB` (`512`-block) KV pool intentionally constrains HBM capacity to model 7B/14B per-GPU KV headroom on a 16 GB card:

| Policy (`12` Async Sessions, `24` Tool Resumes) | Completed | Total Wall Time | P50 Resume TTFT | **P95 Resume TTFT** | Max `decode_batch` | Decode Batches | Runtime Lease Decisions |
|---|---:|---:|---:|---:|---:|---:|---|
| `PIN_ALL` | `4 / 12` *(OOM)* | — | — | — | — | — | Fails with `KestrelOOMError` at session #5 |
| `EVICT + Batching` | `12 / 12` | `16,237 ms` | `2,195.7 ms` | `3,578.3 ms` | `4` | `54` | `24` evict |
| `LRU_OFFLOAD (Reactive)` | `12 / 12` | `8,348 ms` | `711.7 ms` | `1,742.6 ms` | `4` | `67` | `24` offload_reactive (`3,024` blk reclaimed via `Event.query`) |
| **`Kestrel (Lease + Prefetch + Radix)`** | **`12 / 12` (0 OOM)** | **`7,945 ms`** | **`442.9 ms`** | **`1,401.1 ms`** (**`2.55×` vs Evict, `1.24×` vs LRU**) | **`10`** | **`34`** | **`13` `pin_hbm` (fast tools) · `11` `offload_and_prefetch` (slow tools)** · `881` net Radix block hits |

#### Exp D — De-Inflated GPU-Side Logit-Mask Jump-Forward (Matched Prompts, Zero Full-Vocab D2H Copy)

Both Standard FSM and Jump-Forward mask & argmax directly on GPU via cached device index tensors (`select_next_token_torch`, transferring only a single 4-byte token ID per step instead of 606 KB logits):

| JSON Schema (Matched Prompt) | Std Calls → JF Calls | Std ms/call | Std Wall → JF Wall | **Real GPU Speedup** | Schema Valid |
|---|---:|---:|---:|---:|---|
| `agent_tool_call` | `36 → 18` (`-50.0%`) | `40.78 ms` | `1,468.0 ms → 803.0 ms` | **`1.83×`** | `100%` |
| `verifier_decision` | `32 → 20` (`-37.5%`) | `41.06 ms` | `1,313.9 ms → 824.2 ms` | **`1.59×`** | `100%` |

> **Real Engineering Lessons Caught on Hardware**:
> 1. **Removing `.item()` sync bubbles & global stream waits (`0.0% → 99.0%` overlap)**: Calling `query_lens.max().item()` per transformer layer inserted 28 implicit CPU-GPU stalls per forward pass; passing `max_q_len` explicitly and recording per-sequence `last_compute_event` unlocked sustained 3-stream overlap.
> 2. **Preventing block-boundary OOM under live Continuous Batching**: Under tight HBM (`512` blocks), admitting 8 concurrent sessions up to 100% pool fill caused active decodes to OOM when crossing a 16-token block boundary. Adding strict **decode-headroom admission reservation** (`_reserved_decode_headroom_blocks`) plus **in-flight resume priority** (Banker's-algorithm deadlock avoidance) eliminated all concurrency OOMs across 12 async sessions.

---

## System Architecture

```mermaid
flowchart TB
    Client["OpenAI API / Agent Client"] --> GW["FastAPI Gateway\n(/v1/chat/completions · /v1/agent/run · /metrics)\nExplicit execution_mode tagging"]

    GW -- "--backend hf" --> Live["Layer 1: LiveHFPagedRuntime (Real GPU)"]
    GW -- "--backend sim" --> Router["Layer 2: PrefixAffinityRouter (Cluster Simulator)"]

    subgraph Live["Core GPU Runtime (Real PyTorch + Triton)"]
        direction LR
        Sched["Continuous Batching Loop\n(Decode Headroom · Resume Priority\nTrue Token-by-Token SSE · Event.query Poll)"] --> Qwen["KestrelPagedQwenEngine\n(SDPA Full Prefill + Split-KV Triton\nPhysical Radix Cache + CoW Fork)"]
        Qwen <--> DMA["CUDAPagedKVOffloader\n(Coalesced Run DMA · Per-Seq Events\nCompute || d2h || h2d)"]
        Sched <--> Lease["evaluate_lease_costs()\n(Shared 3-Way Cost Model)"]
        Qwen <--> FSM["ConstrainedDecoder\n(GPU Index Mask · Jump-Forward\nOptional xgrammar)"]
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

> **Methodology & Zero-Cheat Guarantees**: All simulator benchmarks ([`results/ablation_results.json`](results/ablation_results.json)) charge real batched prefill compute for Jump-Forward spans (`hardware.prefill_ms`), explicit Step Verifier forward-pass latency for Best-of-N pruning (`verifier_overhead_ms`), preserve exact `exposed_reload_ms`, and run 4 real `KestrelWorkerEngine` instances in Exp 3.

### 1. Saturated 2K–4K Multi-Tenant Policy Sweep (`colab-t4-qwen7b`, `HBM = 640 blocks`)

![Kestrel 5-Policy Ablation Overview](docs/assets/ablation_overview.png)

| Policy (`23` Mixed Multi-Turn Jobs, `HBM = 640`) | P95 Agent JCT (ms) | Speedup vs EVICT | P95 TTFT (ms) | KV Reuse | Recomputed Blocks | Verifier Overhead (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `EVICT + FCFS` | `77,943.5` | `1.00×` | `28,562.7` | `48.6%` | `11,730` | `0.0` |
| `PIN_ALL + FCFS` | `88,217.9` | `0.88×` *(HBM starvation)* | `34,658.6` | `50.5%` | `11,284` | `0.0` |
| `LRU_OFFLOAD + FCFS` | `52,745.6` | `1.48×` | `18,892.8` | `77.7%` | `5,092` | `0.0` |
| `KESTREL (Lease Only)` | `51,939.0` | `1.50×` | `17,591.2` | `77.7%` | `5,092` | `0.0` |
| **`KESTREL (Full)`** | **`39,791.9`** | **`1.96×`** *(2.22× vs Pin)* | **`12,163.0`** | **`76.5%`** | **`4,492` (-61.7%)** | **`1,455.7`** |

### 2. Pure Large-KV Tiering Regime (`Exp 1B`: `a100-80g-qwen32b`, Jump-Forward & Pruning Disabled)

To honestly separate **when KV Lease + Predictive Prefetch beats passive `LRU_OFFLOAD`** from saturated queueing regimes (where 15–20s queue wait dominates 10ms DMA), Exp 1B isolates pure KV tiering on 32B-scale KV (`256 KiB/tok` → `~1 GB` per 4K turn, `~42 ms` PCIe Gen4 DMA) under moderate staggered arrivals (`12` agents, mixed `45 ms` fast / `850–1800 ms` slow tools):

| Policy (Pure KV Tiering, NO JF / NO Pruning) | P95 Agent JCT (ms) | Mean Exposed Reload (ms) | Per-Turn Exposed Reload (ms) | Lease Decisions (`pin` / `offload`) |
|---|---:|---:|---:|---|
| `EVICT + FCFS` | `20,785.6` | `0.0` *(full recompute)* | `0.0` | `0` / `0` (`36` evict) |
| `PIN_ALL + FCFS` | `26,592.3` | `0.0` *(HBM starvation)* | `0.0` | `36` / `0` |
| `LRU_OFFLOAD + FCFS` | `14,493.8` | `32.88` | `58.72` | `0` / `36` reactive |
| `KESTREL (Lease Only)` | `14,602.6` | `19.73` | `27.54` | `17` pin (fast) / `19` reactive |
| **`KESTREL (Lease + Prefetch)`** | **`14,245.0`** | **`18.67` (`-43.2%`)** | **`27.54` (`-53.1%`)** | **`16` pin (fast) / `20` prefetch (slow)** |

### 3. Incremental Attribution & 4-Real-Worker Prefix-Affinity Routing

![Incremental Component Attribution](docs/assets/component_attribution.png)

![4-Worker Prefix-Affinity Router Comparison](docs/assets/router_comparison.png)

| 4-Worker Routing Strategy (`120` Skewed Turns) | Mean Latency (ms) | P95 Latency (ms) | Prefix Hit Rate | Load Imbalance (`max/min`) | Affinity Breaks |
|---|---:|---:|---:|---:|---:|
| `Round-Robin` | `911.6` | `1,494.7` | `67.7%` | `1.00×` | `86` |
| `Least-Loaded` | `940.2` | `1,590.9` | `68.4%` | `1.14×` | `81` |
| `Consistent-Hash (Prefix)` | `1,004.7` | `2,245.4` *(hotspot spike)* | `89.0%` | `87.0×` | `0` |
| **`Kestrel Prefix-Affinity`** | **`713.2`** | **`1,435.5`** *(1.56× vs CH)* | **`85.6%`** | **`1.86×`** | **`7`** |

---

## Quick Start

### 1. Install

```bash
git clone https://github.com/6Riemann9/kestrel-serve.git
cd kestrel-serve
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -e ".[dev]"
uv pip install --python .venv/bin/python torch
```

### 2. Run Real GPU Serving (`--backend hf`)

Serves real `Qwen2.5` weights through `LiveHFPagedRuntime` (true Continuous Batching `decode_batch`, physical Radix prefix cache, CoW multi-branch `parallel_dag` / `bon_pruned`, true token-by-token SSE, and non-blocking async KV offload):

```bash
kestrel serve --backend hf \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --device cuda --dtype float16 \
  --hbm-blocks 512 --host-blocks 2048 \
  --port 8080
```

Structured OpenAI-compatible request (GPU-side logit mask + Jump-Forward):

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

### 3. Run Simulator Dashboard, GPU Benchmark Suite & Tests

```bash
# Multi-worker simulator + Mission-Control Telemetry Dashboard (no GPU required)
kestrel serve --backend sim --workers 3 --port 8080

# Reproduce real GPU benchmarks vs HF Native SDPA + sustained 3-stream trace (NVIDIA GPU)
python -m benchmarks.run_gpu_benchmark --model Qwen/Qwen2.5-1.5B-Instruct --out-dir results/gpu

# Reproduce all 5 simulator & CPU microbenchmarks + regenerate charts
python -m benchmarks.run_ablation --output results/ablation_results.json
python -m benchmarks.plot_results --input results/ablation_results.json --out-dir docs/assets

# Run full 38-test invariant, Triton/PagedAttention, Continuous Batching & API suite
pytest tests/ -v
```

---

## Repository Structure

```text
kestrel-serve/
├── src/kestrel/
│   ├── engine/
│   │   ├── paged_attention.py       # SDPA full prefill + 2-stage Split-KV FlashDecoding Triton kernels
│   │   ├── paged_qwen.py            # KestrelPagedQwenEngine (zero-copy Qwen2.5 + physical Radix cache + CoW fork)
│   │   ├── live_runtime.py          # Continuous-batching LiveHFPagedRuntime (decode_batch, true SSE, KV lease)
│   │   ├── hf_backend.py            # Generic HF PinnedHostKVPool + CPU TinyCausalLM test backend
│   │   ├── continuous_batch.py      # Discrete-event simulator worker (honest prefill/verifier costing)
│   │   ├── scheduler.py             # CriticalPathDAGScheduler (CP slack + join-barrier straggler + KV locality)
│   │   └── hardware_profile.py      # Calibrated GPU roofline profiles + JSON loader
│   ├── kv/
│   │   ├── cuda_offload.py          # Coalesced multi-block async DMA (d2h_stream / h2d_stream + pinned pool)
│   │   ├── radix_pool.py            # O(1) bucketed LRU PagedRadixKVPool + CoW fork + incremental prefix deltas
│   │   ├── lease_manager.py         # Shared evaluate_lease_costs() (Little's Law calibrated PIN / OFFLOAD / EVICT)
│   │   ├── tool_latency.py          # Online per-tool RTT quantile + EWMA estimator with cold-start shrinkage
│   │   └── block.py                 # 7-state BlockTier FSM + chained blake2b prefix hashing
│   ├── decoding/
│   │   ├── tokenizer.py             # Disk-cached fast HFTokenizerAdapter (152K vocab) + local tokenizer
│   │   ├── json_schema_fsm.py       # JSON Schema -> CharDFA with singular-chain compression
│   │   └── constrained_decoder.py   # GPU index-select logit mask, O(1) cache, Jump-Forward + optional xgrammar
│   ├── router/prefix_router.py      # O(|delta|) incremental multi-worker PrefixAffinityRouter
│   ├── agent/                       # Sandboxed tools (AST math, read-only SQLite, doc search), verifier & DAG runtime
│   ├── server/                      # FastAPI gateway (`--backend hf | sim`), true SSE, Prometheus & static UI
│   └── telemetry/                   # Perfetto/Chrome Trace exporter & Prometheus 0.0.4 metrics
├── benchmarks/                      # `run_gpu_benchmark.py`, `run_ablation.py`, `plot_results.py`
├── colab/                           # 1-click Google Colab T4/L4/A100 benchmark notebook
├── results/gpu/                     # Verified Tesla T4 JSON results, calibrated profile & 18,984-event Perfetto trace
├── docs/                            # ARCHITECTURE.md and verified GPU & simulator charts
└── tests/                           # 38 invariant, PagedAttention, Radix/CoW, Continuous Batching & API tests
```

---

## License

Apache-2.0 — see [`LICENSE`](LICENSE).
