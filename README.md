# Kestrel — Tool-RTT-Aware Agentic Inference Engine & Tiered KV-Lease Runtime

> *"Hover across tool pauses, strike back with zero recompute."*

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.4+](https://img.shields.io/badge/PyTorch-CUDA%20Dual--Stream-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![FastAPI OpenAI-Compat](https://img.shields.io/badge/API-OpenAI%20%2B%20SSE%20%2B%20Prometheus-009688?style=flat-square)](src/kestrel/server/app.py)
[![Tests](https://img.shields.io/badge/Tests-22%2F22%20Passing-10B981?style=flat-square)](tests/)
[![Open In Colab](https://img.shields.io/badge/Open%20in%20Colab-T4%20%2F%20L4%20%2F%20A100%20GPU-F9AB00?style=flat-square&logo=googlecolab&logoColor=black)](https://colab.research.google.com/github/6Riemann9/kestrel-serve/blob/main/colab/kestrel_gpu_benchmark.ipynb)

**Kestrel** is an end-to-end **Agent × AI Infra** serving runtime that co-designs LLM inference systems (Paged Radix KV caching, two-tier HBM↔Pinned-Host async DMA, continuous batching, constrained structured decoding, and multi-worker prefix routing) with multi-turn, multi-branch **Agentic execution semantics** (tool-call I/O stalls, fan-out/fan-in DAG barriers, and Best-of-N verifier pruning).

![Kestrel Live Mission-Control Dashboard](docs/assets/dashboard_preview.png)

---

## Why Traditional LLM Serving Breaks on Agentic Workloads

Single-turn chat engines (standard vLLM / TGI / naive FCFS) treat every LLM request as stateless and independent. Multi-step **Coding Agents**, **Parallel Deep-Research DAGs**, and **Best-of-N Verifier Search** break those assumptions along four coupled bottlenecks:

| Agentic Bottleneck | Failure Mode in Naive Serving | Kestrel Solution |
|---|---|---|
| **1. Tool-Call I/O Stalls (20ms–30s)** | `PIN_ALL` exhausts HBM & starves batch admission; `EVICT` triggers catastrophic full-context Prefill recompute on tool return. | **Tool-RTT-Aware Tiered KV Leasing** (`KVLeaseManager`) + **Inclusive Host Shadow Cache** + **Predictive H2D Prefetch** overlapped with tool execution (`CUDA Dual-Stream`). |
| **2. Parallel DAG Join Barriers** | FCFS delays straggler branches while siblings sit blocked at a join barrier holding shared KV cache. | **Critical-Path & Join-Barrier DAG Scheduler** (`CriticalPathDAGScheduler`) scoring critical-path slack, barrier completion ratio, HBM prefix locality, and starvation age. |
| **3. Structured JSON Tool-Call Overhead** | Standard constrained decoding still runs 1 serial forward pass per deterministic JSON syntax token (`{"tool": "`, `", "arguments": {`). | **Compressed CharDFA + Jump-Forward Decoder** (`ConstrainedDecoder`) compiling JSON Schemas with first-char vocab indexing, O(1) mask cache, and singular-chain multi-token prefill injection. |
| **4. Multi-Replica Skew & Wasted BoN Branches** | Round-Robin destroys prefix cache; Consistent Hashing creates hotspot tail spikes; losing Best-of-N branches burn GPU KV & decode steps. | **Prefix-Affinity & Load-Aware Router** (`PrefixAffinityRouter`) + **Verifier-Guided Mid-Flight Branch Pruning** (`SpeculativeBranchPruner`) with instant private-leaf KV reclamation. |

---

## System Architecture

```mermaid
flowchart LR
    Client["OpenAI API / Agent Client"] --> GW["FastAPI Gateway\n(/v1/chat/completions · /v1/agent/run · /metrics)"]
    GW --> Router["PrefixAffinityRouter\nmin(QueueWait + Prefill(miss) + DMA(host) + Overload)"]
    Router --> W["KestrelWorkerEngine (×N Replicas)"]

    subgraph W["Kestrel Worker (Per-GPU)"]
        Sched["CriticalPathDAGScheduler"] --> Batch["ChunkedPrefill + ContinuousBatch"]
        Batch <--> FSM["Compressed FSM Jump-Forward Decoder"]
        Batch <--> Pool["PagedRadixKVPool\n(Chained blake2b + CoW + Inclusive Host Shadow)"]
        Pool <--> Lease["KVLeaseManager\n(Online Tool RTT Quantiles -> PIN / OFFLOAD+PREFETCH / EVICT)"]
        Lease <--> CUDA["CUDAPagedKVOffloader\n(Dual Streams d2h/h2d + pin_memory + Event.query)"]
        Prune["SpeculativeBranchPruner"] --> Pool
    end

    Batch --> Tools["Sandboxed Async Tools\n(AST Math · Read-Only SQLite · Doc Search · Test Sandbox)"]
    W --> UI["Live Control Room UI + Perfetto/Chrome Trace Export"]
```

For full state-machine invariants, mathematical cost derivations, and complexity bounds, see [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

---

## Verified Experimental Results

> **Methodological Honesty**: Experiments 1–3 below run Kestrel's deterministic continuous-batching engine calibrated to the `colab-t4-qwen7b` roofline profile (explicitly parameterized in [`hardware_profile.py`](src/kestrel/engine/hardware_profile.py)), while Experiment 4 executes real PyTorch tensor operations and real Transformer forward passes on CPU. For **real CUDA GPU HBM freeing, PCIe dual-stream DMA bandwidth, and live `Qwen2.5-1.5B/3B-Instruct` wall-clock numbers**, run the included 1-click Google Colab notebook [`colab/kestrel_gpu_benchmark.ipynb`](colab/kestrel_gpu_benchmark.ipynb).

### 1. 5-Policy Matrix Ablation & HBM Capacity Pressure Sweep

Workload: 28 mixed multi-tenant Agent jobs (**14 ReAct Coding + 8 Parallel 3-way Fan-Out DAG + 6 Best-of-4 Verifier Search**) under `colab-t4-qwen7b` profile (`block_size = 16`).

![Kestrel 5-Policy Ablation Overview](docs/assets/ablation_overview.png)

| Policy (`HBM = 128 blocks`) | P95 Agent JCT (ms) | Speedup vs EVICT | P95 Turn TTFT (ms) | KV Cache Reuse | Recomputed Blocks | Jump-Fwd Saved | Branches Pruned |
|---|---:|---:|---:|---:|---:|---:|---:|
| `EVICT + FCFS` (Naive) | 45,842.6 | 1.00× | 15,633.0 | 51.4% | 2,873 | 0 | 0 |
| `PIN_ALL + FCFS` | 52,464.4 | 0.87× *(starved)* | 18,555.6 | 52.6% | 2,818 | 0 | 0 |
| `LRU_OFFLOAD + FCFS` | 40,326.9 | 1.14× | 14,955.3 | 78.0% | 1,304 | 0 | 0 |
| `KESTREL (Lease Only)` | 41,956.6 | 1.09× | 13,779.7 | 70.1% | 1,777 | 0 | 0 |
| **`KESTREL (Full)`** | **21,200.8** | **2.16×** *(2.47× vs Pin)* | **11,772.7** | **73.7%** | **1,308 (-54.5%)** | **3,100** | **12** |

Across the entire HBM pressure sweep (`96 → 128 → 160 → 224 blocks`), **`KESTREL (Full)` delivers 2.00×–2.20× lower P95 Agent JCT than `EVICT + FCFS`** and eliminates the `PIN_ALL` concurrency cliff (`68,060 ms → 28,493 ms` at `96` blocks, **2.39× faster**).

### 2. Incremental Component Attribution & Real PyTorch Jump-Forward Microbenchmark

![Incremental Attribution and Jump-Forward Reduction](docs/assets/component_attribution.png)

| Incremental Subsystem Stage (`Mixed Workload, 128 HBM blocks`) | P95 Agent JCT (ms) | Cumulative Reduction | KV Reuse % |
|---|---:|---:|---:|
| `0. Baseline (EVICT + FCFS)` | 45,842.6 | — | 51.4% |
| `1. + Tiered KV Lease` | 44,417.8 | -3.1% | 67.8% |
| `2. + Predictive H2D Prefetch + Inclusive Host Shadow` | 42,267.7 | -7.8% | 71.5% |
| `3. + Critical-Path & Join-Barrier DAG Scheduler` | 41,610.4 | -9.2% | 71.3% |
| `4. + Compressed FSM Jump-Forward Decoding` | 25,941.6 | -43.4% | 74.0% |
| **`5. + Verifier Speculative Branch Pruning (Full)`** | **21,200.8** | **-53.8%** | **73.7%** |

**Real PyTorch Microbenchmarks** (`TinyCausalLM` 2-layer GQA Transformer + `ConstrainedDecoder` + `CUDAPagedKVOffloader`):
- **Jump-Forward Forward-Call Reduction (100% `jsonschema.validate()` pass rate)**:
  - `tool_call_simple`: `56 → 17` forward calls (**-69.6%**)
  - `code_patch_action`: `60 → 12` forward calls (**-80.0%**)
  - `verifier_verdict`: `48 → 14` forward calls (**-70.8%**)
- **Real PyTorch KV Offload → Zero GPU Pool → Prefetch Roundtrip**: `max_abs_logit_diff = 0.0` (**bit-exact!**)

### 3. 4-Worker Multi-Replica Prefix-Affinity Router Benchmark (Hotspot Skew)

180 multi-turn agent continuations across 4 GPU workers (50% traffic skewed to 6 hot sessions):

![4-Worker Prefix-Affinity Router Comparison](docs/assets/router_comparison.png)

| Routing Strategy | Mean Turn Latency (ms) | P95 Turn Latency (ms) | Prefix Block Hit Rate | Affinity Breaks (Overload Spill) |
|---|---:|---:|---:|---:|
| `Round-Robin` | 88.3 | 185.6 | 65.0% | 120 |
| `Least-Loaded` | 74.8 | 164.4 | 65.5% | 124 |
| `Consistent-Hash` | 50.6 | 219.6 *(hotspot spike!)* | 86.1% | 10 |
| **`Kestrel Prefix-Affinity`** | **32.2** *(2.75× vs RR)* | **110.7** *(1.98× vs CH)* | **87.4%** | **4** |

---

## Real GPU Benchmarks on Google Colab (T4 / L4 / A100)

No local GPU needed! Open [`colab/kestrel_gpu_benchmark.ipynb`](colab/kestrel_gpu_benchmark.ipynb) in Google Colab (**Runtime → T4 / L4 / A100 GPU**) to run 4 real CUDA benchmarks in ~3 minutes:

1. **Dual-Stream Pinned PCIe DMA Bandwidth & Compute Overlap**: Measures real D2H/H2D GB/s on `CUDAPagedKVOffloader` and async overlap against FP16 GEMM.
2. **Real `Qwen/Qwen2.5-1.5B-Instruct` (or `3B` on L4/A100) Tool-Pause KV Offload & Prefetch**: Measures actual `torch.cuda.memory_allocated()` freed during tool wait, proves bit-exact continuation logits (`max_abs_diff == 0.0`), and benchmarks resume TTFT (`Evict+Recompute` vs `Reactive Reload` vs `Kestrel Predictive Prefetch`) from `512` to `4096` tokens.
3. **Real `Qwen2.5` Jump-Forward Constrained Tool-Call Decoding**: Runs real HuggingFace weights through `torch_generate_constrained` with `HFTokenizerAdapter` and verifies 100% JSON Schema validity + real GPU wall-clock speedup.
4. **Calibrated Profile Export**: Exports `colab_calibrated_profile.json` and `colab_gpu_benchmark.png`.

---

## Quick Start

### 1. Install (Local CPU / Mac / Linux)

```bash
git clone https://github.com/6Riemann9/kestrel-serve.git
cd kestrel-serve
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -e ".[dev]"
uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cpu
```

### 2. Launch the Live Mission-Control Dashboard & OpenAI-Compatible Server

```bash
.venv/bin/kestrel serve --host 0.0.0.0 --port 8080 --workers 3
```

Then open `http://localhost:8080` to use the interactive **Agent Playground**, **Multi-Worker HBM/Host Slot Heatmaps**, **Perfetto-style Waterfall Tracer**, **Prometheus `/metrics`**, and **1-Click 5-Policy Ablation Runner**.

Example OpenAI-compatible structured request:

```bash
curl -s http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "kestrel-qwen2.5-7b",
    "messages": [{"role": "user", "content": "Query GPU profiles"}],
    "json_schema": {
      "type": "object",
      "properties": {
        "tool": {"type": "string", "enum": ["sql_query", "doc_search"]},
        "limit": {"type": "integer"}
      },
      "required": ["tool", "limit"]
    }
  }' | jq .
```

### 3. CLI Walkthrough, Full Ablation Suite & Test Suite

```bash
# Interactive CLI demo (ReAct + Parallel DAG + Best-of-N Verifier Pruning)
.venv/bin/kestrel demo

# Reproduce all 4 experimental benchmarks + regenerate all charts
.venv/bin/python -m benchmarks.run_ablation --output results/ablation_results.json
.venv/bin/python -m benchmarks.plot_results --input results/ablation_results.json --out-dir docs/assets

# Run full 22-test invariant, security, bit-exact PyTorch & API test suite
.venv/bin/pytest tests/ -v
```

---

## Repository Structure

```text
kestrel-serve/
├── src/kestrel/
│   ├── config.py                     # Typed configs for HardwareProfile, KVPool, Lease, Scheduler, Router
│   ├── workloads.py                  # ReAct, Parallel DAG, Best-of-N & Mixed workload generators
│   ├── kv/
│   │   ├── block.py                  # 7-state BlockTier FSM + O(1) chained blake2b block hashing
│   │   ├── radix_pool.py             # PagedRadixKVPool (CoW fork, inclusive Host shadow, stale-hash guard)
│   │   ├── tool_latency.py           # Online per-tool RTT quantile + EWMA estimator with cold-start shrinkage
│   │   ├── lease_manager.py          # 3-way cost model (PIN / OFFLOAD+PREFETCH / EVICT) + prefetch ticker
│   │   └── cuda_offload.py           # Real PyTorch Dual-Stream pinned-memory async DMA offloader
│   ├── decoding/
│   │   ├── tokenizer.py              # Local subword tokenizer + HuggingFace AutoTokenizer adapter
│   │   ├── json_schema_fsm.py        # JSON Schema -> deterministic CharDFA with singular-chain compression
│   │   └── constrained_decoder.py    # First-char vocab index, O(1) mask cache & Jump-Forward engine
│   ├── engine/
│   │   ├── hardware_profile.py       # Calibrated T4 / L4 / A100 / RTX-5070Ti profiles + JSON loader
│   │   ├── scheduler.py              # CriticalPathDAGScheduler (CP slack + barrier straggler + KV locality)
│   │   ├── continuous_batch.py       # Chunked-prefill continuous-batching worker + mid-flight branch pruner
│   │   └── hf_backend.py             # Real PyTorch/HF Qwen2.5 KV offload bridge & Jump-Forward generator
│   ├── router/
│   │   └── prefix_router.py          # Multi-worker PrefixAffinityRouter (cache affinity vs overload spill)
│   ├── agent/
│   │   ├── tools.py                  # AST-sandboxed Python math, read-only SQLite, doc search, test runner
│   │   ├── verifier.py               # Pluggable StepVerifier & SpeculativeBranchPruner
│   │   └── dag_runtime.py            # Live multi-worker AgentClusterRuntime (ReAct / Parallel DAG / BoN)
│   ├── telemetry/
│   │   ├── tracer.py                 # Structured Span Tracer with Chrome Trace / Perfetto JSON export
│   │   └── metrics.py                # Exact percentiles + Prometheus 0.0.4 exposition
│   ├── server/
│   │   ├── app.py                    # FastAPI OpenAI-compatible gateway + SSE + Agent + Ablation APIs
│   │   └── static/index.html         # Zero-dependency live Mission-Control Telemetry Dashboard
│   └── cli.py                        # `kestrel serve | bench | demo`
├── benchmarks/                       # Full 4-experiment ablation suite & publication matplotlib scripts
├── colab/                            # Self-contained Google Colab T4/L4/A100 GPU benchmark notebook
├── docs/                             # ARCHITECTURE.md and verified benchmark charts
└── tests/                            # 22 rigorous invariant, fuzzing, security, PyTorch & E2E tests
```

---

## License

Apache-2.0 — see [`LICENSE`](LICENSE).
