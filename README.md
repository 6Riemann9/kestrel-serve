# Kestrel — Tool-RTT-Aware KV Offload Policy & Transparent OpenAI Proxy for vLLM V1

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![vLLM V1 Out-of-Tree Plugin](https://img.shields.io/badge/vLLM-V1%200.35.0%20Out--of--Tree%20Plugin-10B981?style=flat-square)](src/kestrel/vllm_plugin/cache_policy.py)
[![OpenAI Tools + SSE Proxy](https://img.shields.io/badge/OpenAI-tools%20%2B%20tool__calls%20%2B%20SSE-009688?style=flat-square)](src/kestrel/proxy/server.py)
[![Tests](https://img.shields.io/badge/Tests-43%2F43%20Passing-10B981?style=flat-square)](tests/)
[![Open In Colab](https://img.shields.io/badge/Open%20in%20Colab-L4%20%2F%20T4%20vLLM%20Benchmark-F9AB00?style=flat-square&logo=googlecolab&logoColor=black)](https://colab.research.google.com/github/6Riemann9/kestrel-serve/blob/main/colab/kestrel_gpu_benchmark.ipynb)

**Kestrel** is an **out-of-tree vLLM V1 (`>= 0.35.0`) KV offloading policy plugin** (`KestrelToolAwarePolicy`) paired with a **transparent OpenAI-compatible Tool-RTT proxy** (`kestrel proxy`) — requiring **zero fork or patch to vLLM** and **zero changes to external Agent clients** (`openai.AsyncOpenAI`, LangGraph, MCP, coding agents).

### Why vLLM V1's Native `OffloadingConnector` Still Fails Multi-Tenant Tool-Calling Agents

When serving a real 7B BF16 model (`Qwen/Qwen2.5-7B-Instruct`) on a 24 GB GPU (`NVIDIA L4`), weights consume `~15.2 GiB` and leave **`4.85 GiB` (`79,872` tokens)** for GPU KV cache. Under realistic multi-tenant traffic where **multi-turn Tool-Calling Agents** pause for external tools (`pytest`, SQL, web search) alongside **1-shot ephemeral requests** (summarization, chat, batch eval), vLLM's built-in `OffloadingConnector` (`eviction_policy="lru"`) hits two failure modes:

1. **Multi-Tenant CPU Cache Thrashing (`0%` hit rate, worse than no offload!)**: Ephemeral 1-shot traffic writes blindly into the bounded CPU offload pool (`OnComputeStoreHandler`), evicting paused multi-turn Agents from CPU RAM before their tool even returns — triggering a double miss (GPU miss + CPU miss) and full multi-second GPU prefill recomputation (`1,920.8 ms` P95 TTFT + `9.88 GiB` wasted PCIe D2H traffic in our L4 benchmark below).
2. **Reactive-Only CPU→GPU Reload**: Even on a CPU cache hit, `OffloadingConnector` waits until Turn $t+1$ arrives after the tool finishes before issuing PCIe H2D DMA (`+33–55 ms` exposed reload latency on 6K–10K contexts).

### How Kestrel Solves Both Without Forking vLLM

1. **Out-of-Tree vLLM V1 `CachePolicy` Plugin** ([`kestrel.vllm_plugin.cache_policy:KestrelToolAwarePolicy`](src/kestrel/vllm_plugin/cache_policy.py)): Loaded directly by official `vllm serve` via `cache_policy_module_path`. Organizes CPU offload chunks into 3 strict eviction classes driven by standard HTTP `kv_transfer_params`:
   - **Class 0 (`ephemeral` / completed dead sessions)**: 1-shot requests and sessions released upon `finish_reason="stop"` are always evicted first.
   - **Class 1 (`normal` / lease-expired)**: Unclassified traffic or expired sessions (lazy O(log N) min-heap expiry sweep prevents crashed-client leaks).
   - **Class 2 (`agent_lease` / native `chunk.retained`)**: Active multi-turn Agents waiting on tools are protected for their dynamic RTT-derived lease window (with shared-prefix ref tracking across concurrent agents).
2. **Transparent OpenAI Tool-RTT Proxy** ([`kestrel.proxy.server`](src/kestrel/proxy/server.py)): Sits cleanly in front of `vllm serve` speaking 100% standard `/v1/chat/completions` (`tools`, `tool_calls`, zero-buffer SSE streaming). Automatically tracks online per-tool RTT quantiles (`ToolLatencyEstimator`), injects lease/release metadata into `kv_transfer_params`, optionally gates ephemeral 1-shot D2H writes (`max_offload_tokens=0`), and fires a low-priority (`priority=10`, `max_tokens=1`) **predictive GPU pre-warm** before slow tools return (cancelling automatically on early return).

---

## Real GPU Benchmarks Against Official Unmodified vLLM 0.35.0 (`Qwen/Qwen2.5-7B-Instruct` BF16 on NVIDIA L4)

All measurements below ran on an **NVIDIA L4 (`22.03 GiB` VRAM, SM 8.9, PyTorch `2.14.0+cu130`, CUDA `13.0`, Official `vLLM 0.35.0`)** serving **unquantized BF16 `Qwen/Qwen2.5-7B-Instruct`** with **`--gpu-memory-utilization 0.90`** (**100% full natural GPU VRAM: `4.85 GiB` / `79,872` GPU KV tokens, zero artificial GPU shrinkage**). Reproducible via [`benchmarks/run_vllm_benchmark.py`](benchmarks/run_vllm_benchmark.py); raw verified output checked in at [`results/vllm_gpu/vllm_benchmark_results.json`](results/vllm_gpu/vllm_benchmark_results.json).

![Kestrel Out-of-Tree Plugin & Proxy on Official vLLM 0.35.0 — NVIDIA L4 BF16 7B](docs/assets/vllm_industrial_summary.png)

### Exp 1 — Exact 4-Tier Physical TTFT Breakdown on Official `vLLM 0.35.0` (Full Natural GPU Eviction)

| Prompt Length (`Qwen2.5-7B` BF16) | Cold GPU Prefill (Evicted) | Official vLLM `OffloadingConnector` (Reactive CPU) | **Kestrel Predictive Pre-Warm** | Hot GPU Prefix Hit (Physical Floor) | **Speedup vs Cold** | **Speedup vs Official Reactive CPU** |
|---:|---:|---:|---:|---:|---:|---:|
| **`6,165` tok** (`336 MiB` KV) | `1,762.4 ms` | `125.8 ms` (`30.5 ms` DMA) | **`93.6 ms`** | `92.7 ms` | **`18.8×`** | **`1.34×`** |
| **`10,261` tok** (`560 MiB` KV) | `3,058.4 ms` | `157.9 ms` (`50.7 ms` DMA) | **`102.3 ms`** | `103.6 ms` | **`29.9×`** | **`1.54×`** *(hits GPU floor)* |

### Exp 2 — Multi-Tenant Stress Test (`6 × 6,000`-tok Tool-Calling Agents + `14 × 7,680`-tok Ephemeral Churn)

The `14 × 7,680 = 107.5K`-token ephemeral wave naturally exceeds both the L4's full **`79,872`-token GPU KV cache** and the **`2.5 GiB` CPU offload pool**. Every stack runs **official unmodified `vLLM 0.35.0`**:

| Serving Stack (`NVIDIA L4`, `Qwen2.5-7B-Instruct` BF16, `2.5 GiB` CPU Offload Pool) | Resume TTFT P50 | **Resume TTFT P95** | Total Wall | Official vLLM PCIe D2H Written | Official vLLM CPU H2D Reused | P95 Speedup vs Native LRU |
|---|---:|---:|---:|---:|---:|---:|
| **Stack A: Official `vLLM 0.35.0` (GPU Prefix Cache Only)** | `1,787.9 ms` | `1,805.1 ms` | `58.5 s` | `0 MiB` | `0 MiB` | `1.06×` |
| **Stack B: Official `vLLM 0.35.0` + Native `OffloadingConnector` (`lru`)** | `1,871.5 ms` | **`1,920.8 ms`** *(thrashed)* | `60.4 s` | **`9,884 MiB`** (`797 ms` wasted) | **`0 MiB`** *(0.0% reuse)* | `1.00×` |
| **Stack C1: Official `vLLM 0.35.0` + `KestrelToolAwarePolicy` + Proxy Prefetch** *(NO `max_offload_tokens=0` gating!)* | **`132.9 ms`** | **`177.8 ms`** | `51.1 s` | `7,903 MiB` | **`1,981 MiB`** (`36.2K` CPU + `26.1K` GPU hits) | **`10.80×`** *(`10.15×` vs GPU-only)* |
| **Stack C2: Official `vLLM 0.35.0` + Full Kestrel** *(`KestrelToolAwarePolicy` + Ephemeral Gate + Prefetch)* | **`155.1 ms`** | **`201.0 ms`** | **`50.8 s`** | **`2,016 MiB`** (**`-79.6%`** D2H!) | **`2,310 MiB`** (`42.2K` CPU + `20.2K` GPU hits) | **`9.56×`** *(`-79.6%` D2H traffic)* |

> **Key Empirical Takeaway**: In **Stack B**, turning on vLLM's default LRU CPU offloading under multi-tenant churn actually **degraded P95 TTFT (`1,920.8 ms` vs `1,805.1 ms` GPU-only)** and added `+1.9 s` total wall time while burning **`9.88 GiB`** of completely wasted PCIe D2H writes (`0 MiB` reused). Simply plugging in **`KestrelToolAwarePolicy`** (even **without** `max_offload_tokens=0` gating in **Stack C1**) protected 100% of paused Agents, cutting P95 Resume TTFT by **`10.80×` (`1,920.8 ms → 177.8 ms`)** and firing `4` live predictive GPU pre-warms (dropping Agent 0 to **`96.3 ms`**, matching the hot GPU prefix floor) while cancelling `2` early-returning prefetches and releasing all `6` completed sessions. Enabling ephemeral offload gating (**Stack C2**) further eliminated **`79.6%`** of PCIe D2H write amplification (`9,884 → 2,016 MiB`).

### Exp 3 — Real Unmodified External `openai.AsyncOpenAI` Multi-Turn Coding Agent E2E

Verified end-to-end with standard `openai.AsyncOpenAI(base_url="http://127.0.0.1:8082/v1")` (zero custom headers) running real BF16 `Qwen2.5-7B-Instruct` via `KestrelVLLMProxy` → official `vLLM 0.35.0`:
- **Model emitted real OpenAI `tool_calls`**: `python_math({"expression": "12 * 8192 * 56 / 1024"})`
- **Sandboxed AST execution**: `result=5376.0` (`ok=True`)
- **Final streamed answer**: `"The 12 concurrent 8192-token agents require 5376.0 MiB of KV cache."` (`3,748.9 ms` E2E)

### Honest Scope & Tradeoffs

- **Where Kestrel gives large wins (`1.5×` to `10.8×`)**: Multi-tenant clusters mixing multi-turn Tool-Calling Agents with 1-shot/batch traffic under bounded per-GPU CPU offload pools, and long-context (`6K–32K+`) Agents pausing `> 350 ms` on external tools.
- **Where native vLLM `OffloadingConnector` is already sufficient**: Single-tenant deployments with abundant CPU DRAM (zero CPU eviction pressure) and very short contexts or sub-200 ms tools, where reactive CPU reload (`~30–50 ms`) is already small relative to decode time.
- **Implementation boundaries**: `KestrelToolAwarePolicy` hooks into vLLM 0.35.0's official experimental `cache_policy_module_path` & `kv_transfer_params` APIs; predictive GPU pre-warming issues a low-priority (`priority=10`, `max_tokens=1`, `max_offload_tokens=0`) request through vLLM's public OpenAI endpoint rather than maintaining a brittle fork of vLLM's internal scheduler.

---

## Production Quick Start (Official vLLM V1 + Kestrel)

### 1. Install

```bash
git clone https://github.com/6Riemann9/kestrel-serve.git
cd kestrel-serve
uv pip install -e .
# On your GPU serving host (Linux + CUDA):
uv pip install vllm openai
```

### 2. Launch Official Unmodified `vllm serve` with Kestrel's Out-of-Tree Plugin

```bash
vllm serve Qwen/Qwen2.5-7B-Instruct \
  --dtype bfloat16 \
  --max-model-len 16384 \
  --gpu-memory-utilization 0.90 \
  --enable-prefix-caching \
  --enable-auto-tool-choice \
  --tool-call-parser hermes \
  --port 8000 \
  --kv-transfer-config '{
    "kv_connector": "OffloadingConnector",
    "kv_role": "kv_both",
    "kv_connector_extra_config": {
      "cpu_bytes_to_use": 8589934592,
      "eviction_policy": "KestrelToolAwarePolicy",
      "cache_policy_module_path": "kestrel.vllm_plugin.cache_policy"
    }
  }'
```

### 3. Start Transparent OpenAI Tool-RTT Proxy & Point Any Agent Client to `:8080`

```bash
kestrel proxy --vllm-url http://127.0.0.1:8000 --port 8080
```

Any standard OpenAI SDK / LangGraph / MCP agent works unchanged:

```python
from openai import AsyncOpenAI

client = AsyncOpenAI(base_url="http://127.0.0.1:8080/v1", api_key="EMPTY")
# Send standard chat.completions.create(..., tools=[...], stream=True)
# Inspect live tool RTT quantiles & prefetch telemetry anytime at GET http://127.0.0.1:8080/kestrel/stats
```

---

## System Architecture

```mermaid
flowchart TB
    Agent["Any OpenAI SDK / LangGraph / MCP Agent\n(Zero Client Changes · Standard tools / tool_calls / SSE)"] --> Proxy["Kestrel Transparent OpenAI Proxy\n(kestrel proxy :8080)"]
    Noise["Background 1-Shot / Batch Traffic\n(Chat · Summarization · Eval)"] --> Proxy

    subgraph Proxy["Kestrel Tool-RTT Control Plane"]
        direction LR
        Sniff["Stream & JSON Sniffer\n(Auto Session ID · tool_calls · finish_reason)"] --> RTT["Online ToolLatencyEstimator\n(Per-Tool p25/p50/p90 Quantiles)"]
        RTT --> Prewarm["Predictive GPU Pre-Warmer\n(priority=10 · max_tokens=1 · Early-Return Cancel)"]
        Sniff --> Tag["kv_transfer_params Injector\n(agent_lease TTL · ephemeral gate · release_sessions)"]
    end

    Proxy -- "Standard OpenAI HTTP + kv_transfer_params" --> VLLM["Official Unmodified vLLM V1 (>= 0.35.0)\n(FlashAttention · CUDA Graphs · Prefix Caching · Hermes Tool Parser)"]

    subgraph VLLM["Official vLLM V1 EngineCore"]
        direction LR
        GPU["GPU HBM Paged KV Pool\n(Natural Full VRAM)"] <--> Offload["OffloadingConnector\n(Async CUDA DMA · SharedOffloadRegion)"]
        Offload <--> Policy["Out-of-Tree Plugin:\nKestrelToolAwarePolicy\n(Class 0 Ephemeral/Dead -> Class 1 Normal/Expired -> Class 2 Active Agent Lease)"]
    end
```

Full architectural invariants and cost equations are documented in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

---

## Research Reference: Standalone Triton PagedAttention Kernel & Cluster Simulator

In addition to the production vLLM V1 extension above, this repository preserves our standalone PyTorch/Triton reference implementation and discrete-event multi-worker simulator used to study low-level 3-stream CUDA overlap, Split-KV FlashDecoding, CUDA Graph capture, and multi-worker prefix routing:

- **Standalone Triton + CUDA Graph Qwen2 Engine** ([`src/kestrel/engine/paged_qwen.py`](src/kestrel/engine/paged_qwen.py), [`benchmarks/run_gpu_benchmark.py`](benchmarks/run_gpu_benchmark.py), [`results/gpu/`](results/gpu/)): Verified on NVIDIA Tesla T4 (`Qwen2.5-1.5B-Instruct` FP16):
  - Sustained 4-round `torch.profiler` 3-stream overlap (`Compute ∥ D2H ∥ H2D`): **`99.32%`** across `18,880` GPU events and `92` DMA ops ([Perfetto trace](results/gpu/kestrel_cuda_dual_stream_trace.json.gz), [timeline chart](docs/assets/cuda_dual_stream_timeline.png)).
  - Bucketed `torch.cuda.CUDAGraph` 4K decode (`20.47 ms`, `156.5 GB/s`, `0.0` diff vs eager) & live in-flight D2H early-return cancel (`bit_diff = 0.0`, `0` leaked host slots).
- **Discrete-Event Multi-Worker Simulator** (`kestrel serve --backend sim`, [`benchmarks/run_ablation.py`](benchmarks/run_ablation.py), [`results/ablation_results.json`](results/ablation_results.json)): 5-policy KV lease ablation (`1.96×` P95 JCT vs `EVICT`), 32B pure KV tiering (`-43.2%` exposed reload), and 4-real-worker `O(|delta|)` `PrefixAffinityRouter` (`1.56×` P95 vs prefix Consistent-Hash).

---

## Reproducing Benchmarks & Tests

```bash
# Reproduce official vLLM 0.35.0 4-stack L4/T4 7B benchmark + real OpenAI SDK Agent E2E
python -m benchmarks.run_vllm_benchmark --out-dir results/vllm_gpu --cpu-offload-gib 2.5

# Run all 43 unit & integration tests (vLLM plugin, OpenAI proxy, PagedAttention, Radix, Router, API)
pytest tests/ -v
```

## Repository Structure

```text
kestrel-serve/
├── src/kestrel/
│   ├── vllm_plugin/
│   │   └── cache_policy.py          # Out-of-tree vLLM V1 CachePolicy (3-tier Tool-RTT leases + O(log N) expiry)
│   ├── proxy/
│   │   └── server.py                # Transparent OpenAI Tool-RTT Proxy (tools/tool_calls/SSE + predictive pre-warm)
│   ├── kv/
│   │   ├── tool_latency.py          # Online per-tool RTT quantile + EWMA estimator with cold-start shrinkage
│   │   ├── lease_manager.py         # Single-source evaluate_lease_costs() 3-way cost model
│   │   ├── cuda_offload.py          # Standalone coalesced 3-stream CUDA DMA offloader (reference)
│   │   └── radix_pool.py            # O(1) bucketed LRU PagedRadixKVPool + incremental deltas
│   ├── engine/                      # Reference Triton Split-KV/CUDA-Graph Qwen2 engine & cluster simulator
│   ├── decoding/                    # Disk-cached tokenizer + GPU index-select Jump-Forward FSM
│   ├── router/prefix_router.py      # O(|delta|) incremental PrefixAffinityRouter
│   ├── agent/                       # Sandboxed AST math, read-only SQLite & doc tools
│   ├── server/                      # FastAPI control room & simulator server (`kestrel serve`)
│   └── cli.py                       # CLI: `kestrel proxy`, `kestrel serve`, `kestrel bench`, `kestrel demo`
├── benchmarks/
│   ├── run_vllm_benchmark.py        # Official vLLM 0.35.0 4-stack L4/T4 benchmark + real OpenAI Agent E2E
│   ├── run_gpu_benchmark.py         # Reference standalone Triton/CUDA Graph + 3-stream profiler suite
│   └── run_ablation.py              # Discrete-event simulator ablations & 4-worker router benchmark
├── results/
│   ├── vllm_gpu/                    # Verified L4 BF16 7B official vLLM 0.35.0 benchmark JSON
│   └── gpu/                         # Verified T4 standalone Triton/CUDA Graph JSON & 18,880-event Perfetto trace
├── docs/                            # ARCHITECTURE.md and verified GPU & simulator charts
└── tests/                           # 43 tests covering vLLM plugin, OpenAI proxy, kernels, pools & APIs
```

## License

Apache-2.0 — see [`LICENSE`](LICENSE).
