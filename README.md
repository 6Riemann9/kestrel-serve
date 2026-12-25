# Kestrel — Tool-RTT-Aware KV Offload Policy & Transparent OpenAI Proxy for vLLM V1

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![vLLM V1 Out-of-Tree Plugin](https://img.shields.io/badge/vLLM-V1%200.35.0%20Out--of--Tree%20Plugin-10B981?style=flat-square)](src/kestrel/vllm_plugin/cache_policy.py)
[![OpenAI Tools + SSE + Prometheus](https://img.shields.io/badge/OpenAI-tools%20%2B%20SSE%20%2B%20%2Fmetrics-009688?style=flat-square)](src/kestrel/proxy/server.py)
[![Tests](https://img.shields.io/badge/Tests-46%2F46%20Passing-10B981?style=flat-square)](tests/)
[![Open In Colab](https://img.shields.io/badge/Open%20in%20Colab-L4%20%2F%20T4%20vLLM%20Benchmark-F9AB00?style=flat-square&logo=googlecolab&logoColor=black)](https://colab.research.google.com/github/6Riemann9/kestrel-serve/blob/main/colab/kestrel_gpu_benchmark.ipynb)

**Kestrel** is an **out-of-tree vLLM V1 (`>= 0.35.0`) KV offloading policy plugin** (`KestrelToolAwarePolicy`) paired with a **transparent OpenAI-compatible Tool-RTT proxy** (`kestrel proxy`) — requiring **zero fork or patch to vLLM** and **zero changes to external Agent clients** (`openai.AsyncOpenAI`, LangGraph, MCP, coding agents).

### Why vLLM V1's Built-In `LRU`, `ARC`, and `store_threshold=2` Still Fail Multi-Tenant Tool-Calling Agents

When serving an unquantized BF16 7B model (`Qwen/Qwen2.5-7B-Instruct`) on a 24 GB GPU (`NVIDIA L4`), weights consume `~15.2 GiB` and leave **`4.85 GiB` (`79,872` tokens)** for GPU KV cache. Under realistic **continuous concurrent multi-tenant traffic** where multi-turn Tool-Calling Agents pause for slow external tools (`pytest`, CI, SQL, web search) alongside a non-stop stream of 1-shot ephemeral requests, every built-in vLLM `OffloadingConnector` policy hits a structural failure mode:

1. **Native `LRU` & Native `ARC` Collapse (`0–1%` CPU reuse, worse than no offload!)**: Ephemeral 1-shot traffic floods the bounded CPU offload pool while Agents wait on 13–20 s tool calls. Even **vLLM's built-in `ARC`** fails completely (`0.0 MiB` H2D reuse and `23.7 GiB` wasted PCIe D2H writes in our L4 benchmark below): Turn 1 enters ARC's recency list `T1`, gets evicted by 1-shot churn before Turn 2 arrives, misses on Turn 2, and therefore **never promotes to `T2`**.
2. **Native `store_threshold=2` Misses Every Agent's First Tool Pause**: Requiring 2 offers before CPU offload cleanly filters 1-shot write amplification, **but also refuses to offload every Agent's Turn 1** — forcing full GPU prefill recomputation on Turn 2 (`7,546 ms` P50) and only kicking in from Turn 3+ without predictive GPU pre-warming.
3. **Reactive-Only CPU→GPU Reload**: Even on a CPU cache hit, `OffloadingConnector` waits until Turn $t+1$ arrives after the tool finishes before issuing PCIe H2D DMA (`+33–55 ms` exposed reload latency on 6K–10K contexts).

### How Kestrel Solves All Three Without Forking vLLM

1. **Out-of-Tree vLLM V1 `CachePolicy` Plugin** ([`kestrel.vllm_plugin.cache_policy:KestrelToolAwarePolicy`](src/kestrel/vllm_plugin/cache_policy.py)): Loaded directly by official `vllm serve` via `cache_policy_module_path`. Organizes CPU offload chunks into 3 eviction tiers driven by standard HTTP `kv_transfer_params`:
   - **Class 0 (`ephemeral` / completed dead sessions)**: 1-shot requests and completed Agent sessions released upon `finish_reason="stop"` are always evicted first.
   - **Class 1 (`normal` / lease-expired)**: Unclassified traffic or expired sessions (lazy O(log S) min-heap expiry sweep prevents crashed-client leaks).
   - **Class 2 (`agent_lease` / native `chunk.retained`)**: Active multi-turn Agents waiting on tools are protected from Turn 1 for their dynamic RTT-derived lease window, with shared-prefix ref tracking across concurrent agents and an **anti-starvation `max_leased_ratio=0.85` quota** that sheds excess leased blocks in **Earliest-Deadline-First (EDF)** order before starving Class 1 traffic.
2. **Transparent OpenAI Tool-RTT Proxy** ([`kestrel.proxy.server`](src/kestrel/proxy/server.py)): Sits cleanly in front of `vllm serve --scheduling-policy priority`, speaking 100% standard `/v1/chat/completions` (`tools`, `tool_calls`, zero-buffer SSE with upstream HTTP error passthrough & client-disconnect cleanup) plus Prometheus `GET /metrics`. Features **zero-prior online learning** (`ToolLatencyEstimator` learns slow vs fast tools purely from observed traffic with no pre-seeded priors), full-prefix BLAKE2b session hashing (no truncation collisions, preserves non-`tools` multi-turn chats), idle zombie-session TTL sweeping, optional ephemeral D2H gating (`max_offload_tokens=0`), and low-priority (`priority=10`, `max_tokens=1`) **predictive GPU pre-warming**.

---

## Real GPU Benchmarks Against Official Unmodified vLLM 0.35.0 (`Qwen/Qwen2.5-7B-Instruct` BF16 on NVIDIA L4)

All measurements below ran on an **NVIDIA L4 (`22.03 GiB` VRAM, SM 8.9, PyTorch `2.14.0+cu130`, CUDA `13.0`, Official `vLLM 0.35.0`, `--scheduling-policy priority`)** serving **unquantized BF16 `Qwen/Qwen2.5-7B-Instruct`** with **`--gpu-memory-utilization 0.90`** (**100% full natural GPU VRAM: `4.85 GiB` / `79,872` GPU KV tokens, zero artificial GPU shrinkage**). Reproducible via [`benchmarks/run_vllm_benchmark.py`](benchmarks/run_vllm_benchmark.py); verified raw JSON checked in at [`results/vllm_gpu/vllm_benchmark_results.json`](results/vllm_gpu/vllm_benchmark_results.json).

![Kestrel Out-of-Tree Plugin & Proxy vs Official vLLM 0.35.0 (LRU / ARC / store_threshold=2) — NVIDIA L4](docs/assets/vllm_industrial_summary.png)

### Exp 1 — 6-Stack Continuous Concurrent Async Stream (`10 × 5K` Staggered Agents × 3 Tool Turns + Non-Stop Ephemeral Stream)

No staged phase barriers and **zero pre-seeded latency priors** (`pre_seeded_priors=false`, zero custom client headers): **10 staggered multi-turn Coding Agents** (arriving every 2.0 s, 5,000-tok unique repo context, 3 real `tool_calls` turns each: slow `pytest_sandbox` ~16 s → fast `git_status` ~0.25 s → slow `pytest_sandbox` ~16 s → streaming final answer = **30 tool resumes**) run concurrently against a **continuous background 7,680-tok ephemeral 1-shot stream** that never stops during either agent pauses or agent resumes. All 6 stacks run **official unmodified `vLLM 0.35.0`** (`3.5 GiB` CPU Offload Pool):

| Serving Stack (`NVIDIA L4`, `Qwen2.5-7B-Instruct` BF16, `3.5 GiB` CPU Pool, `--scheduling-policy priority`) | Slow Resume P50 | **Slow Resume P95** | Turn 2 P50 *(1st Pause)* | **Turn 4 P50 *(Online Learned)*** | **Decode ITL P95** | PCIe D2H Written | **CPU H2D Reused** | Bg 1-Shot Throughput | Wall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1. Official `vLLM` (GPU Prefix Cache Only)** | `7,078.7 ms` | `8,861.6 ms` | `7,608.4 ms` | `6,307.7 ms` | `1,840.7 ms` | `0 MiB` | `0 MiB` | `0.255 rps` | `109.6 s` |
| **2. Official `vLLM` + Native Offload (`lru`)** | `7,171.7 ms` | **`10,903.1 ms`** | `8,276.3 ms` | `5,941.7 ms` | `1,712.3 ms` | `23,132 MiB` | `242 MiB` | `0.264 rps` | `113.8 s` |
| **3. Official `vLLM` + Native Offload (`arc`)** | `7,500.1 ms` | `10,030.3 ms` | `7,500.1 ms` | `7,335.3 ms` | `1,837.1 ms` | `23,737 MiB` | **`0 MiB`** *(0.0%)* | `0.262 rps` | `114.5 s` |
| **4. Official `vLLM` + Native (`lru`, `store_threshold=2`)** | `3,937.3 ms` | `8,520.9 ms` | **`7,546.0 ms`** *(cold miss)* | `2,576.7 ms` | `1,730.9 ms` | `2,846 MiB` | `2,800 MiB` | `0.306 rps` | `107.8 s` |
| **5. `vLLM` + `KestrelToolAwarePolicy` + Online Prefetch** *(NO `max_offload_tokens=0` gating)* | **`3,448.9 ms`** | **`5,860.0 ms`** | **`5,218.0 ms`** | **`1,068.1 ms`** | **`1,320.2 ms`** | `17,616 MiB` | **`5,744 MiB`** | **`0.338 rps`** | `103.7 s` |
| **6. `vLLM` + Full Kestrel (`Policy` + Gate + Online Prefetch)** *(Zero Priors)* | **`2,798.7 ms`** | **`5,988.9 ms`** | **`5,371.5 ms`** | **`903.4 ms`** | **`1,381.9 ms`** | **`2,905 MiB`** (**`-87.4%`**) | **`6,020 MiB`** (*`2.07×` reuse/write*) | **`0.337 rps`** (**`+32%`**) | **`100.9 s`** |

> **Key Empirical Takeaways**:
> - **Beats every official vLLM 0.35.0 policy — including `ARC` and `store_threshold=2`**: Under continuous mixed traffic, both **Native `LRU`** (`242 MiB` reused) and **Native `ARC`** (`0 MiB` reused!) burn `23+ GiB` of useless PCIe D2H traffic and perform worse than GPU-only. **`store_threshold=2`** filters 1-shot writes cleanly (`2,846 MiB`) but misses 100% of Turn 2 first pauses (`7,546 ms` P50). **Kestrel** protects Agents from Turn 1, achieving **`6,020 MiB`** H2D reuse, cutting **Slow-Tool P50 by `2.68×`** vs ARC (`7,500 → 2,799 ms`), **P95 by `1.82–1.86×`** vs LRU (`10,903 → 5,860 ms`), and **Turn 4 P50 by `8.12×` vs ARC / `6.58×` vs LRU / `2.85×` vs `store_threshold=2`** (`903.4 ms`, with prefetched agents hitting `250–287 ms`), while slashing PCIe D2H writes by **`87.4%`** (`23,132 → 2,905 MiB`) and boosting background 1-shot throughput by **`+32%`** (`0.255 → 0.337 rps`).
> - **Zero-Prior Online Learning Worked Out of the Box**: Starting completely cold, `KestrelVLLMProxy` automatically profiled `git_status` at `p50 = 277.5 ms` (`< 1000 ms` threshold → **0 unnecessary prefetches**) and `pytest_sandbox` at `p50 = 16,669.5 ms` (**11 predictive pre-warms scheduled, 7 completed before Turn arrival, 0 failures, 10/10 sessions cleanly released**).
> - **Foreground Decode ITL Improved (`-24.9%` to `-28.3%` P95)**: Under `--scheduling-policy priority`, low-priority (`priority=10`) pre-warms never degraded foreground streaming ITL; eliminating 5K agent recomputations reduced cluster-wide prefill congestion, dropping Decode ITL P95 from `1,840.7 ms` (GPU-only) to **`1,320.2–1,381.9 ms`**.
> - **Extreme Overload Stress Check (`ephemeral_concurrency=3`, [`results/vllm_gpu/vllm_benchmark_overload_c3.json`](results/vllm_gpu/vllm_benchmark_overload_c3.json))**: Under 3× saturated closed-loop background overload (>10 s GPU compute queueing across all stacks), Kestrel still delivered **`5,600 MiB` H2D reuse vs `0 MiB` on LRU/ARC**, **`-90.8%` D2H write amp** (`31,710 → 2,905 MiB`), **`+30%` background throughput**, and **`1.37×` P95 TTFT reduction**, while `priority=10` pre-warms cleanly yielded to saturated `priority=0` queues (`0` foreground preemptions).

### Exp 2 — Clean Single-Session 4-Tier Physical TTFT Breakdown on Official `vLLM 0.35.0`

| Prompt Length (`Qwen2.5-7B` BF16) | Cold GPU Prefill (Evicted) | Official vLLM `OffloadingConnector` (Reactive CPU) | **Kestrel Predictive Pre-Warm** | Hot GPU Prefix Hit (Physical Floor) | **Speedup vs Cold** | **Speedup vs Official Reactive CPU** |
|---:|---:|---:|---:|---:|---:|---:|
| **`6,165` tok** (`336 MiB` KV) | `1,811.1 ms` | `126.9 ms` (`30.6 ms` DMA) | **`97.0 ms`** | `92.8 ms` | **`18.7×`** | **`1.31×`** |
| **`10,261` tok** (`560 MiB` KV) | `3,095.1 ms` | `156.5 ms` (`50.7 ms` DMA) | **`101.3 ms`** | `103.0 ms` | **`30.6×`** | **`1.55×`** *(matches GPU floor)* |

### Exp 3 — Real Unmodified External `openai.AsyncOpenAI` Multi-Turn Coding Agent E2E

Verified end-to-end with standard `openai.AsyncOpenAI(base_url="http://127.0.0.1:8082/v1")` (zero custom headers) running real BF16 `Qwen2.5-7B-Instruct` via `KestrelVLLMProxy` → official `vLLM 0.35.0`:
- **Model emitted real OpenAI `tool_calls`**: `python_math({"expression": "12 * 8192 * 56 / 1024"})`
- **Sandboxed AST execution**: `result=5376.0` (`ok=True`)
- **Final answer**: `"The 12 concurrent 8192-token agents require 5376.0 MiB of KV cache."` (`3,756.0 ms` E2E)

### Honest Scope & Tradeoffs

- **Where Kestrel gives large wins**: Multi-tenant clusters mixing multi-turn Tool-Calling Agents with 1-shot/batch traffic under bounded per-GPU CPU offload pools, and long-context (`5K–32K+`) Agents pausing `> 1 s` on external tools.
- **Where native vLLM `OffloadingConnector` is already sufficient**: Single-tenant deployments with abundant CPU DRAM (zero CPU eviction pressure) and very short contexts or sub-300 ms tools, where reactive CPU reload (`~30–50 ms`) is already small relative to decode time.
- **Overload queuing boundary**: Under extreme GPU compute saturation (`c=3` continuous 7.7K background streams), KV caching eliminates recomputation and PCIe thrashing (`-90.8%` D2H, `+30%` throughput), while remaining tail latency is bounded by GPU compute queueing unless interactive Agent traffic is also assigned a higher scheduling priority than background batch jobs.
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
  --scheduling-policy priority \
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
# Live JSON telemetry:       GET http://127.0.0.1:8080/kestrel/stats
# Live Prometheus metrics:   GET http://127.0.0.1:8080/metrics
```

---

## System Architecture

```mermaid
flowchart TB
    Agent["Any OpenAI SDK / LangGraph / MCP Agent\n(Zero Client Changes · Standard tools / tool_calls / SSE)"] --> Proxy["Kestrel Transparent OpenAI Proxy\n(kestrel proxy :8080 · /metrics · /kestrel/stats)"]
    Noise["Background 1-Shot / Batch Traffic\n(Chat · Summarization · Eval)"] --> Proxy

    subgraph Proxy["Kestrel Tool-RTT Control Plane"]
        direction LR
        Sniff["Zero-Buffer Stream & JSON Sniffer\n(Full-Prefix BLAKE2b ID · SSE Error Passthrough · Idle TTL Sweep)"] --> RTT["Zero-Prior ToolLatencyEstimator\n(Online Per-Tool p25/p50/p90 Quantiles)"]
        RTT --> Prewarm["Predictive GPU Pre-Warmer\n(priority=10 · max_tokens=1 · Early-Return Cancel)"]
        Sniff --> Tag["kv_transfer_params Injector\n(agent_lease TTL · ephemeral gate · release_sessions)"]
    end

    Proxy -- "Standard OpenAI HTTP + kv_transfer_params" --> VLLM["Official Unmodified vLLM V1 (>= 0.35.0)\n(--scheduling-policy priority · FlashAttention · Prefix Caching)"]

    subgraph VLLM["Official vLLM V1 EngineCore"]
        direction LR
        GPU["GPU HBM Paged KV Pool\n(Natural Full VRAM)"] <--> Offload["OffloadingConnector\n(Async CUDA DMA · SharedOffloadRegion)"]
        Offload <--> Policy["Out-of-Tree Plugin:\nKestrelToolAwarePolicy\n(Class 0 Ephemeral/Dead -> Class 1 Normal/Expired -> Class 2 85% Quota + EDF Lease)"]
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
# Reproduce official vLLM 0.35.0 6-stack L4/T4 7B continuous-stream benchmark + real OpenAI Agent E2E
python -m benchmarks.run_vllm_benchmark --out-dir results/vllm_gpu --cpu-offload-gib 3.5 --num-agents 10 --ephemeral-concurrency 1

# Run all 46 unit & integration tests (vLLM plugin, OpenAI proxy, EDF quota, SSE errors, TTL sweep, kernels, pools, APIs)
pytest tests/ -v
```

## Repository Structure

```text
kestrel-serve/
├── src/kestrel/
│   ├── vllm_plugin/
│   │   └── cache_policy.py          # Out-of-tree vLLM V1 CachePolicy (3-tier leases + O(log S) expiry + 85% EDF quota)
│   ├── proxy/
│   │   └── server.py                # Transparent OpenAI Proxy (tools/SSE error passthrough, TTL sweep, /metrics, pre-warm)
│   ├── kv/
│   │   ├── tool_latency.py          # Zero-prior online per-tool RTT quantile + EWMA estimator
│   │   ├── lease_manager.py         # Single-source evaluate_lease_costs() 3-way cost model
│   │   ├── cuda_offload.py          # Standalone coalesced 3-stream CUDA DMA offloader (reference)
│   │   └── radix_pool.py            # O(1) bucketed LRU PagedRadixKVPool + incremental deltas
│   ├── engine/                      # Reference Triton Split-KV/CUDA-Graph Qwen2 engine & cluster simulator
│   ├── decoding/                    # Disk-cached tokenizer + GPU index-select Jump-Forward FSM
│   ├── router/prefix_router.py      # O(|delta|) incremental PrefixAffinityRouter
│   ├── agent/                       # Sandboxed AST math, read-only SQLite & doc tools
│   ├── server/                      # FastAPI control room & simulator server (`kestrel serve`)
│   └── cli.py                       # CLI: `kestrel proxy` [Production] + `serve`/`bench`/`demo` [Reference]
├── benchmarks/
│   ├── run_vllm_benchmark.py        # Official vLLM 0.35.0 6-stack continuous-stream benchmark + real OpenAI E2E
│   ├── run_gpu_benchmark.py         # Reference standalone Triton/CUDA Graph + 3-stream profiler suite
│   └── run_ablation.py              # Discrete-event simulator ablations & 4-worker router benchmark
├── results/
│   ├── vllm_gpu/                    # Verified L4 BF16 7B 6-stack steady-state & overload JSON results
│   └── gpu/                         # Verified T4 standalone Triton/CUDA Graph JSON & 18,880-event Perfetto trace
├── docs/                            # ARCHITECTURE.md and verified GPU & simulator charts
└── tests/                           # 46 tests covering vLLM plugin, OpenAI proxy, kernels, pools & APIs
```

## License

Apache-2.0 — see [`LICENSE`](LICENSE).
