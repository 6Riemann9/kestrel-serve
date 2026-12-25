# Kestrel — Tool-RTT-Aware KV Offload Policy & Multi-Backend OpenAI Proxy for vLLM V1

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![vLLM V1 Out-of-Tree Plugin](https://img.shields.io/badge/vLLM-V1%200.35.0%20Out--of--Tree%20Plugin-10B981?style=flat-square)](src/kestrel/vllm_plugin/cache_policy.py)
[![OpenAI Tools + SSE + Prometheus](https://img.shields.io/badge/OpenAI-Multi--Backend%20%2B%20SSE%20%2B%20%2Fmetrics-009688?style=flat-square)](src/kestrel/proxy/server.py)
[![Tests](https://img.shields.io/badge/Tests-47%2F47%20Passing-10B981?style=flat-square)](tests/)
[![Open In Colab](https://img.shields.io/badge/Open%20in%20Colab-L4%20%2F%20T4%20vLLM%20Benchmark-F9AB00?style=flat-square&logo=googlecolab&logoColor=black)](https://colab.research.google.com/github/6Riemann9/kestrel-serve/blob/main/colab/kestrel_gpu_benchmark.ipynb)

**Kestrel** is an **out-of-tree vLLM V1 (`>= 0.35.0`) KV offloading policy plugin** (`KestrelToolAwarePolicy`) paired with a **transparent multi-backend OpenAI Tool-RTT proxy & router** (`kestrel proxy`) — requiring **zero fork or patch to vLLM** and **zero changes to external Agent clients** (`openai.AsyncOpenAI`, LangGraph, MCP, coding agents).

### Why vLLM V1's Built-In `LRU`, `ARC`, and `store_threshold=2` Still Fail Multi-Tenant Tool-Calling Agents

When serving an unquantized BF16 7B model (`Qwen/Qwen2.5-7B-Instruct`) on a 24 GB GPU (`NVIDIA L4`), weights consume `~15 GiB` and leave **`4.35–4.86 GiB` (`71.7K–80.9K` tokens)** for GPU KV cache. Under realistic multi-tenant traffic where Coding Agents pause 20–30 s for **real external tools** (`pytest`, AST scans, CI, SQL) alongside an open-loop stream of 1-shot requests, every built-in vLLM `OffloadingConnector` policy hits a structural failure mode (see also our upstream study in [`docs/UPSTREAM_VLLM_RFC.md`](docs/UPSTREAM_VLLM_RFC.md) and zero-dependency reproducer [`examples/vllm_upstream_mre/repro_arc_agent_thrashing.py`](examples/vllm_upstream_mre/repro_arc_agent_thrashing.py)):

1. **Native `LRU` Collapses (`0.0%` CPU reuse, worse than no offload!)**: Ephemeral 1-shot traffic floods the bounded CPU pool while Agents wait on real tools (`18.97 GiB` wasted PCIe D2H writes, `0.0 MiB` H2D reused, `6,461 ms` P95 vs `6,338 ms` GPU-only).
2. **Native `ARC` Suffers Severe T1 Eviction (`0.07×` reuse/write ratio in steady state, `0.0%` under overload)**: Turn 1 of every Agent enters ARC's recency list `T1`, gets evicted by 1-shot traffic before Turn 2 arrives, misses on Turn 2 (`4,497 ms` P50), and struggles to promote into `T2` (`18.59 GiB` D2H burned for only `1.38 GiB` reused).
3. **Native `store_threshold=2` Misses Every Agent's First Tool Pause**: Requiring 2 offers filters 1-shot writes cleanly (`2.31 GiB`), **but also refuses to offload every Agent's Turn 1** — forcing full GPU prefill recomputation on Turn 2 (`4,213 ms` P50) and providing no predictive GPU pre-warming.

### How Kestrel Solves All Three Without Forking vLLM

1. **Out-of-Tree vLLM V1 `CachePolicy` Plugin** ([`kestrel.vllm_plugin.cache_policy:KestrelToolAwarePolicy`](src/kestrel/vllm_plugin/cache_policy.py)): Loaded directly by official `vllm serve` via `cache_policy_module_path` (compatible with both current `kv_transfer_params` and upstream RFC `#53421` / PR `#68333` `kv_hints`):
   - **Class 0 (`ephemeral` / completed dead sessions)**: 1-shot requests and completed sessions released upon `finish_reason="stop"` are always evicted first.
   - **Class 2 Anti-Starvation Quota (`max_leased_ratio=0.85`) + EDF**: Active Tool-Wait Agents are protected from Turn 1, while any leased occupancy above 85% yields excess blocks in **Earliest-Deadline-First (EDF)** order before starving Class 1 normal traffic.
   - **Class 1 (`normal` / lease-expired)**: Lazy O(log S) min-heap expiry sweep prevents crashed-client CPU RAM leaks.
2. **Transparent Multi-Backend OpenAI Tool-RTT Proxy & Router** ([`kestrel.proxy.server`](src/kestrel/proxy/server.py)):
   - **Deterministic Rendezvous (HRW) Multi-Backend Affinity + Stateless Replica Safety**: Supports multiple vLLM backends (`--vllm-urls`). Full-prefix BLAKE2b session IDs + Rendezvous hashing ensure even **multiple stateless Proxy replicas** behind Nginx/ALB deterministically route Turn 1 and Turn 2 of the same Agent to the **exact same vLLM node**, with hotspot load-imbalance spilling (`max_backend_imbalance`) and `502/503/504` circuit-breaker failover.
   - **Zero-Prior Online Tool-RTT Profiling & Predictive Pre-Warming**: Starts completely cold (no pre-seeded priors), guards unseen tools until first real completion, then automatically schedules `priority=10, max_tokens=1` pre-warms for slow tools while skipping fast tools.
   - **Production HTTP Hygiene**: Zero-buffer SSE streaming with true upstream non-200 HTTP error passthrough, client-disconnect cleanup, non-`tools` multi-turn chat protection, idle zombie-session TTL sweeping, and Prometheus `GET /metrics`.

---

## Real GPU Benchmarks Against Official Unmodified vLLM 0.35.0 (`Qwen/Qwen2.5-7B-Instruct` BF16 on NVIDIA L4)

All measurements below ran on an **NVIDIA L4 (`22.03 GiB` VRAM, SM 8.9, PyTorch `2.14.0+cu130`, CUDA `13.0`, Official `vLLM 0.35.0`)** serving **unquantized BF16 `Qwen/Qwen2.5-7B-Instruct`** with **`--gpu-memory-utilization 0.90`**, **`--max-num-batched-tokens 512`**, and **`--scheduling-policy priority`** (**100% full natural GPU VRAM: `4.35–4.86 GiB` / `71.7K–80.9K` GPU KV tokens, zero artificial GPU shrinkage**). Reproducible via [`benchmarks/run_vllm_benchmark.py`](benchmarks/run_vllm_benchmark.py); raw verified JSON checked in at [`results/vllm_gpu/vllm_benchmark_results.json`](results/vllm_gpu/vllm_benchmark_results.json).

![Kestrel Out-of-Tree Plugin & Proxy vs Official vLLM 0.35.0 — Steady-State Real-Tool Stream on NVIDIA L4](docs/assets/vllm_industrial_summary.png)

### Exp 1 — 6-Stack Steady-State Open-Loop Stream (`8 × 5K` Real-Codebase Agents + **Real `pytest`/`git` Subprocess Tools**, Zero `sleep`, Zero Priors)

- **Zero fake prompts & zero `asyncio.sleep`**: Every context is assembled from **61 real Python source files** (this repo + Python stdlib). Slow tool `pytest_suite` executes a **real OS subprocess** running `pytest tests/` + full AST audit (`~24.0 s` natural CPU runtime, `100%` exit code 0 across all 6 stacks); fast tool `git_status` executes a **real `git log` subprocess** (`~3.5 ms`).
- **Open-loop paced ephemeral stream**: One `6,144`-tok real-code audit request every `2.5 s` running non-stop alongside 8 staggered Agents (arriving every `4.5 s`, 3 real `tool_calls` turns each = 24 resumes per stack). All 6 stacks run **official unmodified `vLLM 0.35.0`** (`3.0 GiB` CPU Offload Pool):

| Serving Stack (`NVIDIA L4`, BF16 7B, `3.0 GiB` CPU Pool, `max_batched_tokens=512`, `priority`) | Slow Resume P50 | **Slow Resume P95** | Turn 2 P50 *(1st pytest)* | **Turn 4 P50 *(Online Learned)*** | **Decode ITL P50 / P95** | PCIe D2H Written | **CPU H2D Reused** | Reuse / Write | Bg 1-Shot Throughput |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1. Official `vLLM` (GPU Prefix Cache Only)** | `3,967 ms` | `6,338 ms` | `4,465 ms` | `3,556 ms` | `176 / 681 ms` | `0 MiB` | `0 MiB` | — | `0.289 rps` (`36`) |
| **2. Official `vLLM` + Native Offload (`lru`)** | `3,756 ms` | **`6,461 ms`** | `5,053 ms` | `3,404 ms` | `177 / 689 ms` | `18,967 MiB` | **`0 MiB`** | `0.00×` | `0.286 rps` (`36`) |
| **3. Official `vLLM` + Native Offload (`arc`)** | `3,661 ms` | `5,150 ms` | `4,497 ms` | `1,739 ms` | `176 / 710 ms` | `18,592 MiB` | `1,383 MiB` | `0.07×` | `0.318 rps` (`39`) |
| **4. Official `vLLM` + Native (`lru`, `store_threshold=2`)** | `2,803 ms` | `4,989 ms` | **`4,213 ms`** *(miss)* | `1,180 ms` | `176 / 702 ms` | `2,307 MiB` | `2,240 MiB` | `0.97×` | `0.332 rps` (`41`) |
| **5. `vLLM` + `KestrelToolAwarePolicy` + Online Prefetch** *(no gating)* | **`2,026 ms`** | **`3,553 ms`** | **`3,028 ms`** | **`1,161 ms`** | `173 / 693 ms` | `17,147 MiB` | **`4,991 MiB`** | `0.29×` | **`0.360 rps`** (`44`) |
| **6. `vLLM` + Full Kestrel (`Policy` + Gate + Online Prefetch)** | **`1,690 ms`** | **`3,789 ms`** | **`2,788 ms`** | **`570 ms`** | **`172 / 713 ms`** | **`2,352 MiB`** (**`-87.6%`**) | **`4,701 MiB`** | **`2.00×`** (*`27×` vs ARC*) | **`0.362 rps`** (**`+25%`**) |

> **Candid Engineering Breakdown (No Cherry-Picking)**:
> - **End-to-end wins over every built-in policy**: Compared against official `ARC`, **Full Kestrel** cuts Slow-Tool P50 by **`2.17×`** (`3,661 → 1,690 ms`), Turn 4 P50 by **`3.05×`** (`1,739 → 570 ms`, and **`6.24×`** vs GPU-only / **`5.98×`** vs Native LRU / **`2.07×`** vs `store_threshold=2`, with prefetched agents reaching **`196–243 ms`**), cuts PCIe D2H writes by **`87.6%`** (`18,967 → 2,352 MiB`), lifts PCIe reuse-to-write efficiency from **`0.07×` (ARC) to `2.00×` (`27×`)**, and raises background 1-shot throughput by **`+25%`** (`36 → 44` completed).
> - **100% Zero-Prior Online Learning & Prefetch Readiness**: With zero pre-seeded priors, `KestrelVLLMProxy` learned real `git_status` (`p50 = 10.5 ms` → **0 unnecessary pre-warms**) vs real `pytest_suite` (`p50 = 34.0 s` including shared CPU runner queueing → **`11/11` predictive pre-warms completed before Turn arrival (`100%` hit), `0` failures, `8/8` sessions cleanly released, `0` leaked sessions**).
> - **Why Decode ITL P50 sits at `~172 ms` on L4 (and candid P95 tradeoff)**: On a single L4 (`~3,400 tok/s` BF16 7B prefill rate), a single `512`-token chunked prefill step takes `512 / 3400 = 151 ms` + `~21 ms` decode step = **`172 ms`** physical floor whenever background prefill runs concurrently (down `3.4×` from `588 ms` at default `max_num_batched_tokens=2048`). Kestrel Full slightly improves Decode ITL P50 (`176.4 → 171.9 ms`) while showing a modest `+32 ms` (`+4.7%`) ITL P95 bump (`681 → 713 ms`) during concurrent `priority=10` pre-warms.
> - **Heavy Overload Check (`ephemeral_concurrency=3`, [`results/vllm_gpu/vllm_benchmark_overload_c3.json`](results/vllm_gpu/vllm_benchmark_overload_c3.json))**: Under 3× closed-loop overload, native `ARC` drops all the way to **`0.0 MiB` H2D reuse** (`32.3 GiB` wasted D2H), while Full Kestrel maintains **`5,600 MiB` H2D reuse**, **`-90.8%` D2H**, and **`+30%` background throughput** while `priority=10` pre-warms cleanly yield to saturated `priority=0` queues.

### Exp 2 — Clean Single-Session 4-Tier Physical TTFT Breakdown (Real Codebase Prompts)

| Prompt Length (`Qwen2.5-7B` BF16, `max_batched_tokens=512`) | Cold GPU Prefill (Evicted) | Official vLLM `OffloadingConnector` (Reactive CPU) | **Kestrel Predictive Pre-Warm** | Hot GPU Prefix Hit (Physical Floor) | **Speedup vs Cold** | **Speedup vs Official Reactive CPU** |
|---:|---:|---:|---:|---:|---:|---:|
| **`6,164` tok** (`336 MiB` KV) | `2,190.2 ms` | `137.9 ms` (`30.5 ms` DMA) | **`101.0 ms`** | `105.9 ms` | **`21.7×`** | **`1.37×`** |
| **`10,260` tok** (`560 MiB` KV) | `3,716.8 ms` | `174.4 ms` (`50.8 ms` DMA) | **`117.4 ms`** | `117.7 ms` | **`31.6×`** | **`1.48×`** *(hits GPU floor)* |

### Exp 3 — Real Unmodified External `openai.AsyncOpenAI` Multi-Turn Coding Agent E2E + Live `/metrics`

Verified end-to-end with standard `openai.AsyncOpenAI(base_url="http://127.0.0.1:8082/v1")` (zero custom headers) running real BF16 `Qwen2.5-7B-Instruct` via `KestrelVLLMProxy` → official `vLLM 0.35.0`:
- **Model emitted real OpenAI `tool_calls`**: `python_math({"expression": "12 * 8192 * 56 / 1024"})` → `result=5376.0` (`ok=True`)
- **Final answer**: `"The 12 concurrent 8192-token agents require 5376.0 MiB of KV cache."` (`3,756.2 ms` E2E)
- **Live Prometheus `/metrics` verified**: `kestrel_proxy_prefetches_completed_total 11`, `kestrel_proxy_ephemeral_offloads_gated_total 45`, `kestrel_proxy_active_sessions 0`.

---

## Production Quick Start & Deployment (Docker Compose / Multi-Node vLLM V1)

### Option A: One-Command Docker Compose (`vLLM V1 + Kestrel Proxy + Prometheus`)

```bash
git clone https://github.com/6Riemann9/kestrel-serve.git
cd kestrel-serve/deploy
docker compose up -d
# OpenAI Proxy:   http://127.0.0.1:8080/v1
# Proxy Metrics:  http://127.0.0.1:8080/metrics
# Prometheus UI:  http://127.0.0.1:9090
# Import Grafana dashboard: deploy/grafana-dashboard.json
```

### Option B: Bare-Metal / Multi-Node vLLM Cluster

```bash
pip install -e .
# On GPU hosts (Linux + CUDA), launch official unmodified vllm serve:
vllm serve Qwen/Qwen2.5-7B-Instruct \
  --dtype bfloat16 --max-model-len 16384 --max-num-batched-tokens 512 \
  --gpu-memory-utilization 0.90 --scheduling-policy priority \
  --enable-prefix-caching --enable-auto-tool-choice --tool-call-parser hermes \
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

# Single or multi-node transparent OpenAI Proxy (stateless multi-replica safe via HRW affinity):
kestrel proxy --vllm-urls http://node1:8000,http://node2:8000 --port 8080
```

Any standard OpenAI SDK / LangGraph / MCP agent works unchanged:

```python
from openai import AsyncOpenAI

client = AsyncOpenAI(base_url="http://127.0.0.1:8080/v1", api_key="EMPTY")
# Standard chat.completions.create(..., tools=[...], stream=True)
```

---

## System Architecture

```mermaid
flowchart TB
    Agent["Any OpenAI SDK / LangGraph / MCP Agent\n(Zero Client Changes · Standard tools / tool_calls / SSE)"] --> LB["Load Balancer / Multiple Stateless Proxy Replicas\n(Deterministic Full-Prefix BLAKE2b + Rendezvous HRW Routing)"]
    Noise["Background 1-Shot / Batch Traffic"] --> LB

    subgraph LB["Kestrel Transparent Proxy & Router (kestrel proxy :8080 · /metrics)"]
        direction LR
        Router["Multi-Backend HRW Affinity & Failover\n(Session Pinning · Hotspot Spill · 502/503/504 Cooldown)"]
        Sniff["Zero-Buffer SSE & Error Passthrough\n(Idle TTL Sweep · Non-Tools Multi-Turn Safe)"] --> RTT["Zero-Prior ToolLatencyEstimator\n(Online Per-Tool p25/p50/p90 Quantiles)"]
        RTT --> Prewarm["Predictive GPU Pre-Warmer\n(priority=10 · max_tokens=1 · Pinned Backend)"]
        Sniff --> Tag["kv_transfer_params / kv_hints Injector\n(agent_lease TTL · ephemeral gate · per-node release)"]
    end

    LB -- "Pinned Session Affinity + kv_transfer_params" --> VLLM["Official Unmodified vLLM V1 Cluster (>= 0.35.0)\n(--scheduling-policy priority · --max-num-batched-tokens 512)"]

    subgraph VLLM["Official vLLM V1 EngineCore (Per Node)"]
        direction LR
        GPU["GPU HBM Paged KV Pool\n(Natural Full VRAM)"] <--> Offload["OffloadingConnector\n(Async CUDA DMA · SharedOffloadRegion)"]
        Offload <--> Policy["Out-of-Tree Plugin:\nKestrelToolAwarePolicy\n(Class 0 Ephemeral/Dead -> Class 2 85% EDF Quota -> Class 1 Normal -> Class 2 EDF)"]
    end
```

Full architectural invariants are documented in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md); upstream vLLM RFC data and zero-dependency reproducer are in [`docs/UPSTREAM_VLLM_RFC.md`](docs/UPSTREAM_VLLM_RFC.md) and [`examples/vllm_upstream_mre/repro_arc_agent_thrashing.py`](examples/vllm_upstream_mre/repro_arc_agent_thrashing.py).

---

## Research Reference: Standalone Triton PagedAttention Kernel & Cluster Simulator

In addition to the production vLLM V1 plugin & multi-backend proxy above, this repository preserves our standalone PyTorch/Triton reference implementation and discrete-event simulator used to study low-level 3-stream CUDA overlap, Split-KV FlashDecoding, CUDA Graph capture, and multi-worker prefix routing:

- **Standalone Triton + CUDA Graph Qwen2 Engine** ([`src/kestrel/engine/paged_qwen.py`](src/kestrel/engine/paged_qwen.py), [`benchmarks/run_gpu_benchmark.py`](benchmarks/run_gpu_benchmark.py), [`results/gpu/`](results/gpu/)): Verified on NVIDIA Tesla T4 (`Qwen2.5-1.5B-Instruct` FP16):
  - Sustained 4-round `torch.profiler` 3-stream overlap (`Compute ∥ D2H ∥ H2D`): **`99.32%`** across `18,880` GPU events and `92` DMA ops ([Perfetto trace](results/gpu/kestrel_cuda_dual_stream_trace.json.gz), [timeline chart](docs/assets/cuda_dual_stream_timeline.png)).
  - Bucketed `torch.cuda.CUDAGraph` 4K decode (`20.47 ms`, `156.5 GB/s`, `0.0` diff vs eager) & live in-flight D2H early-return cancel (`bit_diff = 0.0`, `0` leaked host slots).
- **Discrete-Event Multi-Worker Simulator** (`kestrel serve --backend sim`, [`benchmarks/run_ablation.py`](benchmarks/run_ablation.py), [`results/ablation_results.json`](results/ablation_results.json)): 5-policy KV lease ablation (`1.96×` P95 JCT vs `EVICT`), 32B pure KV tiering (`-43.2%` exposed reload), and 4-real-worker `O(|delta|)` `PrefixAffinityRouter` (`1.56×` P95 vs prefix Consistent-Hash).

---

## Reproducing Benchmarks & Tests

```bash
# Reproduce official vLLM 0.35.0 6-stack steady-state real-tool benchmark + OpenAI E2E
python -m benchmarks.run_vllm_benchmark --out-dir results/vllm_gpu --cpu-offload-gib 3.0 --num-agents 8 --max-num-batched-tokens 512

# Reproduce built-in vLLM ARC / LRU thrashing with ZERO Kestrel dependency (for upstream vLLM issues)
python examples/vllm_upstream_mre/repro_arc_agent_thrashing.py --policy-label native-arc

# Run all 47 unit & integration tests (multi-backend HRW routing, failover, EDF quota, SSE errors, TTL sweep, kernels)
pytest tests/ -v
```

## Repository Structure

```text
kestrel-serve/
├── Dockerfile                       # Production slim container for `kestrel proxy`
├── deploy/
│   ├── docker-compose.yml           # One-command vLLM V1 + KestrelToolAwarePolicy + Proxy + Prometheus
│   ├── prometheus.yml               # Dual scrape config (vLLM :8000 + Kestrel Proxy :8080)
│   └── grafana-dashboard.json       # Ready-to-import Grafana dashboard for KV offload & tool RTT telemetry
├── examples/vllm_upstream_mre/
│   └── repro_arc_agent_thrashing.py # Zero-dependency MRE reproducing official vLLM LRU/ARC Agent thrashing
├── src/kestrel/
│   ├── vllm_plugin/cache_policy.py  # Out-of-tree vLLM V1 CachePolicy (3-tier leases + O(log S) expiry + 85% EDF quota)
│   ├── proxy/server.py              # Multi-backend HRW Affinity Proxy (SSE errors, TTL sweep, failover, /metrics, pre-warm)
│   ├── kv/tool_latency.py           # Zero-prior online per-tool RTT quantile + EWMA estimator
│   ├── cli.py                       # CLI: `kestrel proxy` [Production] + `serve`/`bench`/`demo` [Reference]
│   └── engine/, decoding/, ...      # Standalone Triton/CUDA-Graph reference engine & discrete-event simulator
├── benchmarks/
│   ├── run_vllm_benchmark.py        # Official vLLM 0.35.0 6-stack steady-state real-tool benchmark + OpenAI E2E
│   └── run_gpu_benchmark.py, ...    # Reference standalone Triton/CUDA Graph & simulator suites
├── results/vllm_gpu/                # Verified L4 BF16 7B 6-stack steady-state & overload JSON results
├── docs/                            # ARCHITECTURE.md, UPSTREAM_VLLM_RFC.md & verified GPU charts
└── tests/                           # 47 tests covering vLLM plugin, multi-backend proxy, kernels, pools & APIs
```

## License

Apache-2.0 — see [`LICENSE`](LICENSE).
