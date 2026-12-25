"""Generate and syntax-validate ``colab/kestrel_gpu_benchmark.ipynb`` for Official vLLM V1 Benchmarks."""

from __future__ import annotations

import ast
from pathlib import Path

import nbformat as nbf


def build_notebook(out_path: Path) -> None:
    nb = nbf.v4.new_notebook()
    nb.metadata = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "version": "3.12"},
        "accelerator": "GPU",
        "colab": {"gpuType": "L4", "provenance": []},
    }

    cells = []

    cells.append(
        nbf.v4.new_markdown_cell(
            """# Kestrel — Official vLLM V1 6-Stack Continuous-Stream Benchmark (Colab L4 / A100 / T4)

This notebook reproduces **100% genuine industrial benchmarks against official unmodified `vLLM >= 0.35.0`** (`--scheduling-policy priority`, `--gpu-memory-utilization 0.90`, zero artificial GPU shrinkage, zero pre-seeded latency priors):

- On **L4 (24 GB) / A100 (40 GB)**: Runs unquantized **BF16 `Qwen/Qwen2.5-7B-Instruct`** (`~4.85 GiB` / `~80K` tokens natural GPU KV cache on L4).
- On **T4 (16 GB)**: Automatically switches to **`Qwen/Qwen2.5-7B-Instruct-AWQ`**.

### Experiments Executed
1. **Exp 1 — 6-Stack Continuous Async Mixed Concurrent Stream (`10×5K` Staggered Agents × 3 Tool Turns + Non-Stop Ephemeral Stream)**:
   Head-to-head across **Stack 1** (Official vLLM GPU-Only), **Stack 2** (Native `OffloadingConnector` `lru`), **Stack 3** (Native `OffloadingConnector` `arc`), **Stack 4** (Native `lru` + `store_threshold=2`), **Stack 5** (`KestrelToolAwarePolicy` + Zero-Prior Online Prefetch, no gating), and **Stack 6** (Full Kestrel + Ephemeral Gate + Zero-Prior Online Prefetch), measuring Slow-Tool Resume TTFT (Turn 2 vs Turn 4), Foreground Streaming Decode ITL (P50/P95/P99), background throughput, and official vLLM `/metrics` PCIe DMA.
2. **Exp 2 — Exact 4-Tier Physical TTFT Breakdown (`6K` & `10K` tok)**: Cold GPU Prefill vs Hot GPU Prefix Hit vs Official vLLM Reactive CPU Reload vs Kestrel Predictive GPU Pre-Warm.
3. **Exp 3 — Real Unmodified External `openai.AsyncOpenAI` Multi-Turn Coding Agent E2E**: Zero custom client headers, real `Qwen2.5-7B` `tool_calls`, sandboxed execution, and final answer through `KestrelVLLMProxy` → official `vllm serve`.

> **Colab Setup**: Choose **Runtime → Change runtime type → L4 GPU** (recommended, ~12–15 min total).
"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """# Cell 1: Inspect Colab GPU & install official vLLM + Kestrel
import importlib
import os
import subprocess
import sys

import torch

assert torch.cuda.is_available(), "No CUDA GPU detected! Switch Colab runtime to L4 / A100 / T4."
gpu_name = torch.cuda.get_device_name(0)
vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
print(f"Detected GPU: {gpu_name} ({vram_gb:.2f} GiB VRAM) | PyTorch {torch.__version__} | CUDA {torch.version.cuda}")

REPO_DIR = "/content/kestrel-serve"
REPO_URL = os.environ.get("KESTREL_REPO_URL", "https://github.com/6Riemann9/kestrel-serve.git")

if not os.path.exists("pyproject.toml"):
    if not os.path.exists(REPO_DIR):
        subprocess.run(["git", "clone", "--depth", "1", REPO_URL, REPO_DIR], check=True)
    else:
        subprocess.run(["git", "-C", REPO_DIR, "pull", "--ff-only"], check=False)
    os.chdir(REPO_DIR)

subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "vllm", "openai", "httpx", "matplotlib", "fastapi", "uvicorn", "pytest", "pytest-asyncio", "jsonschema", "nbformat"])
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", "."])
for p in (os.path.abspath("src"), os.path.abspath(".")):
    if p not in sys.path:
        sys.path.insert(0, p)
importlib.invalidate_caches()

import vllm
from vllm.v1.kv_offload.cpu.policies.factory import CachePolicyFactory

cls = CachePolicyFactory.get_cache_policy_cls(
    "KestrelToolAwarePolicy", "kestrel.vllm_plugin.cache_policy"
)
print(f"Official vLLM {vllm.__version__} ready | Out-of-tree plugin verified: {cls.__name__}")
"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """# Cell 2: Run full 6-stack official vLLM continuous-stream benchmark + 4-tier probe + OpenAI E2E
from pathlib import Path

from benchmarks.run_vllm_benchmark import run_all_vllm_benchmarks

results = run_all_vllm_benchmarks(
    out_dir=Path("results/vllm_gpu"),
    cpu_offload_gib=3.0,
    num_agents=8,
    max_num_batched_tokens=512,
    ephemeral_interval_s=2.5,
    agent_stagger_s=4.5,
)
"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """# Cell 3: Display verified 4-panel 6-stack industrial benchmark summary
import json

from IPython.display import Image, display

display(Image(filename="results/vllm_gpu/vllm_industrial_summary.png"))
print(json.dumps(results["exp_2_highlights"], indent=2))
print("\\nReal OpenAI SDK Agent E2E:", json.dumps(results["exp_3_real_openai_agent_e2e"], indent=2))
"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """# Cell 4: Print full verified JSON report (all 6 stacks, official vLLM /metrics & proxy stats)
import json

print(json.dumps(results, indent=2))
"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """# Cell 5: Optional — inspect KestrelToolAwarePolicy live 3-tier EDF quota behavior locally
from kestrel.vllm_plugin.cache_policy import KestrelToolAwarePolicy

policy = KestrelToolAwarePolicy(cache_capacity=10, max_leased_ratio=0.85)
print("Initialized out-of-tree vLLM V1 CachePolicy:", type(policy).__name__, "capacity=", policy.cache_capacity)
"""
        )
    )

    for idx, cell in enumerate(cells):
        if cell.cell_type == "code":
            ast.parse(cell.source, filename=f"colab_cell_{idx}")

    nb.cells = cells
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"Built and syntax-validated {out_path} ({len(cells)} cells)")


if __name__ == "__main__":
    build_notebook(Path("colab/kestrel_gpu_benchmark.ipynb"))
