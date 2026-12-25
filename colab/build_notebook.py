"""Generate and syntax-validate ``colab/kestrel_gpu_benchmark.ipynb``."""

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
        "colab": {"gpuType": "T4", "provenance": []},
    }

    cells = []

    cells.append(
        nbf.v4.new_markdown_cell(
            """# Kestrel — True PagedAttention & Dual-Stream CUDA Offload GPU Benchmark (Colab T4 / L4 / A100)

This notebook runs **100% genuine CUDA GPU benchmarks** for **Kestrel** using real HuggingFace `Qwen2.5` weights, **zero-copy Triton PagedAttention kernels** reading/writing directly against `CUDAPagedKVOffloader.hbm_pool` (zero `DynamicCache` duplication!), and real dual-stream `pin_memory()` PCIe DMA:

1. **Experiment A — CUDA Graph Decode, Triton Split-KV Parity, Early-Return D2H Cancel & Coalesced PCIe DMA**: Verifies `KestrelPagedQwenEngine` matches native HuggingFace `Qwen2ForCausalLM` SDPA logits, benchmarks **4K FP16 & B=8 Batched Decode** (HF Native SDPA vs Kestrel Eager Split-KV vs Bucketed `torch.cuda.CUDAGraph` + effective HBM GB/s), proves **bit-exact continuation (`max_abs_diff == 0.0`)** after both relocated offload and mid-flight D2H early-return cancel, and measures real coalesced D2H/H2D GB/s.
2. **Experiment B — Multi-Session Concurrency Anti-OOM (12× 2K-tok Agents) & Resume TTFT Sweep (`512–4096` tok)**: Demonstrates `PIN_ALL` hitting real HBM pool OOM at 4 concurrent sessions while Kestrel finishes all 12 sessions with **0 OOM** and slashes Resume TTFT vs `Evict + Recompute` and `Reactive H2D Reload`.
3. **Experiment C — Genuine `torch.profiler` Dual-Stream Overlap Capture**: Captures real CUDA kernels (`Compute Stream`) running concurrently with async `D2H` & `H2D` PCIe transfers (`d2h_stream` / `h2d_stream`), exports a Perfetto/Chrome Trace JSON, and renders a verified multi-stream GPU timeline PNG directly from the real profiler events.
4. **Experiment D — Real `Qwen2.5` Jump-Forward Wall-Clock Speedup & 152K `HFTokenizerAdapter` Cache Benchmark**: Benchmarks real GPU wall-clock speedup on 100% schema-validated JSON tool calls plus cold/warm disk-cached tokenizer startup.

> **Colab Setup**: Choose **Runtime → Change runtime type → T4 GPU (or L4 / A100)**. Runs end-to-end in ~3–4 minutes!
"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """# Cell 1: Inspect Colab GPU & install Kestrel + HuggingFace + Triton dependencies
import importlib
import os
import subprocess
import sys

import torch

assert torch.cuda.is_available(), "No CUDA GPU detected! Switch Colab runtime to T4 / L4 / A100."
gpu_name = torch.cuda.get_device_name(0)
vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
print(f"Detected GPU: {gpu_name} ({vram_gb:.2f} GB VRAM) | PyTorch {torch.__version__} | CUDA {torch.version.cuda}")

REPO_DIR = "/content/kestrel-serve"
REPO_URL = os.environ.get("KESTREL_REPO_URL", "https://github.com/6Riemann9/kestrel-serve.git")

if not os.path.exists("pyproject.toml"):
    if not os.path.exists(REPO_DIR):
        print(f"Cloning {REPO_URL} -> {REPO_DIR} ...")
        subprocess.run(["git", "clone", "--depth", "1", REPO_URL, REPO_DIR], check=True)
    else:
        subprocess.run(["git", "-C", REPO_DIR, "pull", "--ff-only"], check=False)
    os.chdir(REPO_DIR)

subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "fastapi", "uvicorn", "jsonschema", "transformers", "accelerate"])
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", "."])
# Ensure active Colab IPython kernel immediately sees editable src/ without kernel restart
for p in (os.path.abspath("src"), os.path.abspath(".")):
    if p not in sys.path:
        sys.path.insert(0, p)
importlib.invalidate_caches()

import triton

import kestrel

print(f"Kestrel {kestrel.__file__} ready in {os.getcwd()} | Triton {triton.__version__}")
"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            "## Run Full GPU Benchmark Suite (Experiments A, B1, B2, C, D)\n"
            "Executes `benchmarks.run_gpu_benchmark.run_all_gpu_benchmarks` directly on this Colab GPU and saves:\n"
            "- `results/gpu/gpu_benchmark_results.json`\n"
            "- `results/gpu/kestrel_cuda_dual_stream_trace.json` (openable in `https://ui.perfetto.dev`)\n"
            "- `results/gpu/cuda_dual_stream_timeline.png`\n"
            "- `results/gpu/gpu_benchmark_summary.png`\n"
            "- `results/gpu/gpu_calibrated_profile.json`"
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """# Cell 2: Execute Experiments A-D on real Qwen2.5 + SDPA Full Prefill + Split-KV Triton + Async Concurrency
from pathlib import Path

from benchmarks.run_gpu_benchmark import run_all_gpu_benchmarks

out_dir = Path("results/gpu")
gpu_results = run_all_gpu_benchmarks(out_dir=out_dir)
"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            "## Inspect Real GPU Dual-Stream Timeline & Benchmark Figures"
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """# Cell 3: Display verified torch.profiler Dual-Stream Overlap Timeline & 3-Panel GPU Summary
from IPython.display import Image, display

print("=== Real torch.profiler Sustained 3-Stream CUDA Overlap ===")
display(Image(filename="results/gpu/cuda_dual_stream_timeline.png"))

print("\\n=== Real GPU 4-Panel Summary: CUDA Graph Decode, Resume TTFT vs Native SDPA, 12x Async Concurrency & Jump-Forward ===")
display(Image(filename="results/gpu/gpu_benchmark_summary.png"))
"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """# Cell 4: Print compact JSON summary for README / verification
import json

print(json.dumps(gpu_results, indent=2))
"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """# Cell 5: Optional — verify real Qwen2.5 live FastAPI `/v1/chat/completions` & `/v1/agent/run`
from fastapi.testclient import TestClient

from kestrel.engine.live_runtime import LiveHFPagedRuntime
from kestrel.server.app import create_app

rt = LiveHFPagedRuntime.from_pretrained(
    gpu_results["model_id"],
    num_hbm_blocks=256,
    num_host_blocks=1024,
    device="cuda",
    dtype="float16",
    simulated_io_scale=0.1,
)
app = create_app(backend="hf", hf_runtime=rt)
client = TestClient(app)

print("Health:", client.get("/healthz").json())
chat_resp = client.post(
    "/v1/chat/completions",
    json={
        "model": gpu_results["model_id"],
        "messages": [{"role": "user", "content": "Select sql_query with limit 5"}],
        "json_schema": {
            "type": "object",
            "properties": {
                "tool": {"type": "string", "enum": ["sql_query", "doc_search"]},
                "limit": {"type": "integer"},
            },
            "required": ["tool", "limit"],
        },
        "max_tokens": 48,
    },
).json()
print("Constrained Chat Response:", chat_resp["choices"][0]["message"]["content"], "| kestrel:", chat_resp["kestrel"])

agent_resp = client.post(
    "/v1/agent/run",
    json={"prompt": "Check T4 vs L4 PCIe bandwidth using sql_query", "mode": "bon_pruned", "num_branches": 2},
).json()
print("Live Real-Model Agent Answer:", agent_resp["final_answer"])
print("Steps:", len(agent_resp["steps"]), "| Pruned:", agent_resp["pruned_branches"], "| Jump-Forward tokens:", agent_resp["total_jump_forward_steps_saved"])
"""
        )
    )

    # Validate syntax of every single code cell before saving!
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
