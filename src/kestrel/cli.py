"""Kestrel command-line interface: Production vLLM V1 proxy (`kestrel proxy`) & reference tools."""

from __future__ import annotations

import argparse
import asyncio
import json

import uvicorn

from kestrel.agent.dag_runtime import AgentClusterRuntime
from kestrel.server.app import create_app, run_policy_ablation_matrix


def _cmd_proxy(args: argparse.Namespace) -> None:
    from kestrel.proxy.server import KestrelProxyConfig, create_proxy_app

    cfg = KestrelProxyConfig(
        vllm_base_url=args.vllm_url,
        vllm_base_urls=[u.strip() for u in args.vllm_urls.split(",") if u.strip()]
        if args.vllm_urls
        else [],
        enable_predictive_prefetch=not args.no_prefetch,
        gate_ephemeral_offload=not args.no_ephemeral_gate,
        prefetch_lead_ms=args.prefetch_lead_ms,
        min_prefetch_rtt_ms=args.min_prefetch_rtt_ms,
        min_prefetch_chars=args.min_prefetch_chars,
        default_lease_ttl_s=args.default_lease_ttl_s,
        session_idle_ttl_s=args.session_idle_ttl_s,
        max_backend_imbalance=args.max_backend_imbalance,
        backend_cooldown_s=args.backend_cooldown_s,
    )
    app = create_proxy_app(cfg)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


def _cmd_serve(args: argparse.Namespace) -> None:
    app = create_app(
        num_workers=args.workers,
        hardware_name=args.hardware,
        hbm_blocks_per_worker=args.hbm_blocks,
        backend=args.backend,
        model_id=args.model,
        device=args.device,
        dtype=args.dtype,
        host_blocks=args.host_blocks,
        enable_cuda_graphs=args.cuda_graphs,
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


def _cmd_bench(args: argparse.Namespace) -> None:
    out = run_policy_ablation_matrix(
        scale=args.scale,
        hardware_name=args.hardware,
        hbm_blocks=args.hbm_blocks,
        host_blocks=args.host_blocks,
    )
    print(json.dumps(out, indent=2))


def _cmd_demo(args: argparse.Namespace) -> None:
    async def _run() -> None:
        cluster = AgentClusterRuntime(num_workers=3, simulated_io_scale=0.15)
        for mode, prompt in [
            ("react", "Check T4 vs L4 PCIe bandwidth with sql_query and run sandbox_test."),
            ("parallel_dag", "Parallel research across SQL telemetry, Kestrel docs, and unit tests."),
            ("bon_pruned", "Run Best-of-N verification and prune dominated branches."),
        ]:
            res = await cluster.run_agent(prompt, mode=mode, num_branches=3)
            print(f"\n=== [{mode.upper()}] {res.job_id} ===")
            print(res.final_answer)
            for st in res.steps:
                lease = st.lease_decision["action"] if st.lease_decision else "radix_cached"
                print(
                    f"  Turn {st.turn_index} ({st.branch_id}) -> {st.worker_id} | "
                    f"HBM hit={st.hbm_hit_blocks} | JF saved={st.jump_forward_steps_saved} | "
                    f"lease={lease}"
                )

    asyncio.run(_run())


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="kestrel",
        description="Kestrel: Tool-RTT-Aware Agentic LLM Inference Runtime",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_proxy = sub.add_parser(
        "proxy",
        help="[Production vLLM V1] Transparent OpenAI Tool-RTT Agent Proxy in front of official vllm serve",
    )
    p_proxy.add_argument("--host", default="127.0.0.1")
    p_proxy.add_argument("--port", type=int, default=8080)
    p_proxy.add_argument("--vllm-url", default="http://127.0.0.1:8000")
    p_proxy.add_argument(
        "--vllm-urls",
        default="",
        help="Comma-separated list of vLLM backend URLs for multi-node HRW affinity routing & failover",
    )
    p_proxy.add_argument("--max-backend-imbalance", type=int, default=4)
    p_proxy.add_argument("--backend-cooldown-s", type=float, default=15.0)
    p_proxy.add_argument("--prefetch-lead-ms", type=float, default=220.0)
    p_proxy.add_argument("--min-prefetch-rtt-ms", type=float, default=350.0)
    p_proxy.add_argument("--min-prefetch-chars", type=int, default=4000)
    p_proxy.add_argument("--default-lease-ttl-s", type=float, default=30.0)
    p_proxy.add_argument("--session-idle-ttl-s", type=float, default=600.0)
    p_proxy.add_argument("--no-prefetch", action="store_true")
    p_proxy.add_argument("--no-ephemeral-gate", action="store_true")
    p_proxy.set_defaults(func=_cmd_proxy)

    p_serve = sub.add_parser(
        "serve",
        help="[Research/Reference] Standalone HF/Sim FastAPI server & Telemetry Control Room",
    )
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8080)
    p_serve.add_argument("--backend", choices=["sim", "hf"], default="sim")
    p_serve.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    p_serve.add_argument("--device", default="auto")
    p_serve.add_argument("--dtype", default="auto")
    p_serve.add_argument("--workers", type=int, default=3)
    p_serve.add_argument("--hardware", default="colab-t4-qwen7b")
    p_serve.add_argument("--hbm-blocks", type=int, default=256)
    p_serve.add_argument("--host-blocks", type=int, default=2048)
    p_serve.add_argument(
        "--cuda-graphs",
        action="store_true",
        help="Capture bucketed torch.cuda.CUDAGraph decode steps on CUDA GPUs (--backend hf)",
    )
    p_serve.set_defaults(func=_cmd_serve)

    p_bench = sub.add_parser(
        "bench",
        help="[Research/Reference] Run standalone 5-Policy discrete-event ablation matrix",
    )
    p_bench.add_argument("--scale", choices=["fast", "standard"], default="standard")
    p_bench.add_argument("--hardware", default="colab-t4-qwen7b")
    p_bench.add_argument("--hbm-blocks", type=int, default=640)
    p_bench.add_argument("--host-blocks", type=int, default=4096)
    p_bench.set_defaults(func=_cmd_bench)

    p_demo = sub.add_parser(
        "demo",
        help="[Research/Reference] Run standalone CLI walkthrough of ReAct, DAG, and BoN Pruning",
    )
    p_demo.set_defaults(func=_cmd_demo)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
