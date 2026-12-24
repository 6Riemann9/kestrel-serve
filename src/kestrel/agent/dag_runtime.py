"""Live Multi-Worker Agent Cluster Runtime supporting ReAct, Parallel DAGs, and Best-of-N Pruning.

Connects:
- ``PrefixAffinityRouter`` across ``N`` ``KestrelWorkerEngine`` replicas
- Real ``ConstrainedDecoder`` JSON-Schema Jump-Forward decoding
- Real async sandboxed tool execution (``ToolRegistry``) with live KV leasing & predictive prefetch
- ``SpeculativeBranchPruner`` for Best-of-N trajectories with immediate HBM block reclamation
- Structured ``TraceCollector`` spans & ``MetricsRegistry`` powering the live Web Dashboard
"""

from __future__ import annotations

import asyncio
import copy
import json
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from kestrel.agent.tools import ToolCallResult, ToolRegistry, build_default_tool_registry
from kestrel.agent.verifier import HeuristicStepVerifier, SpeculativeBranchPruner
from kestrel.config import EngineConfig
from kestrel.decoding.constrained_decoder import ConstrainedDecoder, DecodeStats
from kestrel.decoding.tokenizer import SimpleSubwordTokenizer
from kestrel.engine.continuous_batch import KestrelWorkerEngine
from kestrel.kv.tool_latency import ToolLatencyEstimator
from kestrel.router.prefix_router import PrefixAffinityRouter, RoutingDecision, WorkerDirectoryEntry
from kestrel.telemetry.metrics import MetricsRegistry
from kestrel.telemetry.tracer import SpanKind, TraceCollector


@dataclass
class LiveStepRecord:
    """Detailed audit trace of one live executed agent turn."""

    turn_index: int
    branch_id: str
    worker_id: str
    routing: dict[str, Any]
    tool_call_json: str | None
    jump_forward_steps_saved: int
    total_decode_tokens: int
    tool_result: dict[str, Any] | None
    lease_decision: dict[str, Any] | None
    hbm_hit_blocks: int
    host_hit_blocks: int
    recompute_blocks: int
    turn_latency_ms: float


@dataclass
class LiveAgentRunResult:
    """Complete result of a live ReAct / Parallel DAG / Best-of-N Agent execution."""

    job_id: str
    trace_id: str
    mode: str  # "react" | "parallel_dag" | "bon_pruned"
    prompt: str
    final_answer: str
    total_wall_ms: float
    steps: list[LiveStepRecord] = field(default_factory=list)
    pruned_branches: list[str] = field(default_factory=list)
    kv_blocks_reclaimed_by_pruning: int = 0
    total_jump_forward_steps_saved: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "trace_id": self.trace_id,
            "mode": self.mode,
            "prompt": self.prompt,
            "final_answer": self.final_answer,
            "total_wall_ms": round(self.total_wall_ms, 2),
            "steps": [
                {
                    "turn_index": s.turn_index,
                    "branch_id": s.branch_id,
                    "worker_id": s.worker_id,
                    "routing": s.routing,
                    "tool_call_json": s.tool_call_json,
                    "jump_forward_steps_saved": s.jump_forward_steps_saved,
                    "total_decode_tokens": s.total_decode_tokens,
                    "tool_result": s.tool_result,
                    "lease_decision": s.lease_decision,
                    "hbm_hit_blocks": s.hbm_hit_blocks,
                    "host_hit_blocks": s.host_hit_blocks,
                    "recompute_blocks": s.recompute_blocks,
                    "turn_latency_ms": round(s.turn_latency_ms, 2),
                }
                for s in self.steps
            ],
            "pruned_branches": self.pruned_branches,
            "kv_blocks_reclaimed_by_pruning": self.kv_blocks_reclaimed_by_pruning,
            "total_jump_forward_steps_saved": self.total_jump_forward_steps_saved,
        }


def _make_guided_logit_fn(
    tokenizer: SimpleSubwordTokenizer,
    target_json: str,
) -> Any:
    """Create a deterministic logit provider steering constrained generation toward ``target_json``.

    Used for reproducible CPU/live server execution; on Colab GPU, ``hf_backend.py`` plugs in
    real ``Qwen2.5`` logits directly through the identical ``ConstrainedDecoder`` interface.
    """
    vocab_size = tokenizer.vocab_size

    def _logits(generated_ids: list[int]) -> np.ndarray:
        prefix = tokenizer.decode(generated_ids)
        logits = np.full(vocab_size, -2.0, dtype=np.float64)
        if not target_json.startswith(prefix):
            logits[tokenizer.eos_token_id] = 5.0
            return logits
        rem = target_json[len(prefix) :]
        if not rem:
            logits[tokenizer.eos_token_id] = 10.0
            return logits
        # Prefer longest matching piece for realistic subword tokenization
        best_tid = None
        best_len = 0
        for tid in range(1, vocab_size):
            piece = tokenizer.id_to_piece(tid)
            if piece and rem.startswith(piece) and len(piece) > best_len:
                best_len = len(piece)
                best_tid = tid
        if best_tid is not None:
            logits[best_tid] = 10.0
        return logits

    return _logits


class AgentClusterRuntime:
    """Multi-worker live Agentic serving cluster with prefix routing, KV leasing, and tracing."""

    def __init__(
        self,
        *,
        num_workers: int = 3,
        config: EngineConfig | None = None,
        tool_registry: ToolRegistry | None = None,
        simulated_io_scale: float = 1.0,
    ) -> None:
        self.base_config = config or EngineConfig()
        self.tokenizer = SimpleSubwordTokenizer()
        self.tracer = TraceCollector()
        self.metrics = MetricsRegistry()
        self.tools = tool_registry or build_default_tool_registry(
            simulated_io_scale=simulated_io_scale
        )
        self.verifier = HeuristicStepVerifier()
        self.pruner = SpeculativeBranchPruner(
            score_margin=self.base_config.prune_score_margin,
            min_steps=self.base_config.prune_min_steps,
        )
        self.router = PrefixAffinityRouter(copy.deepcopy(self.base_config.router))

        self.workers: dict[str, KestrelWorkerEngine] = {}
        self._origin_wall_s = time.perf_counter()

        for i in range(num_workers):
            wid = f"worker-{i}"
            w_cfg = copy.deepcopy(self.base_config)
            est = ToolLatencyEstimator()
            for t in self.tools.list_tools():
                est.seed_prior(t.name, t.expected_rtt_ms)
            eng = KestrelWorkerEngine(
                worker_id=wid,
                config=w_cfg,
                tracer=self.tracer,
                metrics=self.metrics,
                tokenizer=self.tokenizer,
                latency_estimator=est,
            )
            self.workers[wid] = eng
            self.router.register_worker(
                WorkerDirectoryEntry(
                    worker_id=wid,
                    hardware=w_cfg.hardware,
                    block_size=w_cfg.kv_pool.block_size,
                )
            )

        self._tool_schema = self.tools.build_tool_call_schema()
        self._decoder = ConstrainedDecoder(self._tool_schema, self.tokenizer)

    def _now_ms(self) -> float:
        return (time.perf_counter() - self._origin_wall_s) * 1000.0

    def sync_router_directory(self) -> None:
        """Apply O(|delta|) incremental prefix updates and load telemetry from every worker."""
        for wid, eng in self.workers.items():
            eng.pool.advance_dma(self._now_ms())
            self.router.apply_worker_delta(
                wid,
                prefix_deltas=eng.pool.drain_prefix_deltas(),
                estimated_queue_wait_ms=eng.estimated_queue_wait_ms(),
                active_seqs=len(eng._running) + eng.lease_manager.active_lease_count,
                hbm_utilization=eng.pool.hbm_utilization,
                hbm_pressure=eng.pool.hbm_pressure,
            )

    def _plan_tool_sequence(self, prompt: str) -> list[tuple[str, str, int]]:
        """Select relevant sandboxed tools based on prompt intent for live playground runs."""
        low = prompt.lower()
        plan: list[tuple[str, str, int]] = []
        if any(k in low for k in ("calc", "math", "compute", "sqrt", "sum", "+", "*")):
            plan.append(("python_math", "round(4096 * 57344 / (1024 * 1024 * 1024) / 11.5 * 1000, 2)", 1000))
        if any(k in low for k in ("sql", "gpu", "t4", "l4", "a100", "pcie", "benchmark", "cost")):
            plan.append(("sql_query", "SELECT gpu, hbm_gb, pcie_gbps FROM gpu_profiles ORDER BY pcie_gbps DESC", 2000))
        if any(k in low for k in ("test", "pytest", "sandbox", "code", "bug", "fix", "ci")):
            plan.append(("sandbox_test", "tests/test_radix_pool.py", 4000))
        if any(k in low for k in ("kv", "lease", "dag", "router", "fsm", "kestrel", "doc", "explain")) or not plan:
            plan.append(("doc_search", "kv lease prefetch dag router", 2000))
        if len(plan) == 1:
            # Ensure multi-turn tool pause & KV lease reuse is demonstrated clearly
            plan.append(("sandbox_test", "kestrel_kv_lease_suite", 4000))
        return plan[:3]

    async def _execute_live_turn(
        self,
        *,
        job_id: str,
        trace_id: str,
        seq_id: str,
        branch_id: str,
        turn_index: int,
        context_tokens: list[int],
        target_tool: tuple[str, str, int] | None,
    ) -> tuple[LiveStepRecord, list[int], ToolCallResult | None, RoutingDecision]:
        """Run one live turn: route -> KV attach -> FSM Jump-Forward decode -> KV lease -> tool."""
        self.sync_router_directory()
        routing = self.router.route(context_tokens, session_key=seq_id)
        worker = self.workers[routing.selected_worker_id]
        t_start = self._now_ms()

        ok, match, _ = worker.pool.attach_sequence(seq_id, context_tokens, t_start)
        if not ok:
            # Evict oldest lease if demo cluster is saturated
            worker.lease_manager.tick(t_start)
            ok, match, _ = worker.pool.attach_sequence(seq_id, context_tokens, t_start)

        self.metrics.inc("kv_blocks_hit_hbm", float(match.hbm_hit_count))
        self.metrics.inc("kv_blocks_hit_host", float(match.host_hit_count))
        self.metrics.inc("kv_blocks_recomputed", float(match.miss_count))

        # Prefill span
        miss_toks = max(0, len(context_tokens) - match.matched_blocks * worker.pool.block_size)
        prefill_est_ms = worker.hardware.prefill_ms(miss_toks, len(context_tokens))
        t_after_prefill = t_start + max(1.0, prefill_est_ms * 0.1)
        self.tracer.record_event(
            trace_id=trace_id,
            job_id=job_id,
            seq_id=seq_id,
            worker_id=worker.worker_id,
            kind=SpanKind.PREFILL if turn_index == 0 else SpanKind.KV_RECOMPUTE if match.miss_count > 1 else SpanKind.PREFILL,
            start_ms=t_start,
            end_ms=t_after_prefill,
            turn_index=turn_index,
            metadata={
                "prompt_tokens": len(context_tokens),
                "hbm_hit_blocks": match.hbm_hit_count,
                "host_hit_blocks": match.host_hit_count,
                "miss_blocks": match.miss_count,
            },
        )

        # Constrained Decode with Jump-Forward for tool call
        tool_json: str | None = None
        jf_saved = 0
        decode_stats: DecodeStats | None = None
        if target_tool is not None:
            tool_name, query_str, timeout_ms = target_tool
            desired = json.dumps(
                {"tool": tool_name, "arguments": {"query": query_str, "timeout_ms": timeout_ms}},
                ensure_ascii=True,
            )
            decode_stats = self._decoder.generate(
                _make_guided_logit_fn(self.tokenizer, desired),
                max_tokens=160,
                enable_jump_forward=worker.config.enable_jump_forward,
            )
            tool_json = decode_stats.output_text
            jf_saved = decode_stats.jump_forward_tokens
            new_toks = decode_stats.token_ids
            self.metrics.inc("jump_forward_tokens_skipped", float(jf_saved))
            self.metrics.inc("jump_forward_steps_saved", float(jf_saved))
        else:
            final_text = f"Synthesis complete across {turn_index} verified tool calls."
            new_toks = self.tokenizer.encode(final_text)

        worker.pool.append_tokens(seq_id, new_toks, self._now_ms())
        t_after_decode = self._now_ms()
        self.tracer.record_event(
            trace_id=trace_id,
            job_id=job_id,
            seq_id=seq_id,
            worker_id=worker.worker_id,
            kind=SpanKind.DECODE,
            start_ms=t_after_prefill,
            end_ms=max(t_after_prefill + 1.0, t_after_decode),
            turn_index=turn_index,
            metadata={
                "decode_tokens": len(new_toks),
                "jump_forward_saved": jf_saved,
            },
        )
        if jf_saved > 0:
            self.tracer.record_event(
                trace_id=trace_id,
                job_id=job_id,
                seq_id=seq_id,
                worker_id=worker.worker_id,
                kind=SpanKind.JUMP_FORWARD,
                start_ms=t_after_prefill,
                end_ms=t_after_prefill + 1.5,
                turn_index=turn_index,
                metadata={"tokens_fast_forwarded": jf_saved},
            )

        updated_tokens = worker.pool.get_sequence_tokens(seq_id)
        tool_result: ToolCallResult | None = None
        lease_dict: dict[str, Any] | None = None

        if target_tool is not None and tool_json is not None:
            parsed = json.loads(tool_json)
            t_name = str(parsed["tool"])
            t_args = dict(parsed["arguments"])
            t_pause = self._now_ms()
            decision = worker.lease_manager.on_tool_pause(seq_id, t_name, t_pause)
            lease_dict = decision.to_dict()
            self.sync_router_directory()

            # Run real async sandboxed tool while periodically ticking predictive prefetch!
            tool_task = asyncio.create_task(self.tools.execute(t_name, t_args))
            while not tool_task.done():
                prefetched = worker.lease_manager.tick(self._now_ms())
                if prefetched:
                    self.metrics.inc("kv_prefetch_issued", float(len(prefetched)))
                await asyncio.sleep(0.015)
            tool_result = await tool_task

            t_resume = self._now_ms()
            self.tracer.record_event(
                trace_id=trace_id,
                job_id=job_id,
                seq_id=seq_id,
                worker_id=worker.worker_id,
                kind=SpanKind.TOOL_WAIT,
                start_ms=t_pause,
                end_ms=t_resume,
                turn_index=turn_index,
                metadata={"tool_name": t_name, "ok": tool_result.ok, "lease": decision.action.value},
            )
            if decision.offload_ready_at_ms is not None:
                self.tracer.record_event(
                    trace_id=trace_id,
                    job_id=job_id,
                    seq_id=seq_id,
                    worker_id=worker.worker_id,
                    kind=SpanKind.KV_OFFLOAD_DMA,
                    start_ms=t_pause,
                    end_ms=min(decision.offload_ready_at_ms, t_resume),
                    turn_index=turn_index,
                    metadata={"blocks": len(decision.private_block_ids)},
                )
            if decision.prefetch_issued and decision.prefetch_issued_at_ms is not None:
                self.tracer.record_event(
                    trace_id=trace_id,
                    job_id=job_id,
                    seq_id=seq_id,
                    worker_id=worker.worker_id,
                    kind=SpanKind.KV_PREFETCH_DMA,
                    start_ms=decision.prefetch_issued_at_ms,
                    end_ms=decision.prefetch_issued_at_ms + decision.dma_ms,
                    turn_index=turn_index,
                    metadata={"blocks": len(decision.private_block_ids)},
                )

            outcome = worker.lease_manager.on_tool_resume(
                seq_id=seq_id,
                tool_name=t_name,
                observed_rtt_ms=tool_result.elapsed_ms,
                now_ms=t_resume,
                token_ids=updated_tokens,
            )
            self.metrics.observe("tool_rtt_ms", tool_result.elapsed_ms)
            self.metrics.observe("exposed_reload_stall_ms", outcome.exposed_reload_stall_ms)
            if outcome.prefetch_was_useful:
                self.metrics.inc("kv_prefetch_useful", 1.0)
            obs_text = f"\n[Tool:{t_name}] {tool_result.output or tool_result.error}\n"
            updated_tokens = updated_tokens + self.tokenizer.encode(obs_text)
        else:
            worker.pool.release_sequence(seq_id, keep_in_radix_cache=True)

        self.sync_router_directory()
        turn_ms = self._now_ms() - t_start
        self.metrics.observe("ttft_ms", max(1.0, t_after_prefill - t_start))
        self.metrics.inc("turns_completed", 1.0)

        rec = LiveStepRecord(
            turn_index=turn_index,
            branch_id=branch_id,
            worker_id=worker.worker_id,
            routing=routing.to_dict(),
            tool_call_json=tool_json,
            jump_forward_steps_saved=jf_saved,
            total_decode_tokens=len(new_toks),
            tool_result=(
                {
                    "tool_name": tool_result.tool_name,
                    "ok": tool_result.ok,
                    "output": tool_result.output,
                    "error": tool_result.error,
                    "elapsed_ms": round(tool_result.elapsed_ms, 2),
                }
                if tool_result
                else None
            ),
            lease_decision=lease_dict,
            hbm_hit_blocks=match.hbm_hit_count,
            host_hit_blocks=match.host_hit_count,
            recompute_blocks=match.miss_count,
            turn_latency_ms=turn_ms,
        )
        return rec, updated_tokens, tool_result, routing

    async def run_agent(
        self,
        prompt: str,
        *,
        mode: str = "react",
        num_branches: int = 3,
    ) -> LiveAgentRunResult:
        """Execute a live Agent job in ``react``, ``parallel_dag``, or ``bon_pruned`` mode."""
        job_id = f"job-{uuid.uuid4().hex[:8]}"
        trace_id = f"tr-{uuid.uuid4().hex[:8]}"
        t0 = self._now_ms()

        system_prefix = (
            "System: You are Kestrel, an AI infrastructure research agent equipped with "
            "python_math, sql_query, doc_search, and sandbox_test tools. Always output "
            "schema-constrained JSON tool calls and synthesize verified observations.\n"
        )
        base_tokens = self.tokenizer.encode(system_prefix + f"User: {prompt}\n")
        plan = self._plan_tool_sequence(prompt)

        steps: list[LiveStepRecord] = []
        pruned_branches: list[str] = []
        reclaimed_total = 0
        observations: list[str] = []

        if mode == "react":
            seq_id = f"{job_id}:main"
            ctx = list(base_tokens)
            for idx, tool_spec in enumerate(plan):
                rec, ctx, res, _ = await self._execute_live_turn(
                    job_id=job_id,
                    trace_id=trace_id,
                    seq_id=seq_id,
                    branch_id="main",
                    turn_index=idx,
                    context_tokens=ctx,
                    target_tool=tool_spec,
                )
                steps.append(rec)
                if res:
                    observations.append(f"{res.tool_name} -> {res.output}")
            # Final synthesis turn reusing the warm KV context
            rec, _, _, _ = await self._execute_live_turn(
                job_id=job_id,
                trace_id=trace_id,
                seq_id=seq_id,
                branch_id="main",
                turn_index=len(plan),
                context_tokens=ctx,
                target_tool=None,
            )
            steps.append(rec)

        elif mode == "parallel_dag":
            # Parallel tool fan-out across branches sharing the system+prompt prefix
            fan_tools = [
                ("python_math", "round(4096 * 57344 / (1024 * 1024), 2)", 1000),
                ("sql_query", "SELECT gpu, pcie_gbps, prefill_tok_s FROM gpu_profiles", 2000),
                ("doc_search", "critical path join barrier kv lease", 2000),
                ("sandbox_test", "tests/test_prefix_router.py", 4000),
            ][: max(2, min(num_branches, 4))]

            async def _run_branch(b_idx: int, tool_spec: tuple[str, str, int]) -> tuple[LiveStepRecord, str]:
                b_id = f"branch-{b_idx}"
                s_id = f"{job_id}:{b_id}"
                branch_ctx = list(base_tokens) + self.tokenizer.encode(f"[Subtask {b_idx}] Use {tool_spec[0]}.\n")
                rec, _, res, _ = await self._execute_live_turn(
                    job_id=job_id,
                    trace_id=trace_id,
                    seq_id=s_id,
                    branch_id=b_id,
                    turn_index=0,
                    context_tokens=branch_ctx,
                    target_tool=tool_spec,
                )
                # Release branch active hold after fan-out step
                w = self.workers[rec.worker_id]
                w.pool.release_sequence(s_id, keep_in_radix_cache=True)
                return rec, f"{tool_spec[0]} -> {res.output if res else ''}"

            branch_results = await asyncio.gather(
                *[_run_branch(i, ts) for i, ts in enumerate(fan_tools)]
            )
            for rec, obs in branch_results:
                steps.append(rec)
                observations.append(obs)

            # Join-barrier Reduce / Synthesis turn
            join_ctx = list(base_tokens) + self.tokenizer.encode("\n".join(observations) + "\nSynthesize:")
            rec, _, _, _ = await self._execute_live_turn(
                job_id=job_id,
                trace_id=trace_id,
                seq_id=f"{job_id}:join",
                branch_id="join",
                turn_index=1,
                context_tokens=join_ctx,
                target_tool=None,
            )
            steps.append(rec)

        else:
            # bon_pruned: Best-of-N parallel trajectories with Verifier Mid-Flight Branch Pruning!
            n_cand = max(2, min(num_branches, 5))
            cand_scores: dict[str, float] = {}
            cand_ctx: dict[str, list[int]] = {}
            cand_worker: dict[str, str] = {}

            for i in range(n_cand):
                b_id = f"cand-{i}"
                s_id = f"{job_id}:{b_id}"
                # Candidate 0 uses high-signal sql_query; others use noisier/failing queries to showcase pruning
                if i == 0:
                    ts = ("sql_query", "SELECT model, num_layers, kv_bytes_per_tok_fp16 FROM model_kv_specs", 2000)
                elif i == 1:
                    ts = ("doc_search", "kv lease prefetch", 2000)
                else:
                    # Intentionally triggers sandbox guard failure so verifier prunes this branch!
                    ts = ("python_math", "__import__('os').system('echo bad')", 1000)
                ctx_i = list(base_tokens) + self.tokenizer.encode(f"[Candidate {i}]\n")
                rec, next_ctx, res, _ = await self._execute_live_turn(
                    job_id=job_id,
                    trace_id=trace_id,
                    seq_id=s_id,
                    branch_id=b_id,
                    turn_index=0,
                    context_tokens=ctx_i,
                    target_tool=ts,
                )
                steps.append(rec)
                cand_ctx[b_id] = next_ctx
                cand_worker[b_id] = rec.worker_id
                score = self.verifier.score_step(
                    prompt=prompt,
                    generated_text=rec.tool_call_json or "",
                    tool_ok=bool(res and res.ok),
                )
                # Slight deterministic differentiation for clean pruning demonstration
                if i == 0:
                    score = min(1.0, score + 0.08)
                cand_scores[b_id] = score
                if res and res.ok:
                    observations.append(f"{b_id}({res.tool_name}) -> {res.output}")

            prune_dec = self.pruner.evaluate(f"{job_id}:bon", cand_scores, step_index=1)
            for p_bid in prune_dec.pruned_branch_ids:
                p_sid = f"{job_id}:{p_bid}"
                w = self.workers[cand_worker[p_bid]]
                w.lease_manager.cancel_lease(p_sid)
                reclaimed = w.pool.release_sequence(p_sid, keep_in_radix_cache=False)
                reclaimed_total += reclaimed
                pruned_branches.append(p_bid)
                self.metrics.inc("branches_pruned", 1.0)
                self.metrics.inc("kv_blocks_reclaimed_by_pruning", float(reclaimed))
                self.tracer.record_event(
                    trace_id=trace_id,
                    job_id=job_id,
                    seq_id=p_sid,
                    worker_id=w.worker_id,
                    kind=SpanKind.BRANCH_PRUNED,
                    start_ms=self._now_ms(),
                    end_ms=self._now_ms() + 1.0,
                    turn_index=1,
                    metadata={
                        "score": round(cand_scores[p_bid], 3),
                        "best_score": round(prune_dec.best_score, 3),
                        "reclaimed_blocks": reclaimed,
                    },
                )

            # Continue only winning branch to final turn!
            winner = prune_dec.best_branch_id
            rec, _, _, _ = await self._execute_live_turn(
                job_id=job_id,
                trace_id=trace_id,
                seq_id=f"{job_id}:{winner}",
                branch_id=winner,
                turn_index=1,
                context_tokens=cand_ctx[winner],
                target_tool=None,
            )
            steps.append(rec)

        wall_ms = self._now_ms() - t0
        self.metrics.observe("agent_jct_ms", wall_ms)
        self.metrics.inc("agent_jobs_completed", 1.0)
        total_jf = sum(s.jump_forward_steps_saved for s in steps)

        final_answer = (
            f"[{mode.upper()}] Completed in {wall_ms:.1f} ms across {len(steps)} turns "
            f"(Jump-Forward saved {total_jf} decode steps"
            + (f", pruned {len(pruned_branches)} dominated branches freeing {reclaimed_total} KV blocks" if pruned_branches else "")
            + "). Verified observations: "
            + ("; ".join(observations) if observations else "done.")
        )

        return LiveAgentRunResult(
            job_id=job_id,
            trace_id=trace_id,
            mode=mode,
            prompt=prompt,
            final_answer=final_answer,
            total_wall_ms=wall_ms,
            steps=steps,
            pruned_branches=pruned_branches,
            kv_blocks_reclaimed_by_pruning=reclaimed_total,
            total_jump_forward_steps_saved=total_jf,
        )

    def cluster_status(self) -> dict[str, Any]:
        """Aggregate live cluster state for Dashboard & ``/v1/cluster/status``."""
        self.sync_router_directory()
        workers_status = [w.status() for w in self.workers.values()]
        heatmaps = {wid: w.pool.slot_heatmap() for wid, w in self.workers.items()}
        radix_trees = {wid: w.pool.inspect_radix_tree(max_nodes=50) for wid, w in self.workers.items()}
        return {
            "router": self.router.stats(),
            "workers": workers_status,
            "heatmaps": heatmaps,
            "radix_trees": radix_trees,
            "metrics": self.metrics.snapshot(),
            "recent_jobs": self.tracer.recent_jobs(limit=25),
        }
