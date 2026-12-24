"""Discrete-Event Continuous-Batching & Chunked-Prefill Agentic Worker Simulator.

Explicitly models single-GPU continuous batching calibrated to ``HardwareProfile`` for
multi-policy and multi-worker cluster scheduling studies (for real CUDA PyTorch execution
with PagedAttention KV pools, see ``kestrel.engine.paged_qwen``).

Integrates:
- ``PagedRadixKVPool`` (Tier-1 HBM + Tier-2 Host Pinned DRAM + CoW Forking)
- ``KVLeaseManager`` (Tool-RTT-Aware PIN / OFFLOAD+PREFETCH / EVICT)
- ``CriticalPathDAGScheduler`` (Critical-path + join-barrier straggler + prefix locality)
- ``ConstrainedDecoder`` (Single-path DFA Jump-Forward savings with explicit prefill cost)
- Mid-flight Speculative Branch Pruning with explicit Step Verifier forward-pass latency
- Full structured ``TraceCollector`` spans + Prometheus ``MetricsRegistry``
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any

from kestrel.config import EngineConfig, LeasePolicyMode
from kestrel.decoding.constrained_decoder import ConstrainedDecoder
from kestrel.decoding.tokenizer import SimpleSubwordTokenizer
from kestrel.engine.scheduler import AgentTurnRequest, CriticalPathDAGScheduler
from kestrel.kv.lease_manager import KVLeaseManager, LeaseAction, LeaseDecision
from kestrel.kv.radix_pool import PagedRadixKVPool
from kestrel.kv.tool_latency import ToolLatencyEstimator
from kestrel.telemetry.metrics import MetricsRegistry
from kestrel.telemetry.tracer import SpanKind, TraceCollector


@dataclass
class AgentStepSpec:
    """Declarative specification of one LLM turn (+ optional tool call) in an agent trajectory."""

    prompt_delta_tokens: list[int]  # New tokens appended after previous turn/tool result
    decode_tokens: int
    tool_name: str | None = None
    tool_rtt_ms: float = 0.0
    tool_result_tokens: list[int] = field(default_factory=list)
    has_structured_tool_call: bool = False
    tool_schema: dict[str, Any] | None = None
    verifier_score_after_turn: float = 1.0  # Used for Best-of-N speculative branch pruning


@dataclass
class AgentBranchSpec:
    """One sequential trajectory branch inside an Agent DAG job."""

    branch_id: str
    shared_prefix_tokens: list[int]
    steps: list[AgentStepSpec]
    barrier_id: str | None = None
    branch_group_id: str | None = None  # Non-None for Best-of-N prunable sibling groups


@dataclass
class AgentJobSpec:
    """Complete Agentic Job (ReAct loop, parallel Tool Fan-out DAG, or Best-of-N search)."""

    job_id: str
    workload_type: str  # "react_coding" | "parallel_dag" | "bon_verifier" | "chat"
    arrival_ms: float
    deadline_ms: float
    branches: list[AgentBranchSpec]
    join_synthesis_step: AgentStepSpec | None = None  # Final reduce turn after parallel fan-in


@dataclass
class TurnExecutionResult:
    """Detailed latency & KV reuse report for one completed LLM turn."""

    job_id: str
    seq_id: str
    turn_index: int
    worker_id: str
    queue_wait_ms: float
    exposed_reload_ms: float
    prefill_ms: float
    decode_ms: float
    ttft_ms: float
    tpot_ms: float
    hbm_hit_blocks: int
    host_hit_blocks: int
    recompute_blocks: int
    jump_forward_steps_saved: int
    pruned: bool = False


@dataclass
class _PausedToolWait:
    job: AgentJobSpec
    branch: AgentBranchSpec
    seq_id: str
    trace_id: str
    next_step_idx: int
    accumulated_tokens: list[int]
    tool_name: str
    pause_started_ms: float
    tool_ready_at_ms: float
    observed_rtt_ms: float
    lease_decision: LeaseDecision


class KestrelWorkerEngine:
    """Single-GPU continuous-batching inference worker with tiered KV leasing."""

    def __init__(
        self,
        worker_id: str,
        config: EngineConfig,
        *,
        tracer: TraceCollector | None = None,
        metrics: MetricsRegistry | None = None,
        tokenizer: SimpleSubwordTokenizer | None = None,
        latency_estimator: ToolLatencyEstimator | None = None,
    ) -> None:
        self.worker_id = worker_id
        self.config = config
        self.hardware = config.hardware
        self.tokenizer = tokenizer or SimpleSubwordTokenizer()
        self.pool = PagedRadixKVPool(config.kv_pool)
        self.latency_estimator = latency_estimator or ToolLatencyEstimator()
        self.lease_manager = KVLeaseManager(
            self.pool, self.hardware, config.lease, self.latency_estimator
        )
        self.scheduler = CriticalPathDAGScheduler(config.scheduler)
        self.metrics = metrics or MetricsRegistry()
        self.tracer = tracer or TraceCollector()

        # Pre-compiled Jump-Forward ratio cache by schema signature: (ratio, jf_events_per_path)
        self._schema_jf_ratio_cache: dict[str, tuple[float, int]] = {}

        # Live runtime queues & job state
        self.clock_ms: float = 0.0
        self._waiting: list[AgentTurnRequest] = []
        self._running: list[AgentTurnRequest] = []
        self._paused_tools: dict[str, _PausedToolWait] = {}

        # Job & barrier tracking
        self._jobs: dict[str, AgentJobSpec] = {}
        self._job_traces: dict[str, str] = {}
        self._job_start_ms: dict[str, float] = {}
        self._job_completed_ms: dict[str, float] = {}
        self._barrier_totals: dict[str, int] = {}
        self._barrier_done: dict[str, int] = {}
        self._barrier_outputs: dict[str, list[int]] = {}
        self._branch_scores: dict[str, dict[str, float]] = {}  # group_id -> {seq_id: score}
        self._pruned_seqs: set[str] = set()
        self._job_branch_specs: dict[str, tuple[AgentJobSpec, AgentBranchSpec, int, list[int]]] = {}

        self.completed_turns: list[TurnExecutionResult] = []
        self.completed_job_jcts: dict[str, float] = {}

    # ------------------------------------------------------------------
    # Jump-Forward Deterministic Savings Computation (Single Valid Path)
    # ------------------------------------------------------------------
    def _estimate_jump_forward_savings(
        self, decode_tokens: int, schema: dict[str, Any] | None
    ) -> tuple[int, int, int]:
        """Estimate Jump-Forward skipped tokens on ONE complete valid DFA output path.

        Unlike summing all mutually exclusive enum branches across the DFA, this walks
        a single deterministic representative valid JSON output from ``start_state`` to
        an accepting state and computes the true fraction of forced syntax tokens.

        Returns ``(saved_tokens, decode_steps_saved, jump_events)``.
        """
        if not self.config.enable_jump_forward or decode_tokens <= 4:
            return 0, 0, 0
        if schema is None:
            ratio, jf_events = 0.36, 3
        else:
            sig = repr(sorted(schema.items()))
            cached = self._schema_jf_ratio_cache.get(sig)
            if cached is None:
                decoder = ConstrainedDecoder(schema, self.tokenizer)
                state = decoder.dfa.start_state
                path_total_tokens = 0
                path_forced_tokens = 0
                path_jf_events = 0
                in_free_span_steps = 0
                max_walk = 256

                for _ in range(max_walk):
                    if decoder.dfa.is_accepting(state) and not decoder.dfa.transitions.get(state):
                        break
                    jf = decoder.try_jump_forward(state)
                    if jf.jumped and jf.forced_token_ids:
                        path_forced_tokens += len(jf.forced_token_ids)
                        path_total_tokens += len(jf.forced_token_ids)
                        path_jf_events += 1
                        state = jf.new_state
                        in_free_span_steps = 0
                        continue

                    edges = decoder.dfa.transitions.get(state, {})
                    if not edges:
                        break
                    # Walk representative non-trivial free content (e.g., 6 chars inside a string
                    # or 3 digits inside a number) before taking the closing delimiter, so the
                    # deterministic syntax ratio reflects realistic tool calls rather than empty "".
                    chosen_ch: str | None = None
                    if '"' in edges and len(edges) > 20:
                        if in_free_span_steps >= 6:
                            chosen_ch = '"'
                        else:
                            chosen_ch = next((c for c in "query01" if c in edges), sorted(edges)[0])
                    elif any(c in edges for c in (",", "}", "]")) and any(c.isdigit() for c in edges):
                        if in_free_span_steps >= 3:
                            chosen_ch = next(c for c in (",", "}", "]") if c in edges)
                        else:
                            chosen_ch = next(c for c in "2501" if c in edges)
                    else:
                        # Enum / boolean / key start: pick lexicographically first valid branch
                        chosen_ch = sorted(edges)[0]

                    nxt = decoder.dfa.step_char(state, chosen_ch)
                    if nxt is None:
                        break
                    state = nxt
                    path_total_tokens += 1
                    in_free_span_steps += 1

                ratio = min(0.65, path_forced_tokens / max(path_total_tokens, 1))
                cached = (ratio, max(1, path_jf_events))
                self._schema_jf_ratio_cache[sig] = cached

            ratio, jf_events = cached

        saved_tokens = min(decode_tokens - 2, max(0, int(round(decode_tokens * ratio))))
        # Each Jump-Forward span still requires 1 batched prefill forward call (charged in iter_ms),
        # so the net serial decode steps eliminated is saved_tokens - jf_events (clamped >= 0).
        eff_events = min(jf_events, max(1, saved_tokens // 2)) if saved_tokens > 0 else 0
        steps_saved = max(0, saved_tokens - eff_events)
        return saved_tokens, steps_saved, eff_events

    # ------------------------------------------------------------------
    # Job Submission (Discrete-Event & Live Cluster Execution)
    # ------------------------------------------------------------------
    def submit_job(self, job: AgentJobSpec) -> None:
        """Enqueue all initial branches of an AgentJobSpec into the worker."""
        trace_id = f"tr-{uuid.uuid4().hex[:8]}"
        self._jobs[job.job_id] = job
        self._job_traces[job.job_id] = trace_id
        self._job_start_ms[job.job_id] = job.arrival_ms

        # Initialize join barrier counts
        barrier_counts: dict[str, int] = {}
        for br in job.branches:
            if br.barrier_id:
                barrier_counts[br.barrier_id] = barrier_counts.get(br.barrier_id, 0) + 1
        for bid, cnt in barrier_counts.items():
            self._barrier_totals[bid] = cnt
            self._barrier_done[bid] = 0
            self._barrier_outputs[bid] = []

        for br in job.branches:
            if not br.steps:
                continue
            seq_id = f"{job.job_id}:{br.branch_id}"
            step0 = br.steps[0]
            tokens = list(br.shared_prefix_tokens) + list(step0.prompt_delta_tokens)
            cp_rem = self._remaining_critical_path_ms(job, br, 0)
            req = AgentTurnRequest(
                job_id=job.job_id,
                seq_id=seq_id,
                trace_id=trace_id,
                turn_index=0,
                token_ids=tokens,
                decode_tokens_target=step0.decode_tokens,
                arrival_ms=job.arrival_ms,
                critical_path_remaining_ms=cp_rem,
                deadline_slack_ms=max(100.0, job.deadline_ms - job.arrival_ms),
                barrier_id=br.barrier_id,
                barrier_siblings_total=barrier_counts.get(br.barrier_id or "", 1),
                barrier_siblings_done=0,
                branch_group_id=br.branch_group_id,
                branch_score=step0.verifier_score_after_turn,
                has_structured_tool_call=step0.has_structured_tool_call,
                tool_schema=step0.tool_schema,
                next_tool_name=step0.tool_name,
                next_tool_rtt_ms=step0.tool_rtt_ms,
                next_tool_result_tokens=list(step0.tool_result_tokens),
                is_final_turn=(len(br.steps) == 1),
            )
            self._job_branch_specs[seq_id] = (job, br, 0, tokens)
            self._waiting.append(req)

    def _remaining_critical_path_ms(
        self, job: AgentJobSpec, branch: AgentBranchSpec, from_step_idx: int
    ) -> float:
        rem = 0.0
        for s in branch.steps[from_step_idx:]:
            rem += self.hardware.prefill_ms(len(s.prompt_delta_tokens) + 64)
            rem += s.decode_tokens * self.hardware.decode_base_ms
            rem += s.tool_rtt_ms
        if job.join_synthesis_step is not None:
            rem += self.hardware.prefill_ms(len(job.join_synthesis_step.prompt_delta_tokens) + 256)
            rem += job.join_synthesis_step.decode_tokens * self.hardware.decode_base_ms
        return rem

    # ------------------------------------------------------------------
    # Speculative Branch Pruning (Verifier-Guided Early Cancel)
    # ------------------------------------------------------------------
    def _maybe_prune_sibling_branches(
        self, group_id: str, now_ms: float
    ) -> list[str]:
        """Cancel dominated Best-of-N branches and immediately reclaim their KV blocks."""
        if not self.config.enable_branch_pruning:
            return []
        scores = self._branch_scores.get(group_id)
        if not scores or len(scores) < 2:
            return []
        best_score = max(scores.values())
        pruned_now: list[str] = []

        for seq_id, sc in list(scores.items()):
            if seq_id in self._pruned_seqs:
                continue
            if (best_score - sc) >= self.config.prune_score_margin:
                self._pruned_seqs.add(seq_id)
                pruned_now.append(seq_id)

                # Cancel from waiting queue
                self._waiting = [r for r in self._waiting if r.seq_id != seq_id]
                # Cancel from paused tools + cancel lease + immediately free HBM/Host blocks
                paused = self._paused_tools.pop(seq_id, None)
                self.lease_manager.cancel_lease(seq_id)
                reclaimed = self.pool.release_sequence(seq_id, keep_in_radix_cache=False)

                saved_toks = 0
                job_id = seq_id.split(":", 1)[0]
                trace_id = self._job_traces.get(job_id, "tr-prune")
                if paused is not None:
                    for rem_step in paused.branch.steps[paused.next_step_idx :]:
                        saved_toks += len(rem_step.prompt_delta_tokens) + rem_step.decode_tokens
                    # Count barrier completion so parent doesn't deadlock waiting on pruned branch!
                    if paused.branch.barrier_id:
                        self._mark_barrier_branch_finished(paused.job, paused.branch, [], now_ms)
                else:
                    info = self._job_branch_specs.get(seq_id)
                    if info is not None:
                        job_obj, br_obj, st_idx, _ = info
                        for rem_step in br_obj.steps[st_idx + 1 :]:
                            saved_toks += len(rem_step.prompt_delta_tokens) + rem_step.decode_tokens
                        if br_obj.barrier_id:
                            self._mark_barrier_branch_finished(job_obj, br_obj, [], now_ms)

                self.metrics.inc("branches_pruned", 1.0)
                self.metrics.inc("kv_blocks_reclaimed_by_pruning", float(reclaimed))
                self.metrics.inc("tokens_saved_by_pruning", float(max(saved_toks, 1)))
                self.tracer.record_event(
                    trace_id=trace_id,
                    job_id=job_id,
                    seq_id=seq_id,
                    worker_id=self.worker_id,
                    kind=SpanKind.BRANCH_PRUNED,
                    start_ms=now_ms,
                    end_ms=now_ms + 0.5,
                    metadata={
                        "group_id": group_id,
                        "branch_score": round(sc, 3),
                        "best_score": round(best_score, 3),
                        "reclaimed_blocks": reclaimed,
                        "tokens_saved": saved_toks,
                    },
                )
        return pruned_now

    # ------------------------------------------------------------------
    # Barrier Completion & Join Synthesis Spawning
    # ------------------------------------------------------------------
    def _mark_barrier_branch_finished(
        self,
        job: AgentJobSpec,
        branch: AgentBranchSpec,
        output_tokens: list[int],
        now_ms: float,
    ) -> None:
        bid = branch.barrier_id
        if not bid:
            self._check_job_completion(job, now_ms)
            return

        self._barrier_done[bid] = self._barrier_done.get(bid, 0) + 1
        self._barrier_outputs.setdefault(bid, []).extend(output_tokens[:32])

        # Propagate updated barrier progress to waiting sibling stragglers!
        done_cnt = self._barrier_done[bid]
        for req in self._waiting:
            if req.barrier_id == bid:
                req.barrier_siblings_done = done_cnt

        if done_cnt >= self._barrier_totals.get(bid, 1):
            if job.join_synthesis_step is not None:
                syn = job.join_synthesis_step
                # Spawn final Reduce / Synthesis turn reusing the job's shared prefix!
                syn_seq_id = f"{job.job_id}:join_synthesis"
                if syn_seq_id not in self._job_branch_specs:
                    prefix = list(job.branches[0].shared_prefix_tokens) if job.branches else []
                    syn_tokens = prefix + self._barrier_outputs[bid] + list(syn.prompt_delta_tokens)
                    syn_br = AgentBranchSpec(
                        branch_id="join_synthesis",
                        shared_prefix_tokens=prefix,
                        steps=[syn],
                    )
                    req = AgentTurnRequest(
                        job_id=job.job_id,
                        seq_id=syn_seq_id,
                        trace_id=self._job_traces[job.job_id],
                        turn_index=len(branch.steps),
                        token_ids=syn_tokens,
                        decode_tokens_target=syn.decode_tokens,
                        arrival_ms=now_ms,
                        critical_path_remaining_ms=syn.decode_tokens * self.hardware.decode_base_ms + 80.0,
                        deadline_slack_ms=max(100.0, job.deadline_ms - now_ms),
                        has_structured_tool_call=syn.has_structured_tool_call,
                        tool_schema=syn.tool_schema,
                        is_final_turn=True,
                    )
                    self._job_branch_specs[syn_seq_id] = (job, syn_br, 0, syn_tokens)
                    self._waiting.append(req)
            else:
                self._check_job_completion(job, now_ms)

    def _check_job_completion(self, job: AgentJobSpec, now_ms: float) -> None:
        if job.job_id in self._job_completed_ms:
            return
        # Job is complete if no waiting, running, or paused sequences remain for job_id
        has_active = any(r.job_id == job.job_id for r in self._waiting) or any(
            r.job_id == job.job_id for r in self._running
        ) or any(p.job.job_id == job.job_id for p in self._paused_tools.values())
        if not has_active:
            self._job_completed_ms[job.job_id] = now_ms
            jct = max(0.0, now_ms - self._job_start_ms[job.job_id])
            self.completed_job_jcts[job.job_id] = jct
            self.metrics.observe("agent_jct_ms", jct)
            self.metrics.inc("agent_jobs_completed", 1.0)

    # ------------------------------------------------------------------
    # Event-Driven Continuous Batching Simulation Loop
    # ------------------------------------------------------------------
    def _resume_ready_tools(self, now_ms: float) -> None:
        """Resume any paused tool calls whose tool execution finished by ``now_ms``."""
        ready_keys = [
            seq_id
            for seq_id, p in self._paused_tools.items()
            if p.tool_ready_at_ms <= now_ms
        ]
        ready_keys.sort(key=lambda k: self._paused_tools[k].tool_ready_at_ms)

        for seq_id in ready_keys:
            p = self._paused_tools.pop(seq_id)
            if seq_id in self._pruned_seqs:
                continue

            # Record tool-wait span
            self.tracer.record_event(
                trace_id=p.trace_id,
                job_id=p.job.job_id,
                seq_id=seq_id,
                worker_id=self.worker_id,
                kind=SpanKind.TOOL_WAIT,
                start_ms=p.pause_started_ms,
                end_ms=p.tool_ready_at_ms,
                turn_index=p.next_step_idx - 1,
                metadata={
                    "tool_name": p.tool_name,
                    "rtt_ms": round(p.observed_rtt_ms, 2),
                    "lease_action": p.lease_decision.action.value,
                },
            )
            # Record offload DMA span if D2H offload occurred
            if p.lease_decision.offload_ready_at_ms is not None:
                self.tracer.record_event(
                    trace_id=p.trace_id,
                    job_id=p.job.job_id,
                    seq_id=seq_id,
                    worker_id=self.worker_id,
                    kind=SpanKind.KV_OFFLOAD_DMA,
                    start_ms=p.pause_started_ms,
                    end_ms=min(p.lease_decision.offload_ready_at_ms, p.tool_ready_at_ms),
                    turn_index=p.next_step_idx - 1,
                    metadata={"blocks": len(p.lease_decision.private_block_ids)},
                )
            # Record predictive prefetch DMA span if H2D prefetch fired during tool pause
            if p.lease_decision.prefetch_issued and p.lease_decision.prefetch_issued_at_ms is not None:
                pf_end = p.lease_decision.prefetch_issued_at_ms + p.lease_decision.dma_ms
                self.tracer.record_event(
                    trace_id=p.trace_id,
                    job_id=p.job.job_id,
                    seq_id=seq_id,
                    worker_id=self.worker_id,
                    kind=SpanKind.KV_PREFETCH_DMA,
                    start_ms=p.lease_decision.prefetch_issued_at_ms,
                    end_ms=pf_end,
                    turn_index=p.next_step_idx - 1,
                    metadata={"blocks": len(p.lease_decision.private_block_ids)},
                )

            outcome = self.lease_manager.on_tool_resume(
                seq_id=seq_id,
                tool_name=p.tool_name,
                observed_rtt_ms=p.observed_rtt_ms,
                now_ms=p.tool_ready_at_ms,
                token_ids=p.accumulated_tokens,
            )
            self.metrics.observe("tool_rtt_ms", p.observed_rtt_ms)
            self.metrics.observe("exposed_reload_stall_ms", outcome.exposed_reload_stall_ms)
            if outcome.prefetch_was_useful:
                self.metrics.inc("kv_prefetch_useful", 1.0)
            if outcome.prefetch_was_wasted:
                self.metrics.inc("kv_prefetch_wasted", 1.0)

            step = p.branch.steps[p.next_step_idx]
            new_tokens = list(p.accumulated_tokens) + list(step.prompt_delta_tokens)
            cp_rem = self._remaining_critical_path_ms(p.job, p.branch, p.next_step_idx)
            bid = p.branch.barrier_id
            req = AgentTurnRequest(
                job_id=p.job.job_id,
                seq_id=seq_id,
                trace_id=p.trace_id,
                turn_index=p.next_step_idx,
                token_ids=new_tokens,
                decode_tokens_target=step.decode_tokens,
                arrival_ms=p.tool_ready_at_ms,
                critical_path_remaining_ms=cp_rem,
                deadline_slack_ms=max(80.0, p.job.deadline_ms - p.tool_ready_at_ms),
                barrier_id=bid,
                barrier_siblings_total=self._barrier_totals.get(bid or "", 1),
                barrier_siblings_done=self._barrier_done.get(bid or "", 0),
                branch_group_id=p.branch.branch_group_id,
                branch_score=step.verifier_score_after_turn,
                has_structured_tool_call=step.has_structured_tool_call,
                tool_schema=step.tool_schema,
                next_tool_name=step.tool_name,
                next_tool_rtt_ms=step.tool_rtt_ms,
                next_tool_result_tokens=list(step.tool_result_tokens),
                is_final_turn=(p.next_step_idx == len(p.branch.steps) - 1),
                pending_reload_ms=outcome.exposed_reload_stall_ms,
                total_exposed_reload_ms=outcome.exposed_reload_stall_ms,
            )
            self._job_branch_specs[seq_id] = (p.job, p.branch, p.next_step_idx, new_tokens)
            self._waiting.append(req)

    def _next_wakeup_time(self) -> float | None:
        times: list[float] = []
        for req in self._waiting:
            if req.arrival_ms > self.clock_ms:
                times.append(req.arrival_ms)
        for p in self._paused_tools.values():
            times.append(p.tool_ready_at_ms)
            if (
                p.lease_decision.prefetch_trigger_at_ms is not None
                and not p.lease_decision.prefetch_issued
                and p.lease_decision.prefetch_trigger_at_ms > self.clock_ms
            ):
                times.append(p.lease_decision.prefetch_trigger_at_ms)
            if (
                p.lease_decision.offload_ready_at_ms is not None
                and p.lease_decision.offload_ready_at_ms > self.clock_ms
            ):
                times.append(p.lease_decision.offload_ready_at_ms)
        return min(times) if times else None

    def advance_until(self, target_ms: float, max_iterations: int = 50_000) -> None:
        """Advance discrete-event worker simulation up to ``target_ms`` (used for multi-worker routing)."""
        if self.clock_ms >= target_ms:
            return
        self._run_loop(stop_at_ms=target_ms, max_iterations=max_iterations)
        if self.clock_ms < target_ms:
            self.clock_ms = target_ms
            self.lease_manager.tick(self.clock_ms)
            self._resume_ready_tools(self.clock_ms)

    def run_until_idle(self, max_iterations: int = 200_000) -> dict[str, Any]:
        """Advance continuous-batching simulation clock until all submitted jobs finish."""
        if not self._waiting and not self._running and not self._paused_tools:
            return self.summary()

        # Start clock at earliest job arrival if clock is still at 0
        if self.clock_ms == 0.0 and self._waiting:
            self.clock_ms = min(r.arrival_ms for r in self._waiting)

        self._run_loop(stop_at_ms=None, max_iterations=max_iterations)
        return self.summary()

    def _run_loop(self, *, stop_at_ms: float | None, max_iterations: int) -> None:
        iterations = 0
        last_failed_state: tuple[int, int, int, int] | None = None
        while (self._waiting or self._running or self._paused_tools) and iterations < max_iterations:
            if stop_at_ms is not None and self.clock_ms >= stop_at_ms:
                break
            iterations += 1

            # 1. Tick lease manager (completes D2H/H2D DMA + triggers predictive prefetches)
            prefetched = self.lease_manager.tick(self.clock_ms)
            if prefetched:
                self.metrics.inc("kv_prefetch_issued", float(len(prefetched)))

            # 2. Resume any completed tool calls
            self._resume_ready_tools(self.clock_ms)

            # 3. Admit arrived waiting requests up to batch & HBM capacity
            arrived = [r for r in self._waiting if r.arrival_ms <= self.clock_ms]
            future = [r for r in self._waiting if r.arrival_ms > self.clock_ms]
            cur_state = (
                len(arrived),
                len(self._running),
                len(self.pool._free_hbm_slots),
                self.pool.total_offloads_completed + self.pool.total_evictions_hbm + len(self.completed_turns),
            )
            can_admit_any = (
                bool(arrived)
                and len(self._running) < self.config.scheduler.max_batch_seqs
                and cur_state != last_failed_state
            )
            if can_admit_any:
                ranked = self.scheduler.rank_waiting_queue(arrived, self.pool, self.clock_ms)
                still_waiting: list[AgentTurnRequest] = []
                admitted_this_tick = 0
                allow_demote = self.config.lease.mode in (
                    LeasePolicyMode.LRU_OFFLOAD,
                    LeasePolicyMode.KESTREL,
                    LeasePolicyMode.KESTREL_NO_PREFETCH,
                )
                for req in ranked:
                    if len(self._running) >= self.config.scheduler.max_batch_seqs:
                        still_waiting.append(req)
                        continue
                    evictions_before = self.pool.total_evictions_hbm
                    ok, match, _ = self.pool.attach_sequence(
                        req.seq_id,
                        req.token_ids,
                        self.clock_ms,
                        precomputed_hashes=req.get_block_hashes(self.pool.block_size),
                        allow_demote_to_host=allow_demote,
                    )
                    if not ok:
                        still_waiting.append(req)
                        continue
                    admitted_this_tick += 1
                    # Under passive LRU_OFFLOAD, synchronous eviction-time D2H demotion stalls admission
                    # on the critical path (proactive KESTREL offloads asynchronously during tool pauses!).
                    if self.config.lease.mode == LeasePolicyMode.LRU_OFFLOAD:
                        demoted_blks = max(0, self.pool.total_evictions_hbm - evictions_before)
                        if demoted_blks > 0:
                            sync_demote_ms = self.hardware.dma_ms(demoted_blks * self.pool.block_size)
                            req.pending_reload_ms += sync_demote_ms
                            req.total_exposed_reload_ms += sync_demote_ms

                    req.admitted_at_ms = self.clock_ms
                    req.hbm_hit_blocks = match.hbm_hit_count
                    req.host_hit_blocks = match.host_hit_count
                    req.recompute_blocks = match.miss_count

                    # Cached tokens skip prefill compute! Only uncached suffix + partial tail need prefill
                    cached_tokens = match.matched_blocks * self.pool.block_size
                    req.prefill_tokens_done = min(cached_tokens, req.total_prompt_tokens)

                    # If host blocks weren't already covered by tool resume stall, account reload DMA
                    if match.host_blocks and req.pending_reload_ms == 0.0:
                        extra_dma = self.hardware.dma_ms(
                            len(match.host_blocks) * self.pool.block_size
                        )
                        req.pending_reload_ms += extra_dma
                        req.total_exposed_reload_ms += extra_dma

                    self.metrics.inc("kv_blocks_hit_hbm", float(match.hbm_hit_count))
                    self.metrics.inc("kv_blocks_hit_host", float(match.host_hit_count))
                    self.metrics.inc("kv_blocks_recomputed", float(match.miss_count))

                    q_wait = max(0.0, self.clock_ms - req.arrival_ms)
                    if q_wait > 0.1:
                        self.tracer.record_event(
                            trace_id=req.trace_id,
                            job_id=req.job_id,
                            seq_id=req.seq_id,
                            worker_id=self.worker_id,
                            kind=SpanKind.QUEUE_WAIT,
                            start_ms=req.arrival_ms,
                            end_ms=self.clock_ms,
                            turn_index=req.turn_index,
                        )
                    if req.pending_reload_ms > 0.05:
                        self.tracer.record_event(
                            trace_id=req.trace_id,
                            job_id=req.job_id,
                            seq_id=req.seq_id,
                            worker_id=self.worker_id,
                            kind=SpanKind.KV_RELOAD_DMA,
                            start_ms=self.clock_ms,
                            end_ms=self.clock_ms + req.pending_reload_ms,
                            turn_index=req.turn_index,
                            metadata={"host_blocks": match.host_hit_count},
                        )
                    self._running.append(req)
                last_failed_state = cur_state if admitted_this_tick == 0 else None
            else:
                still_waiting = arrived

            self._waiting = still_waiting + future

            # 4. If nothing can run right now, jump clock to next event (tool return / DMA / arrival)
            if not self._running:
                nxt = self._next_wakeup_time()
                if nxt is None:
                    # Deadlock guard if PIN_ALL completely filled HBM with no paused tools
                    if self._waiting and self._paused_tools:
                        nxt = min(p.tool_ready_at_ms for p in self._paused_tools.values())
                    else:
                        break
                if stop_at_ms is not None and nxt > stop_at_ms:
                    self.clock_ms = stop_at_ms
                    break
                self.clock_ms = max(self.clock_ms + 0.1, nxt)
                continue

            # 5. Execute ONE chunked-prefill + continuous-batching iteration
            step_start_ms = self.clock_ms
            token_budget = self.config.scheduler.max_batch_tokens
            prefill_step_ms = 0.0
            decode_seqs: list[AgentTurnRequest] = []

            # First honor any pending exposed reload stall on newly admitted sequences
            # (never zero out total_exposed_reload_ms so final TurnExecutionResult stays accurate!)
            reload_wait_ms = 0.0
            for req in self._running:
                if req.pending_reload_ms > 0.0 and req.first_token_at_ms is None:
                    reload_wait_ms = max(reload_wait_ms, req.pending_reload_ms)
                    req.pending_reload_ms = 0.0

            # Chunked Prefill phase within token budget
            for req in self._running:
                if not req.is_prefill_complete and token_budget > 0:
                    rem = req.total_prompt_tokens - req.prefill_tokens_done
                    chunk = min(rem, token_budget)
                    req.prefill_tokens_done += chunk
                    token_budget -= chunk
                    chunk_ms = self.hardware.prefill_ms(chunk, req.total_prompt_tokens)
                    prefill_step_ms += chunk_ms
                    span_kind = (
                        SpanKind.KV_RECOMPUTE
                        if (req.turn_index > 0 and req.recompute_blocks > 0)
                        else SpanKind.PREFILL
                    )
                    self.tracer.record_event(
                        trace_id=req.trace_id,
                        job_id=req.job_id,
                        seq_id=req.seq_id,
                        worker_id=self.worker_id,
                        kind=span_kind,
                        start_ms=step_start_ms + reload_wait_ms,
                        end_ms=step_start_ms + reload_wait_ms + chunk_ms,
                        turn_index=req.turn_index,
                        metadata={
                            "chunk_tokens": chunk,
                            "hbm_hit_blocks": req.hbm_hit_blocks,
                            "recompute_blocks": req.recompute_blocks,
                        },
                    )
                elif req.is_prefill_complete:
                    decode_seqs.append(req)

            # Plan Jump-Forward batched prefill cost BEFORE advancing clock (no zero-cost teleportation!)
            jf_pending: list[tuple[AgentTurnRequest, int, int, int, float]] = []
            jump_forward_prefill_ms = 0.0
            for req in decode_seqs:
                if req.decode_tokens_done == 0 and req.has_structured_tool_call:
                    saved_toks, saved_steps, jf_events = self._estimate_jump_forward_savings(
                        req.decode_tokens_target, req.tool_schema
                    )
                    if saved_toks > 0:
                        total_ctx = req.total_prompt_tokens + req.decode_tokens_done + saved_toks
                        # Charge full multi-token prefill compute for the fast-forwarded tokens
                        jf_ms = self.hardware.prefill_ms(saved_toks, total_ctx)
                        # Account for per-span launch overhead when multiple singular spans occur
                        if jf_events > 1:
                            jf_ms += (jf_events - 1) * (self.hardware.prefill_base_ms * 0.5)
                        jump_forward_prefill_ms += jf_ms
                        jf_pending.append((req, saved_toks, saved_steps, jf_events, jf_ms))

            # Continuous-batching Decode phase
            decode_step_ms = 0.0
            if decode_seqs:
                total_attended = sum(
                    r.total_prompt_tokens + r.decode_tokens_done for r in decode_seqs
                )
                decode_step_ms = self.hardware.decode_step_ms(len(decode_seqs), total_attended)

            iter_ms = max(0.5, reload_wait_ms + prefill_step_ms + jump_forward_prefill_ms + decode_step_ms)
            self.clock_ms = step_start_ms + iter_ms

            # Apply planned Jump-Forward token injections and record spans with honest prefill durations
            jf_cursor_ms = step_start_ms + reload_wait_ms + prefill_step_ms
            for req, saved_toks, saved_steps, jf_events, jf_ms in jf_pending:
                req.jump_forward_tokens_saved = saved_toks
                req.jump_forward_steps_saved = saved_steps
                req.jump_forward_prefill_ms = jf_ms
                req.decode_tokens_done += saved_toks
                jf_ids = [1000 + (i % 64) for i in range(saved_toks)]
                self.pool.append_tokens(
                    req.seq_id,
                    jf_ids,
                    self.clock_ms,
                    allow_demote_to_host=(
                        self.config.lease.mode
                        in (
                            LeasePolicyMode.LRU_OFFLOAD,
                            LeasePolicyMode.KESTREL,
                            LeasePolicyMode.KESTREL_NO_PREFETCH,
                        )
                    ),
                )
                self.metrics.inc("jump_forward_tokens_skipped", float(saved_toks))
                self.metrics.inc("jump_forward_steps_saved", float(saved_steps))
                self.tracer.record_event(
                    trace_id=req.trace_id,
                    job_id=req.job_id,
                    seq_id=req.seq_id,
                    worker_id=self.worker_id,
                    kind=SpanKind.JUMP_FORWARD,
                    start_ms=jf_cursor_ms,
                    end_ms=jf_cursor_ms + jf_ms,
                    turn_index=req.turn_index,
                    metadata={
                        "tokens_fast_forwarded": saved_toks,
                        "decode_steps_saved": saved_steps,
                        "jump_events": jf_events,
                        "prefill_cost_ms": round(jf_ms, 2),
                    },
                )
                jf_cursor_ms += jf_ms

            # Advance decode progress
            finished_now: list[AgentTurnRequest] = []
            for req in decode_seqs:
                if req.first_token_at_ms is None:
                    req.first_token_at_ms = self.clock_ms
                    ttft = max(0.0, req.first_token_at_ms - req.arrival_ms)
                    self.metrics.observe("ttft_ms", ttft)

                # Standard single decode token advance
                if req.decode_tokens_done < req.decode_tokens_target:
                    req.decode_tokens_done += 1
                    tok_id = 2000 + ((hash(req.seq_id) + req.turn_index * 131 + req.decode_tokens_done) % 4096)
                    self.pool.append_tokens(
                        req.seq_id,
                        [tok_id],
                        self.clock_ms,
                        allow_demote_to_host=(
                            self.config.lease.mode
                            in (
                                LeasePolicyMode.LRU_OFFLOAD,
                                LeasePolicyMode.KESTREL,
                                LeasePolicyMode.KESTREL_NO_PREFETCH,
                            )
                        ),
                    )

                if req.decode_tokens_done >= req.decode_tokens_target:
                    req.completed_at_ms = self.clock_ms
                    finished_now.append(req)

            # Also finish prefill-only turns with decode_tokens_target == 0
            for req in self._running:
                if req.is_prefill_complete and req.decode_tokens_target == 0 and req not in finished_now:
                    req.first_token_at_ms = self.clock_ms
                    req.completed_at_ms = self.clock_ms
                    finished_now.append(req)

            # 6. Handle completed turns: transition to Tool Pause (with KV Lease) or Branch Finish
            for req in finished_now:
                self._running.remove(req)
                self._on_turn_completed(req, self.clock_ms)

            # Update live gauges
            self.metrics.set_gauge("hbm_utilization", self.pool.hbm_utilization)
            self.metrics.set_gauge("host_utilization", self.pool.host_utilization)
            self.metrics.set_gauge("active_leases", float(self.lease_manager.active_lease_count))

    def _on_turn_completed(self, req: AgentTurnRequest, now_ms: float) -> None:
        first_tok = req.first_token_at_ms or now_ms
        decode_ms = max(0.0, now_ms - first_tok)
        effective_decode_steps = max(1, req.decode_tokens_target - req.jump_forward_steps_saved)
        tpot = decode_ms / effective_decode_steps
        ttft = max(0.0, first_tok - req.arrival_ms)
        q_wait = max(0.0, (req.admitted_at_ms or req.arrival_ms) - req.arrival_ms)

        self.metrics.observe("tpot_ms", tpot)
        self.metrics.inc("turns_completed", 1.0)
        self.tracer.record_event(
            trace_id=req.trace_id,
            job_id=req.job_id,
            seq_id=req.seq_id,
            worker_id=self.worker_id,
            kind=SpanKind.DECODE,
            start_ms=first_tok - self.hardware.decode_base_ms,
            end_ms=now_ms,
            turn_index=req.turn_index,
            metadata={
                "decode_tokens": req.decode_tokens_target,
                "jump_forward_saved": req.jump_forward_steps_saved,
                "tpot_ms": round(tpot, 2),
            },
        )

        self.completed_turns.append(
            TurnExecutionResult(
                job_id=req.job_id,
                seq_id=req.seq_id,
                turn_index=req.turn_index,
                worker_id=self.worker_id,
                queue_wait_ms=q_wait,
                exposed_reload_ms=req.total_exposed_reload_ms,
                prefill_ms=max(0.0, ttft - q_wait - req.total_exposed_reload_ms),
                decode_ms=decode_ms,
                ttft_ms=ttft,
                tpot_ms=tpot,
                hbm_hit_blocks=req.hbm_hit_blocks,
                host_hit_blocks=req.host_hit_blocks,
                recompute_blocks=req.recompute_blocks,
                jump_forward_steps_saved=req.jump_forward_steps_saved,
            )
        )

        # Retrieve job/branch metadata
        info = self._job_branch_specs.get(req.seq_id)
        if info is None:
            self.pool.release_sequence(req.seq_id, keep_in_radix_cache=True)
            return
        job, branch, step_idx, _ = info
        full_seq_tokens = self.pool.get_sequence_tokens(req.seq_id)

        # Register verifier score for Best-of-N speculative branch pruning
        # Charge genuine Step Verifier / PRM forward-pass overhead (no free oracle!)
        if req.branch_group_id and (step_idx + 1) >= self.config.prune_min_steps:
            if self.config.enable_branch_pruning:
                verifier_ms = (
                    self.config.verifier_forward_ms
                    if self.config.verifier_forward_ms is not None
                    else self.hardware.prefill_ms(
                        self.config.verifier_context_tokens,
                        req.total_prompt_tokens + req.decode_tokens_done,
                    )
                )
                self.clock_ms = max(self.clock_ms, now_ms) + verifier_ms
                now_ms = self.clock_ms
                self.metrics.inc("verifier_overhead_ms", verifier_ms)
            grp = self._branch_scores.setdefault(req.branch_group_id, {})
            grp[req.seq_id] = req.branch_score
            self._maybe_prune_sibling_branches(req.branch_group_id, now_ms)
            if req.seq_id in self._pruned_seqs:
                return

        # If more steps remain in this branch -> pause for tool execution with KV Lease!
        if step_idx + 1 < len(branch.steps):
            tool_name = req.next_tool_name or "generic_tool"
            tool_rtt = max(5.0, req.next_tool_rtt_ms)
            decision = self.lease_manager.on_tool_pause(req.seq_id, tool_name, now_ms)
            next_acc = list(full_seq_tokens) + list(req.next_tool_result_tokens)
            self._paused_tools[req.seq_id] = _PausedToolWait(
                job=job,
                branch=branch,
                seq_id=req.seq_id,
                trace_id=req.trace_id,
                next_step_idx=step_idx + 1,
                accumulated_tokens=next_acc,
                tool_name=tool_name,
                pause_started_ms=now_ms,
                tool_ready_at_ms=now_ms + tool_rtt,
                observed_rtt_ms=tool_rtt,
                lease_decision=decision,
            )
        else:
            # Final turn of this branch: release active ownership (keep warm in Radix tree)
            self.pool.release_sequence(req.seq_id, keep_in_radix_cache=True)
            self._mark_barrier_branch_finished(job, branch, full_seq_tokens[-32:], now_ms)

    # ------------------------------------------------------------------
    # Live Worker Status & Routing Cost Helpers
    # ------------------------------------------------------------------
    def estimated_queue_wait_ms(self) -> float:
        """Estimate time until a newly routed request starts executing on this worker."""
        queued_prefill = sum(
            max(0, r.total_prompt_tokens - r.prefill_tokens_done)
            for r in self._waiting + self._running
        )
        active_decode_work = sum(r.remaining_decode_tokens for r in self._running)
        return (
            self.hardware.prefill_ms(queued_prefill)
            + (active_decode_work / max(len(self._running), 1)) * self.hardware.decode_base_ms * 0.25
        )

    def status(self) -> dict[str, Any]:
        """Full live worker telemetry snapshot for Dashboard & Cluster API."""
        return {
            "worker_id": self.worker_id,
            "hardware": self.hardware.name,
            "policy_mode": self.config.lease.mode.value,
            "scheduler_policy": self.config.scheduler.policy.value,
            "clock_ms": round(self.clock_ms, 2),
            "waiting_count": len(self._waiting),
            "running_count": len(self._running),
            "paused_tools_count": len(self._paused_tools),
            "active_leases": self.lease_manager.active_lease_count,
            "hbm_utilization": round(self.pool.hbm_utilization, 4),
            "hbm_pressure": round(self.pool.hbm_pressure, 4),
            "host_utilization": round(self.pool.host_utilization, 4),
            "hbm_used_blocks": self.pool.hbm_used_blocks,
            "hbm_capacity": self.pool.hbm_capacity,
            "host_used_blocks": self.pool.host_used_blocks,
            "host_capacity": self.pool.host_capacity,
            "tier_breakdown": self.pool.tier_breakdown(),
            "lease_decisions": dict(self.lease_manager.decisions_by_action),
            "tool_latency_models": self.latency_estimator.snapshot(),
            "metrics": self.metrics.snapshot(),
        }

    def summary(self) -> dict[str, Any]:
        snap = self.metrics.snapshot()
        return {
            "worker_id": self.worker_id,
            "policy_mode": self.config.lease.mode.value,
            "scheduler_policy": self.config.scheduler.policy.value,
            "jump_forward_enabled": self.config.enable_jump_forward,
            "branch_pruning_enabled": self.config.enable_branch_pruning,
            "total_clock_ms": round(self.clock_ms, 2),
            "jobs_completed": len(self.completed_job_jcts),
            "turns_completed": len(self.completed_turns),
            "lease_decisions": dict(self.lease_manager.decisions_by_action),
            "prefetches_issued": self.lease_manager.total_prefetches_issued,
            "prefetches_useful": self.lease_manager.total_prefetches_useful,
            "prefetches_wasted": self.lease_manager.total_prefetches_wasted,
            "hbm_evictions": self.pool.total_evictions_hbm,
            "offloads_completed": self.pool.total_offloads_completed,
            "metrics": snap,
        }
