"""Critical-Path, Join-Barrier, and Prefix-Locality-Aware Agent DAG Scheduler.

Traditional LLM serving schedulers (FCFS / SJF) treat every LLM turn as an isolated
stateless request. In Agentic DAGs (parallel tool fan-out, Map-Reduce sub-agents,
Best-of-N search), this causes two pathological failure modes:
1. **Barrier Straggler Amplification**: A single delayed branch stalls the parent join
   barrier while sibling branches hold KV cache or wait idle.
2. **Prefix Thrashing**: Interleaving unrelated contexts evicts shared HBM prefixes
   before sibling turns can reuse them.

``CriticalPathDAGScheduler`` scores every runnable turn using:
    Score(r) = w_cp * (CP_rem / max(Slack, 50))
               + w_barrier * I[barrier_total > 1] * (barrier_done / barrier_total)
               + w_kv * (L_hbm_hit / L_total)
               + w_age * wait_seconds(r)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from kestrel.config import SchedulerConfig, SchedulerPolicy
from kestrel.kv.radix_pool import PagedRadixKVPool


@dataclass
class AgentTurnRequest:
    """Single runnable LLM turn queued at a Kestrel inference worker."""

    job_id: str
    seq_id: str
    trace_id: str
    turn_index: int
    token_ids: list[int]
    decode_tokens_target: int
    arrival_ms: float
    # DAG & SLA metadata
    critical_path_remaining_ms: float = 500.0
    deadline_slack_ms: float = 2000.0
    barrier_id: str | None = None
    barrier_siblings_total: int = 1
    barrier_siblings_done: int = 0
    # Speculative Branch Pruning metadata
    branch_group_id: str | None = None
    branch_score: float = 1.0
    # Structured output / tool-call continuation metadata
    has_structured_tool_call: bool = False
    tool_schema: dict[str, Any] | None = None
    next_tool_name: str | None = None
    next_tool_rtt_ms: float = 0.0
    next_tool_result_tokens: list[int] = field(default_factory=list)
    is_final_turn: bool = True
    # Execution progress (chunked prefill + incremental decode)
    prefill_tokens_done: int = 0
    decode_tokens_done: int = 0
    admitted_at_ms: float | None = None
    first_token_at_ms: float | None = None
    completed_at_ms: float | None = None
    jump_forward_tokens_saved: int = 0
    jump_forward_steps_saved: int = 0
    jump_forward_prefill_ms: float = 0.0
    pending_reload_ms: float = 0.0
    total_exposed_reload_ms: float = 0.0
    recompute_blocks: int = 0
    hbm_hit_blocks: int = 0
    host_hit_blocks: int = 0
    block_hashes: list[int] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def total_prompt_tokens(self) -> int:
        return len(self.token_ids)

    @property
    def is_prefill_complete(self) -> bool:
        return self.prefill_tokens_done >= self.total_prompt_tokens

    @property
    def remaining_decode_tokens(self) -> int:
        return max(0, self.decode_tokens_target - self.decode_tokens_done)

    def get_block_hashes(self, block_size: int) -> list[int]:
        if self.block_hashes is None:
            from kestrel.kv.block import compute_block_hashes

            self.block_hashes = compute_block_hashes(self.token_ids, block_size)
        return self.block_hashes


class CriticalPathDAGScheduler:
    """Priority scheduler uniting DAG critical path, join-barrier boost, and HBM locality."""

    def __init__(self, config: SchedulerConfig) -> None:
        self.config = config

    def score_request(
        self,
        req: AgentTurnRequest,
        pool: PagedRadixKVPool,
        now_ms: float,
    ) -> float:
        """Compute scheduling priority score (higher = scheduled earlier)."""
        wait_s = max(0.0, (now_ms - req.arrival_ms) / 1000.0)

        if self.config.policy == SchedulerPolicy.FCFS:
            # Pure arrival-time order (tie-break by seq_id deterministically)
            return -req.arrival_ms

        match = pool.match_prefix(
            req.token_ids, precomputed_hashes=req.get_block_hashes(pool.block_size)
        )
        total_blk = max(match.total_full_blocks, 1)
        hbm_locality = (match.hbm_hit_count + 0.5 * len(match.prefetching_blocks)) / total_blk

        if self.config.policy == SchedulerPolicy.PREFIX_LOCALITY:
            return self.config.w_kv_locality * hbm_locality + self.config.w_starvation_age_per_s * wait_s

        # CRITICAL_PATH_DAG
        slack_ms = max(req.deadline_slack_ms - (now_ms - req.arrival_ms), 50.0)
        cp_urgency = min(10.0, req.critical_path_remaining_ms / slack_ms)

        barrier_boost = 0.0
        if req.barrier_siblings_total > 1:
            # Strongly prioritize stragglers when siblings have already arrived at the join barrier
            done_frac = req.barrier_siblings_done / req.barrier_siblings_total
            barrier_boost = 0.25 + done_frac

        return (
            self.config.w_critical_path * cp_urgency
            + self.config.w_barrier_straggler * barrier_boost
            + self.config.w_kv_locality * hbm_locality
            + self.config.w_starvation_age_per_s * wait_s
        )

    def rank_waiting_queue(
        self,
        waiting: list[AgentTurnRequest],
        pool: PagedRadixKVPool,
        now_ms: float,
    ) -> list[AgentTurnRequest]:
        """Sort waiting queue in descending priority order (stable deterministic tie-breaking)."""
        if self.config.policy == SchedulerPolicy.FCFS:
            return sorted(waiting, key=lambda r: (r.arrival_ms, r.job_id, r.seq_id))
        scored = [
            (self.score_request(req, pool, now_ms), -req.arrival_ms, req)
            for req in waiting
        ]
        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return [item[2] for item in scored]
