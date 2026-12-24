"""Realistic Agentic Workload Generators for Kestrel Ablation, Server & Router Benchmarks.

Models four canonical production agent traffic patterns:
1. ``react_coding``: Multi-turn ReAct coding agents with shared system prefixes and bimodal
   tool RTTs (fast local AST lookups ~45ms vs medium-slow pytest sandbox ~900ms).
2. ``parallel_dag``: Fan-Out / Fan-In research DAGs synchronizing at a join barrier before a
   final synthesis turn (exposes FCFS straggler blocking vs Critical-Path DAG scheduling).
3. ``bon_verifier``: Best-of-N (N=4) test-time scaling jobs with shared CoW prefixes and
   intermediate step verifier scores (exposes mid-flight branch pruning & KV reclamation).
4. ``mixed_multi_tenant``: Combined burst workload under HBM contention.
"""

from __future__ import annotations

import random
from typing import Any

from kestrel.engine.continuous_batch import AgentBranchSpec, AgentJobSpec, AgentStepSpec

TOOL_CALL_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "tool": {
            "type": "string",
            "enum": ["ast_lookup", "doc_search", "pytest_sandbox", "sql_query"],
        },
        "arguments": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "maxLength": 32},
                "timeout_ms": {"type": "integer"},
            },
            "required": ["query", "timeout_ms"],
        },
    },
    "required": ["tool", "arguments"],
}


def _make_token_block(seed_offset: int, length: int) -> list[int]:
    return [100 + ((seed_offset * 997 + i * 31) % 3000) for i in range(length)]


def generate_react_coding_jobs(
    *,
    num_jobs: int = 12,
    seed: int = 42,
    shared_prefix_tokens: int = 1024,
    private_turn_tokens: int = 1024,
) -> list[AgentJobSpec]:
    """Generate multi-turn ReAct coding agents at realistic 2K-4K context & 0.5-4s tool RTT scale."""
    rng = random.Random(seed)
    shared_system = _make_token_block(1, shared_prefix_tokens)
    jobs: list[AgentJobSpec] = []

    t_cursor = 0.0
    for idx in range(num_jobs):
        t_cursor += rng.uniform(350.0, 750.0)
        num_turns = rng.choice([3, 4])
        steps: list[AgentStepSpec] = []
        for turn in range(num_turns):
            is_last = turn == num_turns - 1
            if is_last:
                tool_name = None
                rtt = 0.0
            else:
                if turn % 2 == 0:
                    tool_name = "pytest_sandbox"
                    rtt = max(900.0, rng.gauss(2400.0, 380.0))
                else:
                    tool_name = "ast_lookup"
                    rtt = max(15.0, rng.gauss(45.0, 10.0))

            delta = _make_token_block(
                1000 + idx * 17 + turn, private_turn_tokens if turn == 0 else 192
            )
            tool_res = _make_token_block(5000 + idx * 17 + turn, 320) if tool_name else []
            steps.append(
                AgentStepSpec(
                    prompt_delta_tokens=delta,
                    decode_tokens=36 if not is_last else 48,
                    tool_name=tool_name,
                    tool_rtt_ms=rtt,
                    tool_result_tokens=tool_res,
                    has_structured_tool_call=(not is_last),
                    tool_schema=TOOL_CALL_SCHEMA if not is_last else None,
                )
            )
        jobs.append(
            AgentJobSpec(
                job_id=f"react-{idx:03d}",
                workload_type="react_coding",
                arrival_ms=t_cursor,
                deadline_ms=t_cursor + 12000.0,
                branches=[
                    AgentBranchSpec(
                        branch_id="main",
                        shared_prefix_tokens=shared_system,
                        steps=steps,
                    )
                ],
            )
        )
    return jobs


def generate_parallel_dag_jobs(
    *,
    num_jobs: int = 8,
    fanout: int = 3,
    seed: int = 101,
) -> list[AgentJobSpec]:
    """Generate Fan-Out / Fan-In parallel deep-research DAGs at 2K-3.5K context scale."""
    rng = random.Random(seed)
    shared_system = _make_token_block(2, 1024)
    jobs: list[AgentJobSpec] = []

    t_cursor = 0.0
    for idx in range(num_jobs):
        t_cursor += rng.uniform(550.0, 1100.0)
        barrier_id = f"bar-dag-{idx:03d}"
        job_prefix = shared_system + _make_token_block(200 + idx, 512)
        branches: list[AgentBranchSpec] = []
        for b in range(fanout):
            rtt = max(400.0, rng.gauss(900.0 + b * 650.0, 140.0))
            t_name = "doc_search" if b == 0 else "pytest_sandbox"
            branches.append(
                AgentBranchSpec(
                    branch_id=f"fan-{b}",
                    shared_prefix_tokens=job_prefix,
                    barrier_id=barrier_id,
                    steps=[
                        AgentStepSpec(
                            prompt_delta_tokens=_make_token_block(3000 + idx * 10 + b, 384),
                            decode_tokens=32,
                            tool_name=t_name,
                            tool_rtt_ms=rtt,
                            tool_result_tokens=_make_token_block(6000 + idx * 10 + b, 384),
                            has_structured_tool_call=True,
                            tool_schema=TOOL_CALL_SCHEMA,
                        ),
                        AgentStepSpec(
                            prompt_delta_tokens=_make_token_block(7000 + idx * 10 + b, 128),
                            decode_tokens=28,
                            has_structured_tool_call=False,
                        ),
                    ],
                )
            )

        join_step = AgentStepSpec(
            prompt_delta_tokens=_make_token_block(8000 + idx, 256),
            decode_tokens=48,
            has_structured_tool_call=False,
        )
        jobs.append(
            AgentJobSpec(
                job_id=f"dag-{idx:03d}",
                workload_type="parallel_dag",
                arrival_ms=t_cursor,
                deadline_ms=t_cursor + 10000.0,
                branches=branches,
                join_synthesis_step=join_step,
            )
        )
    return jobs


def generate_bon_verifier_jobs(
    *,
    num_jobs: int = 6,
    n_branches: int = 4,
    seed: int = 202,
) -> list[AgentJobSpec]:
    """Generate Best-of-N (N=4) test-time scaling jobs at 2K-3.5K context scale."""
    rng = random.Random(seed)
    shared_system = _make_token_block(3, 1024)
    jobs: list[AgentJobSpec] = []

    t_cursor = 0.0
    for idx in range(num_jobs):
        t_cursor += rng.uniform(700.0, 1250.0)
        group_id = f"bon-grp-{idx:03d}"
        barrier_id = f"bar-bon-{idx:03d}"
        job_prefix = shared_system + _make_token_block(400 + idx, 768)
        branches: list[AgentBranchSpec] = []
        score_profile = [0.92, 0.72, 0.42, 0.30, 0.25]
        for b in range(n_branches):
            sc = score_profile[min(b, len(score_profile) - 1)] + rng.uniform(-0.04, 0.04)
            branches.append(
                AgentBranchSpec(
                    branch_id=f"cand-{b}",
                    shared_prefix_tokens=job_prefix,
                    barrier_id=barrier_id,
                    branch_group_id=group_id,
                    steps=[
                        AgentStepSpec(
                            prompt_delta_tokens=_make_token_block(9000 + idx * 10 + b, 320),
                            decode_tokens=34,
                            tool_name="pytest_sandbox",
                            tool_rtt_ms=max(600.0, rng.gauss(1800.0, 260.0)),
                            tool_result_tokens=_make_token_block(11000 + idx * 10 + b, 320),
                            has_structured_tool_call=True,
                            tool_schema=TOOL_CALL_SCHEMA,
                            verifier_score_after_turn=sc,
                        ),
                        AgentStepSpec(
                            prompt_delta_tokens=_make_token_block(12000 + idx * 10 + b, 256),
                            decode_tokens=40,
                            tool_name="pytest_sandbox",
                            tool_rtt_ms=max(600.0, rng.gauss(1800.0, 260.0)),
                            tool_result_tokens=_make_token_block(13000 + idx * 10 + b, 256),
                            has_structured_tool_call=True,
                            tool_schema=TOOL_CALL_SCHEMA,
                            verifier_score_after_turn=sc,
                        ),
                        AgentStepSpec(
                            prompt_delta_tokens=_make_token_block(14000 + idx * 10 + b, 128),
                            decode_tokens=36,
                            has_structured_tool_call=False,
                            verifier_score_after_turn=sc,
                        ),
                    ],
                )
            )
        jobs.append(
            AgentJobSpec(
                job_id=f"bon-{idx:03d}",
                workload_type="bon_verifier",
                arrival_ms=t_cursor,
                deadline_ms=t_cursor + 12000.0,
                branches=branches,
            )
        )
    return jobs


def generate_mixed_agent_workload(
    *,
    scale: str = "standard",
    seed: int = 42,
) -> list[AgentJobSpec]:
    """Build combined multi-tenant workload mixing ReAct, Parallel DAG, and Best-of-N agents."""
    if scale == "fast":
        react = generate_react_coding_jobs(num_jobs=6, seed=seed)
        dag = generate_parallel_dag_jobs(num_jobs=3, fanout=3, seed=seed + 1)
        bon = generate_bon_verifier_jobs(num_jobs=3, n_branches=4, seed=seed + 2)
    else:
        react = generate_react_coding_jobs(num_jobs=12, seed=seed)
        dag = generate_parallel_dag_jobs(num_jobs=6, fanout=3, seed=seed + 1)
        bon = generate_bon_verifier_jobs(num_jobs=5, n_branches=4, seed=seed + 2)

    combined = react + dag + bon
    combined.sort(key=lambda j: j.arrival_ms)
    return combined
