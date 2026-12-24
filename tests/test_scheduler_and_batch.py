"""Tests for CriticalPathDAGScheduler and KestrelWorkerEngine continuous batching."""

from __future__ import annotations

from kestrel.config import (
    EngineConfig,
    KVPoolConfig,
    LeasePolicyConfig,
    LeasePolicyMode,
    SchedulerConfig,
    SchedulerPolicy,
)
from kestrel.engine.continuous_batch import (
    AgentBranchSpec,
    AgentJobSpec,
    AgentStepSpec,
    KestrelWorkerEngine,
)
from kestrel.engine.scheduler import AgentTurnRequest, CriticalPathDAGScheduler
from kestrel.kv.radix_pool import PagedRadixKVPool


def test_critical_path_scheduler_boosts_join_barrier_straggler_and_prevents_starvation() -> None:
    pool = PagedRadixKVPool(KVPoolConfig(block_size=16, hbm_blocks=64, host_blocks=64))
    sched = CriticalPathDAGScheduler(SchedulerConfig(policy=SchedulerPolicy.CRITICAL_PATH_DAG))

    normal_req = AgentTurnRequest(
        job_id="j-normal",
        seq_id="j-normal:main",
        trace_id="t1",
        turn_index=0,
        token_ids=list(range(64)),
        decode_tokens_target=20,
        arrival_ms=10.0,
        critical_path_remaining_ms=400.0,
        deadline_slack_ms=3000.0,
    )
    straggler_req = AgentTurnRequest(
        job_id="j-dag",
        seq_id="j-dag:fan-2",
        trace_id="t2",
        turn_index=1,
        token_ids=list(range(100, 164)),
        decode_tokens_target=20,
        arrival_ms=50.0,  # Arrived LATER than normal_req
        critical_path_remaining_ms=900.0,
        deadline_slack_ms=800.0,
        barrier_id="bar-1",
        barrier_siblings_total=4,
        barrier_siblings_done=3,  # 3/4 siblings already waiting at barrier!
    )

    ranked = sched.rank_waiting_queue([normal_req, straggler_req], pool, now_ms=60.0)
    assert ranked[0].seq_id == "j-dag:fan-2"

    # Starvation guard: an old normal_req waiting 50s MUST overtake a freshly arrived straggler
    fresh_straggler = AgentTurnRequest(
        job_id="j-dag-new",
        seq_id="j-dag-new:fan-2",
        trace_id="t3",
        turn_index=1,
        token_ids=list(range(200, 264)),
        decode_tokens_target=20,
        arrival_ms=49_000.0,
        critical_path_remaining_ms=900.0,
        deadline_slack_ms=800.0,
        barrier_id="bar-2",
        barrier_siblings_total=4,
        barrier_siblings_done=3,
    )
    aged_ranked = sched.rank_waiting_queue([normal_req, fresh_straggler], pool, now_ms=50_000.0)
    assert aged_ranked[0].seq_id == "j-normal:main"


def test_worker_engine_parallel_dag_join_synthesis_and_bon_pruning() -> None:
    cfg = EngineConfig(
        kv_pool=KVPoolConfig(block_size=16, hbm_blocks=128, host_blocks=512),
        lease=LeasePolicyConfig(mode=LeasePolicyMode.KESTREL),
        scheduler=SchedulerConfig(policy=SchedulerPolicy.CRITICAL_PATH_DAG),
        enable_jump_forward=True,
        enable_branch_pruning=True,
        prune_score_margin=0.25,
    )
    eng = KestrelWorkerEngine("w-test", cfg)
    shared = list(range(128))

    # Best-of-3 job where cand-2 has low verifier score (0.30) vs cand-0 (0.95) -> MUST prune cand-2
    bon_job = AgentJobSpec(
        job_id="bon-1",
        workload_type="bon_verifier",
        arrival_ms=0.0,
        deadline_ms=5000.0,
        branches=[
            AgentBranchSpec(
                branch_id=f"cand-{i}",
                shared_prefix_tokens=shared,
                barrier_id="bar-bon-1",
                branch_group_id="grp-1",
                steps=[
                    AgentStepSpec(
                        prompt_delta_tokens=[500 + i * 20 + k for k in range(32)],
                        decode_tokens=20,
                        tool_name="sandbox",
                        tool_rtt_ms=200.0,
                        tool_result_tokens=[900 + i * 20 + k for k in range(32)],
                        has_structured_tool_call=True,
                        verifier_score_after_turn=sc,
                    ),
                    AgentStepSpec(
                        prompt_delta_tokens=[1200 + i * 20 + k for k in range(16)],
                        decode_tokens=18,
                        verifier_score_after_turn=sc,
                    ),
                ],
            )
            for i, sc in enumerate([0.95, 0.85, 0.30])
        ],
        join_synthesis_step=AgentStepSpec(
            prompt_delta_tokens=[2000 + k for k in range(24)],
            decode_tokens=24,
        ),
    )
    eng.submit_job(bon_job)
    summary = eng.run_until_idle()

    assert summary["jobs_completed"] == 1
    assert summary["metrics"]["counters"].get("branches_pruned", 0) >= 1
    assert summary["metrics"]["counters"].get("jump_forward_steps_saved", 0) > 0
    # Final join synthesis turn must have executed cleanly even after cand-2 was pruned!
    seq_ids = {t.seq_id for t in eng.completed_turns}
    assert "bon-1:join_synthesis" in seq_ids
    # Verifier forward-pass overhead must be charged (no free oracle pruning)
    assert summary["metrics"]["counters"].get("verifier_overhead_ms", 0.0) > 0.0
    eng.pool.verify_invariants()


def test_simulator_records_nonzero_exposed_reload_and_charges_jump_forward_prefill() -> None:
    """Regression test for P0 simulator fixes: exposed_reload_ms preserved & JF prefill charged."""
    # 1. Verify exposed_reload_ms is preserved in TurnExecutionResult under reactive offload
    cfg_reactive = EngineConfig(
        kv_pool=KVPoolConfig(block_size=16, hbm_blocks=64, host_blocks=256),
        lease=LeasePolicyConfig(mode=LeasePolicyMode.KESTREL_NO_PREFETCH, enable_predictive_prefetch=False),
        scheduler=SchedulerConfig(policy=SchedulerPolicy.FCFS),
        enable_jump_forward=False,
        enable_branch_pruning=False,
    )
    eng = KestrelWorkerEngine("w-reload", cfg_reactive)
    # Create pressure so private suffix gets offloaded to Host DRAM during slow tool pause
    eng.latency_estimator.seed_prior("slow_ci", 3000.0, 200.0)
    bg_job = AgentJobSpec(
        job_id="bg",
        workload_type="react_coding",
        arrival_ms=0.0,
        deadline_ms=10000.0,
        branches=[
            AgentBranchSpec(
                branch_id="main",
                shared_prefix_tokens=list(range(512)),  # 32 blocks (50% of HBM)
                steps=[AgentStepSpec(prompt_delta_tokens=[], decode_tokens=40)],
            )
        ],
    )
    agent_job = AgentJobSpec(
        job_id="react-reload",
        workload_type="react_coding",
        arrival_ms=1.0,
        deadline_ms=10000.0,
        branches=[
            AgentBranchSpec(
                branch_id="main",
                shared_prefix_tokens=list(range(5000, 5256)),  # 16 private blocks
                steps=[
                    AgentStepSpec(
                        prompt_delta_tokens=[],
                        decode_tokens=16,
                        tool_name="slow_ci",
                        tool_rtt_ms=3000.0,
                        tool_result_tokens=list(range(6000, 6032)),
                    ),
                    AgentStepSpec(prompt_delta_tokens=[], decode_tokens=16),
                ],
            )
        ],
    )
    eng.submit_job(bg_job)
    eng.submit_job(agent_job)
    eng.run_until_idle()

    turn1 = [t for t in eng.completed_turns if t.job_id == "react-reload" and t.turn_index == 1]
    assert len(turn1) == 1
    assert turn1[0].host_hit_blocks > 0
    assert turn1[0].exposed_reload_ms > 0.0, "exposed_reload_ms must NOT be zeroed before recording!"

    # 2. Verify Jump-Forward estimates a single valid path (never sums mutually exclusive enums)
    # and explicitly charges prefill compute in the Jump-Forward trace span
    enum_schema = {
        "type": "object",
        "properties": {
            "tool": {
                "type": "string",
                "enum": [
                    "very_long_tool_name_alpha_001",
                    "very_long_tool_name_beta_002",
                    "very_long_tool_name_gamma_003",
                    "very_long_tool_name_delta_004",
                    "very_long_tool_name_epsilon_005",
                ],
            },
            "limit": {"type": "integer"},
        },
        "required": ["tool", "limit"],
    }
    cfg_jf = EngineConfig(
        kv_pool=KVPoolConfig(block_size=16, hbm_blocks=64, host_blocks=128),
        enable_jump_forward=True,
    )
    eng_jf = KestrelWorkerEngine("w-jf", cfg_jf)
    saved_toks, saved_steps, jf_events = eng_jf._estimate_jump_forward_savings(32, enum_schema)
    assert 0 < saved_toks <= 21  # <= 65% of 32, never inflated by 5 mutually exclusive enum branches
    assert saved_steps <= saved_toks
    assert jf_events >= 1

    jf_job = AgentJobSpec(
        job_id="jf-cost",
        workload_type="react_coding",
        arrival_ms=0.0,
        deadline_ms=5000.0,
        branches=[
            AgentBranchSpec(
                branch_id="main",
                shared_prefix_tokens=list(range(256)),
                steps=[
                    AgentStepSpec(
                        prompt_delta_tokens=[],
                        decode_tokens=32,
                        has_structured_tool_call=True,
                        tool_schema=enum_schema,
                    )
                ],
            )
        ],
    )
    eng_jf.submit_job(jf_job)
    eng_jf.run_until_idle()
    jf_spans = [s for s in eng_jf.tracer.get_spans(job_id="jf-cost") if s["kind"] == "jump_forward"]
    assert len(jf_spans) == 1
    assert jf_spans[0]["metadata"]["prefill_cost_ms"] >= eng_jf.hardware.prefill_base_ms
    assert jf_spans[0]["duration_ms"] >= eng_jf.hardware.prefill_base_ms

