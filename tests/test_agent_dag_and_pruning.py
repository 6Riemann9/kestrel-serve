"""Tests for sandboxed ToolRegistry security, SpeculativeBranchPruner, and live AgentClusterRuntime."""

from __future__ import annotations

import pytest

from kestrel.agent.dag_runtime import AgentClusterRuntime
from kestrel.agent.tools import build_default_tool_registry, safe_eval_math_expr
from kestrel.agent.verifier import SpeculativeBranchPruner


def test_math_sandbox_blocks_code_injection_and_dos() -> None:
    assert safe_eval_math_expr("round(sqrt(144) + 2 * 5, 2)") == 22.0
    for malicious in [
        "__import__('os').system('id')",
        "(lambda x: x)(1)",
        "[x for x in range(10)]",
        "2 ** 1000000",
        "().__class__.__base__",
    ]:
        with pytest.raises(ValueError):
            safe_eval_math_expr(malicious)


@pytest.mark.asyncio
async def test_sql_sandbox_allows_select_and_blocks_mutations() -> None:
    reg = build_default_tool_registry(simulated_io_scale=0.0)
    ok_res = await reg.execute("sql_query", {"query": "SELECT gpu, pcie_gbps FROM gpu_profiles"})
    assert ok_res.ok is True
    assert "T4" in ok_res.output

    for bad_sql in [
        "DROP TABLE gpu_profiles",
        "SELECT * FROM gpu_profiles; DROP TABLE gpu_profiles",
        "INSERT INTO gpu_profiles VALUES ('X', 1, 1, 1, 1)",
        "PRAGMA table_info(gpu_profiles)",
    ]:
        res = await reg.execute("sql_query", {"query": bad_sql})
        assert res.ok is False
        assert res.error is not None


def test_speculative_branch_pruner_margin_and_min_survivors() -> None:
    pruner = SpeculativeBranchPruner(score_margin=0.25, min_steps=1, min_survivors=1)
    # Step 0 (< min_steps) must not prune
    d0 = pruner.evaluate("g1", {"b0": 0.95, "b1": 0.20}, step_index=0)
    assert d0.pruned_branch_ids == []

    # Step 1 prunes dominated branches (>0.25 below best) while preserving competitive ones
    d1 = pruner.evaluate("g1", {"b0": 0.95, "b1": 0.80, "b2": 0.40, "b3": 0.20}, step_index=1)
    assert d1.best_branch_id == "b0"
    assert set(d1.surviving_branch_ids) == {"b0", "b1"}
    assert set(d1.pruned_branch_ids) == {"b2", "b3"}


@pytest.mark.asyncio
async def test_live_agent_cluster_all_three_modes() -> None:
    cluster = AgentClusterRuntime(num_workers=3, simulated_io_scale=0.02)

    react_res = await cluster.run_agent("Compute T4 vs L4 sql_query and run sandbox_test", mode="react")
    assert len(react_res.steps) >= 2
    assert react_res.total_jump_forward_steps_saved > 0
    # Turn 1+ should hit cached prefix on the affinity-routed worker!
    assert any(st.hbm_hit_blocks > 0 for st in react_res.steps[1:])

    dag_res = await cluster.run_agent("Parallel research across sql and docs", mode="parallel_dag", num_branches=3)
    assert len(dag_res.steps) == 4  # 3 fan-out + 1 join

    bon_res = await cluster.run_agent("Best-of-N verification test", mode="bon_pruned", num_branches=3)
    assert len(bon_res.pruned_branches) >= 1
    assert bon_res.kv_blocks_reclaimed_by_pruning >= 0

    status = cluster.cluster_status()
    assert len(status["workers"]) == 3
    assert status["router"]["total_routed"] > 0
    for w in cluster.workers.values():
        w.pool.verify_invariants()
