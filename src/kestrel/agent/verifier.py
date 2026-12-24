"""Pluggable Step Verifiers and Speculative Branch Pruning for Best-of-N / Tree-of-Thought Agents."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Protocol


class StepVerifier(Protocol):
    """Interface for Process Reward Models (PRMs) or deterministic step verifiers."""

    def score_step(self, *, prompt: str, generated_text: str, tool_ok: bool) -> float: ...


class HeuristicStepVerifier:
    """Fast deterministic step verifier combining JSON validity, tool success, and lexical grounding."""

    def score_step(self, *, prompt: str, generated_text: str, tool_ok: bool) -> float:
        score = 0.35
        if tool_ok:
            score += 0.35
        # Reward valid structured JSON or rich grounded numeric/factual content
        stripped = generated_text.strip()
        if stripped.startswith("{") and stripped.endswith("}"):
            try:
                json.loads(stripped)
                score += 0.20
            except json.JSONDecodeError:
                score -= 0.15
        if len(stripped) >= 24:
            score += 0.10
        return max(0.0, min(1.0, score))


@dataclass(frozen=True)
class PruneDecision:
    """Decision identifying dominated parallel branches to cancel mid-flight."""

    group_id: str
    best_branch_id: str
    best_score: float
    pruned_branch_ids: list[str]
    surviving_branch_ids: list[str]


class SpeculativeBranchPruner:
    """Margin-based Best-of-N / ToT mid-flight branch pruner with minimum-step safety guard.

    Prevents premature over-pruning via ``min_steps`` and ``min_survivors``, while
    aggressively reclaiming HBM KV cache blocks from clearly dominated trajectories.
    """

    def __init__(
        self,
        *,
        score_margin: float = 0.22,
        min_steps: int = 1,
        min_survivors: int = 1,
    ) -> None:
        self.score_margin = score_margin
        self.min_steps = min_steps
        self.min_survivors = min_survivors

    def evaluate(
        self,
        group_id: str,
        branch_scores: dict[str, float],
        step_index: int,
    ) -> PruneDecision:
        if not branch_scores:
            return PruneDecision(group_id, "", 0.0, [], [])

        ranked = sorted(branch_scores.items(), key=lambda kv: (-kv[1], kv[0]))
        best_id, best_score = ranked[0]

        if step_index < self.min_steps or len(ranked) <= self.min_survivors:
            return PruneDecision(
                group_id=group_id,
                best_branch_id=best_id,
                best_score=best_score,
                pruned_branch_ids=[],
                surviving_branch_ids=[bid for bid, _ in ranked],
            )

        survivors: list[str] = []
        pruned: list[str] = []
        for idx, (bid, sc) in enumerate(ranked):
            if idx < self.min_survivors:
                survivors.append(bid)
            elif (best_score - sc) >= self.score_margin:
                pruned.append(bid)
            else:
                survivors.append(bid)

        return PruneDecision(
            group_id=group_id,
            best_branch_id=best_id,
            best_score=best_score,
            pruned_branch_ids=pruned,
            surviving_branch_ids=survivors,
        )
