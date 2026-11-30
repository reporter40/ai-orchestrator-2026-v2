"""Fail-closed comparison gate for proposed agent instruction changes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping


@dataclass(frozen=True)
class InstructionGateResult:
    accepted: bool
    reason: str
    case_count: int
    mean_score_delta: float
    worst_case_delta: float


def _score(result: Mapping[str, object]) -> float:
    """Use the orchestrator's score formula on one evaluation result."""
    fulfillment = float(result["task_fulfillment"])
    accuracy = float(result["rag_accuracy"])
    hallucination = float(result["hallucination_penalty"])
    values = (fulfillment, accuracy, hallucination)
    if any(value < 0.0 or value > 1.0 for value in values):
        raise ValueError("evaluation dimensions must be between 0 and 1")
    return max(0.0, min(1.0, (fulfillment + accuracy) / 2 - hallucination * 0.3))


def evaluate_instruction_candidate(
    baseline: Mapping[str, Mapping[str, object]],
    candidate: Mapping[str, Mapping[str, object]],
    *,
    min_cases: int = 3,
    min_mean_improvement: float = 0.02,
    max_case_regression: float = 0.05,
    max_hallucination_regression: float = 0.02,
) -> InstructionGateResult:
    """Compare paired control cases and fail closed on missing or weak evidence.

    Each result must include task_fulfillment, rag_accuracy,
    hallucination_penalty, and approved. IDs must match between baseline and
    candidate so the comparison is paired rather than a comparison of different
    tasks.
    """
    shared_ids = sorted(set(baseline) & set(candidate))
    if len(shared_ids) < min_cases or set(baseline) != set(candidate):
        return InstructionGateResult(
            False,
            f"need {min_cases} paired cases with identical IDs",
            len(shared_ids),
            0.0,
            0.0,
        )

    deltas: list[float] = []
    for case_id in shared_ids:
        before = baseline[case_id]
        after = candidate[case_id]
        try:
            if not bool(after["approved"]):
                return InstructionGateResult(
                    False, f"candidate failed evaluator on {case_id}", len(shared_ids), 0.0, 0.0
                )
            if float(after["hallucination_penalty"]) - float(before["hallucination_penalty"]) > max_hallucination_regression:
                return InstructionGateResult(
                    False, f"hallucination regression on {case_id}", len(shared_ids), 0.0, 0.0
                )
            deltas.append(_score(after) - _score(before))
        except (KeyError, TypeError, ValueError) as exc:
            return InstructionGateResult(
                False, f"invalid evaluation for {case_id}: {exc}", len(shared_ids), 0.0, 0.0
            )

    mean_delta = sum(deltas) / len(deltas)
    worst_delta = min(deltas)
    if worst_delta < -max_case_regression:
        return InstructionGateResult(
            False, "candidate regresses a control case", len(shared_ids), mean_delta, worst_delta
        )
    if mean_delta < min_mean_improvement:
        return InstructionGateResult(
            False, "mean improvement is below the required margin", len(shared_ids), mean_delta, worst_delta
        )
    return InstructionGateResult(
        True, "paired control cases passed", len(shared_ids), mean_delta, worst_delta
    )
