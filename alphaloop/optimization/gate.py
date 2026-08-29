"""Fixed gate for accepting or rejecting a reasoning-module candidate."""

from __future__ import annotations

from alphaloop.optimization.contracts import ExecutionEvidence


def gate_decision(
    incumbent: ExecutionEvidence,
    candidate: ExecutionEvidence,
) -> tuple[str, str]:
    """Keep the incumbent unless complete evidence shows a strict improvement."""

    if incumbent.status != "complete":
        return "incumbent", "insufficient_evidence"
    if candidate.status != "complete":
        return "incumbent", "candidate_failed"
    if (
        incumbent.workflow_digest is not None
        and incumbent.workflow_digest == candidate.workflow_digest
    ):
        return "incumbent", "no_change"
    if candidate.score is not None and incumbent.score is not None:
        if candidate.score > incumbent.score:
            return "candidate", "higher_promotion_score"
        if candidate.score == incumbent.score:
            return "incumbent", "tie"
    return "incumbent", "no_improvement"
