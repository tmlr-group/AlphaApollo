"""Fixed gate for accepting or rejecting an artifact candidate."""

from __future__ import annotations

from alphahebe.evidence import ExecutionEvidence


def gate_decision(
    incumbent: ExecutionEvidence,
    candidate: ExecutionEvidence,
) -> tuple[str, str]:
    """Keep the incumbent unless complete evidence shows a strict improvement."""

    if incumbent.status != "complete":
        return "incumbent", "insufficient_evidence"
    if candidate.status != "complete":
        return "incumbent", "candidate_failed"
    if incumbent.evaluator_digest != candidate.evaluator_digest:
        return "incumbent", "evaluator_mismatch"
    if (
        incumbent.artifact_digest is not None
        and incumbent.artifact_digest == candidate.artifact_digest
    ):
        return "incumbent", "no_change"
    if candidate.score is not None and incumbent.score is not None:
        if candidate.score > incumbent.score:
            return "candidate", "higher_promotion_score"
        if candidate.score == incumbent.score:
            return "incumbent", "tie"
    return "incumbent", "no_improvement"
