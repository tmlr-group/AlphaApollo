"""Minimum synchronous seams for the first single-branch Reasoning slice.

These protocols freeze message direction, not Solver or Verifier policy.
Concrete model backends, prompts, voting, retry, termination and workspace
visibility remain Reasoning-owned implementations injected by Workflows.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from alphaapollo.schema import (
    CandidateSubmission,
    ProblemView,
    VerificationReport,
)


@runtime_checkable
class Solver(Protocol):
    """Propose a candidate and revise it from structured verifier failures."""

    def propose(self, problem: ProblemView) -> CandidateSubmission: ...

    def revise(
        self,
        problem: ProblemView,
        candidate: CandidateSubmission,
        report: VerificationReport,
    ) -> CandidateSubmission: ...


@runtime_checkable
class Verifier(Protocol):
    """Synchronously evaluate one GT-free candidate submission."""

    def verify(self, submission: CandidateSubmission) -> VerificationReport: ...


def repair_feedback(report: VerificationReport) -> tuple[str, ...]:
    """Return the canonical, ordered feedback channel consumed by ``revise``.

    Repair feedback lives in ``VerificationReport.failures[].message``. Details,
    raw report text and individual verifier results are audit/debug information;
    a loop must not interpret them as additional policy-bearing feedback fields.
    """

    seen: set[str] = set()
    messages: list[str] = []
    for failure in report.failures:
        message = failure.message.strip()
        if message and message not in seen:
            seen.add(message)
            messages.append(message)
    return tuple(messages)


__all__ = ["Solver", "Verifier", "repair_feedback"]
