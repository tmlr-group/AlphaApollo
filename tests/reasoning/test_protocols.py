from __future__ import annotations

from alphaapollo.reasoning import Solver, Verifier, repair_feedback
from alphaapollo.schema import (
    CandidateSubmission,
    Domain,
    ProblemSpec,
    ProblemView,
    RepairableFailure,
    Verdict,
    VerificationReport,
)


def _candidate() -> CandidateSubmission:
    return CandidateSubmission(
        candidate_id="candidate-1",
        session_id="session-1",
        answer_text="42",
        problem_view=ProblemView(statement="compute", domain=Domain.MATH),
    )


class FixedSolver:
    def propose(self, problem: ProblemSpec) -> CandidateSubmission:
        return _candidate()

    def revise(
        self,
        problem: ProblemSpec,
        candidate: CandidateSubmission,
        report: VerificationReport,
    ) -> CandidateSubmission:
        return candidate.model_copy(update={"round": candidate.round + 1})


class FixedVerifier:
    def verify(self, submission: CandidateSubmission) -> VerificationReport:
        return VerificationReport(verdict=Verdict.PASS)


def test_minimum_reasoning_protocols_are_structural_and_importable() -> None:
    assert isinstance(FixedSolver(), Solver)
    assert isinstance(FixedVerifier(), Verifier)


def test_repair_feedback_uses_only_deduplicated_structured_failures() -> None:
    report = VerificationReport(
        verdict=Verdict.FAIL,
        failures=[
            RepairableFailure(code="step", message=" revise step two "),
            RepairableFailure(code="duplicate", message="revise step two"),
            RepairableFailure(code="empty", message="  "),
        ],
        report_text="raw model text must not become a second feedback channel",
        details={"feedback": "also ignored"},
    )

    assert repair_feedback(report) == ("revise step two",)
