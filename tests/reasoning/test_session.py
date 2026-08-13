"""ProblemSession: GT-isolated eval seam over the single-branch loop."""

from __future__ import annotations

from pathlib import Path

from alphaapollo.common.execution import ArtifactStore
from alphaapollo.reasoning.session import ProblemSession, build_store, score_answer
from alphaapollo.schema import (
    CandidateSubmission,
    Domain,
    ProblemView,
    RepairableFailure,
    Verdict,
    VerificationReport,
    VerifierLayer,
    VerifierResult,
)


class RevisingSolver:
    """Proposes a wrong answer, then revises to the right one on failure feedback."""

    def __init__(self) -> None:
        self.saw_gold = False

    def propose(self, problem: ProblemView) -> CandidateSubmission:
        self._scan_for_gold(problem)
        return CandidateSubmission(
            candidate_id="candidate-0",
            session_id="session-1",
            branch_id="main",
            round=0,
            answer_text="41",
            problem_view=problem,
        )

    def revise(self, problem, candidate, report) -> CandidateSubmission:
        self._scan_for_gold(problem)
        next_round = candidate.round + 1
        return CandidateSubmission(
            candidate_id=f"candidate-{next_round}",
            parent_candidate_id=candidate.candidate_id,
            session_id=candidate.session_id,
            branch_id=candidate.branch_id,
            round=next_round,
            answer_text="42",
            problem_view=problem,
        )

    def _scan_for_gold(self, problem: ProblemView) -> None:
        # ProblemView is structurally GT-free (statement/constraints/domain only);
        # scan everything the solver can see for the gold answer.
        blob = " ".join([problem.statement, *problem.constraints])
        if "42" in blob or "gold" in blob.lower():
            self.saw_gold = True


class FailThenCertify:
    def __init__(self, witness) -> None:
        self._witness = witness
        self.calls = 0

    def verify(self, submission: CandidateSubmission) -> VerificationReport:
        self.calls += 1
        if self.calls == 1:
            return VerificationReport(
                verdict=Verdict.FAIL,
                trust_level=1,
                failures=[RepairableFailure(code="arithmetic", message="Recompute.")],
            )
        result = VerifierResult(
            verifier_id="test.deterministic",
            layer=VerifierLayer.EXECUTABLE,
            trust_level=2,
            verdict=Verdict.PASS,
            score=1.0,
            witness=self._witness,
            false_positive_risk=0.0,
        )
        return VerificationReport(
            verdict=Verdict.PASS,
            trust_level=2,
            is_solve=True,
            results=[result],
        )


class NeverCertifies:
    """A weak LLM verifier: always FAIL at trust 1, never a witness."""

    def verify(self, submission: CandidateSubmission) -> VerificationReport:
        return VerificationReport(
            verdict=Verdict.FAIL,
            trust_level=1,
            failures=[RepairableFailure(code="weak", message="Not convinced.")],
        )


def _session(tmp_path: Path, verifier, *, max_rounds: int = 3) -> ProblemSession:
    store = build_store(tmp_path / "traj.jsonl", tmp_path / "artifacts")
    return ProblemSession(
        solver=RevisingSolver(),
        verifier=verifier,
        store=store,
        session_id="session-1",
        max_rounds=max_rounds,
    )


def test_score_answer_normalizes_and_isolates_gold() -> None:
    assert score_answer("42", "42.") is True
    assert score_answer(" 42 ", "42") is True
    assert score_answer("41", "42") is False
    assert score_answer(None, "42") is None
    assert score_answer("42", None) is None


def test_certified_solve_packages_and_scores_correct(tmp_path: Path) -> None:
    artifacts = ArtifactStore(tmp_path / "artifacts")
    store = build_store(tmp_path / "traj.jsonl", tmp_path / "artifacts")
    witness = artifacts.ref(
        artifacts.put(b"42 == 40 + 2", type_="deterministic-witness", created_by="test")
    )
    session = ProblemSession(
        solver=RevisingSolver(),
        verifier=FailThenCertify(witness),
        store=store,
        session_id="session-1",
    )

    outcome = session.run("Compute the answer.", gold="42")

    assert outcome.outcome == "solved"
    assert outcome.certified is True
    assert outcome.final_answer == "42"
    assert outcome.correct is True
    assert outcome.rounds == 2
    assert outcome.package is not None
    assert outcome.package.final_answer == "42"


def test_gold_is_never_visible_to_the_solver(tmp_path: Path) -> None:
    solver = RevisingSolver()
    store = build_store(tmp_path / "traj.jsonl", tmp_path / "artifacts")
    session = ProblemSession(
        solver=solver,
        verifier=NeverCertifies(),
        store=store,
        session_id="session-1",
    )

    outcome = session.run("Compute the answer.", gold="42")

    # The gold "42" is scored outside the loop and never reached the solver.
    assert solver.saw_gold is False
    assert outcome.correct is True  # candidate happened to reach 42 on revise
    assert outcome.certified is False  # weak verifier cannot certify


def test_uncertified_run_has_no_package_and_no_gold_needed(tmp_path: Path) -> None:
    session = _session(tmp_path, NeverCertifies(), max_rounds=2)

    outcome = session.run("Compute the answer.", domain=Domain.MATH)

    assert outcome.outcome == "unsolved"
    assert outcome.certified is False
    assert outcome.package is None
    assert outcome.correct is None  # no gold supplied
    assert outcome.trajectory_location.endswith("traj.jsonl")
