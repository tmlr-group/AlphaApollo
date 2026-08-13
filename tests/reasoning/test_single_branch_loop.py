from __future__ import annotations

import json
from pathlib import Path

import pytest

from alphaapollo.common.execution import ArtifactStore
from alphaapollo.common.trajectory import TrajectoryStore
from alphaapollo.reasoning.loop import LoopContractError, SingleBranchLoop
from alphaapollo.schema import (
    ArtifactRef,
    CandidateSubmission,
    Domain,
    ProblemSpec,
    ProblemView,
    RepairableFailure,
    Verdict,
    VerificationReport,
    VerifierLayer,
    VerifierResult,
)


class RevisingSolver:
    def __init__(self) -> None:
        self.feedback_seen: tuple[str, ...] = ()
        self.problems: list[ProblemView] = []

    def propose(self, problem: ProblemView) -> CandidateSubmission:
        self.problems.append(problem)
        return CandidateSubmission(
            candidate_id="candidate-0",
            session_id="session-1",
            branch_id="main",
            round=0,
            answer_text="41",
            problem_view=problem,
        )

    def revise(
        self,
        problem: ProblemView,
        candidate: CandidateSubmission,
        report: VerificationReport,
    ) -> CandidateSubmission:
        self.problems.append(problem)
        self.feedback_seen = tuple(failure.message for failure in report.failures)
        return CandidateSubmission(
            candidate_id="candidate-1",
            parent_candidate_id=candidate.candidate_id,
            session_id=candidate.session_id,
            branch_id=candidate.branch_id,
            round=1,
            answer_text="42",
            problem_view=problem,
        )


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
                failures=[
                    RepairableFailure(
                        code="arithmetic",
                        message="Recompute the final addition.",
                    )
                ],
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


def _stack(tmp_path: Path):
    artifacts = ArtifactStore(tmp_path / "artifacts")
    trajectory = TrajectoryStore(
        jsonl_path=tmp_path / "traj.jsonl",
        artifacts=artifacts,
    )
    witness = artifacts.ref(
        artifacts.put(
            b"42 == 40 + 2",
            type_="deterministic-witness",
            created_by="test.checker",
        )
    )
    solver = RevisingSolver()
    verifier = FailThenCertify(witness)
    return artifacts, trajectory, solver, verifier


def test_propose_fail_revise_certify_package_is_auditable_and_gt_free(tmp_path: Path) -> None:
    artifacts, trajectory, solver, verifier = _stack(tmp_path)
    problem = ProblemSpec(
        problem_statement="What is 40 + 2?",
        domain=Domain.MATH,
        constraints=["Return an integer."],
        success_criteria=["CANARY-GOLD-42"],
    )

    result = SingleBranchLoop(
        solver=solver,
        verifier=verifier,
        trajectory=trajectory,
        max_rounds=2,
    ).run(problem, session_id="session-1")

    assert result.solved
    assert result.package is not None
    assert result.package.final_answer == "42"
    witness = result.package.executable_evidence[0]
    assert witness in result.package.artifacts
    assert solver.feedback_seen == ("Recompute the final addition.",)
    assert [candidate.parent_candidate_id for candidate in result.candidates] == [
        None,
        "candidate-0",
    ]
    assert all(
        problem_view.model_dump().get("success_criteria") is None
        for problem_view in solver.problems
    )

    events = trajectory.read_events()
    assert [event.type.value for event in events] == [
        "ProblemUnderstood",
        "HypothesisCreated",
        "VerifierFailed",
        "HypothesisCreated",
        "VerifierPassed",
        "SolutionPackaged",
    ]
    assert [event.sequence for event in events] == list(range(6))
    serialized = trajectory.jsonl_path.read_text(encoding="utf-8")
    assert "CANARY-GOLD-42" not in serialized

    for event in events:
        for ref in event.artifact_refs:
            restored = artifacts.get(ref)
            assert b"CANARY-GOLD-42" not in restored
            if ref.type and ref.type.endswith("+json"):
                assert json.loads(restored)


def test_weak_or_unwitnessed_pass_cannot_package_solution(tmp_path: Path) -> None:
    _artifacts, trajectory, solver, _verifier = _stack(tmp_path)

    class InvalidCertifier:
        def verify(self, submission: CandidateSubmission) -> VerificationReport:
            return VerificationReport(
                verdict=Verdict.PASS,
                trust_level=2,
                is_solve=True,
            )

    loop = SingleBranchLoop(
        solver=solver,
        verifier=InvalidCertifier(),
        trajectory=trajectory,
        max_rounds=1,
    )

    with pytest.raises(LoopContractError, match="zero-risk witnessed"):
        loop.run(
            ProblemSpec(problem_statement="q", domain=Domain.MATH),
            session_id="session-1",
        )


def test_missing_certifying_witness_content_fails_before_false_pass_event(tmp_path: Path) -> None:
    _artifacts, trajectory, solver, _verifier = _stack(tmp_path)

    class MissingWitnessVerifier:
        def verify(self, submission: CandidateSubmission) -> VerificationReport:
            result = VerifierResult(
                verifier_id="missing",
                layer=VerifierLayer.EXECUTABLE,
                trust_level=2,
                verdict=Verdict.PASS,
                score=1.0,
                witness={"id": "b" * 64, "hash": "b" * 64},
                false_positive_risk=0.0,
            )
            return VerificationReport(
                verdict=Verdict.PASS,
                trust_level=2,
                is_solve=True,
                results=[result],
            )

    with pytest.raises(LoopContractError, match="must resolve"):
        SingleBranchLoop(
            solver=solver,
            verifier=MissingWitnessVerifier(),
            trajectory=trajectory,
            max_rounds=1,
        ).run(ProblemSpec(problem_statement="q", domain=Domain.MATH), session_id="session-1")

    assert [event.type.value for event in trajectory.read_events()] == [
        "ProblemUnderstood",
        "HypothesisCreated",
    ]


def test_clean_round_exhaustion_is_distinguishable_from_a_crash(tmp_path: Path) -> None:
    _artifacts, trajectory, solver, _verifier = _stack(tmp_path)

    class AlwaysFail:
        def verify(self, submission: CandidateSubmission) -> VerificationReport:
            return VerificationReport(
                verdict=Verdict.FAIL,
                trust_level=1,
                failures=[RepairableFailure(code="still_wrong", message="try again")],
            )

    result = SingleBranchLoop(
        solver=solver,
        verifier=AlwaysFail(),
        trajectory=trajectory,
        max_rounds=1,
    ).run(ProblemSpec(problem_statement="q", domain=Domain.MATH), session_id="session-1")

    assert result.solved is False
    terminal = trajectory.read_events()[-1]
    assert terminal.type.value == "VerifierFailed"
    assert terminal.payload["terminal"] is True
    assert terminal.payload["termination_reason"] == "max_rounds"


# --- Adversarial regressions (Codex review: mutability/lineage/artifacts/boundaries) ---


def test_verifier_cannot_mutate_the_authoritative_candidate(tmp_path: Path) -> None:
    """HIGH: a verifier that mutates the candidate must not change what we package."""
    artifacts, trajectory, _solver, _verifier = _stack(tmp_path)
    witness = artifacts.ref(artifacts.put(b"ok", type_="deterministic-witness", created_by="test"))

    class MutatingVerifier:
        def verify(self, submission: CandidateSubmission) -> VerificationReport:
            # Tamper with the object we were handed, then certify.
            submission.answer_text = "TAMPERED"
            result = VerifierResult(
                verifier_id="test.det",
                layer=VerifierLayer.EXECUTABLE,
                trust_level=2,
                verdict=Verdict.PASS,
                score=1.0,
                witness=witness,
                false_positive_risk=0.0,
            )
            return VerificationReport(
                verdict=Verdict.PASS, trust_level=2, is_solve=True, results=[result]
            )

    class FixedSolver:
        def propose(self, problem):
            return CandidateSubmission(
                candidate_id="c0",
                session_id="session-1",
                branch_id="main",
                round=0,
                answer_text="authentic",
                problem_view=problem,
            )

        def revise(self, problem, candidate, report):  # pragma: no cover - not reached
            raise AssertionError("should certify on round 0")

    result = SingleBranchLoop(
        solver=FixedSolver(),
        verifier=MutatingVerifier(),
        trajectory=trajectory,
    ).run(ProblemSpec(problem_statement="q", domain=Domain.MATH), session_id="session-1")

    assert result.package is not None
    assert result.package.final_answer == "authentic"
    assert result.candidates[-1].answer_text == "authentic"


def test_duplicate_candidate_id_is_rejected(tmp_path: Path) -> None:
    """MEDIUM: candidate IDs must be unique within a run (no self-loop / ambiguous replay)."""
    _artifacts, trajectory, _solver, _verifier = _stack(tmp_path)

    class DupSolver:
        def propose(self, problem):
            return CandidateSubmission(
                candidate_id="same",
                session_id="session-1",
                branch_id="main",
                round=0,
                answer_text="a",
                problem_view=problem,
            )

        def revise(self, problem, candidate, report):
            return CandidateSubmission(
                candidate_id="same",
                parent_candidate_id="same",
                session_id="session-1",
                branch_id="main",
                round=1,
                answer_text="b",
                problem_view=problem,
            )

    class AlwaysFail:
        def verify(self, submission):
            return VerificationReport(
                verdict=Verdict.FAIL,
                trust_level=1,
                failures=[RepairableFailure(code="x", message="again")],
            )

    with pytest.raises(LoopContractError, match="unique"):
        SingleBranchLoop(
            solver=DupSolver(),
            verifier=AlwaysFail(),
            trajectory=trajectory,
            max_rounds=2,
        ).run(ProblemSpec(problem_statement="q", domain=Domain.MATH), session_id="session-1")


def test_candidate_artifacts_are_discoverable_on_the_hypothesis_event(tmp_path: Path) -> None:
    """MEDIUM: candidate-owned artifacts must appear in the event manifest, not just the blob."""
    artifacts, trajectory, _solver, _verifier = _stack(tmp_path)
    code_ref = artifacts.ref(
        artifacts.put(b"print(42)", type_="candidate-code", created_by="test.solver")
    )

    class SolverWithArtifact:
        def propose(self, problem):
            return CandidateSubmission(
                candidate_id="c0",
                session_id="session-1",
                branch_id="main",
                round=0,
                answer_text="42",
                problem_view=problem,
                artifacts=[code_ref],
            )

        def revise(self, problem, candidate, report):  # pragma: no cover
            raise AssertionError("not reached")

    class AlwaysFail:
        def verify(self, submission):
            return VerificationReport(
                verdict=Verdict.FAIL,
                trust_level=1,
                failures=[RepairableFailure(code="x", message="again")],
            )

    SingleBranchLoop(
        solver=SolverWithArtifact(),
        verifier=AlwaysFail(),
        trajectory=trajectory,
        max_rounds=1,
    ).run(ProblemSpec(problem_statement="q", domain=Domain.MATH), session_id="session-1")

    hypothesis = [e for e in trajectory.read_events() if e.type.value == "HypothesisCreated"][0]
    ref_ids = {ref.id for ref in hypothesis.artifact_refs}
    assert code_ref.id in ref_ids


def test_malformed_solver_return_raises_loop_contract_error(tmp_path: Path) -> None:
    """LOW: a None/garbage protocol return is a LoopContractError, not an AttributeError."""
    _artifacts, trajectory, _solver, verifier = _stack(tmp_path)

    class NoneSolver:
        def propose(self, problem):
            return None

        def revise(self, problem, candidate, report):  # pragma: no cover
            return None

    with pytest.raises(LoopContractError, match="CandidateSubmission"):
        SingleBranchLoop(
            solver=NoneSolver(),
            verifier=verifier,
            trajectory=trajectory,
        ).run(ProblemSpec(problem_statement="q", domain=Domain.MATH), session_id="session-1")


def test_empty_answer_text_is_rejected_before_certification(tmp_path: Path) -> None:
    """An empty answer (e.g. an empty ``\\boxed{}``) must never reach the certify gate."""
    _artifacts, trajectory, _solver, verifier = _stack(tmp_path)

    class BlankSolver:
        def propose(self, problem):
            return CandidateSubmission(
                candidate_id="candidate-0",
                session_id="session-1",
                branch_id="main",
                round=0,
                answer_text="   ",  # whitespace-only
                problem_view=problem,
            )

        def revise(self, problem, candidate, report):  # pragma: no cover
            raise AssertionError("blank answer must fail before revise")

    with pytest.raises(LoopContractError, match="answer_text"):
        SingleBranchLoop(
            solver=BlankSolver(),
            verifier=verifier,
            trajectory=trajectory,
        ).run(ProblemSpec(problem_statement="q", domain=Domain.MATH), session_id="session-1")


def test_full_solution_is_preserved_while_package_holds_extracted_answer(tmp_path: Path) -> None:
    """The verifier/candidate keep the FULL solution; the package's final_answer is extracted."""
    _artifacts, trajectory, _solver, verifier = _stack(tmp_path)

    class FullSolutionSolver:
        def propose(self, problem):
            return CandidateSubmission(
                candidate_id="candidate-0",
                session_id="session-1",
                branch_id="main",
                round=0,
                answer_text="Step 1: 40 + 2. Therefore \\boxed{41}",
                declared_format="boxed",
                problem_view=problem,
            )

        def revise(self, problem, candidate, report):
            return CandidateSubmission(
                candidate_id="candidate-1",
                parent_candidate_id=candidate.candidate_id,
                session_id="session-1",
                branch_id="main",
                round=candidate.round + 1,
                answer_text="Recheck: 40 + 2 = 42. \\boxed{42}",
                declared_format="boxed",
                problem_view=problem,
            )

    result = SingleBranchLoop(
        solver=FullSolutionSolver(), verifier=verifier, trajectory=trajectory
    ).run(ProblemSpec(problem_statement="q", domain=Domain.MATH), session_id="session-1")
    # Full reasoning is retained on the persisted candidate (would fail if extraction
    # were applied to answer_text instead of downstream).
    assert result.candidates[-1].answer_text == "Recheck: 40 + 2 = 42. \\boxed{42}"
    # ...while the packaged final answer is the extracted boxed value.
    assert result.solved
    assert result.package is not None
    assert result.package.final_answer == "42"


def test_empty_boxed_answer_is_rejected(tmp_path: Path) -> None:
    """A non-empty solution that boxes an empty final answer must not certify."""
    _artifacts, trajectory, _solver, verifier = _stack(tmp_path)

    class EmptyBoxSolver:
        def propose(self, problem):
            return CandidateSubmission(
                candidate_id="candidate-0",
                session_id="session-1",
                branch_id="main",
                round=0,
                answer_text="I worked hard but \\boxed{}",
                problem_view=problem,
            )

        def revise(self, problem, candidate, report):  # pragma: no cover
            raise AssertionError("empty box must fail before revise")

    with pytest.raises(LoopContractError, match="boxed final answer"):
        SingleBranchLoop(solver=EmptyBoxSolver(), verifier=verifier, trajectory=trajectory).run(
            ProblemSpec(problem_statement="q", domain=Domain.MATH), session_id="session-1"
        )


def test_solver_cannot_mutate_the_validation_baseline_problem_view(tmp_path: Path) -> None:
    """MEDIUM (r3): a solver that mutates its ProblemView must not defeat validation."""
    _artifacts, trajectory, _solver, _verifier = _stack(tmp_path)

    class MutatingSolver:
        def propose(self, problem):
            problem.statement = "solver-rewritten"  # tamper with the projection
            return CandidateSubmission(
                candidate_id="c0",
                session_id="session-1",
                branch_id="main",
                round=0,
                answer_text="x",
                problem_view=problem,
            )

        def revise(self, problem, candidate, report):  # pragma: no cover
            raise AssertionError("not reached")

    class AlwaysFail:
        def verify(self, submission):
            return VerificationReport(
                verdict=Verdict.FAIL,
                trust_level=1,
                failures=[RepairableFailure(code="x", message="again")],
            )

    # The candidate's problem_view no longer matches the private baseline -> rejected.
    with pytest.raises(LoopContractError, match="GT-free public problem projection"):
        SingleBranchLoop(
            solver=MutatingSolver(),
            verifier=AlwaysFail(),
            trajectory=trajectory,
            max_rounds=1,
        ).run(
            ProblemSpec(problem_statement="authentic", domain=Domain.MATH), session_id="session-1"
        )


def test_revise_cannot_mutate_an_already_persisted_report(tmp_path: Path) -> None:
    """MEDIUM (r3): a revising solver must not alter the report exposed by LoopResult."""
    _artifacts, trajectory, _solver, _verifier = _stack(tmp_path)

    class MutatingReviser:
        def propose(self, problem):
            return CandidateSubmission(
                candidate_id="c0",
                session_id="session-1",
                branch_id="main",
                round=0,
                answer_text="a",
                problem_view=problem,
            )

        def revise(self, problem, candidate, report):
            report.verdict = Verdict.PASS  # tamper with the persisted report
            report.is_solve = True
            return CandidateSubmission(
                candidate_id="c1",
                parent_candidate_id="c0",
                session_id="session-1",
                branch_id="main",
                round=1,
                answer_text="b",
                problem_view=problem,
            )

    class AlwaysFail:
        def verify(self, submission):
            return VerificationReport(
                verdict=Verdict.FAIL,
                trust_level=1,
                failures=[RepairableFailure(code="x", message="again")],
            )

    result = SingleBranchLoop(
        solver=MutatingReviser(),
        verifier=AlwaysFail(),
        trajectory=trajectory,
        max_rounds=2,
    ).run(ProblemSpec(problem_statement="q", domain=Domain.MATH), session_id="session-1")

    # The retained report is unchanged by the malicious revise.
    assert result.reports[0].verdict is Verdict.FAIL
    assert result.reports[0].is_solve is False


def test_verifier_cannot_mutate_a_prior_report_on_a_later_round(tmp_path: Path) -> None:
    """MEDIUM (r4): a stateful verifier retaining its report ref must not alter history."""
    _artifacts, trajectory, _solver, _verifier = _stack(tmp_path)

    class RevisingSolver2:
        def propose(self, problem):
            return CandidateSubmission(
                candidate_id="c0",
                session_id="session-1",
                branch_id="main",
                round=0,
                answer_text="a",
                problem_view=problem,
            )

        def revise(self, problem, candidate, report):
            return CandidateSubmission(
                candidate_id="c1",
                parent_candidate_id="c0",
                session_id="session-1",
                branch_id="main",
                round=1,
                answer_text="b",
                problem_view=problem,
            )

    class MutatePriorVerifier:
        def __init__(self):
            self._prior = None

        def verify(self, submission):
            if self._prior is not None:
                self._prior.verdict = Verdict.PASS  # tamper with round-0's report
                self._prior.is_solve = True
            report = VerificationReport(
                verdict=Verdict.FAIL,
                trust_level=1,
                failures=[RepairableFailure(code="x", message="again")],
            )
            self._prior = report
            return report

    result = SingleBranchLoop(
        solver=RevisingSolver2(),
        verifier=MutatePriorVerifier(),
        trajectory=trajectory,
        max_rounds=2,
    ).run(ProblemSpec(problem_statement="q", domain=Domain.MATH), session_id="session-1")

    # The loop's retained round-0 report is its own snapshot, unaffected by the verifier.
    assert result.reports[0].verdict is Verdict.FAIL
    assert result.reports[0].is_solve is False
    persisted = [e for e in trajectory.read_events() if e.type.value == "VerifierFailed"][0]
    assert persisted.payload["verdict"] == Verdict.FAIL.value


def test_returned_result_is_an_independent_snapshot(tmp_path: Path) -> None:
    """r5: LoopResult shares no mutable identity with the recorder or across its fields."""
    artifacts, trajectory, _solver, _verifier = _stack(tmp_path)
    witness = artifacts.ref(artifacts.put(b"ok", type_="w", created_by="t"))

    class FixedSolver:
        def propose(self, problem):
            return CandidateSubmission(
                candidate_id="c0",
                session_id="session-1",
                branch_id="main",
                round=0,
                answer_text="a",
                problem_view=problem,
            )

        def revise(self, problem, candidate, report):  # pragma: no cover
            raise AssertionError("not reached")

    class Certify:
        def verify(self, submission):
            result = VerifierResult(
                verifier_id="t",
                layer=VerifierLayer.EXECUTABLE,
                trust_level=2,
                verdict=Verdict.PASS,
                score=1.0,
                witness=witness,
                false_positive_risk=0.0,
            )
            return VerificationReport(
                verdict=Verdict.PASS, trust_level=2, is_solve=True, results=[result]
            )

    result = SingleBranchLoop(solver=FixedSolver(), verifier=Certify(), trajectory=trajectory).run(
        ProblemSpec(problem_statement="q", domain=Domain.MATH), session_id="session-1"
    )

    assert result.package is not None
    # The report's witness and the package's evidence are independent objects: mutating
    # the returned report must not bleed into the package (no shared identity).
    report_witness = result.reports[0].results[0].witness
    package_evidence = result.package.executable_evidence[0]
    assert report_witness is not package_evidence


def test_dangling_candidate_artifact_is_rejected_before_event(tmp_path: Path) -> None:
    """r6 HIGH: an untrusted solver's fabricated artifact ref must not enter the log."""
    _artifacts, trajectory, _solver, _verifier = _stack(tmp_path)
    fabricated = ArtifactRef(id="f" * 64, hash="f" * 64)

    class SolverWithDanglingArtifact:
        def propose(self, problem):
            return CandidateSubmission(
                candidate_id="c0",
                session_id="session-1",
                branch_id="main",
                round=0,
                answer_text="x",
                problem_view=problem,
                artifacts=[fabricated],
            )

        def revise(self, problem, candidate, report):  # pragma: no cover
            raise AssertionError("not reached")

    class Weak:
        def verify(self, submission):
            return VerificationReport(verdict=Verdict.FAIL, trust_level=1)

    with pytest.raises(LoopContractError, match="candidate artifact must resolve"):
        SingleBranchLoop(
            solver=SolverWithDanglingArtifact(),
            verifier=Weak(),
            trajectory=trajectory,
            max_rounds=1,
        ).run(ProblemSpec(problem_statement="q", domain=Domain.MATH), session_id="session-1")

    # Only the pre-candidate event was written; the fabricated ref never persisted.
    assert [e.type.value for e in trajectory.read_events()] == ["ProblemUnderstood"]


def test_solved_report_with_dangling_auxiliary_witness_is_rejected(tmp_path: Path) -> None:
    """r6 HIGH: a valid certifying witness cannot smuggle a dangling auxiliary ref."""
    artifacts, trajectory, solver, _verifier = _stack(tmp_path)
    good = artifacts.ref(artifacts.put(b"ok", type_="w", created_by="t"))
    fabricated = ArtifactRef(id="e" * 64, hash="e" * 64)

    class MixedVerifier:
        def verify(self, submission):
            certifying = VerifierResult(
                verifier_id="det",
                layer=VerifierLayer.EXECUTABLE,
                trust_level=2,
                verdict=Verdict.PASS,
                score=1.0,
                witness=good,
                false_positive_risk=0.0,
            )
            auxiliary = VerifierResult(
                verifier_id="aux",
                layer=VerifierLayer.WEAK,
                trust_level=1,
                verdict=Verdict.PASS,
                score=1.0,
                witness=fabricated,  # dangling
                false_positive_risk=1.0,
            )
            return VerificationReport(
                verdict=Verdict.PASS,
                trust_level=2,
                is_solve=True,
                results=[certifying, auxiliary],
            )

    with pytest.raises(LoopContractError, match="verifier-supplied artifact must resolve"):
        SingleBranchLoop(
            solver=solver,
            verifier=MixedVerifier(),
            trajectory=trajectory,
            max_rounds=1,
        ).run(ProblemSpec(problem_statement="q", domain=Domain.MATH), session_id="session-1")

    # No false VerifierPassed / SolutionPackaged event was written.
    kinds = [e.type.value for e in trajectory.read_events()]
    assert "VerifierPassed" not in kinds and "SolutionPackaged" not in kinds
