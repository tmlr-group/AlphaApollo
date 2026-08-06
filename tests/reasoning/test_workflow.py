"""ReasoningWorkflow seam: the loop is one workflow form; others plug in the same way."""

from __future__ import annotations

from pathlib import Path

from alphaapollo.reasoning import (
    LoopResult,
    ReasoningWorkflow,
    SingleBranchLoop,
    build_store,
)
from alphaapollo.schema import (
    CandidateSubmission,
    Domain,
    ProblemSpec,
    ProblemView,
    RepairableFailure,
    Verdict,
    VerificationReport,
)


class _Solver:
    def propose(self, problem: ProblemView) -> CandidateSubmission:
        return CandidateSubmission(
            candidate_id="c0",
            session_id="s",
            branch_id="main",
            round=0,
            answer_text="1",
            problem_view=problem,
        )

    def revise(self, problem, candidate, report) -> CandidateSubmission:
        return CandidateSubmission(
            candidate_id=f"c{candidate.round + 1}",
            parent_candidate_id=candidate.candidate_id,
            session_id=candidate.session_id,
            branch_id=candidate.branch_id,
            round=candidate.round + 1,
            answer_text="1",
            problem_view=problem,
        )


class _Verifier:
    def verify(self, submission) -> VerificationReport:
        return VerificationReport(
            verdict=Verdict.FAIL,
            trust_level=1,
            failures=[RepairableFailure(code="x", message="no")],
        )


def _loop(tmp_path: Path) -> SingleBranchLoop:
    store = build_store(tmp_path / "t.jsonl", tmp_path / "art")
    return SingleBranchLoop(solver=_Solver(), verifier=_Verifier(), trajectory=store, max_rounds=2)


def _problem() -> ProblemSpec:
    return ProblemSpec(problem_statement="Q", domain=Domain.MATH, constraints=[])


def test_single_branch_loop_is_a_reasoning_workflow(tmp_path: Path) -> None:
    assert isinstance(_loop(tmp_path), ReasoningWorkflow)


def test_alternate_workflow_plugs_into_the_same_seam(tmp_path: Path) -> None:
    # A second workflow form is a new class implementing `run` -- no core change,
    # no new import in loop.py, no schema touch. This is the whole point of the seam.
    class ConstantWorkflow:
        def run(self, problem, *, session_id: str, branch_id: str = "main") -> LoopResult:
            return LoopResult(session_id=session_id, candidates=(), reports=(), package=None)

    def drive(workflow: ReasoningWorkflow, problem: ProblemSpec) -> LoopResult:
        return workflow.run(problem, session_id="s")

    assert isinstance(ConstantWorkflow(), ReasoningWorkflow)
    r_loop = drive(_loop(tmp_path), _problem())
    r_alt = drive(ConstantWorkflow(), _problem())
    assert isinstance(r_loop, LoopResult)
    assert isinstance(r_alt, LoopResult)
    assert r_loop.solved is False  # two FAIL rounds -> unsolved
    assert r_alt.solved is False
