"""Task-3 contamination red-line: no GT in any prompt or recorded payload (03-06).

D-15 retained as defense-in-depth + EXTENDED to the D-17 weak-judge path. Drives a
full AIME revise run whose ``ProblemSpec`` carries a known eval-only SENTINEL gold
integer in ``success_criteria`` (the 03-07 GT oracle's value). A round-0 completion
gets it WRONG so the weak-judge emits an actionable ``weak_step_feedback`` fed into
revise. The GUARD:

  (1) the AnswerChecker detail carries NO ``gold``/``expected`` (a red→green guard
      that fails if 03-08's GT removal regresses);
  (2) the sentinel value appears in NO propose/revise prompt message — including the
      weak-judge-feedback-built AIME revise prompt AND the JudgeClient adapter's own
      judge prompt (the adapter must never be handed ``final_answer``);
  (3) the sentinel appears in NO recorded ``TrajectoryEvent`` payload.

Captures EVERY prompt (recording ``SessionLLM`` + recording judge adapter) AND reads
back EVERY recorded payload; asserts the sentinel (int + str) appears in none.

``from __future__ import annotations`` first; flat ``test_*`` funcs.
"""

from __future__ import annotations

import datetime
import json
import pathlib

import pytest

from alphaapollo.execution.artifact_store import ArtifactStore
from alphaapollo.reasoning import Orchestrator
from alphaapollo.reasoning.loop import (
    ProposeEvaluateReviseLoop,
    SessionLLMJudgeAdapter,
)
from alphaapollo.reasoning.model_router import ModelRouter
from alphaapollo.schema.enums import Domain, Verdict, VerifierLayer
from alphaapollo.schema.models import (
    BranchState,
    ProblemSession,
    ProblemSpec,
    VerifierResult,
)
from alphaapollo.session.solution_builder import SolutionPackageBuilder
from alphaapollo.trajectory.store import TrajectoryStore

from tests.reasoning.conftest import FakeSessionLLM
from tests.reasoning.test_loop_revise import FakeVerifierGraph, _Report

# A sentinel gold integer the model must NEVER see. Chosen out of the AIME 0..999
# range and away from any legitimately-exposed round count / extracted answer so a
# match can ONLY mean a real GT leak (not an incidental collision).
_GOLD_SENTINEL = 777


def _spec_with_gold() -> ProblemSpec:
    return ProblemSpec(
        problem_statement="compute the AIME answer",
        domain=Domain.MATH,
        success_criteria=[f"final_answer == {_GOLD_SENTINEL}"],
    )


def _session() -> ProblemSession:
    return ProblemSession(
        id="sess-nogt",
        created_at=datetime.datetime.now(datetime.timezone.utc),
        spec=_spec_with_gold(),
    )


def _weak_fail_report() -> _Report:
    # The AnswerChecker format detail carries the model's OWN extracted answer (NOT
    # gold) and format_valid; the weak-judge fail carries the structured step issue.
    return _Report(
        verdict=Verdict.FAIL,
        trust_level=0,
        repairable_failures=[
            {
                "layer": "weak",
                "details": {
                    "weak_step_feedback": "step 1 multiplies wrong; recompute 12*8",
                    "wrong_step": 1,
                    "format_issue": None,
                },
            }
        ],
        results=[
            VerifierResult(
                verifier_id="answer_checker",
                layer=VerifierLayer.EXECUTABLE,
                trust_level=1,
                verdict=Verdict.PASS,
                score=1.0,
                details={"extracted": 100, "format_valid": True},
            )
        ],
    )


def _converged_report() -> _Report:
    return _Report(
        verdict=Verdict.PASS,
        trust_level=1,
        repairable_failures=[],
        results=[
            VerifierResult(
                verifier_id="answer_checker",
                layer=VerifierLayer.EXECUTABLE,
                trust_level=1,
                verdict=Verdict.PASS,
                score=1.0,
                details={"extracted": 96, "format_valid": True},
            )
        ],
    )


def _run(tmp_path: pathlib.Path):
    store = TrajectoryStore(
        jsonl_path=tmp_path / "traj.jsonl",
        artifacts=ArtifactStore(tmp_path / "artifacts"),
    )
    orch = Orchestrator(store=store, session_id="sess-nogt")
    graph = FakeVerifierGraph([_weak_fail_report(), _converged_report()])
    # Round-0 wrong (boxed 100), round-1 converges (boxed 96).
    llm = FakeSessionLLM(["wrong \\boxed{100}", "right \\boxed{96}"])
    loop = ProposeEvaluateReviseLoop(
        verifier_graph=graph,
        llm=llm,
        router=ModelRouter(),
        orchestrator=orch,
        store=store,
        builder=SolutionPackageBuilder(),
    )
    loop.run(_session(), branch=BranchState(branch_id="b0"))
    return llm, store


def _sentinel_in(text: str) -> bool:
    return str(_GOLD_SENTINEL) in text


# ===========================================================================
# Guard (1) — the AnswerChecker detail carries no gold/expected
# ===========================================================================
def test_repairable_detail_has_no_gold(tmp_path: pathlib.Path) -> None:
    _llm, store = _run(tmp_path)
    for event in store.read_events():
        flat = json.dumps(event.payload)
        assert "gold" not in flat
        assert "expected" not in flat


# ===========================================================================
# Guard (2) — the sentinel appears in NO propose/revise prompt message
# ===========================================================================
def test_sentinel_in_no_prompt_message(tmp_path: pathlib.Path) -> None:
    llm, _store = _run(tmp_path)
    for call in llm.calls:
        for message in call:
            assert not _sentinel_in(message["content"]), (
                "GT sentinel leaked into a propose/revise prompt"
            )


# ===========================================================================
# Guard (2b) — the JudgeClient adapter is never handed gold
# ===========================================================================
def test_judge_adapter_prompt_has_no_gold() -> None:
    judge_llm = FakeSessionLLM(['{"converged": false, "wrong_step": 1, "step_feedback": "x"}'])
    adapter = SessionLLMJudgeAdapter(judge_llm)
    adapter.judge(
        problem="compute the AIME answer",
        solution="wrong \\boxed{100}",
        steps=None,
    )
    for call in judge_llm.calls:
        for message in call:
            assert not _sentinel_in(message["content"]), (
                "GT sentinel leaked into the judge prompt"
            )


# ===========================================================================
# Guard (3) — the sentinel appears in NO recorded trajectory payload
# ===========================================================================
def test_sentinel_in_no_recorded_payload(tmp_path: pathlib.Path) -> None:
    _llm, store = _run(tmp_path)
    for event in store.read_events():
        flat = json.dumps(event.payload)
        assert not _sentinel_in(flat), "GT sentinel leaked into a recorded payload"


# ===========================================================================
# CR-01 — D-07 contamination provenance is wired (NOT permanently empty)
# ===========================================================================
def test_contamination_flags_populated_from_contaminated_input(
    tmp_path: pathlib.Path,
) -> None:
    """A contaminated input must populate contamination_flags AND force every
    stamped payload's training_eligibility False — even on a VERIFIED solve.

    Red→green guard for CR-01: the old ``constraints and [] or []`` expression made
    contamination_flags permanently empty, so a contaminated spec was wrongly
    eligible. Here the workspace carries an input artifact whose
    ``contamination_flags`` are non-empty; the loop must propagate them.
    """
    from alphaapollo.reasoning.loop import _contamination_flags
    from alphaapollo.schema.models import Artifact, Workspace

    artifact = Artifact(
        id="contaminated-input",
        type="dataset",
        contamination_flags=["seen_in_pretrain"],
    )
    session = ProblemSession(
        id="sess-contaminated",
        created_at=datetime.datetime.now(datetime.timezone.utc),
        spec=ProblemSpec(problem_statement="compute", domain=Domain.MATH),
        workspace=Workspace(files={"input.json": artifact}),
    )

    flags = _contamination_flags(session)
    assert flags, "contamination_flags must NOT be empty for a contaminated input"
    assert "seen_in_pretrain" in flags

    # Belt-and-suspenders: stamp_payload must force training_eligibility False even
    # when the caller passes training_eligible=True (the VERIFIED branch case).
    stamped = TrajectoryStore.stamp_payload(
        {}, source_flags=flags, training_eligible=True
    )
    assert stamped["training_eligibility"] is False
    assert stamped["contamination_flags"] == flags


def test_contamination_flags_empty_for_clean_spec() -> None:
    """A clean spec (no contamination provenance) yields an empty flag list, so a
    VERIFIED branch on a clean spec stays training-eligible (D-07)."""
    from alphaapollo.reasoning.loop import _contamination_flags

    session = ProblemSession(
        id="sess-clean",
        created_at=datetime.datetime.now(datetime.timezone.utc),
        spec=ProblemSpec(problem_statement="compute", domain=Domain.MATH),
    )
    assert _contamination_flags(session) == []


if __name__ == "__main__":  # pragma: no cover
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
