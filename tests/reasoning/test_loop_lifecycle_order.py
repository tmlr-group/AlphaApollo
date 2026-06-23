"""Task-2 loop tests: §5.6 lifecycle emission order (LIFECYCLE-01, 03-06).

The loop emits per-step lifecycle events through the ``Orchestrator`` in the
canonical ``STEP_EVENT_ORDER`` (§5.6). This suite drives a real ``TrajectoryStore``
on ``tmp_path`` and asserts the recorded ``TrajectoryEvent`` types appear in the
§5.6-consistent order, that ``verifier_result`` resolves to VerifierPassed on a solve
and VerifierFailed on a fail, that a budget_charge-driven step carries the round
``CostProgressRecord``, and that ``SolutionPackaged`` is emitted last on a solve.

GPU/vLLM-free via ``FakeSessionLLM`` + scripted ``FakeVerifierGraph``.
``from __future__ import annotations`` first; flat ``test_*`` funcs.
"""

from __future__ import annotations

import datetime
import pathlib

import pytest

from alphaapollo.execution.artifact_store import ArtifactStore
from alphaapollo.reasoning import Orchestrator
from alphaapollo.reasoning.loop import ProposeEvaluateReviseLoop
from alphaapollo.reasoning.model_router import ModelRouter
from alphaapollo.schema.enums import (
    Domain,
    TrajectoryEventType,
    Verdict,
    VerifierLayer,
)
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


def _spec() -> ProblemSpec:
    return ProblemSpec(problem_statement="compute", domain=Domain.MATH)


def _session() -> ProblemSession:
    return ProblemSession(
        id="sess-lc",
        created_at=datetime.datetime.now(datetime.timezone.utc),
        spec=_spec(),
    )


def _build(tmp_path: pathlib.Path, *, graph, llm):
    store = TrajectoryStore(
        jsonl_path=tmp_path / "traj.jsonl",
        artifacts=ArtifactStore(tmp_path / "artifacts"),
    )
    orch = Orchestrator(store=store, session_id="sess-lc")
    loop = ProposeEvaluateReviseLoop(
        verifier_graph=graph,
        llm=llm,
        router=ModelRouter(),
        orchestrator=orch,
        store=store,
        builder=SolutionPackageBuilder(),
    )
    return loop, store


def _solve_report() -> _Report:
    return _Report(
        verdict=Verdict.PASS,
        trust_level=2,
        results=[
            VerifierResult(
                verifier_id="executable",
                layer=VerifierLayer.EXECUTABLE,
                trust_level=2,
                verdict=Verdict.PASS,
                score=1.0,
            )
        ],
    )


def _fail_report() -> _Report:
    return _Report(
        verdict=Verdict.FAIL,
        trust_level=0,
        repairable_failures=[],
        results=[
            VerifierResult(
                verifier_id="executable",
                layer=VerifierLayer.EXECUTABLE,
                trust_level=0,
                verdict=Verdict.FAIL,
                score=0.0,
            )
        ],
    )


# ===========================================================================
# §5.6 ordered emission
# ===========================================================================
def test_single_round_solve_emits_section_5_6_order(tmp_path: pathlib.Path) -> None:
    graph = FakeVerifierGraph([_solve_report()])
    llm = FakeSessionLLM(["\\boxed{42} solved"])
    loop, store = _build(tmp_path, graph=graph, llm=llm)

    loop.run(_session(), branch=BranchState(branch_id="b0"))

    types = [e.type for e in store.read_events()]
    # The §5.6 subset that emits a non-None TrajectoryEvent, in order:
    #   PROPOSE_END -> HypothesisCreated
    #   VERIFIER_RESULT -> VerifierPassed (solve)
    #   VERIFY_END -> ArtifactGenerated
    #   SOLUTION_FINALIZE -> SolutionPackaged
    expected = [
        TrajectoryEventType.HYPOTHESIS_CREATED,
        TrajectoryEventType.VERIFIER_PASSED,
        TrajectoryEventType.ARTIFACT_GENERATED,
        TrajectoryEventType.SOLUTION_PACKAGED,
    ]
    assert types == expected


def test_verifier_result_passed_on_solve(tmp_path: pathlib.Path) -> None:
    graph = FakeVerifierGraph([_solve_report()])
    llm = FakeSessionLLM(["solved \\boxed{42}"])
    loop, store = _build(tmp_path, graph=graph, llm=llm)
    loop.run(_session(), branch=BranchState(branch_id="b0"))

    types = [e.type for e in store.read_events()]
    assert TrajectoryEventType.VERIFIER_PASSED in types
    assert TrajectoryEventType.VERIFIER_FAILED not in types


def test_verifier_result_failed_on_fail(tmp_path: pathlib.Path) -> None:
    graph = FakeVerifierGraph([_fail_report()])
    llm = FakeSessionLLM(["garbage"])
    loop, store = _build(tmp_path, graph=graph, llm=llm)
    loop.run(_session(), branch=BranchState(branch_id="b0"))

    types = [e.type for e in store.read_events()]
    assert TrajectoryEventType.VERIFIER_FAILED in types
    assert TrajectoryEventType.VERIFIER_PASSED not in types


def test_budget_charge_carries_cost_delta(tmp_path: pathlib.Path) -> None:
    # A revise round (fail then solve) records a budget-charged step; the recorded
    # events carry a non-empty cost_delta on the emitted rows of that step.
    fail = _Report(
        verdict=Verdict.FAIL,
        trust_level=0,
        repairable_failures=[
            {"layer": "executable", "details": {"failing_test": "t::c", "message": "x"}}
        ],
    )
    graph = FakeVerifierGraph([fail, _solve_report()])
    llm = FakeSessionLLM(["broken", "fixed \\boxed{1}"])
    loop, store = _build(tmp_path, graph=graph, llm=llm)
    loop.run(_session(), branch=BranchState(branch_id="b0"))

    events = store.read_events()
    # At least one recorded event in the run carries a non-zero cost_delta token spend
    # (the round metering rolled through a BUDGET_CHARGE-adjacent emit).
    assert any(e.cost_delta.tokens > 0 for e in events)


def test_solution_packaged_emitted_last_on_solve(tmp_path: pathlib.Path) -> None:
    graph = FakeVerifierGraph([_solve_report()])
    llm = FakeSessionLLM(["solved \\boxed{42}"])
    loop, store = _build(tmp_path, graph=graph, llm=llm)
    loop.run(_session(), branch=BranchState(branch_id="b0"))

    types = [e.type for e in store.read_events()]
    assert types[-1] is TrajectoryEventType.SOLUTION_PACKAGED


def test_session_state_wired_after_run(tmp_path: pathlib.Path) -> None:
    graph = FakeVerifierGraph([_solve_report()])
    llm = FakeSessionLLM(["solved \\boxed{42}"])
    loop, store = _build(tmp_path, graph=graph, llm=llm)
    session = _session()
    result = loop.run(session, branch=BranchState(branch_id="b0"))

    # CR-03: run() returns a NEW session on the LoopResult instead of mutating the
    # caller's in place. SESSION-01 state (trajectory_ref + solution_package) is
    # wired on result.session; the input session is left untouched.
    assert result.session is not None
    assert result.session.trajectory_ref is not None
    assert result.session.solution_package is not None
    # The caller's original session must NOT have been mutated (no stale snapshot).
    assert session.trajectory_ref is None
    assert session.solution_package is None


if __name__ == "__main__":  # pragma: no cover
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
