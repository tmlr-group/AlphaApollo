"""Task-3 loop tests: replay equivalence (XCUT-04, TRAJ-01) + barrel export (03-06).

Running a loop records completions into the ``TrajectoryStore``; a ``replay`` that
re-feeds the recorded completions (``read_events`` + dereferenced blobs) through the
SAME ``VerifierGraph`` reproduces the same final trust AND an equal ``SolutionPackage``
(``model_dump``) WITHOUT calling the live LLM (a replay driven with a raising
``SessionLLM`` still succeeds — model-free, D-05).

GPU/vLLM-free via ``FakeSessionLLM`` + scripted ``FakeVerifierGraph``.
``from __future__ import annotations`` first; flat ``test_*`` funcs.
"""

from __future__ import annotations

import datetime
import pathlib

import pytest

from alphaapollo.execution.artifact_store import ArtifactStore
from alphaapollo.reasoning import (
    LoopError,
    LoopResult,
    ProposeEvaluateReviseLoop,
    replay_session,
)
from alphaapollo.reasoning.loop import RoundRecord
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


class RaisingSessionLLM:
    """A ``SessionLLM`` that raises if ``propose`` is called (proves replay is model-free)."""

    def propose(self, messages):  # noqa: ANN001, ANN201
        raise AssertionError("replay must NOT call the live model (D-05)")


def _spec() -> ProblemSpec:
    return ProblemSpec(problem_statement="compute", domain=Domain.MATH)


def _session() -> ProblemSession:
    return ProblemSession(
        id="sess-replay",
        created_at=datetime.datetime.now(datetime.timezone.utc),
        spec=_spec(),
    )


def _store(tmp_path: pathlib.Path) -> TrajectoryStore:
    return TrajectoryStore(
        jsonl_path=tmp_path / "traj.jsonl",
        artifacts=ArtifactStore(tmp_path / "artifacts"),
    )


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


def _run_to_solve(tmp_path: pathlib.Path):
    fail = _Report(
        verdict=Verdict.FAIL,
        trust_level=0,
        repairable_failures=[
            {"layer": "executable", "details": {"failing_test": "t::c", "message": "assert x"}}
        ],
    )
    store = _store(tmp_path)
    from alphaapollo.reasoning import Orchestrator

    orch = Orchestrator(store=store, session_id="sess-replay")
    graph = FakeVerifierGraph([fail, _solve_report()])
    llm = FakeSessionLLM(["broken", "fixed \\boxed{42}"])
    loop = ProposeEvaluateReviseLoop(
        verifier_graph=graph,
        llm=llm,
        router=ModelRouter(),
        orchestrator=orch,
        store=store,
        builder=SolutionPackageBuilder(),
    )
    result = loop.run(_session(), branch=BranchState(branch_id="b0"))
    return result, store


# ===========================================================================
# Barrel export
# ===========================================================================
def test_barrel_exports_loop_surface() -> None:
    from alphaapollo.reasoning import (
        AimeBoxedStrategy,
        AnswerExtractStrategy,
        LoopError as LE,
        LoopResult as LR,
        ProposeEvaluateReviseLoop as P,
        RoundRecord as RR,
        SessionLLMJudgeAdapter,
    )

    assert P is ProposeEvaluateReviseLoop
    assert LE is LoopError
    assert LR is LoopResult
    assert RR is RoundRecord
    assert AnswerExtractStrategy is not None
    assert AimeBoxedStrategy is not None
    assert SessionLLMJudgeAdapter is not None


# ===========================================================================
# Replay equivalence (XCUT-04)
# ===========================================================================
def test_replay_reproduces_trust_and_package(tmp_path: pathlib.Path) -> None:
    live, store = _run_to_solve(tmp_path)

    # Replay re-feeds the recorded completions through a FRESH verifier graph with
    # the SAME scripted reports, driven by a RaisingSessionLLM (model-free).
    replay_graph = FakeVerifierGraph(
        [
            _Report(
                verdict=Verdict.FAIL,
                trust_level=0,
                repairable_failures=[
                    {"layer": "executable", "details": {"failing_test": "t::c", "message": "assert x"}}
                ],
            ),
            _solve_report(),
        ]
    )
    replayed = replay_session(
        _session(),
        branch=BranchState(branch_id="b0"),
        store=store,
        verifier_graph=replay_graph,
        builder=SolutionPackageBuilder(),
    )

    assert replayed.final_trust == live.final_trust
    assert replayed.solution_package is not None
    assert live.solution_package is not None
    assert (
        replayed.solution_package.trust_level == live.solution_package.trust_level
    )
    assert replayed.solution_package.confidence == live.solution_package.confidence
    assert (
        replayed.solution_package.model_dump() == live.solution_package.model_dump()
    )


def test_replay_is_model_free(tmp_path: pathlib.Path) -> None:
    _live, store = _run_to_solve(tmp_path)

    replay_graph = FakeVerifierGraph(
        [
            _Report(
                verdict=Verdict.FAIL,
                trust_level=0,
                repairable_failures=[
                    {"layer": "executable", "details": {"failing_test": "t::c", "message": "assert x"}}
                ],
            ),
            _solve_report(),
        ]
    )
    # A RaisingSessionLLM proves the replay never calls the live model (D-05).
    replayed = replay_session(
        _session(),
        branch=BranchState(branch_id="b0"),
        store=store,
        verifier_graph=replay_graph,
        builder=SolutionPackageBuilder(),
        llm=RaisingSessionLLM(),
    )
    assert replayed.final_trust >= 2


if __name__ == "__main__":  # pragma: no cover
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
