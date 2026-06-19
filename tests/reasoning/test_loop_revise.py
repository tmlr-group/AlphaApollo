"""Task-1 loop tests: propose/verify/revise + dual termination (03-06).

Covers ``ProposeEvaluateReviseLoop.run`` (REASON-01): the executable trust-2 solve
exit (D-04), AIME weak-judge convergence + budget exhaustion (D-17c/d) ending as
``BranchStatus.FAILED`` with a disambiguating ``termination_reason``, the
non-repairable D-03 early stop, GT-free weak-judge revise feedback (D-17b/c) behind
an injectable per-benchmark extract/format seam (D-16) with ``</think>``-robust
extraction (D-19b), the ``SessionLLMJudgeAdapter`` (thinking-off, D-19a), stderr
capping (D-01), and the retained per-round ``RoundRecord`` view (D-18b).

GPU/vLLM-free via ``FakeSessionLLM`` + ``FakeJudgeClient`` and recorded fakes.
``from __future__ import annotations`` first; flat ``test_*`` funcs.
"""

from __future__ import annotations

import pathlib
from typing import Any

import pytest

from alphaapollo.execution.artifact_store import ArtifactStore
from alphaapollo.reasoning import Orchestrator
from alphaapollo.reasoning.loop import (
    AimeBoxedStrategy,
    LoopError,
    LoopResult,
    ProposeEvaluateReviseLoop,
    RoundRecord,
    SessionLLMJudgeAdapter,
)
from alphaapollo.reasoning.model_router import ModelRouter
from alphaapollo.schema.enums import BranchStatus, Domain, Verdict, VerifierLayer
from alphaapollo.schema.models import (
    BranchState,
    ProblemSession,
    ProblemSpec,
    VerifierResult,
)
from alphaapollo.session.solution_builder import SolutionPackageBuilder
from alphaapollo.trajectory.store import TrajectoryStore
from alphaapollo.verifiers.base import JudgeClient

from tests.reasoning.conftest import FakeSessionLLM


# ===========================================================================
# Fakes & fixtures
# ===========================================================================
class FakeVerifierGraph:
    """A scripted ``VerifierGraph`` stand-in returning a queued report per verify.

    Each ``verify`` call pops the next report from ``reports`` (the last report is
    reused once the queue is drained so an over-long run still terminates).
    Records every ``(candidate, spec)`` pair for assertions.
    """

    def __init__(self, reports: list[Any]) -> None:
        self._reports = list(reports)
        self._index = 0
        self.calls: list[tuple[Any, Any]] = []

    def verify(self, candidate: Any, spec: Any, config: Any = None) -> Any:
        self.calls.append((candidate, spec))
        idx = min(self._index, len(self._reports) - 1)
        self._index += 1
        return self._reports[idx]


class _Report:
    """Minimal duck-typed ``VerifierGraphReport`` for the loop tests."""

    def __init__(
        self,
        *,
        verdict: Verdict,
        trust_level: int,
        repairable_failures: list[dict] | None = None,
        results: list[VerifierResult] | None = None,
    ) -> None:
        self.verdict = verdict
        self.trust_level = trust_level
        self.repairable_failures = repairable_failures or []
        self.results = results or []

    @property
    def is_solve(self) -> bool:
        return self.verdict is Verdict.PASS and self.trust_level >= 2


def _spec(domain: Domain = Domain.MATH) -> ProblemSpec:
    return ProblemSpec(problem_statement="compute the value", domain=domain)


def _session(spec: ProblemSpec | None = None) -> ProblemSession:
    import datetime

    return ProblemSession(
        id="sess-loop",
        created_at=datetime.datetime.now(datetime.timezone.utc),
        spec=spec or _spec(),
    )


def _branch() -> BranchState:
    return BranchState(branch_id="b0")


def _store(tmp_path: pathlib.Path) -> TrajectoryStore:
    return TrajectoryStore(
        jsonl_path=tmp_path / "traj.jsonl",
        artifacts=ArtifactStore(tmp_path / "artifacts"),
    )


def _loop(
    tmp_path: pathlib.Path,
    *,
    graph: Any,
    llm: Any,
    max_revise_rounds: int = 4,
) -> tuple[ProposeEvaluateReviseLoop, TrajectoryStore]:
    store = _store(tmp_path)
    orch = Orchestrator(store=store, session_id="sess-loop")
    loop = ProposeEvaluateReviseLoop(
        verifier_graph=graph,
        llm=llm,
        router=ModelRouter(),
        orchestrator=orch,
        store=store,
        builder=SolutionPackageBuilder(),
        max_revise_rounds=max_revise_rounds,
    )
    return loop, store


# ===========================================================================
# Executable line — trust-2 solve after a repairable revise (D-04)
# ===========================================================================
def test_executable_revise_raises_to_trust2_solve(tmp_path: pathlib.Path) -> None:
    fail = _Report(
        verdict=Verdict.FAIL,
        trust_level=0,
        repairable_failures=[
            {"layer": "executable", "details": {"failing_test": "t::case", "message": "assert 1 == 2"}}
        ],
    )
    solve = _Report(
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
    graph = FakeVerifierGraph([fail, solve])
    llm = FakeSessionLLM(["broken attempt", "fixed \\boxed{1}"])
    loop, _ = _loop(tmp_path, graph=graph, llm=llm)

    result = loop.run(_session(), branch=_branch())

    assert result.final_trust >= 2
    assert result.branch.status is BranchStatus.VERIFIED
    assert result.termination_reason == "verified"


def test_executable_revise_prompt_keeps_failing_pytest_case(tmp_path: pathlib.Path) -> None:
    fail = _Report(
        verdict=Verdict.FAIL,
        trust_level=0,
        repairable_failures=[
            {"layer": "executable", "details": {"failing_test": "tests/test_x::test_add", "message": "assert add(1,1)==3"}}
        ],
    )
    solve = _Report(verdict=Verdict.PASS, trust_level=2)
    graph = FakeVerifierGraph([fail, solve])
    llm = FakeSessionLLM(["broken", "fixed"])
    loop, _ = _loop(tmp_path, graph=graph, llm=llm)

    loop.run(_session(), branch=_branch())

    # Round-1 (revise) messages must carry the failing pytest case + assertion (D-01).
    revise_msgs = llm.calls[1]
    blob = "\n".join(m["content"] for m in revise_msgs)
    assert "tests/test_x::test_add" in blob
    assert "assert add(1,1)==3" in blob


# ===========================================================================
# AIME line — weak-judge convergence (D-17c/d), FAILED + aime_converged
# ===========================================================================
def _weak_fail(feedback: str, wrong_step: int | None = 1) -> _Report:
    return _Report(
        verdict=Verdict.FAIL,
        trust_level=0,
        repairable_failures=[
            {
                "layer": "weak",
                "details": {
                    "weak_step_feedback": feedback,
                    "wrong_step": wrong_step,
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
                details={"extracted": 42, "format_valid": True},
            )
        ],
    )


def _aime_converged() -> _Report:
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


def test_aime_weak_judge_convergence_ends_failed_with_reason(tmp_path: pathlib.Path) -> None:
    graph = FakeVerifierGraph([_weak_fail("step 1 wrong"), _aime_converged()])
    llm = FakeSessionLLM(["wrong \\boxed{42}", "right \\boxed{96}"])
    loop, _ = _loop(tmp_path, graph=graph, llm=llm)

    result = loop.run(_session(), branch=_branch())

    assert result.branch.status is BranchStatus.FAILED
    assert result.branch.status is not BranchStatus.VERIFIED
    assert result.termination_reason == "aime_converged"
    # No infinite loop: it stopped at the convergence round (2 proposes).
    assert llm.call_count == 2


def test_aime_revise_prompt_carries_weak_feedback_no_gt(tmp_path: pathlib.Path) -> None:
    graph = FakeVerifierGraph([_weak_fail("re-check step 1: 12*8 is not 100"), _aime_converged()])
    llm = FakeSessionLLM(["wrong \\boxed{100}", "right \\boxed{96}"])
    loop, _ = _loop(tmp_path, graph=graph, llm=llm)

    loop.run(_session(), branch=_branch())

    revise_msgs = llm.calls[1]
    blob = "\n".join(m["content"] for m in revise_msgs)
    assert "re-check step 1: 12*8 is not 100" in blob
    # The model's own extracted answer is surfaced; NO gold/expected.
    assert "gold" not in blob.lower()
    assert "expected" not in blob.lower()


# ===========================================================================
# FAILED disambiguation — aime_converged vs non_repairable (XCUT-03)
# ===========================================================================
def test_non_repairable_fail_stops_at_round0(tmp_path: pathlib.Path) -> None:
    nonrep = _Report(verdict=Verdict.FAIL, trust_level=0, repairable_failures=[])
    graph = FakeVerifierGraph([nonrep])
    llm = FakeSessionLLM(["garbage unparseable"])
    loop, _ = _loop(tmp_path, graph=graph, llm=llm)

    result = loop.run(_session(), branch=_branch())

    assert result.branch.status is BranchStatus.FAILED
    assert result.termination_reason == "non_repairable"
    assert llm.call_count == 1  # no second propose


def test_two_failed_meanings_share_enum_differ_in_reason(tmp_path: pathlib.Path) -> None:
    # aime_converged
    g1 = FakeVerifierGraph([_aime_converged()])
    l1 = FakeSessionLLM(["\\boxed{96}"])
    loop1, _ = _loop(tmp_path / "a", graph=g1, llm=l1)
    r1 = loop1.run(_session(), branch=_branch())

    # non_repairable
    g2 = FakeVerifierGraph([_Report(verdict=Verdict.FAIL, trust_level=0, repairable_failures=[])])
    l2 = FakeSessionLLM(["junk"])
    loop2, _ = _loop(tmp_path / "b", graph=g2, llm=l2)
    r2 = loop2.run(_session(), branch=_branch())

    assert r1.branch.status is BranchStatus.FAILED
    assert r2.branch.status is BranchStatus.FAILED
    assert r1.termination_reason != r2.termination_reason
    assert r1.termination_reason == "aime_converged"
    assert r2.termination_reason == "non_repairable"


# ===========================================================================
# Budget exhaustion — all-failing revise stops at max_revise_rounds (XCUT-05)
# ===========================================================================
def test_all_failing_stops_at_budget_exhausted(tmp_path: pathlib.Path) -> None:
    repairable = _Report(
        verdict=Verdict.FAIL,
        trust_level=0,
        repairable_failures=[
            {"layer": "weak", "details": {"weak_step_feedback": "still wrong", "wrong_step": 1}}
        ],
        results=[
            VerifierResult(
                verifier_id="answer_checker",
                layer=VerifierLayer.EXECUTABLE,
                trust_level=1,
                verdict=Verdict.PASS,
                score=1.0,
                details={"extracted": 1, "format_valid": True},
            )
        ],
    )
    graph = FakeVerifierGraph([repairable])
    llm = FakeSessionLLM(["a", "b", "c", "d", "e", "f", "g", "h"])
    loop, _ = _loop(tmp_path, graph=graph, llm=llm, max_revise_rounds=3)

    result = loop.run(_session(), branch=_branch())

    assert result.branch.status is BranchStatus.FAILED
    assert result.termination_reason == "budget_exhausted"
    # round 0 + 3 revise = 4 proposes
    assert llm.call_count == 4


# ===========================================================================
# Per-round records (D-18b) — the 03-07 improvement evaluator's input
# ===========================================================================
def test_rounds_retains_per_round_records(tmp_path: pathlib.Path) -> None:
    graph = FakeVerifierGraph([_weak_fail("step 1 wrong"), _aime_converged()])
    llm = FakeSessionLLM(["wrong \\boxed{42}", "right \\boxed{96}"])
    loop, _ = _loop(tmp_path, graph=graph, llm=llm)

    result = loop.run(_session(), branch=_branch())

    assert len(result.rounds) == 2
    assert all(isinstance(r, RoundRecord) for r in result.rounds)
    assert [r.round_index for r in result.rounds] == [0, 1]
    # Round 0 carries the weak-judge step-issue; round 1 (converged) has none.
    r0 = result.rounds[0]
    assert any("weak_step_feedback" in rf.get("details", {}) for rf in r0.repairable_failures)
    assert result.rounds[1].repairable_failures == []
    # Each round retains its output_ref (the recorded completion blob ref).
    assert all(r.output_ref is not None for r in result.rounds)
    # extracted / format_valid present per round.
    assert result.rounds[1].extracted == 96
    assert result.rounds[1].format_valid is True


# ===========================================================================
# </think>-robust extraction (D-19b)
# ===========================================================================
def test_aime_strategy_extracts_after_think() -> None:
    strat = AimeBoxedStrategy()
    extracted, valid = strat.extract_and_validate(
        "<think>let me compute 12*8</think>\n\nThe answer is \\boxed{96}"
    )
    assert extracted == 96
    assert valid is True


def test_aime_strategy_ignores_boxed_inside_think() -> None:
    strat = AimeBoxedStrategy()
    extracted, valid = strat.extract_and_validate(
        "<think>maybe \\boxed{123}</think>\n\nno final answer here"
    )
    assert valid is False
    assert extracted is None


def test_aime_strategy_plain_boxed() -> None:
    strat = AimeBoxedStrategy()
    extracted, valid = strat.extract_and_validate("the result is \\boxed{42}")
    assert extracted == 42
    assert valid is True


# ===========================================================================
# Injectable per-benchmark strategy seam (D-16)
# ===========================================================================
def test_answer_strategy_is_injectable(tmp_path: pathlib.Path) -> None:
    class StubStrategy:
        def extract_and_validate(self, completion: str) -> tuple[str | None, bool]:
            return ("STUB", True)

    graph = FakeVerifierGraph([_aime_converged()])
    llm = FakeSessionLLM(["\\boxed{96}"])
    store = _store(tmp_path)
    orch = Orchestrator(store=store, session_id="sess-loop")
    loop = ProposeEvaluateReviseLoop(
        verifier_graph=graph,
        llm=llm,
        router=ModelRouter(),
        orchestrator=orch,
        store=store,
        builder=SolutionPackageBuilder(),
        answer_strategy=StubStrategy(),
    )
    result = loop.run(_session(), branch=_branch())
    assert result.rounds[0].extracted == "STUB"


# ===========================================================================
# stderr cap (D-01 / T-03-06-02)
# ===========================================================================
def test_oversized_stderr_truncated_in_revise_prompt(tmp_path: pathlib.Path) -> None:
    huge = "X" * 9000
    fail = _Report(
        verdict=Verdict.FAIL,
        trust_level=0,
        repairable_failures=[
            {"layer": "executable", "details": {"failing_test": "t::c", "message": huge}}
        ],
    )
    solve = _Report(verdict=Verdict.PASS, trust_level=2)
    graph = FakeVerifierGraph([fail, solve])
    llm = FakeSessionLLM(["broken", "fixed"])
    store = _store(tmp_path)
    orch = Orchestrator(store=store, session_id="sess-loop")
    loop = ProposeEvaluateReviseLoop(
        verifier_graph=graph,
        llm=llm,
        router=ModelRouter(),
        orchestrator=orch,
        store=store,
        builder=SolutionPackageBuilder(),
        stderr_cap=256,
    )
    loop.run(_session(), branch=_branch())
    revise_blob = "\n".join(m["content"] for m in llm.calls[1])
    # The 9000-char message must not appear verbatim; capped well below it.
    assert huge not in revise_blob
    assert revise_blob.count("X") <= 256 + 8  # cap + a little marker slack


# ===========================================================================
# Config fail-loud
# ===========================================================================
def test_non_positive_round_cap_fails_loud(tmp_path: pathlib.Path) -> None:
    store = _store(tmp_path)
    orch = Orchestrator(store=store, session_id="sess-loop")
    with pytest.raises(LoopError):
        ProposeEvaluateReviseLoop(
            verifier_graph=FakeVerifierGraph([]),
            llm=FakeSessionLLM([]),
            router=ModelRouter(),
            orchestrator=orch,
            store=store,
            builder=SolutionPackageBuilder(),
            max_revise_rounds=0,
        )


# ===========================================================================
# SessionLLMJudgeAdapter (thinking-off D-19a; </think>-robust parse D-19b)
# ===========================================================================
def test_judge_adapter_is_judgeclient() -> None:
    adapter = SessionLLMJudgeAdapter(FakeSessionLLM(['{"converged": true}']))
    assert isinstance(adapter, JudgeClient)


def test_judge_adapter_parses_bare_verdict() -> None:
    llm = FakeSessionLLM(['{"converged": false, "wrong_step": 2, "step_feedback": "bad", "format_issue": null}'])
    adapter = SessionLLMJudgeAdapter(llm)
    verdict = adapter.judge(problem="p", solution="s", steps=None)
    assert verdict["converged"] is False
    assert verdict["wrong_step"] == 2
    assert verdict["step_feedback"] == "bad"
    # the judge prompt went through llm.propose
    assert llm.call_count == 1


def test_judge_adapter_tolerates_stray_think() -> None:
    llm = FakeSessionLLM(['<think>hmm</think>\n{"converged": true, "wrong_step": null}'])
    adapter = SessionLLMJudgeAdapter(llm)
    verdict = adapter.judge(problem="p", solution="s", steps=None)
    assert verdict["converged"] is True


def test_judge_adapter_never_handed_gold(tmp_path: pathlib.Path) -> None:
    # The adapter's judge() signature exposes only problem/solution/steps — never
    # final_answer / gold. A grep-style structural check on the call.
    llm = FakeSessionLLM(['{"converged": true}'])
    adapter = SessionLLMJudgeAdapter(llm)
    adapter.judge(problem="p", solution="s")
    sent = llm.calls[0]
    blob = "\n".join(m["content"] for m in sent)
    assert "gold" not in blob.lower()


if __name__ == "__main__":  # pragma: no cover
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
