# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""VanillaWorkflow: propose -> verify -> revise control flow, config-driven."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from alphaapollo.reasoning.eval.trajectory_metrics import reduce_trajectory
from alphaapollo.reasoning.session import build_store
from alphaapollo.reasoning.workflows import (
    EvaluationConfig,
    RoleConfig,
    ScriptedBackend,
    ToolConfig,
    WorkflowConfig,
    build_vanilla_workflow,
    parse_verdict,
)
from alphaapollo.schema import Domain, ProblemView, Verdict

_GOLD_KEYS = {"gold", "gold_answer", "success_criteria", "expected_answer"}


def _config() -> WorkflowConfig:
    return WorkflowConfig(
        solver=RoleConfig(backend="fake"),
        verifier=RoleConfig(backend="fake"),
        tools=ToolConfig(solver=("python_code",), verifier=("python_code",)),
        evaluation=EvaluationConfig(conditions=("no_tool", "python_code"), k=1),
        max_rounds=2,
    )


def _view() -> ProblemView:
    return ProblemView(statement="What is 2+2?", domain=Domain.MATH)


def test_pass_on_first_round_returns_immediately(tmp_path: Path) -> None:
    store = build_store(tmp_path / "t.jsonl", tmp_path / "art")
    wf = build_vanilla_workflow(
        _config(),
        condition="no_tool",
        session_id="p0",
        store=store,
        solver_backend=ScriptedBackend("answer is \\boxed{4}"),
        verifier_backend=ScriptedBackend("looks right\nVERDICT: PASS"),
    )
    result = wf.run(_view())
    store.close()
    assert result.verifier_passed is True
    assert result.certified is False
    assert result.rounds == 1
    assert result.termination_reason == "verifier_pass"
    assert result.final_answer == "4"


def test_fail_triggers_one_revision(tmp_path: Path) -> None:
    solver_turns = iter(["first try \\boxed{3}", "corrected \\boxed{4}"])
    verifier_turns = iter(
        ["wrong\nVERDICT: FAIL\nFEEDBACK: 2+2 is not 3", "now right\nVERDICT: PASS"]
    )
    store = build_store(tmp_path / "t.jsonl", tmp_path / "art")
    wf = build_vanilla_workflow(
        _config(),
        condition="no_tool",
        session_id="p0",
        store=store,
        solver_backend=ScriptedBackend(lambda _m: next(solver_turns)),
        verifier_backend=ScriptedBackend(lambda _m: next(verifier_turns)),
    )
    result = wf.run(_view())
    store.close()
    assert result.rounds == 2
    assert result.final_answer == "4"
    assert result.termination_reason == "verifier_pass"

    events = [json.loads(line) for line in (tmp_path / "t.jsonl").read_text().splitlines()]
    types = [e["type"] for e in events]
    # Control-flow spine (model-interaction EVIDENCE events filtered out): unchanged.
    control = [t for t in types if t != "EvidenceAdded"]
    assert control == [
        "ProblemUnderstood",
        "HypothesisCreated",
        "VerifierFailed",
        "HypothesisCreated",
        "VerifierPassed",
        "SolutionPackaged",
    ]
    # Complete model interactions are now persisted for the no_tool condition too
    # (#158): one EvidenceAdded per model turn -- 2 rounds x (solver + verifier) x 1
    # turn each = 4 -- and each carries a model_interaction capture + usage.
    model_events = [e for e in events if e["type"] == "EvidenceAdded"]
    assert len(model_events) == 4
    assert all(e["payload"]["capture_kind"] == "model_interaction" for e in model_events)
    assert {e["payload"]["role"] for e in model_events} == {"solver", "verifier"}


def test_pass_without_answer_is_downgraded_and_forces_revision(tmp_path: Path) -> None:
    # Round 0: a prose conclusion with NO extractable answer; the verifier says
    # PASS, but strictness downgrades it to FAIL so the run does not terminate
    # "solved" yet unscoreable. Round 1: the solver boxes an answer and passes.
    solver_turns = iter(["The reasoning is complete and correct.", "final \\boxed{4}"])
    verifier_turns = iter(["looks fine\nVERDICT: PASS", "now scoreable\nVERDICT: PASS"])
    store = build_store(tmp_path / "t.jsonl", tmp_path / "art")
    wf = build_vanilla_workflow(
        _config(),
        condition="no_tool",
        session_id="p0",
        store=store,
        solver_backend=ScriptedBackend(lambda _m: next(solver_turns)),
        verifier_backend=ScriptedBackend(lambda _m: next(verifier_turns)),
    )
    result = wf.run(_view())
    store.close()
    assert result.rounds == 2
    assert result.final_answer == "4"
    assert result.termination_reason == "verifier_pass"

    events = [json.loads(line) for line in (tmp_path / "t.jsonl").read_text().splitlines()]
    control = [e["type"] for e in events if e["type"] != "EvidenceAdded"]
    # Round-0 PASS was downgraded, so it is recorded as VerifierFailed.
    assert control == [
        "ProblemUnderstood",
        "HypothesisCreated",
        "VerifierFailed",
        "HypothesisCreated",
        "VerifierPassed",
        "SolutionPackaged",
    ]


def test_pass_on_empty_box_is_downgraded(tmp_path: Path) -> None:
    # An empty \boxed{} extracts to "" (not None); strictness must still treat it
    # as no-answer and refuse the PASS rather than terminating unscoreable.
    solver_turns = iter(["here \\boxed{}", "fixed \\boxed{4}"])
    verifier_turns = iter(["ok\nVERDICT: PASS", "ok\nVERDICT: PASS"])
    store = build_store(tmp_path / "t.jsonl", tmp_path / "art")
    wf = build_vanilla_workflow(
        _config(),
        condition="no_tool",
        session_id="p0",
        store=store,
        solver_backend=ScriptedBackend(lambda _m: next(solver_turns)),
        verifier_backend=ScriptedBackend(lambda _m: next(verifier_turns)),
    )
    result = wf.run(_view())
    store.close()
    assert result.rounds == 2
    assert result.final_answer == "4"
    assert result.termination_reason == "verifier_pass"


def test_pass_without_answer_never_certifies_unscoreable(tmp_path: Path) -> None:
    # A solver that never boxes an answer + a verifier that always PASSes must not
    # terminate as solved: strictness keeps it unscoreable and runs to max_rounds.
    store = build_store(tmp_path / "t.jsonl", tmp_path / "art")
    wf = build_vanilla_workflow(
        _config(),
        condition="no_tool",
        session_id="p0",
        store=store,
        solver_backend=ScriptedBackend("done, the reasoning stands."),
        verifier_backend=ScriptedBackend("great\nVERDICT: PASS"),
    )
    result = wf.run(_view())
    store.close()
    assert result.final_answer is None
    assert result.verifier_passed is False
    assert result.termination_reason == "max_rounds"


def test_persistent_fail_stops_at_max_rounds(tmp_path: Path) -> None:
    store = build_store(tmp_path / "t.jsonl", tmp_path / "art")
    wf = build_vanilla_workflow(
        _config(),
        condition="no_tool",
        session_id="p0",
        store=store,
        solver_backend=ScriptedBackend("try \\boxed{9}"),
        verifier_backend=ScriptedBackend("no\nVERDICT: FAIL\nFEEDBACK: still wrong"),
    )
    result = wf.run(_view())
    store.close()
    assert result.rounds == 2  # max_rounds
    assert result.verifier_passed is False
    assert result.termination_reason == "max_rounds"


def test_gt_isolation_no_gold_in_trajectory(tmp_path: Path) -> None:
    # The workflow only ever receives a gold-free ProblemView; assert no gold-bearing
    # key appears anywhere in the persisted trajectory payloads.
    store = build_store(tmp_path / "t.jsonl", tmp_path / "art")
    wf = build_vanilla_workflow(
        _config(),
        condition="no_tool",
        session_id="p0",
        store=store,
        solver_backend=ScriptedBackend("\\boxed{4}"),
        verifier_backend=ScriptedBackend("VERDICT: PASS"),
    )
    wf.run(_view())
    store.close()
    for line in (tmp_path / "t.jsonl").read_text().splitlines():
        payload_keys = _all_keys(json.loads(line))
        assert not (_GOLD_KEYS & payload_keys), payload_keys


def test_condition_selects_tool_environment(tmp_path: Path) -> None:
    # python_code runs the tool then finalizes; no_tool ignores the tag entirely.
    tool_turns = iter(["compute\n<python_code>print(2+2)</python_code>", "so \\boxed{4}"])
    store_tool = build_store(tmp_path / "tool.jsonl", tmp_path / "tool-art")
    wf_tool = build_vanilla_workflow(
        _config(),
        condition="python_code",
        session_id="p0",
        store=store_tool,
        solver_backend=ScriptedBackend(lambda _m: next(tool_turns)),
        verifier_backend=ScriptedBackend("VERDICT: PASS"),
    )
    r_tool = wf_tool.run(_view())
    store_tool.close()
    assert r_tool.solver_tool_calls == 1

    # Under no_tool the SAME first output is treated as a final answer (no parsing).
    store_text = build_store(tmp_path / "text.jsonl", tmp_path / "text-art")
    wf_text = build_vanilla_workflow(
        _config(),
        condition="no_tool",
        session_id="p1",
        store=store_text,
        solver_backend=ScriptedBackend("compute\n<python_code>print(2+2)</python_code>"),
        verifier_backend=ScriptedBackend("VERDICT: PASS"),
    )
    r_text = wf_text.run(_view())
    store_text.close()
    assert r_text.solver_tool_calls == 0  # no_tool env never parses the tag


def test_tool_budget_exhaustion_is_unscoreable_not_a_clean_finish(tmp_path: Path) -> None:
    # A solver that never stops calling Python must not be recorded as a normal
    # answer: the run hits max_turns and the final answer stays None (unscoreable).
    store = build_store(tmp_path / "t.jsonl", tmp_path / "art")
    wf = build_vanilla_workflow(
        _config(),
        condition="python_code",
        session_id="p0",
        store=store,
        solver_backend=ScriptedBackend("<python_code>print(1)</python_code>"),
        verifier_backend=ScriptedBackend("VERDICT: FAIL\nFEEDBACK: no answer"),
    )
    result = wf.run(_view())
    store.close()
    assert result.final_answer is None  # never boxed an answer -> unscoreable
    assert result.solver_tool_calls >= 1


def test_over_budget_refusal_is_not_a_tool_failure(tmp_path: Path) -> None:
    # Two tools execute and succeed, a third is refused (budget spent), then the model
    # answers. The refusal must not count as a tool call or a failure.
    config = WorkflowConfig(
        solver=RoleConfig(backend="fake"),
        verifier=RoleConfig(backend="fake"),
        tools=ToolConfig(solver=("python_code",), verifier=(), max_tool_calls=2),
        evaluation=EvaluationConfig(conditions=("no_tool", "python_code"), k=1),
        max_rounds=1,
    )
    turns = iter(
        [
            "<python_code>print(1)</python_code>",
            "<python_code>print(2)</python_code>",
            "<python_code>print(3)</python_code>",  # over budget -> refused
            "final \\boxed{204}",
        ]
    )
    store = build_store(tmp_path / "t.jsonl", tmp_path / "art")
    wf = build_vanilla_workflow(
        config,
        condition="python_code",
        session_id="p0",
        store=store,
        solver_backend=ScriptedBackend(lambda _m: next(turns)),
        verifier_backend=ScriptedBackend("VERDICT: PASS"),
    )
    result = wf.run(_view())
    store.close()
    assert result.final_answer == "204"
    assert result.solver_tool_calls == 2  # the two executed calls, not the refusal
    assert result.solver_tool_failures == 0  # a refusal is not a failure
    reduced = reduce_trajectory(tmp_path / "t.jsonl")
    assert reduced.solver_tool_calls == result.solver_tool_calls
    assert reduced.solver_tool_failures == result.solver_tool_failures

    types = [json.loads(line)["type"] for line in (tmp_path / "t.jsonl").read_text().splitlines()]
    assert "ToolFailed" not in types  # no failure event for a refusal


def test_malformed_python_call_reduces_as_generic_failure(tmp_path: Path) -> None:
    turns = iter(
        [
            "<python_code>print(1)</python_code><python_code>print(2)</python_code>",
            "recovered \\boxed{4}",
        ]
    )
    store = build_store(tmp_path / "t.jsonl", tmp_path / "art")
    wf = build_vanilla_workflow(
        _config(),
        condition="python_code",
        session_id="p0",
        store=store,
        solver_backend=ScriptedBackend(lambda _m: next(turns)),
        verifier_backend=ScriptedBackend("VERDICT: PASS"),
    )
    result = wf.run(_view())
    store.close()

    reduced = reduce_trajectory(tmp_path / "t.jsonl")

    assert result.final_answer == "4"
    assert reduced.solver_tool_calls == result.solver_tool_calls == 1
    assert reduced.solver_tool_failures == result.solver_tool_failures == 1
    assert reduced.solver_python_tool_failures == result.solver_python_tool_failures == 0


def test_python_code_through_production_environment_stack(tmp_path: Path) -> None:
    # Hermetic Stage-3 wiring proof: drive the PRODUCTION path
    # AlphaApolloAgentRuntime -> AgentRuntimeEnvironmentAdapter -> AgentEnvironment ->
    # GatewayToolBridge (real ingress/normalize) with an in-process executor (no
    # Podman). This exercises the real Environment stack, not the reference env.
    from alphaapollo.reasoning.workflows.fakes import FakeToolExecutor
    from tests.common.environment.fakes import CanonicalTestToolBridge

    turns = iter(["compute\n<python_code>print(2 + 2)</python_code>", "so \\boxed{4}"])
    store = build_store(tmp_path / "t.jsonl", tmp_path / "art")
    wf = build_vanilla_workflow(
        _config(),
        condition="python_code",
        session_id="p0",
        store=store,
        solver_backend=ScriptedBackend(lambda _m: next(turns)),
        verifier_backend=ScriptedBackend("VERDICT: PASS"),
        tool_bridge_factory=lambda: CanonicalTestToolBridge(FakeToolExecutor()),
    )
    result = wf.run(_view())
    store.close()
    assert result.final_answer == "4"
    assert result.solver_tool_calls == 1
    assert result.verifier_passed is True
    reduced = reduce_trajectory(tmp_path / "t.jsonl")
    assert reduced.solver_tool_calls == result.solver_tool_calls
    assert reduced.solver_tool_failures == result.solver_tool_failures


def test_production_stack_persists_completed_turn_before_later_backend_error(
    tmp_path: Path,
) -> None:
    from alphaapollo.reasoning.workflows.fakes import FakeToolExecutor
    from tests.common.environment.fakes import CanonicalTestToolBridge

    turns = iter(["<python_code>print(2 + 2)</python_code>"])
    store = build_store(tmp_path / "t.jsonl", tmp_path / "art")
    workflow = build_vanilla_workflow(
        _config(),
        condition="python_code",
        session_id="p0",
        store=store,
        solver_backend=ScriptedBackend(lambda _messages: next(turns)),
        verifier_backend=ScriptedBackend("VERDICT: PASS"),
        tool_bridge_factory=lambda: CanonicalTestToolBridge(FakeToolExecutor()),
    )

    with pytest.raises(StopIteration):
        workflow.run(_view())
    store.close()

    reduced = reduce_trajectory(tmp_path / "t.jsonl")
    assert reduced.solver_tool_calls == 1
    assert reduced.prompt_tokens > 0
    assert reduced.completion_tokens > 0


def test_parse_verdict_forms() -> None:
    assert parse_verdict("VERDICT: PASS").verdict is Verdict.PASS
    assert parse_verdict("blah\nVERDICT: FAIL\nFEEDBACK: x").verdict is Verdict.FAIL
    assert parse_verdict("no verdict here").verdict is Verdict.FAIL  # conservative
    last = parse_verdict("VERDICT: PASS\nVERDICT: FAIL")
    assert last.verdict is Verdict.FAIL  # last line wins
    fail = parse_verdict("VERDICT: FAIL")
    assert fail.feedback  # a FAIL always carries at least a default note


def test_parse_verdict_is_token_exact_not_substring() -> None:
    # "NOT PASS" / "FAIL, not PASS" must not be misread by substring containment.
    assert parse_verdict("VERDICT: NOT PASS").verdict is Verdict.FAIL
    assert parse_verdict("VERDICT: FAIL, not PASS").verdict is Verdict.FAIL
    assert parse_verdict("VERDICT: PASS.").verdict is Verdict.PASS  # trailing punctuation ok


def test_nonzero_exit_counts_as_a_tool_failure(tmp_path: Path) -> None:
    # A Python tool that runs but exits non-zero is an execution failure, not a success.
    from alphaapollo.common.execution.protocols import ToolResponse

    def failing_tool(request):
        return ToolResponse(
            call_id=request.call_id,
            tool_id=request.tool_id,
            stdout="",
            stderr="Traceback: boom",
            exit_code=1,
        )

    turns = iter(["<python_code>raise SystemExit(1)</python_code>", "recovered \\boxed{4}"])
    store = build_store(tmp_path / "t.jsonl", tmp_path / "art")
    wf = build_vanilla_workflow(
        _config(),
        condition="python_code",
        session_id="p0",
        store=store,
        seed=0,
        solver_backend=ScriptedBackend(lambda _m: next(turns)),
        verifier_backend=ScriptedBackend("VERDICT: PASS"),
        tool_executor_factory=lambda: _FailingExecutor(failing_tool),
    )
    result = wf.run(_view())
    store.close()
    assert result.solver_tool_calls == 1
    assert result.solver_tool_failures == 1  # non-zero exit counts as a failure
    reduced = reduce_trajectory(tmp_path / "t.jsonl")
    assert reduced.solver_tool_calls == result.solver_tool_calls
    assert reduced.solver_tool_failures == result.solver_tool_failures


class _FailingExecutor:
    def __init__(self, handler) -> None:
        self._handler = handler

    def execute(self, request, context):  # noqa: ANN001
        return self._handler(request)


def _all_keys(obj: object) -> set[str]:
    keys: set[str] = set()
    if isinstance(obj, dict):
        for key, value in obj.items():
            keys.add(key)
            keys |= _all_keys(value)
    elif isinstance(obj, list):
        for item in obj:
            keys |= _all_keys(item)
    return keys


def test_mixed_role_environments_still_record_every_tool_call(tmp_path: Path) -> None:
    """The two roles can resolve to different Environments; neither may silence the other.

    A fake solver runs the offline reference Environment (no store sink) while a real
    verifier runs the production stack (which has one). A single combined
    ``env_records_tools`` flag let the verifier's sink suppress the workflow's emission
    for BOTH roles, leaving nothing to write the solver's tool events -- an authoritative
    zero, since traj.jsonl is now the cost ledger.
    """

    from alphaapollo.reasoning.workflows.config import VerifierConfig
    from alphaapollo.reasoning.workflows.fakes import FakeToolExecutor

    config = WorkflowConfig(
        solver=RoleConfig(backend="fake"),
        verifier=VerifierConfig(backend="openai_compatible", base_url="http://127.0.0.1:1"),
        tools=ToolConfig(solver=("python_code",), verifier=("python_code",)),
        evaluation=EvaluationConfig(conditions=("no_tool", "python_code"), k=1),
        max_rounds=1,
    )
    turns = iter(["compute\n<python_code>print(2 + 2)</python_code>", "so \\boxed{4}"])
    store = build_store(tmp_path / "t.jsonl", tmp_path / "art")
    wf = build_vanilla_workflow(
        config,
        condition="python_code",
        session_id="p0",
        store=store,
        solver_backend=ScriptedBackend(lambda _m: next(turns)),
        verifier_backend=ScriptedBackend("VERDICT: PASS"),
        tool_executor_factory=FakeToolExecutor,
    )
    result = wf.run(_view())
    store.close()

    assert result.solver_tool_calls == 1
    reduced = reduce_trajectory(tmp_path / "t.jsonl")
    assert reduced.solver_tool_calls == result.solver_tool_calls


def test_a_lost_tool_event_is_published_as_partial_not_complete(tmp_path: Path) -> None:
    """A swallowed Environment sink failure must not be stamped as whole evidence."""

    from alphaapollo.common.trajectory import TrajectoryStore
    from alphaapollo.reasoning.eval.trajectory_metrics import (
        METRICS_EVIDENCE_PARTIAL,
        materialize_trajectory_metrics,
        reduce_trajectory_evidence,
    )
    from alphaapollo.reasoning.workflows.fakes import FakeToolExecutor
    from alphaapollo.schema import TrajectoryEventType
    from tests.common.environment.fakes import CanonicalTestToolBridge

    original_append = TrajectoryStore.append

    def drop_tool_events(self, event):
        if event.type in (TrajectoryEventType.TOOL_CALLED, TrajectoryEventType.TOOL_FAILED):
            raise OSError("simulated disk error while recording the tool event")
        return original_append(self, event)

    turns = iter(["compute\n<python_code>print(2 + 2)</python_code>", "so \\boxed{4}"])
    store = build_store(tmp_path / "t.jsonl", tmp_path / "art")
    wf = build_vanilla_workflow(
        _config(),
        condition="python_code",
        session_id="p0",
        store=store,
        solver_backend=ScriptedBackend(lambda _m: next(turns)),
        verifier_backend=ScriptedBackend("VERDICT: PASS"),
        tool_bridge_factory=lambda: CanonicalTestToolBridge(FakeToolExecutor()),
    )
    TrajectoryStore.append = drop_tool_events
    try:
        result = wf.run(_view())
    finally:
        TrajectoryStore.append = original_append
        store.close()

    # The run itself is unaffected: losing evidence must never change model execution.
    assert result.final_answer == "4"
    assert result.solver_tool_calls == 1

    metrics, gaps = reduce_trajectory_evidence(tmp_path / "t.jsonl")
    assert metrics.solver_tool_calls == 0  # the event really is gone
    assert gaps  # ...and the ledger says so
    payload = materialize_trajectory_metrics({}, tmp_path / "t.jsonl")
    assert payload["metrics_evidence_status"] == METRICS_EVIDENCE_PARTIAL
