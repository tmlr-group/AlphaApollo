"""Constructed Workflow/controller checks for episode-level memory settlement."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

import alphaapollo.workflows._resources.lifecycle as lifecycle_resources
from alphaapollo.evolving.memory import MemoryBackendRegistry, WorkingMemory
from alphaapollo.reasoning.robotics import EpisodeOutcome, EpisodeValidity
from alphaapollo.reasoning.robotics import evaluator as evaluator_module
from alphaapollo.reasoning.robotics.evaluator import (
    FatalRoboticsEvaluationError,
    RoboticsEvaluator,
)
from alphaapollo.reasoning.runtime import AgentResult
from alphaapollo.workflows.config import MemoryConfig
from alphaapollo.workflows.memory import WORKFLOW_MEMORY_HEADER, WorkflowMemorySession
from alphaapollo.workflows.memory.episode import RoboticsEpisodeMemory
from tests.reasoning.robotics.test_controller import _spec
from tests.reasoning.robotics.test_evaluator import _Backend, _result
from tests.workflows import test_robotics_workflow as workflow_tests
from tests.workflows.memory.test_episode import _committed, _terminal_result


def _compose_memory(tmp_path, monkeypatch, *, adapter="robotics", **kwargs):
    raw_config = workflow_tests._workflow_raw_config

    def with_memory(directory):
        raw = raw_config(directory)
        raw["memory"] = {"mode": "working", "adapter": adapter, "profile": "full"}
        return raw

    monkeypatch.setattr(workflow_tests, "_workflow_raw_config", with_memory)
    return workflow_tests._compose(tmp_path, monkeypatch, **kwargs)


@pytest.mark.parametrize("adapter", ["robotics", "unified"])
@pytest.mark.parametrize(
    ("options", "expected_outcome"),
    [
        ({}, EpisodeOutcome.FAILURE),
        ({"budget": 4}, EpisodeOutcome.FAILURE),
        ({"success_after": 1}, EpisodeOutcome.SUCCESS),
    ],
)
def test_workflow_stores_one_controller_outcome_only_after_persistence(
    tmp_path, monkeypatch, adapter, options, expected_outcome
):
    method, identity, backend, _, owned = _compose_memory(
        tmp_path, monkeypatch, adapter=adapter, **options
    )
    memory = method._session._memory
    persisted = tmp_path / "persisted-episode.txt"
    spec = _spec(prediction_horizon=10, replan_steps=5, policy_horizon=10)
    staged = []

    def persist(_index, _specification, result, _elapsed):
        assert _committed(tmp_path) == []
        staged.append(memory._staged[spec.episode_id][2])
        persisted.write_text(result.terminal_reason)
        return result

    evaluator = RoboticsEvaluator(
        method=method,
        activate_backend=lambda: backend,
        load_cached=lambda *_: None,
        persist=persist,
        fatal_error=lambda: None,
        invalid_episode_retries=0,
    )
    try:
        [result] = evaluator.evaluate([spec])
        assert persisted.read_text() == result.terminal_reason
        assert result.validity is EpisodeValidity.VALID, result.error
        assert result.outcome is expected_outcome
        assert identity["memory"]["adapter"] == adapter
        assert identity["memory"]["outcome_projection"] == "controller_v1"
        assert len(_committed(tmp_path)) == 1
        assert memory._staged == {}
        method.settle_episode_result(result=result, accepted=True)
        assert len(_committed(tmp_path)) == 1
        recalled = memory.recall(task_key="row-0", instruction="do task", episode_id="next-episode")
        assert WORKFLOW_MEMORY_HEADER in recalled
        assert '"source":"robotics-controller"' in recalled
        assert f'"success":{str(result.correct).lower()}' in recalled
        assert f'"termination_reason":"{result.terminal_reason}"' in recalled
        assert '"agent_summary_trust":"untrusted"' in recalled
        summary = result.driver_attempts[0].decision.evidence["agent"]["trajectory"]["final_text"]
        assert f'"agent_summary":{json.dumps(summary, ensure_ascii=False)}' in recalled
        assert "private-sentinel" not in recalled
        assert "reset_seed" not in recalled
        if not options:
            # A completed graph is a measured task failure here, despite its
            # verifier passing and its last Agent turn being nonterminal.
            assert staged[0].turns[-1].environment_transition.done is False
            assert staged[0].turns[-1].environment_transition.success is None
    finally:
        lifecycle_resources._shutdown_resources(owned)


@pytest.mark.parametrize("failure", ["persistence", "fatal"])
def test_workflow_drops_staged_memory_when_persistence_or_run_fails(tmp_path, monkeypatch, failure):
    method, _, backend, _, owned = _compose_memory(tmp_path, monkeypatch)
    memory = method._session._memory
    persisted = False

    def persist(*_args):
        nonlocal persisted
        assert _committed(tmp_path) == []
        if failure == "persistence":
            raise OSError("episode store unavailable")
        persisted = True
        return "stored"

    evaluator = RoboticsEvaluator(
        method=method,
        activate_backend=lambda: backend,
        load_cached=lambda *_: None,
        persist=persist,
        fatal_error=lambda: RuntimeError("late fatal") if persisted else None,
        invalid_episode_retries=0,
    )
    try:
        expected_error = OSError if failure == "persistence" else FatalRoboticsEvaluationError
        with pytest.raises(expected_error):
            evaluator.evaluate([_spec(prediction_horizon=10, replan_steps=5, policy_horizon=10)])
        assert _committed(tmp_path) == []
        assert memory._staged == {}
    finally:
        lifecycle_resources._shutdown_resources(owned)


def test_next_workflow_episode_receives_recalled_controller_evidence(tmp_path, monkeypatch):
    method, _, backend, requests, owned = _compose_memory(tmp_path, monkeypatch)
    spec = _spec(prediction_horizon=10, replan_steps=5, policy_horizon=10)
    evaluator = RoboticsEvaluator(
        method=method,
        activate_backend=lambda: backend,
        load_cached=lambda *_: None,
        persist=lambda _index, _specification, result, _elapsed: result,
        fatal_error=lambda: None,
        invalid_episode_retries=0,
    )
    try:
        results = evaluator.evaluate(
            [spec, replace(spec, episode_id="run:suite:000:001", rollout_index=1)]
        )
        assert all(result.validity is EpisodeValidity.VALID for result in results)
        assert len(_committed(tmp_path)) == 2
        planner_requests = [request for request in requests if ":plan:" in request.request_id]
        assert len(planner_requests) == 2
        assert WORKFLOW_MEMORY_HEADER not in json.dumps(planner_requests[0].messages)
        second_prompt = json.dumps(planner_requests[1].messages)
        assert WORKFLOW_MEMORY_HEADER in second_prompt
        assert "robotics-controller" in second_prompt
        assert results[0].terminal_reason in second_prompt
    finally:
        lifecycle_resources._shutdown_resources(owned)


def _memory(tmp_path, *, controller_outcomes=True, adapter="robotics"):
    return RoboticsEpisodeMemory(
        WorkflowMemorySession(
            MemoryConfig(adapter=adapter, profile="full"),
            workflow_name="evaluation:profile-v1",
            run_id="run-1",
            journal_path=tmp_path / "workflow-memory.jsonl",
        ),
        controller_outcomes=controller_outcomes,
    )


def _stage(memory, result):
    memory.stage(
        task_key="task-0",
        instruction="place the bowl",
        episode_id=result.spec.episode_id,
        # There need not be any Agent terminal for a controller outcome.
        result=AgentResult(task_id="stage", final_text="unconfirmed claim", turns=()),
    )


@pytest.mark.parametrize("validity", list(EpisodeValidity)[1:])
def test_invalid_controller_results_cannot_become_task_memory(tmp_path, validity):
    memory = _memory(tmp_path)
    result = _result(_spec(), validity)
    _stage(memory, result)

    memory.settle_result(result=result, accepted=True)

    assert _committed(tmp_path) == []
    assert memory._staged == {}


@pytest.mark.parametrize("outcome", [None, "SUCCESS"])
def test_controller_memory_requires_a_typed_outcome(tmp_path, outcome):
    memory = _memory(tmp_path)
    result = replace(_result(_spec(), EpisodeValidity.VALID), outcome=outcome)
    _stage(memory, result)

    memory.settle_result(result=result, accepted=True)

    assert _committed(tmp_path) == []


def test_retry_stores_only_the_final_controller_outcome(tmp_path, monkeypatch):
    memory = _memory(tmp_path)
    spec = _spec()
    invalid = _result(spec, EpisodeValidity.EVIDENCE_INVALID)
    valid = _result(spec, EpisodeValidity.VALID)
    outcomes = iter((invalid, valid))

    class Method:
        def settle_episode_result(self, *, result, accepted):
            assert result is valid
            memory.settle_result(result=result, accepted=accepted)

    def run(*_args, retry_ordinal):
        assert _committed(tmp_path) == []
        result = next(outcomes)
        _stage(memory, result)
        return result

    monkeypatch.setattr(evaluator_module, "run_robot_episode", run)
    evaluator = RoboticsEvaluator(
        method=Method(),
        activate_backend=_Backend,
        load_cached=lambda *_: None,
        persist=lambda _index, _specification, result, _elapsed: result,
        fatal_error=lambda: None,
        invalid_episode_retries=1,
    )

    assert evaluator.evaluate([spec]) == [valid]
    assert len(_committed(tmp_path)) == 1
    assert memory._staged == {}


def test_legacy_typed_settlement_keeps_the_terminal_agent_projection(tmp_path):
    memory = _memory(tmp_path, controller_outcomes=False)
    result = replace(_result(_spec(), EpisodeValidity.VALID), outcome=EpisodeOutcome.SUCCESS)
    memory.stage(
        task_key="task-0",
        instruction="place the bowl",
        episode_id=result.spec.episode_id,
        result=_terminal_result(),
    )

    memory.settle_result(result=result, accepted=True)

    recalled = memory.recall(task_key="task-0", instruction="place the bowl", episode_id="next")
    assert '"schema_version":1' in recalled
    assert '"success":false' in recalled
    assert '"termination_reason":"policy_horizon_exhausted"' in recalled


@pytest.mark.parametrize("adapter", ["robotics", "unified"])
@pytest.mark.parametrize("cross_run", [False, True])
def test_controller_outcomes_keep_persistent_cross_run_scoping(tmp_path, adapter, cross_run):
    store = WorkingMemory()
    registry = MemoryBackendRegistry()
    registry.register("shared", lambda _config: store)

    def memory(run_id):
        return RoboticsEpisodeMemory(
            WorkflowMemorySession(
                MemoryConfig(
                    mode="persistent",
                    adapter=adapter,
                    profile="full",
                    cross_run=cross_run,
                    persistent_backend="shared",
                    persistent_config={},
                ),
                workflow_name="evaluation:profile-v1",
                run_id=run_id,
                journal_path=tmp_path / f"{run_id}.jsonl",
                backends=registry,
            ),
            controller_outcomes=True,
        )

    first = memory("run-1")
    result = _result(_spec(), EpisodeValidity.VALID)
    _stage(first, result)
    first.settle_result(result=result, accepted=True)
    second = memory("run-2")
    recalled = second.recall(task_key="task-0", instruction="place the bowl", episode_id="next")

    assert (WORKFLOW_MEMORY_HEADER in recalled) is cross_run
    if cross_run:
        assert '"source":"robotics-controller"' in recalled
        assert '"success":false' in recalled


def test_evaluator_keeps_old_method_bool_settlement(monkeypatch):
    calls = []

    class Method:
        def settle_episode_memory(self, *, episode_id, accepted):
            calls.append((episode_id, accepted))

    spec = _spec()
    result = _result(spec, EpisodeValidity.VALID)
    monkeypatch.setattr(evaluator_module, "run_robot_episode", lambda *_args, retry_ordinal: result)
    evaluator = RoboticsEvaluator(
        method=Method(),
        activate_backend=_Backend,
        load_cached=lambda *_: None,
        persist=lambda *_: "stored",
        fatal_error=lambda: None,
        invalid_episode_retries=0,
    )

    assert evaluator.evaluate([spec]) == ["stored"]
    assert calls == [(spec.episode_id, True)]
