# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Tests for the robot environment: lifecycle, budgets, and termination oracle."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest

from alphaapollo.common.environment.base import EnvironmentContext, EnvironmentState
from alphaapollo.common.environment.default.bridge import ToolBridgeResult
from alphaapollo.common.environment.robotics import (
    RobotEnvironment,
    RobotObservation,
    RobotResetResult,
    RobotTask,
    RobotTransition,
    project_model_action,
)
from alphaapollo.common.execution import ToolError, ToolRequest, ToolResponse
from alphaapollo.common.execution.robotics import (
    RobotObservation as CanonicalRobotObservation,
)
from alphaapollo.common.execution.robotics import RobotTask as CanonicalRobotTask
from alphaapollo.common.execution.robotics.backends.fake import FakeBackend
from alphaapollo.common.execution.tools.schemas import ToolCallRecord
from alphaapollo.common.generation import ToolCall


def _observation() -> RobotObservation:
    return RobotObservation(state=[0.0, 0.0, 0.0], artifact_refs=())


def _context(*, task_payload: dict[str, Any] | None = None) -> EnvironmentContext:
    payload = (
        {"benchmark": "fake", "environment_version": "test-v1"}
        if task_payload is None
        else task_payload
    )
    return EnvironmentContext(
        session_id="s1",
        actor="solver",
        task_id="t1",
        user_prompt="pick the red cube",
        task_payload=payload,
    )


def _tool_call(
    name: str,
    arguments: str | None = None,
    call_id: str = "c1",
) -> dict[str, Any]:
    if arguments is None:
        arguments = json.dumps({"instruction": "pick the red cube"}) if name == "vla_act" else "{}"
    return {
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": arguments},
            }
        ]
    }


def _finish(status: str = "success") -> dict[str, Any]:
    return _tool_call(
        "finish",
        json.dumps({"status": status, "summary": "agent-requested stop"}),
    )


class FakeRobotBackend:
    """Deterministic backend with mutable authoritative episode state."""

    def __init__(self) -> None:
        self.reset_calls: list[RobotTask] = []
        self.close_count = 0
        self.closed = False
        self.terminated = False
        self.truncated = False
        self.success: bool | None = None
        self.termination_reason: str | None = None
        self.steps_used = 0
        self._observation = _observation()
        self.observe_error: Exception | None = None

    def reset(self, task: RobotTask) -> RobotResetResult:
        self.reset_calls.append(task)
        return RobotResetResult(observation=self._observation)

    def observe(self) -> RobotObservation:
        if self.observe_error is not None:
            raise self.observe_error
        return self._observation

    def execute(self, action: Any) -> RobotTransition:
        del action
        return RobotTransition(
            observation=self._observation,
            terminated=self.terminated,
            truncated=self.truncated,
            success=self.success,
            termination_reason=self.termination_reason,
            steps_used=self.steps_used,
        )

    def close(self) -> None:
        self.close_count += 1
        self.closed = True


class ScriptedBridge:
    """Return pre-built tool results and record each dispatched action."""

    def __init__(self, results: list[ToolBridgeResult]) -> None:
        self._results = list(results)
        self.dispatched: list[Any] = []
        self.closed = False

    def dispatch(self, action: Any, context: Any) -> ToolBridgeResult:
        self.dispatched.append((action, context))
        return self._results.pop(0)

    def close(self) -> None:
        self.closed = True


def _ok_result(call_id: str = "c1", tool_id: str = "vla_act") -> ToolBridgeResult:
    return ToolBridgeResult(
        request=ToolRequest(call_id=call_id, tool_id=tool_id),
        response=ToolResponse(call_id=call_id, tool_id=tool_id, stdout="{}"),
        record=ToolCallRecord(tool_id=tool_id, args={}, stdout="{}"),
    )


def _payload(transition: Any) -> dict[str, Any]:
    value = json.loads(transition.observation)
    assert isinstance(value, dict)
    return value


def test_planner_text_does_not_terminate() -> None:
    env = RobotEnvironment(backend=FakeRobotBackend(), tool_bridge=ScriptedBridge([]))
    env.init(_context())

    transition = env.step("task completed")

    assert transition.done is False
    assert transition.success is None
    payload = _payload(transition)
    assert payload["environment_terminated"] is False
    assert payload["environment_success"] is None
    assert payload["next_action_required"] is True
    assert payload["planner_text"] == "task completed"


def test_finish_cannot_fabricate_success() -> None:
    env = RobotEnvironment(backend=FakeRobotBackend(), tool_bridge=ScriptedBridge([]))
    env.init(_context())

    transition = env.step(_finish("success"))

    assert transition.done is False
    assert transition.success is None
    payload = _payload(transition)
    assert payload["environment_success"] is None
    assert payload["environment_terminated"] is False
    assert payload["next_action_required"] is True
    assert payload["tool"]["advisory"] is True
    assert payload["agent_claim"] == "success"


def test_custom_finish_tool_uses_the_canonical_finish_schema() -> None:
    env = RobotEnvironment(
        backend=FakeRobotBackend(),
        tool_bridge=ScriptedBridge([]),
        finish_tool_id="stop_episode",
    )
    env.init(_context())

    transition = env.step(
        _tool_call(
            "stop_episode",
            json.dumps({"status": "stuck", "summary": "object is unreachable"}),
        )
    )

    assert transition.done is False
    payload = _payload(transition)
    assert payload["tool"]["advisory"] is True
    assert payload["agent_claim"] == "stuck"


def test_every_tool_result_exposes_episode_status() -> None:
    bridge = ScriptedBridge([_ok_result()])
    env = RobotEnvironment(backend=FakeRobotBackend(), tool_bridge=bridge)
    env.init(_context())

    transition = env.step(_tool_call("vla_act"))

    assert transition.done is False
    payload = _payload(transition)
    for field in ("environment_terminated", "environment_success", "next_action_required"):
        assert field in payload
    assert payload["tool"]["ok"] is True


def test_backend_termination_closes_episode() -> None:
    backend = FakeRobotBackend()
    backend.terminated = True
    backend.success = True
    backend.termination_reason = "task_completed"
    env = RobotEnvironment(backend=backend, tool_bridge=ScriptedBridge([_ok_result()]))
    env.init(_context())

    transition = env.step(_tool_call("vla_act"))

    assert transition.done is True
    assert transition.success is True
    assert transition.termination_reason == "task_completed"
    assert env.state is EnvironmentState.TERMINATED


def test_backend_truncation_is_not_success() -> None:
    backend = FakeRobotBackend()
    backend.truncated = True
    env = RobotEnvironment(backend=backend, tool_bridge=ScriptedBridge([_ok_result()]))
    env.init(_context())

    transition = env.step(_tool_call("vla_act"))

    assert transition.done is True
    assert transition.success is False
    payload = _payload(transition)
    assert payload["environment_terminated"] is True
    assert payload["next_action_required"] is False


def test_max_turns_budget_exhausted() -> None:
    bridge = ScriptedBridge([_ok_result(call_id="c1"), _ok_result(call_id="c2")])
    env = RobotEnvironment(
        backend=FakeRobotBackend(),
        tool_bridge=bridge,
        max_turns=1,
    )
    env.init(_context())

    first = env.step(_tool_call("vla_act", call_id="c1"))
    second = env.step(_tool_call("vla_act", call_id="c2"))

    assert first.done is False
    assert second.done is True
    assert second.success is False
    assert second.termination_reason == "max_turns_exhausted"
    assert len(bridge.dispatched) == 1  # the second call was never executed


def test_max_episode_steps_budget_exhausted() -> None:
    backend = FakeRobotBackend()
    bridge = ScriptedBridge([_ok_result()])
    env = RobotEnvironment(
        backend=backend,
        tool_bridge=bridge,
        max_episode_steps=5,
    )
    env.init(_context())
    backend.steps_used = 10  # the primitive consumed steps past the budget

    transition = env.step(_tool_call("vla_act"))

    assert transition.done is True
    assert transition.success is False
    assert transition.termination_reason == "max_episode_steps_exhausted"
    payload = _payload(transition)
    assert payload["environment_terminated"] is True
    assert payload["next_action_required"] is False


def test_projection_error_is_nonterminal() -> None:
    env = RobotEnvironment(backend=FakeRobotBackend(), tool_bridge=ScriptedBridge([]))
    env.init(_context())

    # A tool call without an id is a parse error, not a terminal answer.
    action = {
        "tool_calls": [{"type": "function", "function": {"name": "vla_act", "arguments": "{}"}}]
    }
    transition = env.step(action)

    assert transition.done is False
    payload = _payload(transition)
    assert payload["tool"]["status"] == "rejected"


def test_bridge_error_is_nonterminal() -> None:
    error = ToolBridgeResult(
        request=ToolRequest(call_id="c1", tool_id="vla_act"),
        error=ToolError(
            stage="catalog",
            code="unknown_tool",
            message="unknown tool",
            call_id="c1",
            tool_id="vla_act",
        ),
    )
    env = RobotEnvironment(backend=FakeRobotBackend(), tool_bridge=ScriptedBridge([error]))
    env.init(_context())

    transition = env.step(_tool_call("vla_act"))

    assert transition.done is False
    payload = _payload(transition)
    assert payload["tool"]["error"]["code"] == "unknown_tool"


def test_close_is_idempotent() -> None:
    backend = FakeRobotBackend()
    bridge = ScriptedBridge([])
    env = RobotEnvironment(backend=backend, tool_bridge=bridge)
    env.init(_context())

    env.close()
    env.close()

    assert backend.close_count == 1
    assert bridge.closed is True
    assert env.state is EnvironmentState.CLOSED


def test_init_builds_robot_task() -> None:
    backend = FakeRobotBackend()
    env = RobotEnvironment(backend=backend, tool_bridge=ScriptedBridge([]))
    result = env.init(
        _context(
            task_payload={
                "benchmark": "libero",
                "instruction": "pick the red cube",
                "environment_version": "v1",
            }
        )
    )

    assert backend.reset_calls == [
        RobotTask(
            task_id="t1",
            benchmark="libero",
            instruction="pick the red cube",
            environment_version="v1",
        )
    ]
    assert result.observation == "pick the red cube"


def test_environment_reexports_canonical_robot_contracts() -> None:
    assert RobotTask is CanonicalRobotTask
    assert RobotObservation is CanonicalRobotObservation


def test_canonical_fake_backend_initializes_without_an_adapter() -> None:
    backend = FakeBackend(initial_observation=_observation())
    env = RobotEnvironment(backend=backend, tool_bridge=ScriptedBridge([]))

    env.init(_context())

    assert backend.task == RobotTask(
        task_id="t1",
        benchmark="fake",
        instruction="pick the red cube",
        environment_version="test-v1",
    )
    env.close()


def test_init_rejects_missing_robot_task_identity() -> None:
    env = RobotEnvironment(backend=FakeRobotBackend(), tool_bridge=ScriptedBridge([]))

    with pytest.raises(ValueError, match="benchmark"):
        env.init(_context(task_payload={"environment_version": "test-v1"}))

    other = RobotEnvironment(backend=FakeRobotBackend(), tool_bridge=ScriptedBridge([]))
    with pytest.raises(ValueError, match="environment_version"):
        other.init(_context(task_payload={"benchmark": "fake"}))


def test_catalog_rejects_invalid_arguments_without_dispatching() -> None:
    bridge = ScriptedBridge([])
    env = RobotEnvironment(backend=FakeRobotBackend(), tool_bridge=bridge)
    env.init(_context())

    transition = env.step(_tool_call("vla_act", "{}"))

    assert transition.done is False
    payload = _payload(transition)
    assert payload["tool"]["error"]["code"] == "invalid_arguments"
    assert bridge.dispatched == []


@pytest.mark.parametrize("action", ["planner prose", _tool_call("vla_act")])
def test_observation_fault_is_an_episode_local_failure(action: Any) -> None:
    backend = FakeRobotBackend()
    bridge = ScriptedBridge([] if isinstance(action, str) else [_ok_result()])
    env = RobotEnvironment(backend=backend, tool_bridge=bridge)
    env.init(_context())
    backend.observe_error = RuntimeError("camera offline")

    transition = env.step(action)

    assert transition.done is True
    assert transition.success is False
    assert transition.termination_reason == "internal_error"
    payload = _payload(transition)
    assert payload["error"]["message"] == "camera offline"
    assert payload["environment_terminated"] is True
    assert payload["next_action_required"] is False


def test_single_tool_call_continuation_keeps_the_matching_call() -> None:
    env = RobotEnvironment(
        backend=FakeRobotBackend(),
        tool_bridge=ScriptedBridge([_ok_result()]),
    )
    env.init(_context())
    transition = env.step(_tool_call("vla_act"))
    response = SimpleNamespace(
        content="",
        tool_calls=(ToolCall(id="c1", name="vla_act", arguments="{}"),),
    )

    messages = env.continuation_messages(response, transition)

    assert [call["id"] for call in messages[0]["tool_calls"]] == ["c1"]
    assert messages[1]["role"] == "tool"
    assert messages[1]["tool_call_id"] == "c1"


def test_parallel_tool_call_error_produces_a_valid_continuation() -> None:
    env = RobotEnvironment(backend=FakeRobotBackend(), tool_bridge=ScriptedBridge([]))
    env.init(_context())
    action = {
        "tool_calls": [
            {
                "id": "c1",
                "type": "function",
                "function": {"name": "vla_act", "arguments": "{}"},
            },
            {
                "id": "c2",
                "type": "function",
                "function": {"name": "vla_act", "arguments": "{}"},
            },
        ]
    }
    transition = env.step(action)
    response = SimpleNamespace(
        content="",
        tool_calls=(
            ToolCall(id="c1", name="vla_act", arguments="{}"),
            ToolCall(id="c2", name="vla_act", arguments="{}"),
        ),
    )

    messages = env.continuation_messages(response, transition)

    assert "tool_calls" not in messages[0]
    assert messages[1]["role"] == "user"


def test_project_model_action_text_is_none() -> None:
    assert project_model_action("some planner prose") is None


def test_project_model_action_tool_call() -> None:
    projected = project_model_action(_tool_call("vla_act"))
    assert isinstance(projected, ToolRequest)
    assert projected.tool_id == "vla_act"


def test_observation_payload_serializes_nested_frozen_backend_metadata() -> None:
    from alphaapollo.common.environment.robotics.projection import observation_to_payload

    observation = RobotObservation(
        state={"proprio": {"robot0_eef_pos": [0.0, 0.1, 1.0]}},
        backend_metadata={
            "backend": "libero",
            "environment": {"suite": "libero_spatial", "camera": {"height": 256}},
            "artifact_roles": {"fixed_camera": "abc123"},
        },
    )

    payload = observation_to_payload(observation)

    encoded = json.loads(json.dumps(payload, sort_keys=True))
    assert encoded["backend_metadata"]["environment"]["camera"]["height"] == 256
    assert encoded["state"]["proprio"]["robot0_eef_pos"] == [0.0, 0.1, 1.0]
