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

from alphaapollo.common.artifacts.schemas import ArtifactRef
from alphaapollo.common.environment.base import (
    EnvironmentContext,
    EnvironmentLifecycleError,
    EnvironmentState,
)
from alphaapollo.common.environment.default.bridge import TextOnlyToolBridge, ToolBridgeResult
from alphaapollo.common.environment.robotics import (
    RobotEnvironment,
    RobotObservation,
    RobotTask,
    project_model_action,
)
from alphaapollo.common.execution import ToolError, ToolRequest, ToolResponse
from alphaapollo.common.execution.robotics import (
    BackendRobotEpisode,
    EpisodeResetContext,
    RobotEpisodeStatus,
    RobotResetResult,
    RobotTransition,
    to_public_robot_observation,
)
from alphaapollo.common.execution.robotics import (
    RobotObservation as CanonicalRobotObservation,
)
from alphaapollo.common.execution.robotics import (
    RobotTask as CanonicalRobotTask,
)
from alphaapollo.common.execution.robotics.backends.fake import FakeBackend
from alphaapollo.common.execution.tools import ToolCatalog
from alphaapollo.common.execution.tools.robotics import ROBOTICS_TOOL_SPECS, VLA_ACT_SPEC
from alphaapollo.common.execution.tools.schemas import ToolCallRecord
from alphaapollo.common.generation import ToolCall
from alphaapollo.common.trajectory.recorder import (
    EnvironmentEventKind,
    RecordingEnvironmentEventSink,
)


def _png_bytes(top_left: tuple[int, int, int] = (255, 0, 0)) -> bytes:
    """A real 2x2 PNG whose corners differ, so a rotation is detectable."""

    import io

    from PIL import Image

    image = Image.new("RGB", (2, 2), (0, 0, 255))
    image.putpixel((0, 0), top_left)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _observation() -> RobotObservation:
    return RobotObservation(state=[0.0, 0.0, 0.0], artifact_refs=())


def _context(
    *,
    task_payload: dict[str, Any] | None = None,
    user_prompt: str = "pick the red cube",
    seed: int | None = 7,
    simulator_seed: int | None = 7,
) -> EnvironmentContext:
    payload = dict(
        {"benchmark": "fake", "environment_version": "test-v1"}
        if task_payload is None
        else task_payload
    )
    nested = payload.get("backend_metadata")
    nested_has_seed = isinstance(nested, dict) and "simulator_seed" in nested
    if simulator_seed is not None and "simulator_seed" not in payload and not nested_has_seed:
        payload["simulator_seed"] = simulator_seed
    return EnvironmentContext(
        session_id="s1",
        actor="solver",
        task_id="t1",
        seed=seed,
        user_prompt=user_prompt,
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
        self.reset_contexts: list[EpisodeResetContext] = []
        self.reset_error: Exception | None = None
        self.reset_info: dict[str, Any] = {}
        self.close_count = 0
        self.closed = False
        self._terminated = False
        self._truncated = False
        self._success: bool | None = None
        self._termination_reason: str | None = None
        self.terminated_error: Exception | None = None
        self.truncated_error: Exception | None = None
        self.success_error: Exception | None = None
        self.termination_reason_error: Exception | None = None
        self.steps_used = 0
        self._observation = _observation()
        self.observe_error: Exception | None = None
        self.close_error: Exception | None = None

    def reset(
        self,
        task: RobotTask,
        context: EpisodeResetContext,
    ) -> RobotResetResult:
        self.reset_calls.append(task)
        self.reset_contexts.append(context)
        if self.reset_error is not None:
            raise self.reset_error
        return RobotResetResult(observation=self._observation, info=self.reset_info)

    @property
    def terminated(self) -> bool:
        if self.terminated_error is not None:
            raise self.terminated_error
        return self._terminated

    @terminated.setter
    def terminated(self, value: bool) -> None:
        self._terminated = value

    @property
    def truncated(self) -> bool:
        if self.truncated_error is not None:
            raise self.truncated_error
        return self._truncated

    @truncated.setter
    def truncated(self, value: bool) -> None:
        self._truncated = value

    @property
    def success(self) -> bool | None:
        if self.success_error is not None:
            raise self.success_error
        return self._success

    @success.setter
    def success(self, value: bool | None) -> None:
        self._success = value

    @property
    def termination_reason(self) -> str | None:
        if self.termination_reason_error is not None:
            raise self.termination_reason_error
        return self._termination_reason

    @termination_reason.setter
    def termination_reason(self, value: str | None) -> None:
        self._termination_reason = value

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

    def status(self) -> RobotEpisodeStatus:
        return RobotEpisodeStatus(
            terminated=self.terminated,
            truncated=self.truncated,
            success=self.success,
            termination_reason=self.termination_reason,
            episode_steps_used=self.steps_used,
        )

    def close(self) -> None:
        self.close_count += 1
        if self.close_error is not None:
            raise self.close_error
        self.closed = True


class SingleReadBackend(FakeRobotBackend):
    """Terminal backend whose verdict properties may be read only once.

    A second read raises, so an implementation that re-reads the properties
    after the environment's guarded snapshot lets the fault escape ``step``
    instead of ending only this episode. A real simulator handle behaves the
    same way once the episode's process or socket is gone.
    """

    def __init__(self) -> None:
        super().__init__()
        self.reads: dict[str, int] = {}
        self._status_calls = 0
        self._terminated = True
        self._success = True
        self._termination_reason = "task_success"

    def _read(self, name: str, value: Any) -> Any:
        self.reads[name] = self.reads.get(name, 0) + 1
        if self.reads[name] > 1:
            raise RuntimeError(f"backend {name} is readable once per step")
        return value

    @property
    def terminated(self) -> bool:
        return bool(self._read("terminated", self._terminated))

    @property
    def truncated(self) -> bool:
        return bool(self._read("truncated", self._truncated))

    @property
    def success(self) -> bool | None:
        return self._read("success", self._success)

    @property
    def termination_reason(self) -> str | None:
        return self._read("termination_reason", self._termination_reason)

    def status(self) -> RobotEpisodeStatus:
        self._status_calls += 1
        if self._status_calls == 1:
            return RobotEpisodeStatus(
                terminated=False,
                truncated=False,
                success=None,
                termination_reason=None,
                episode_steps_used=self.steps_used,
            )
        return super().status()


class ScriptedBridge:
    """Return pre-built tool results and record each dispatched action."""

    def __init__(self, results: list[ToolBridgeResult]) -> None:
        self._results = list(results)
        self.dispatched: list[Any] = []
        self.closed = False
        self.dispatch_error: Exception | None = None
        self.close_error: Exception | None = None

    def dispatch(self, action: Any, context: Any) -> ToolBridgeResult:
        self.dispatched.append((action, context))
        if self.dispatch_error is not None:
            raise self.dispatch_error
        return self._results.pop(0)

    def close(self) -> None:
        if self.close_error is not None:
            raise self.close_error
        self.closed = True


def test_environment_rejects_raw_backend_before_lifecycle_side_effects() -> None:
    backend = FakeRobotBackend()
    bridge = ScriptedBridge([])

    with pytest.raises(TypeError, match="episode must implement RobotEpisode"):
        RobotEnvironment(
            episode=backend,
            instruction="pick the red cube",
            task_id="t1",
            benchmark="fake",
            tool_bridge=bridge,
        )

    assert backend.reset_calls == []
    assert backend.reset_contexts == []
    assert backend.steps_used == 0
    assert backend.close_count == 0
    assert bridge.dispatched == []


def _environment(
    *,
    backend: Any,
    tool_bridge: Any,
    instruction: str = "pick the red cube",
    task_id: str = "t1",
    benchmark: str = "fake",
    environment_version: str = "test-v1",
    backend_metadata: dict[str, Any] | None = None,
    initial_state_index: int = 0,
    simulator_seed: int | None = 7,
    **options: Any,
) -> RobotEnvironment:
    seed = 7 if simulator_seed is None else simulator_seed
    episode = BackendRobotEpisode(
        backend=backend,
        task=RobotTask(
            task_id=task_id,
            benchmark=benchmark,
            instruction=instruction,
            environment_version=environment_version,
            backend_metadata=backend_metadata or {},
        ),
        reset_context=EpisodeResetContext(
            episode_id="s1",
            initial_state_index=initial_state_index,
            simulator_seed=seed,
        ),
    )
    return RobotEnvironment(
        episode=episode,
        instruction=instruction,
        task_id=task_id,
        benchmark=benchmark,
        tool_bridge=tool_bridge,
        **options,
    )


class SelectiveFailingSink:
    def __init__(self, *failed_kinds: EnvironmentEventKind) -> None:
        self.failed_kinds = set(failed_kinds)
        self.payloads: dict[EnvironmentEventKind, dict[str, Any]] = {}

    def emit(
        self,
        kind: EnvironmentEventKind,
        session: Any,
        payload: dict[str, Any] | None = None,
        capture: Any = None,
    ) -> None:
        del session, capture
        if kind in self.failed_kinds:
            raise RuntimeError("trajectory store unavailable")
        self.payloads[kind] = dict(payload or {})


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


def _initial_payload(result: Any) -> dict[str, Any]:
    content = result.observation
    if isinstance(content, str):
        _, encoded = content.split("\n\n", 1)
    else:
        assert isinstance(content, list)
        encoded = content[1]["text"]
    value = json.loads(encoded)
    assert isinstance(value, dict)
    return value


def _assert_internal_error_visible(transition: Any, private_message: str) -> None:
    payload = _payload(transition)
    error = payload["error"]
    assert error["stage"] == "internal"
    assert error["code"] == "environment_internal_error"
    assert private_message in error["message"]
    assert private_message in error["traceback"]


def test_planner_text_does_not_terminate() -> None:
    env = _environment(backend=FakeRobotBackend(), tool_bridge=ScriptedBridge([]))
    env.init(_context())

    transition = env.step("task completed")

    assert transition.done is False
    assert transition.success is None
    payload = _payload(transition)
    assert payload["environment_terminated"] is False
    assert payload["environment_success"] is None
    assert payload["next_action_required"] is True
    assert payload["planner_text"] == "task completed"
    assert payload["turns_used"] == 0
    assert payload["episode_steps_used"] == 0


def test_init_fails_closed_when_image_artifacts_have_no_loader() -> None:
    backend = FakeRobotBackend()
    backend._observation = RobotObservation(
        state=[],
        artifact_refs=(ArtifactRef(id="4" * 64, type="image/png", created_by="test"),),
        backend_metadata={"artifact_roles": {"fixed_camera": "4" * 64}},
    )
    env = _environment(backend=backend, tool_bridge=ScriptedBridge([]))

    with pytest.raises(RuntimeError, match="no artifact loader"):
        env.init(_context())

    assert env.state is EnvironmentState.FAILED


def test_finish_cannot_fabricate_success() -> None:
    env = _environment(backend=FakeRobotBackend(), tool_bridge=ScriptedBridge([]))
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
    env = _environment(
        backend=FakeRobotBackend(),
        tool_bridge=ScriptedBridge([]),
        finish_tool_id="stop_episode",
        catalog=ToolCatalog((VLA_ACT_SPEC,)),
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


@pytest.mark.parametrize(
    ("finish_tool_id", "catalog"),
    [("vla_act", None), ("vla_act", ToolCatalog((VLA_ACT_SPEC,)))],
)
def test_finish_tool_id_cannot_shadow_an_executable_tool(
    finish_tool_id: str,
    catalog: ToolCatalog | None,
) -> None:
    with pytest.raises(ValueError, match="collides with an executable robotics tool"):
        _environment(
            backend=FakeRobotBackend(),
            tool_bridge=ScriptedBridge([]),
            finish_tool_id=finish_tool_id,
            catalog=catalog,
        )


def test_the_shipped_robotics_catalog_is_accepted_with_the_default_finish_id() -> None:
    """`ROBOTICS_TOOL_SPECS` bundles `FINISH_SPEC` as a declaration, not an executable.

    `build_robotics_tool_executors` registers no executor for `finish`, so the
    catalog the production factory passes carries it purely so the model sees
    the schema. Rejecting that combination would refuse the only wiring the
    workflow layer builds.
    """

    env = _environment(
        backend=FakeRobotBackend(),
        tool_bridge=ScriptedBridge([]),
        catalog=ToolCatalog(ROBOTICS_TOOL_SPECS),
    )

    dispatchable = {spec.tool_id for spec in env._catalog.list_specs(include_internal=True)}
    assert "finish" not in dispatchable
    assert "vla_act" in dispatchable


def test_the_shipped_catalog_still_rejects_a_finish_id_naming_an_executable_tool() -> None:
    with pytest.raises(ValueError, match="collides with an executable robotics tool"):
        _environment(
            backend=FakeRobotBackend(),
            tool_bridge=ScriptedBridge([]),
            catalog=ToolCatalog(ROBOTICS_TOOL_SPECS),
            finish_tool_id="vla_act",
        )


def test_custom_finish_tool_still_rejects_invalid_arguments() -> None:
    bridge = ScriptedBridge([])
    env = _environment(
        backend=FakeRobotBackend(),
        tool_bridge=bridge,
        finish_tool_id="stop_episode",
        catalog=ToolCatalog((VLA_ACT_SPEC,)),
    )
    env.init(_context())

    transition = env.step(_tool_call("stop_episode", json.dumps({"status": "success"})))

    payload = _payload(transition)
    assert "bad arguments for stop_episode:" in payload["tool"]["error"]
    assert payload["tool"]["got"] == {"status": "success"}
    assert payload["tool"]["isError"] is True
    assert "agent_claim" not in payload
    assert bridge.dispatched == []


def test_every_tool_result_exposes_episode_status() -> None:
    bridge = ScriptedBridge([_ok_result()])
    env = _environment(backend=FakeRobotBackend(), tool_bridge=bridge)
    env.init(_context())

    transition = env.step(_tool_call("vla_act"))

    assert transition.done is False
    assert transition.response_format_valid is True
    assert transition.env_action_valid is True
    assert transition.action_valid is True
    payload = _payload(transition)
    for field in ("environment_terminated", "environment_success", "next_action_required"):
        assert field in payload
    assert payload["tool"]["ok"] is True
    assert payload["turns_used"] == 1
    assert payload["episode_steps_used"] == 0


@pytest.mark.parametrize("exit_code", [0, 1])
def test_vla_inference_evidence_is_persisted_but_not_model_visible(exit_code: int) -> None:
    checkpoint = "PRIVATE-CHECKPOINT-SENTINEL"
    prompt = "PRIVATE-PROMPT-SENTINEL"
    raw_payload: dict[str, Any] = {
        "inference_metadata": [{"checkpoint": checkpoint, "prompt": prompt}],
        "actions_requested": 2,
        "vla_inference_calls": 1,
        "action_chunks": 1,
    }
    if exit_code == 0:
        raw_payload.update({"actions_executed": 2, "simulator_steps_executed": 2})
    else:
        raw_payload.update(
            {
                "error": "provider failed",
                "traceback": "provider traceback",
                "actions_executed": 0,
                "simulator_steps_executed": 0,
            }
        )
    stdout = json.dumps(raw_payload, sort_keys=True)
    request = ToolRequest(
        call_id="c1",
        tool_id="vla_act",
        arguments={"instruction": "pick the red cube"},
    )
    response = ToolResponse(
        call_id="c1",
        tool_id="vla_act",
        stdout=stdout,
        exit_code=exit_code,
    )
    bridge = ScriptedBridge(
        [
            ToolBridgeResult(
                request=request,
                response=response,
                record=ToolCallRecord(
                    tool_id="vla_act",
                    args=request.arguments,
                    stdout=stdout,
                    exit_code=exit_code,
                ),
            )
        ]
    )
    # No event sink or optional recorder is configured: transition metadata is
    # the unconditional trajectory handoff for the full raw ToolResponse.
    env = _environment(backend=FakeRobotBackend(), tool_bridge=bridge)
    env.init(_context())

    transition = env.step(_tool_call("vla_act"))

    captured = json.loads(transition.metadata["tool_response"]["stdout"])
    assert captured == raw_payload
    model_payload = _payload(transition)
    encoded_model_payload = json.dumps(model_payload, sort_keys=True)
    assert "inference_metadata" not in model_payload["tool"]
    assert checkpoint not in encoded_model_payload
    assert prompt not in encoded_model_payload


def test_backend_termination_closes_episode() -> None:
    backend = FakeRobotBackend()
    env = _environment(backend=backend, tool_bridge=ScriptedBridge([_ok_result()]))
    env.init(_context())
    backend.terminated = True
    backend.success = True
    backend.termination_reason = "task_completed"

    transition = env.step(_tool_call("vla_act"))

    assert transition.done is True
    assert transition.success is True
    assert transition.termination_reason == "task_completed"
    assert env.state is EnvironmentState.TERMINATED


@pytest.mark.parametrize(
    ("terminated", "truncated", "success"),
    [
        (True, False, None),
        (False, True, None),
        (False, True, True),
    ],
)
def test_backend_terminal_success_preserves_the_canonical_three_valued_state(
    terminated: bool,
    truncated: bool,
    success: bool | None,
) -> None:
    backend = FakeRobotBackend()
    env = _environment(backend=backend, tool_bridge=ScriptedBridge([_ok_result()]))
    env.init(_context())
    backend.terminated = terminated
    backend.truncated = truncated
    backend.success = success
    backend.termination_reason = "task_completed"

    transition = env.step(_tool_call("vla_act"))

    assert transition.done is True
    assert transition.success is success
    assert transition.reward == (1.0 if success is True else 0.0)
    payload = _payload(transition)
    assert payload["environment_terminated"] is True
    assert payload["environment_success"] is success
    assert payload["next_action_required"] is False


def test_max_turns_budget_exhausted() -> None:
    bridge = ScriptedBridge([_ok_result(call_id="c1"), _ok_result(call_id="c2")])
    env = _environment(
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
    assert _payload(second)["turns_used"] == 1


def test_max_episode_steps_budget_exhausted() -> None:
    backend = FakeRobotBackend()
    bridge = ScriptedBridge([_ok_result()])
    env = _environment(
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
    assert payload["turns_used"] == 1
    assert payload["episode_steps_used"] == 10


def test_remaining_episode_steps_are_passed_as_a_hard_tool_limit() -> None:
    backend = FakeRobotBackend()
    bridge = ScriptedBridge([_ok_result()])
    env = _environment(
        backend=backend,
        tool_bridge=bridge,
        max_episode_steps=5,
    )
    env.init(_context())
    backend.steps_used = 3
    env.step("refresh the current state")

    env.step(_tool_call("vla_act"))

    assert len(bridge.dispatched) == 1
    assert bridge.dispatched[0][1].max_steps == 2


def test_native_step_overrun_cannot_be_scored_as_backend_success() -> None:
    backend = FakeRobotBackend()

    class OverrunningBridge(ScriptedBridge):
        def dispatch(self, action: Any, context: Any) -> ToolBridgeResult:
            result = super().dispatch(action, context)
            backend.steps_used = 6
            backend.terminated = True
            backend.success = True
            backend.termination_reason = "task_success"
            return result

    env = _environment(
        backend=backend,
        tool_bridge=OverrunningBridge([_ok_result()]),
        max_episode_steps=5,
    )
    env.init(_context())

    transition = env.step(_tool_call("vla_act"))

    assert transition.done is True
    assert transition.success is False
    assert transition.termination_reason == "max_episode_steps_exhausted"
    payload = _payload(transition)
    assert payload["episode_steps_used"] == 6
    assert payload["environment_success"] is False


def test_reset_consumed_step_budget_stops_before_any_planner_action() -> None:
    backend = FakeRobotBackend()
    backend.steps_used = 5
    bridge = ScriptedBridge([])
    env = _environment(
        backend=backend,
        tool_bridge=bridge,
        max_episode_steps=5,
    )
    env.init(_context())

    transition = env.step("inspect before acting")

    assert transition.done is True
    assert transition.termination_reason == "max_episode_steps_exhausted"
    assert bridge.dispatched == []


def test_projection_error_is_nonterminal() -> None:
    env = _environment(backend=FakeRobotBackend(), tool_bridge=ScriptedBridge([]))
    env.init(_context())

    # A tool call without an id is a parse error, not a terminal answer.
    action = {
        "tool_calls": [{"type": "function", "function": {"name": "vla_act", "arguments": "{}"}}]
    }
    transition = env.step(action)

    assert transition.done is False
    assert transition.response_format_valid is False
    assert transition.env_action_valid is False
    assert transition.action_valid is False
    payload = _payload(transition)
    assert payload["tool"]["status"] == "rejected"
    assert payload["turns_used"] == 1
    assert payload["episode_steps_used"] == 0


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
    env = _environment(backend=FakeRobotBackend(), tool_bridge=ScriptedBridge([error]))
    env.init(_context())

    transition = env.step(_tool_call("vla_act"))

    assert transition.done is False
    assert transition.response_format_valid is True
    assert transition.env_action_valid is False
    assert transition.action_valid is False
    payload = _payload(transition)
    assert payload["tool"]["error"] == "unknown tool"
    assert payload["tool"]["isError"] is True


def test_bridge_refusal_marks_the_action_unavailable() -> None:
    refused = ToolBridgeResult(
        refusal_code="tool_not_granted",
        refusal_message="tool is not granted",
    )
    env = _environment(
        backend=FakeRobotBackend(),
        tool_bridge=ScriptedBridge([refused]),
    )
    env.init(_context())

    transition = env.step(_tool_call("vla_act"))

    assert transition.done is False
    assert transition.response_format_valid is True
    assert transition.env_action_valid is False
    payload = _payload(transition)
    assert payload["tool"]["error"] == "tool is not granted"
    assert payload["tool"]["isError"] is True


def test_bridge_result_without_an_outcome_is_never_reported_as_advisory() -> None:
    env = _environment(
        backend=FakeRobotBackend(),
        tool_bridge=ScriptedBridge([ToolBridgeResult()]),
    )
    env.init(_context())

    transition = env.step(_tool_call("vla_act"))

    assert transition.done is True
    assert transition.success is False
    assert transition.termination_reason == "internal_error"
    payload = _payload(transition)
    assert "tool" not in payload
    _assert_internal_error_visible(transition, "no outcome for 'vla_act'")


def test_text_only_bridge_cannot_report_an_unexecuted_call_as_successful() -> None:
    env = _environment(backend=FakeRobotBackend(), tool_bridge=TextOnlyToolBridge())
    env.init(_context())

    transition = env.step(_tool_call("vla_act"))

    assert transition.done is True
    assert transition.termination_reason == "internal_error"


def test_bridge_exception_is_an_episode_local_failure() -> None:
    bridge = ScriptedBridge([])
    bridge.dispatch_error = RuntimeError("executor unavailable")
    env = _environment(backend=FakeRobotBackend(), tool_bridge=bridge)
    env.init(_context())

    transition = env.step(_tool_call("vla_act"))

    assert transition.done is True
    assert transition.termination_reason == "internal_error"
    assert transition.action_valid is True
    _assert_internal_error_visible(transition, "executor unavailable")


def test_close_is_idempotent() -> None:
    backend = FakeRobotBackend()
    bridge = ScriptedBridge([])
    env = _environment(backend=backend, tool_bridge=bridge)
    env.init(_context())

    env.close()
    env.close()

    assert backend.close_count == 1
    assert bridge.closed is True
    assert env.state is EnvironmentState.CLOSED


def test_close_records_all_cleanup_failures() -> None:
    backend = FakeRobotBackend()
    backend.close_error = RuntimeError("backend unavailable")
    bridge = ScriptedBridge([])
    bridge.close_error = RuntimeError("bridge unavailable")
    env = _environment(backend=backend, tool_bridge=bridge)
    env.init(_context())

    env.close()

    assert env.session is not None
    assert env.session.cleanup_errors == [
        "RuntimeError: tool bridge cleanup failed",
        "RuntimeError: episode cleanup failed",
    ]
    assert env.state is EnvironmentState.CLOSED


def test_event_sink_failures_are_recorded_and_reported_on_close() -> None:
    sink = SelectiveFailingSink(EnvironmentEventKind.INITIALIZED)
    env = _environment(
        backend=FakeRobotBackend(),
        tool_bridge=ScriptedBridge([]),
        event_sink=sink,
    )

    result = env.init(_context())
    env.close()

    expected = "environment_initialized: RuntimeError: event recording failed"
    assert result.metadata["session"]["event_errors"] == [expected]
    assert env.session is not None
    assert env.session.event_errors == [expected]
    assert sink.payloads[EnvironmentEventKind.CLOSED]["event_errors"] == [expected]


def test_robot_event_order_preserves_advisory_rejection_and_execution_boundaries() -> None:
    sink = RecordingEnvironmentEventSink()
    backend = FakeRobotBackend()
    bridge = ScriptedBridge([_ok_result(call_id="executed")])
    env = _environment(backend=backend, tool_bridge=bridge, event_sink=sink)
    env.init(_context())

    rejected = env.step(_tool_call("unknown_tool", call_id="rejected"))
    claimed = env.step(_finish())
    assert bridge.dispatched == []
    assert rejected.done is False
    assert claimed.done is False
    backend.terminated = True
    backend.success = True
    backend.termination_reason = "task_completed"
    completed = env.step(_tool_call("vla_act", call_id="executed"))
    env.close()

    assert [event.kind for event in sink.events] == [
        EnvironmentEventKind.INITIALIZED,
        EnvironmentEventKind.ACTION_RECEIVED,
        EnvironmentEventKind.PREFLIGHT_FAILED,
        EnvironmentEventKind.ACTION_RECEIVED,
        EnvironmentEventKind.TOOL_REQUESTED,
        EnvironmentEventKind.ACTION_RECEIVED,
        EnvironmentEventKind.TOOL_REQUESTED,
        EnvironmentEventKind.EXECUTION_ATTEMPTED,
        EnvironmentEventKind.EXECUTION_COMPLETED,
        EnvironmentEventKind.TERMINATED,
        EnvironmentEventKind.CLOSED,
    ]
    assert [event.session["step_index"] for event in sink.events] == [
        0,
        1,
        1,
        2,
        2,
        3,
        3,
        3,
        3,
        3,
        3,
    ]
    rejection, claim, request, execution, terminal = (
        sink.events[index] for index in (2, 4, 6, 8, 9)
    )
    assert rejection.payload == {
        "call_id": "rejected",
        "tool_id": "unknown_tool",
        "stage": "catalog",
        "code": "unknown_tool",
        "attempted": False,
    }
    assert rejection.capture is not None
    assert rejection.capture["content"] == rejected.metadata["tool_error"]
    assert claim.payload == {"call_id": "c1", "tool_id": "finish", "advisory": True}
    assert claim.capture is not None
    assert claim.capture["content"] == claimed.metadata["tool_request"]
    assert request.payload == {"call_id": "executed", "tool_id": "vla_act", "source": "direct"}
    assert execution.payload == {
        "call_id": "executed",
        "tool_id": "vla_act",
        "ok": True,
        "attempted": True,
        "exit_code": 0,
    }
    assert execution.capture is not None
    assert execution.capture["content"] == completed.metadata["tool_response"]
    assert terminal.session["state"] == "terminated"
    assert terminal.capture is not None
    assert terminal.capture["content"] == {"role": "assistant", "content": completed.observation}
    assert sink.events[-1].session["state"] == "closed"
    assert completed.success is True


@pytest.mark.parametrize(
    "failed_kind",
    [
        EnvironmentEventKind.ACTION_RECEIVED,
        EnvironmentEventKind.TOOL_REQUESTED,
        EnvironmentEventKind.EXECUTION_ATTEMPTED,
        EnvironmentEventKind.EXECUTION_COMPLETED,
        EnvironmentEventKind.TERMINATED,
    ],
)
def test_robot_recording_failure_does_not_change_a_successful_turn(
    failed_kind: EnvironmentEventKind,
) -> None:
    sink = SelectiveFailingSink(failed_kind)
    backend = FakeRobotBackend()
    bridge = ScriptedBridge([_ok_result()])
    env = _environment(backend=backend, tool_bridge=bridge, event_sink=sink)
    env.init(_context())
    backend.terminated = True
    backend.success = True
    backend.termination_reason = "task_completed"

    transition = env.step(_tool_call("vla_act"))
    env.close()

    expected_error = f"{failed_kind.value}: RuntimeError: event recording failed"
    assert transition.success is True
    assert transition.reward == 1.0
    assert transition.termination_reason == "task_completed"
    assert transition.metadata["session"]["event_errors"] == [expected_error]
    assert transition.metadata["tool_response"]["stdout"] == "{}"
    assert sink.payloads[EnvironmentEventKind.CLOSED]["event_errors"] == [expected_error]
    assert len(bridge.dispatched) == 1
    assert backend.close_count == 1


def test_close_before_init_logs_cleanup_failures(caplog: pytest.LogCaptureFixture) -> None:
    backend = FakeRobotBackend()
    backend.close_error = RuntimeError("backend unavailable")
    bridge = ScriptedBridge([])
    bridge.close_error = RuntimeError("bridge unavailable")
    env = _environment(backend=backend, tool_bridge=bridge)

    with caplog.at_level("ERROR"):
        env.close()

    assert "tool bridge cleanup failed before environment close" in caplog.text
    assert "episode cleanup failed before environment close" in caplog.text
    assert env.state is EnvironmentState.CLOSED


def test_runtime_terminate_closes_the_active_episode() -> None:
    env = _environment(backend=FakeRobotBackend(), tool_bridge=ScriptedBridge([]))
    env.init(_context())

    env.terminate("runtime_cancelled")

    assert env.state is EnvironmentState.TERMINATED
    assert env.session is not None
    assert env.session.termination_reason == "runtime_cancelled"


def test_environment_uses_bound_public_identity_and_ignores_private_task_payload() -> None:
    private_canary = "PRIVATE-BDDL-CANARY"
    backend = FakeRobotBackend()
    env = _environment(
        backend=backend,
        tool_bridge=ScriptedBridge([]),
        benchmark="libero",
        environment_version="libero-v1",
        backend_metadata={"bddl_file": private_canary},
    )

    result = env.init(
        _context(
            task_payload={
                "benchmark": "malicious-shadow",
                "environment_version": "shadow-v1",
                "bddl_file": "PRIVATE-UNBOUND-CANARY",
            }
        )
    )

    assert backend.reset_calls[0].benchmark == "libero"
    assert backend.reset_calls[0].backend_metadata["bddl_file"] == private_canary
    assert result.metadata["task_id"] == "t1"
    assert result.metadata["benchmark"] == "libero"
    assert private_canary not in json.dumps(result.metadata, sort_keys=True)
    assert "PRIVATE-UNBOUND-CANARY" not in json.dumps(result.metadata, sort_keys=True)


def test_init_projects_public_images_without_reset_provenance() -> None:
    fixed_id = "1" * 64
    wrist_id = "2" * 64
    backend = FakeRobotBackend()
    backend.reset_info = {"environment": {"suite": "PRIVATE-SUITE-CANARY"}}
    backend._observation = RobotObservation(
        state={"proprio": {"eef": [0.0, 0.1, 0.2]}},
        artifact_refs=(
            ArtifactRef(id=fixed_id, type="image/png", created_by="test"),
            ArtifactRef(id=wrist_id, type="image/png", created_by="test"),
        ),
        backend_metadata={"artifact_roles": {"fixed_camera": fixed_id, "wrist_camera": wrist_id}},
    )
    loaded: list[str] = []

    def load_artifact(ref: ArtifactRef) -> bytes:
        loaded.append(ref.id)
        return _png_bytes()

    env = _environment(
        backend=backend,
        tool_bridge=ScriptedBridge([]),
        instruction="open the top drawer",
        load_artifact=load_artifact,
    )
    result = env.init(_context(user_prompt="open the top drawer"))

    assert loaded == [fixed_id, wrist_id]
    assert "reset_info" not in result.metadata
    assert isinstance(result.observation, list)
    assert result.observation[0] == {"type": "text", "text": "open the top drawer"}
    payload = _initial_payload(result)
    assert payload["observation"] == {"visible_views": ["fixed_camera", "wrist_camera"]}
    model_visible = json.dumps(result.observation, sort_keys=True)
    assert fixed_id not in model_visible
    assert wrist_id not in model_visible
    assert "PRIVATE-SUITE-CANARY" not in model_visible


def test_environment_reexports_canonical_robot_contracts() -> None:
    assert RobotTask is CanonicalRobotTask
    assert RobotObservation is CanonicalRobotObservation


def test_canonical_fake_backend_initializes_without_an_adapter() -> None:
    backend = FakeBackend(initial_observation=_observation())
    env = _environment(backend=backend, tool_bridge=ScriptedBridge([]))

    env.init(_context())

    assert backend.task == RobotTask(
        task_id="t1",
        benchmark="fake",
        instruction="pick the red cube",
        environment_version="test-v1",
    )
    env.close()


def test_init_requires_the_public_user_prompt_even_with_a_private_instruction() -> None:
    env = _environment(backend=FakeRobotBackend(), tool_bridge=ScriptedBridge([]))

    with pytest.raises(ValueError, match="user_prompt"):
        env.init(
            _context(
                user_prompt="",
                task_payload={
                    "benchmark": "fake",
                    "environment_version": "test-v1",
                    "instruction": "private instruction",
                },
            )
        )


def test_failed_reset_is_not_retried_and_cleanup_remains_observable() -> None:
    backend = FakeRobotBackend()
    backend.reset_error = RuntimeError("simulator reset failed")
    backend.close_error = RuntimeError("simulator cleanup failed")
    sink = SelectiveFailingSink()
    env = _environment(backend=backend, tool_bridge=ScriptedBridge([]), event_sink=sink)

    with pytest.raises(RuntimeError, match="simulator reset failed"):
        env.init(_context())

    assert env.state is EnvironmentState.FAILED
    assert sink.payloads[EnvironmentEventKind.FAILED] == {
        "stage": "init",
        "error_type": "RuntimeError",
    }
    assert EnvironmentEventKind.INITIALIZED not in sink.payloads
    with pytest.raises(EnvironmentLifecycleError, match="init requires created state"):
        env.init(_context())
    assert len(backend.reset_calls) == 1

    env.close()

    assert env.session is not None
    assert env.session.cleanup_errors == ["RuntimeError: episode cleanup failed"]
    assert env.state is EnvironmentState.CLOSED


def test_catalog_rejects_invalid_arguments_without_dispatching() -> None:
    bridge = ScriptedBridge([])
    env = _environment(backend=FakeRobotBackend(), tool_bridge=bridge)
    env.init(_context())

    transition = env.step(_tool_call("vla_act", "{}"))

    assert transition.done is False
    assert transition.response_format_valid is True
    assert transition.env_action_valid is False
    payload = _payload(transition)
    assert "bad arguments for vla_act:" in payload["tool"]["error"]
    assert payload["tool"]["got"] == {}
    assert payload["tool"]["isError"] is True
    assert bridge.dispatched == []


@pytest.mark.parametrize("action", ["planner prose", _tool_call("vla_act")])
def test_observation_fault_is_an_episode_local_failure(action: Any) -> None:
    backend = FakeRobotBackend()
    bridge = ScriptedBridge([] if isinstance(action, str) else [_ok_result()])
    env = _environment(backend=backend, tool_bridge=bridge)
    env.init(_context())
    backend.observe_error = RuntimeError("camera offline")

    transition = env.step(action)

    assert transition.done is True
    assert transition.success is False
    assert transition.termination_reason == "internal_error"
    payload = _payload(transition)
    _assert_internal_error_visible(transition, "camera offline")
    assert payload["environment_terminated"] is True
    assert payload["next_action_required"] is False


def test_post_step_observation_failure_preserves_consumed_step_count() -> None:
    backend = FakeRobotBackend()

    class PostStepFailureBridge(ScriptedBridge):
        def dispatch(self, action: Any, context: Any) -> ToolBridgeResult:
            result = super().dispatch(action, context)
            backend.steps_used = 1
            backend.observe_error = RuntimeError("post-step LIBERO conformance failure")
            return result

    failed_result = ToolBridgeResult(
        request=ToolRequest(call_id="c1", tool_id="vla_act"),
        response=ToolResponse(
            call_id="c1",
            tool_id="vla_act",
            stderr="RuntimeError: post-step observation failure",
            exit_code=1,
        ),
        record=ToolCallRecord(
            tool_id="vla_act",
            args={},
            stderr="RuntimeError: post-step observation failure",
            exit_code=1,
        ),
    )
    bridge = PostStepFailureBridge([failed_result])
    env = _environment(backend=backend, tool_bridge=bridge)
    env.init(_context())

    transition = env.step(_tool_call("vla_act"))

    assert transition.done is True
    assert transition.termination_reason == "internal_error"
    payload = _payload(transition)
    assert payload["episode_steps_used"] == 1
    assert transition.metadata["episode_steps_used"] == 1
    assert transition.metadata["observation"]["episode_steps_used"] == 1


@pytest.mark.parametrize(
    ("action", "field"),
    [
        ("planner prose", "success_error"),
        (_tool_call("vla_act"), "termination_reason_error"),
    ],
)
def test_backend_status_fault_is_an_episode_local_failure(action: Any, field: str) -> None:
    backend = FakeRobotBackend()
    bridge = ScriptedBridge([] if isinstance(action, str) else [_ok_result()])
    env = _environment(backend=backend, tool_bridge=bridge)
    env.init(_context())
    if field == "termination_reason_error":
        backend.terminated = True
    setattr(backend, field, RuntimeError("simulator handle is gone"))

    transition = env.step(action)

    assert transition.done is True
    assert transition.termination_reason == "internal_error"
    _assert_internal_error_visible(transition, "simulator handle is gone")


def test_planner_text_uses_the_snapshotted_backend_terminal_state() -> None:
    backend = SingleReadBackend()
    env = _environment(backend=backend, tool_bridge=ScriptedBridge([]))
    env.init(_context())

    transition = env.step("task appears complete")

    assert transition.done is True
    assert transition.success is True
    assert transition.termination_reason == "task_success"
    assert backend.reads == {
        "terminated": 1,
        "truncated": 1,
        "success": 1,
        "termination_reason": 1,
    }


def test_backend_verdict_read_after_the_snapshot_stays_episode_local() -> None:
    backend = SingleReadBackend()
    backend.reads["success"] = 1
    env = _environment(backend=backend, tool_bridge=ScriptedBridge([]))
    env.init(_context())

    transition = env.step("task appears complete")

    assert transition.done is True
    assert transition.termination_reason == "internal_error"
    _assert_internal_error_visible(transition, "backend success is readable once per step")


@pytest.mark.parametrize("success", [1, 0, "yes"])
def test_non_bool_backend_success_does_not_escape_the_step(success: Any) -> None:
    backend = FakeRobotBackend()
    env = _environment(backend=backend, tool_bridge=ScriptedBridge([_ok_result()]))
    env.init(_context())
    backend.terminated = True
    backend.termination_reason = "task_completed"
    backend.success = success

    transition = env.step(_tool_call("vla_act"))

    assert transition.done is True
    assert transition.termination_reason == "internal_error"
    _assert_internal_error_visible(transition, "$.success must be a bool or None")


@pytest.mark.parametrize("reason", ["   ", 7, b"done"])
def test_unusable_backend_termination_reason_falls_back_to_the_environment(reason: Any) -> None:
    backend = FakeRobotBackend()
    env = _environment(backend=backend, tool_bridge=ScriptedBridge([_ok_result()]))
    env.init(_context())
    backend.terminated = True
    backend.termination_reason = reason

    transition = env.step(_tool_call("vla_act"))

    assert transition.done is True
    assert transition.termination_reason == "internal_error"
    _assert_internal_error_visible(transition, "termination_reason")


def test_mid_episode_backend_success_is_reported_as_unknown() -> None:
    backend = FakeRobotBackend()
    env = _environment(backend=backend, tool_bridge=ScriptedBridge([_ok_result()]))
    env.init(_context())
    backend.success = False

    transition = env.step(_tool_call("vla_act"))

    assert transition.done is True
    assert transition.termination_reason == "internal_error"
    _assert_internal_error_visible(transition, "$.success requires a terminal episode")


def test_single_tool_call_continuation_keeps_the_matching_call() -> None:
    env = _environment(
        backend=FakeRobotBackend(),
        tool_bridge=ScriptedBridge([_ok_result()]),
    )
    env.init(_context())
    transition = env.step(_tool_call("vla_act"))
    response = SimpleNamespace(
        content="",
        reasoning_content="inspect the scene before acting again",
        tool_calls=(ToolCall(id="c1", name="vla_act", arguments="{}"),),
    )

    messages = env.continuation_messages(response, transition)

    assert messages[0]["reasoning_content"] == "inspect the scene before acting again"
    assert [call["id"] for call in messages[0]["tool_calls"]] == ["c1"]
    assert messages[1]["role"] == "tool"
    assert messages[1]["tool_call_id"] == "c1"


def test_terminal_transition_does_not_emit_continuation_messages() -> None:
    backend = FakeRobotBackend()
    env = _environment(
        backend=backend,
        tool_bridge=ScriptedBridge([_ok_result()]),
    )
    env.init(_context())
    backend.terminated = True
    backend.success = True
    backend.termination_reason = "task_success"
    transition = env.step(_tool_call("vla_act"))

    messages = env.continuation_messages(
        SimpleNamespace(content="", reasoning_content=None, tool_calls=()),
        transition,
    )

    assert messages == ()


def test_artifact_load_fault_is_an_episode_local_failure() -> None:
    digest = "0" * 64
    backend = FakeRobotBackend()

    def missing_artifact(ref: Any) -> bytes:
        del ref
        raise ValueError("artifact content is missing")

    env = _environment(
        backend=backend,
        tool_bridge=ScriptedBridge([]),
        load_artifact=missing_artifact,
    )
    env.init(_context())
    backend._observation = RobotObservation(
        state=[],
        artifact_refs=(
            ArtifactRef(
                id=digest,
                location=f"00/{digest}",
                hash=digest,
                type="image/png",
                created_by="test",
            ),
        ),
        backend_metadata={"artifact_roles": {"fixed_camera": digest}},
    )

    transition = env.step("inspect the scene")

    assert transition.done is True
    assert transition.success is False
    assert transition.termination_reason == "internal_error"
    _assert_internal_error_visible(transition, "artifact content is missing")


@pytest.mark.parametrize(
    ("loaded", "message"),
    [
        (b"", "is empty"),
        ("not-bytes", "loader must return bytes"),
    ],
)
def test_invalid_image_artifact_is_an_episode_local_failure(
    loaded: object,
    message: str,
) -> None:
    digest = "3" * 64
    backend = FakeRobotBackend()
    env = _environment(
        backend=backend,
        tool_bridge=ScriptedBridge([]),
        load_artifact=lambda ref: loaded,  # type: ignore[return-value]
    )
    env.init(_context())
    backend._observation = RobotObservation(
        state=[],
        artifact_refs=(ArtifactRef(id=digest, type="image/png", created_by="test"),),
        backend_metadata={"artifact_roles": {"fixed_camera": digest}},
    )

    transition = env.step("inspect the scene")

    assert transition.done is True
    assert transition.termination_reason == "internal_error"
    _assert_internal_error_visible(transition, message)


def test_continuation_uses_images_preloaded_during_the_environment_step() -> None:
    digest = "1" * 64
    backend = FakeRobotBackend()
    loaded: list[Any] = []

    def load_artifact(ref: Any) -> bytes:
        loaded.append(ref)
        return _png_bytes()

    env = _environment(
        backend=backend,
        tool_bridge=ScriptedBridge([]),
        load_artifact=load_artifact,
    )
    env.init(_context())
    backend._observation = RobotObservation(
        state=[],
        artifact_refs=(
            ArtifactRef(
                id=digest,
                location=f"11/{digest}",
                hash=digest,
                type="image/png",
                created_by="test",
            ),
        ),
        backend_metadata={"artifact_roles": {"fixed_camera": digest}},
    )
    transition = env.step("inspect the scene")

    messages = env.continuation_messages(
        SimpleNamespace(content="", reasoning_content=None, tool_calls=()),
        transition,
    )

    assert len(loaded) == 1
    assert messages[-1]["role"] == "user"
    assert messages[-1]["content"][0] == {"type": "text", "text": "FIXED_CAMERA"}
    assert messages[-1]["content"][1]["type"] == "image_url"
    assert messages[-1]["content"][1]["image_url"]["url"].startswith("data:image/png;base64,")


def test_parallel_tool_call_error_produces_a_valid_continuation() -> None:
    env = _environment(backend=FakeRobotBackend(), tool_bridge=ScriptedBridge([]))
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


def test_project_model_action_does_not_treat_python_tags_as_robot_tools() -> None:
    assert project_model_action("<python_code>print('inspect')</python_code>") is None
    assert project_model_action({"content": "<python_code>print('inspect')</python_code>"}) is None


def test_project_model_action_tool_call() -> None:
    projected = project_model_action(_tool_call("vla_act"))
    assert isinstance(projected, ToolRequest)
    assert projected.tool_id == "vla_act"


def test_project_response_preserves_tool_call_content_and_reasoning() -> None:
    bridge = ScriptedBridge([_ok_result()])
    env = _environment(backend=FakeRobotBackend(), tool_bridge=bridge)
    env.init(_context())
    response = SimpleNamespace(
        content="move carefully",
        reasoning_content="the cube is near the gripper",
        tool_calls=(
            ToolCall(
                id="c1",
                name="vla_act",
                arguments=json.dumps({"instruction": "pick the red cube"}),
            ),
        ),
    )

    projected = env.project_response(response)
    transition = env.step(projected)

    assert projected["content"] == "move carefully"
    assert projected["reasoning_content"] == "the cube is near the gripper"
    assert transition.done is False
    dispatched = bridge.dispatched[0][0]
    assert "content" not in dispatched
    assert "reasoning_content" not in dispatched
    assert dispatched["tool_calls"][0]["function"]["name"] == "vla_act"
    assert env.project_response(SimpleNamespace(content="inspect", tool_calls=())) == "inspect"


def test_structured_robot_call_ignores_python_tags_in_assistant_content() -> None:
    action = {
        "content": "<python_code>print('reasoning only')</python_code>",
        **_tool_call("vla_act"),
    }

    projected = project_model_action(action)

    assert isinstance(projected, ToolRequest)
    assert projected.tool_id == "vla_act"


def test_agent_observation_payload_is_a_fail_closed_allowlist() -> None:
    from alphaapollo.common.environment.robotics.projection import observation_to_payload

    digest = "a" * 64
    canaries = {
        "state": "PRIVATE-STATE-CANARY",
        "timestamp": "PRIVATE-TIMESTAMP-CANARY",
        "metadata": "PRIVATE-METADATA-CANARY",
        "role": "PRIVATE-ROLE-CANARY",
    }
    observation = RobotObservation(
        state={
            "proprio": {
                "robot0_eef_pos": [0.1, 0.2, 0.3],
                "oracle": canaries["state"],
            }
        },
        artifact_refs=(ArtifactRef(id=digest, type="image/png", created_by="test"),),
        timestamp=canaries["timestamp"],
        backend_metadata={
            "environment": {"bddl": canaries["metadata"]},
            "artifact_roles": {canaries["role"]: digest},
        },
    )

    public_observation = to_public_robot_observation(observation)
    assert public_observation.proprioception is not None
    payload = observation_to_payload(public_observation)

    assert payload == {"visible_views": ["camera_view_1"]}
    encoded = json.dumps(payload, sort_keys=True)
    assert all(canary not in encoded for canary in canaries.values())
    internal = json.dumps(observation.to_dict(), sort_keys=True)
    assert all(canary in internal for canary in canaries.values())


def test_agent_tool_result_exposes_only_the_vla_outcome_allowlist() -> None:
    from alphaapollo.common.environment.robotics.projection import agent_tool_response_payload

    canary = "PRIVATE-TOOL-RESULT-CANARY"
    response = ToolResponse(
        call_id="c1",
        tool_id="vla_act",
        stdout=json.dumps(
            {
                "actions_requested": 5,
                "actions_executed": 4,
                "simulator_steps_executed": 4,
                "provider": canary,
                "provider_metadata": {"secret": canary},
                "inference_metadata": [
                    {"checkpoint": canary, "prompt": f"private prompt: {canary}"}
                ],
                "backend_info": {"oracle": canary},
                "observation": {"backend_metadata": {"bddl": canary}},
            }
        ),
    )

    payload = agent_tool_response_payload(response)

    assert payload == {
        "ok": True,
        "call_id": "c1",
        "tool_id": "vla_act",
        "exit_code": 0,
        "result": {
            "actions_executed": 4,
            "simulator_steps_executed": 4,
        },
    }
    assert canary not in json.dumps(payload, sort_keys=True)


@pytest.mark.parametrize("tool_id", ["segment", "view_env_state", "view_camera_meta"])
@pytest.mark.parametrize("stdout", ["not JSON", "null", "[]", "42", '"text"'])
@pytest.mark.parametrize("exit_code", [0, 1])
def test_unstructured_tool_output_does_not_invent_results(
    tool_id: str, stdout: str, exit_code: int
) -> None:
    from alphaapollo.common.environment.robotics.projection import agent_tool_response_payload

    payload = agent_tool_response_payload(
        ToolResponse(call_id="c1", tool_id=tool_id, stdout=stdout, exit_code=exit_code)
    )

    expected = {
        "ok": exit_code == 0,
        "call_id": "c1",
        "tool_id": tool_id,
        "exit_code": exit_code,
    }
    if exit_code:
        expected.update(error="robotics tool failed", isError=True, status="failed")
    assert payload == expected


@pytest.mark.parametrize(
    ("tool_id", "expected"),
    [
        ("segment", {"operation": "segment", "query": None, "items": [], "count": 0}),
        ("view_env_state", {"proprio": {}}),
        ("view_camera_meta", {"cameras": []}),
    ],
)
def test_empty_tool_output_keeps_its_structured_projection(
    tool_id: str, expected: dict[str, Any]
) -> None:
    from alphaapollo.common.environment.robotics.projection import agent_tool_response_payload

    payload = agent_tool_response_payload(ToolResponse(call_id="c1", tool_id=tool_id, stdout="{}"))

    assert payload == {
        "ok": True,
        "call_id": "c1",
        "tool_id": tool_id,
        "exit_code": 0,
        "result": expected,
    }


def test_agent_tool_counter_projection_uses_explicit_delta_and_cumulative_names() -> None:
    from alphaapollo.common.environment.robotics.projection import agent_tool_response_payload

    primitive = agent_tool_response_payload(
        ToolResponse(
            call_id="primitive-1",
            tool_id="move_to",
            stdout=json.dumps(
                {
                    "primitive": "move_to",
                    "reached": True,
                    "error": 0.0,
                    "simulator_steps_executed": 4,
                    "steps_used": "AMBIGUOUS-COUNTER-CANARY",
                }
            ),
        )
    )
    state = agent_tool_response_payload(
        ToolResponse(
            call_id="state-1",
            tool_id="view_env_state",
            stdout=json.dumps(
                {
                    "proprio": {},
                    "episode_steps_used": 12,
                    "reset_settle_steps": 9,
                }
            ),
        )
    )
    grounded = agent_tool_response_payload(
        ToolResponse(
            call_id="point-1",
            tool_id="back_project",
            stdout=json.dumps(
                {
                    "camera": "fixed_camera",
                    "episode_steps_used": 12,
                    "steps_used": "AMBIGUOUS-COUNTER-CANARY",
                }
            ),
        )
    )

    assert primitive["result"]["simulator_steps_executed"] == 4
    assert state["result"] == {"proprio": {}, "episode_steps_used": 12}
    assert grounded["result"] == {
        "camera": "fixed_camera",
        "episode_steps_used": 12,
    }
    assert "AMBIGUOUS-COUNTER-CANARY" not in json.dumps(
        {"primitive": primitive, "state": state, "grounded": grounded},
        sort_keys=True,
    )


def test_agent_tool_failures_follow_rpent_debug_contract() -> None:
    from alphaapollo.common.environment.robotics.projection import agent_tool_response_payload

    canary = "PRIVATE-TOOL-ERROR-CANARY"
    failed = agent_tool_response_payload(
        ToolResponse(
            call_id="c1",
            tool_id="vla_act",
            stdout=json.dumps({"error": canary, "traceback": f"trace: {canary}"}),
            exit_code=1,
        )
    )
    raw_stream_canary = "PRIVATE-RAW-STREAM-CANARY"
    unstructured = agent_tool_response_payload(
        ToolResponse(
            call_id="c3",
            tool_id="vla_act",
            stdout=raw_stream_canary,
            stderr=raw_stream_canary,
            exit_code=1,
        )
    )
    rejected = agent_tool_response_payload(
        ToolError(stage="catalog", code="unknown_tool", message=canary, call_id="c2")
    )

    assert canary in json.dumps({"failed": failed, "rejected": rejected}, sort_keys=True)
    assert failed["error"] == canary
    assert failed["traceback"] == f"trace: {canary}"
    assert failed["isError"] is True
    assert unstructured["error"] == "robotics tool failed"
    assert raw_stream_canary not in json.dumps(unstructured, sort_keys=True)
    assert rejected["error"] == canary
    assert rejected["isError"] is True


def test_agent_segment_projection_keeps_documented_mask_statistics() -> None:
    from alphaapollo.common.environment.robotics.projection import agent_tool_response_payload

    response = ToolResponse(
        call_id="seg-1",
        tool_id="segment",
        stdout=json.dumps(
            {
                "operation": "segment",
                "query": "black bowl",
                "items": [
                    {
                        "label": "black bowl",
                        "score": 0.91,
                        "box": [1, 2, 3, 4],
                        "mask_area_fraction": 0.01734,
                        "centroid_pixel": {"x": 2, "y": 3},
                        "provider_debug": "PRIVATE",
                    }
                ],
                "count": 1,
            }
        ),
    )

    payload = agent_tool_response_payload(response)

    item = payload["result"]["items"][0]
    assert item["mask_area_fraction"] == 0.01734
    assert "provider_debug" not in item


def test_agent_tool_payloads_preserve_the_retained_feedback_size_bound() -> None:
    from alphaapollo.common.environment.default.projection import MAX_OBSERVATION_STREAM_BYTES
    from alphaapollo.common.environment.robotics.projection import agent_tool_response_payload

    # A provider may return arbitrarily many items; the retained planner
    # payload must stay bounded with a visible truncation marker.
    items = [
        {
            "label": f"instance-{index}",
            "score": 0.5,
            "box": [index, index, index + 10, index + 10],
            "centroid_pixel": {"x": index, "y": index},
        }
        for index in range(1000)
    ]
    oversized_success = ToolResponse(
        call_id="seg-big",
        tool_id="segment",
        stdout=json.dumps({"operation": "segment", "query": "bowl", "items": items}),
    )
    payload = agent_tool_response_payload(oversized_success)
    result = payload["result"]
    encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
    assert len(encoded) <= MAX_OBSERVATION_STREAM_BYTES + 512
    assert result["count"] == 1000
    assert result["items_truncated"] == 1000 - len(result["items"])
    assert result["items_truncated"] > 0

    oversized_failure = ToolResponse(
        call_id="seg-boom",
        tool_id="segment",
        stdout=json.dumps({"error": "provider exploded", "traceback": "trace-line\n" * 8000}),
        exit_code=1,
    )
    failure = agent_tool_response_payload(oversized_failure)
    assert failure["isError"] is True
    assert len(failure["traceback"].encode("utf-8")) <= MAX_OBSERVATION_STREAM_BYTES + 256
    assert "truncated" in failure["traceback"]

    oversized_arguments = {"query": "x" * 50_000}
    rejected = agent_tool_response_payload(
        ToolError(
            stage="catalog",
            code="invalid_arguments",
            message="bad query",
            call_id="seg-args",
            tool_id="segment",
        ),
        request=ToolRequest(call_id="seg-args", tool_id="segment", arguments=oversized_arguments),
    )
    assert len(json.dumps(rejected, sort_keys=True).encode("utf-8")) <= (
        MAX_OBSERVATION_STREAM_BYTES + 512
    )
    assert "truncated" in rejected["got"]


def test_agent_failure_counters_are_validated_and_bounded() -> None:
    from alphaapollo.common.environment.default.projection import MAX_OBSERVATION_STREAM_BYTES
    from alphaapollo.common.environment.robotics.projection import agent_tool_response_payload

    def _failure(fields: dict) -> dict:
        response = ToolResponse(
            call_id="vla-bad-counters",
            tool_id="vla_act",
            stdout=json.dumps({"error": "provider exploded", **fields}),
            exit_code=1,
        )
        return agent_tool_response_payload(response)

    # Stdout is tool-controlled: oversized strings, objects, negatives, and
    # booleans must never cross the boundary as counters.
    malformed = _failure(
        {
            "actions_executed": "x" * 50_000,
            "simulator_steps_executed": {"nested": "y" * 50_000},
        }
    )
    assert "actions_executed" not in malformed
    assert "simulator_steps_executed" not in malformed
    assert len(json.dumps(malformed, sort_keys=True).encode("utf-8")) <= (
        MAX_OBSERVATION_STREAM_BYTES + 512
    )

    rejected = _failure({"actions_executed": -3, "simulator_steps_executed": True})
    assert "actions_executed" not in rejected
    assert "simulator_steps_executed" not in rejected

    valid = _failure(
        {
            "actions_executed": 2,
            "simulator_steps_executed": 6,
            "vla_inference_calls": 2,
            "action_chunks": 1,
            "inference_metadata": [
                {
                    "checkpoint": "PRIVATE-CHECKPOINT-CANARY",
                    "prompt": "PRIVATE-PROMPT-CANARY",
                }
            ],
        }
    )
    assert valid["actions_executed"] == 2
    assert valid["simulator_steps_executed"] == 6
    # Provider/runtime accounting is trajectory data, not Agent feedback.
    assert "vla_inference_calls" not in valid
    assert "action_chunks" not in valid
    assert "inference_metadata" not in valid
    assert "PRIVATE-CHECKPOINT-CANARY" not in json.dumps(valid, sort_keys=True)
    assert "PRIVATE-PROMPT-CANARY" not in json.dumps(valid, sort_keys=True)

    uncertain = _failure(
        {
            "progress_uncertain": True,
            "actions_executed": 0,
            "simulator_steps_executed": 0,
        }
    )
    assert uncertain["progress_uncertain"] is True
    assert "actions_executed" not in uncertain
    assert "simulator_steps_executed" not in uncertain

    # Arbitrary-precision integers must be dropped rather than truncated into
    # strings that violate the exact integer counter contract.
    huge = _failure(
        {
            "actions_executed": 10**4000,
            "simulator_steps_executed": 10**4000,
        }
    )
    assert len(json.dumps(huge, sort_keys=True).encode("utf-8")) <= (
        MAX_OBSERVATION_STREAM_BYTES + 512
    )
    assert "actions_executed" not in huge
    assert "simulator_steps_executed" not in huge

    # Beyond CPython's integer string conversion limit the whole stdout
    # fails to parse; the projection must fail closed, not raise.
    absurd = ToolResponse(
        call_id="vla-absurd-counters",
        tool_id="vla_act",
        stdout='{"error": "boom", "actions_executed": ' + "9" * 50_000 + "}",
        exit_code=1,
    )
    from alphaapollo.common.environment.robotics.projection import (
        agent_tool_response_payload as _project,
    )

    fail_closed = _project(absurd)
    # Interpreters with the conversion limit (3.10.7+/3.11+) fail the whole
    # parse closed; older ones parse the huge int and drop the oversized
    # counter. Either way: no exception, no type change, bounded payload.
    assert fail_closed["isError"] is True
    assert fail_closed["error"] in {"robotics tool failed", "boom"}
    assert "actions_executed" not in fail_closed
    assert len(json.dumps(fail_closed, sort_keys=True).encode("utf-8")) <= (
        MAX_OBSERVATION_STREAM_BYTES + 512
    )


class TestModelVisibleImageOrientation:
    """The planner must see the physical scene upright.

    A MuJoCo Backend stores the raw render buffer, which is upside down. The
    VLA adapter applies its own training-pinned orientation, while a planner
    reading the same stored bytes needs the true upright scene for spatial
    questions such as which bowl is between two others. Without that projection
    nothing failed; the answers were just worse.
    """

    @staticmethod
    def _decode(block):
        import base64
        import io

        from PIL import Image

        url = block["image_url"]["url"]
        data = base64.b64decode(url.split(",", 1)[1])
        return Image.open(io.BytesIO(data)).convert("RGB")

    def _decode_bytes(self, data):
        import io

        from PIL import Image

        return Image.open(io.BytesIO(data)).convert("RGB")

    def _blocks(self, stored_orientation):
        from alphaapollo.common.environment.robotics.projection import (
            load_observation_image_blocks,
        )
        from alphaapollo.common.execution.robotics.schemas import (
            ArtifactRef,
            PublicRobotObservation,
            PublicRobotRGBView,
            RobotCameraRole,
        )

        # The orientation is read from the view the Backend published, not
        # supplied by the caller: the Backend is the only party that knows how
        # it stored the frame.
        view = PublicRobotRGBView(
            name="fixed_camera",
            role=RobotCameraRole.FIXED,
            artifact_ref=ArtifactRef(id="1" * 64, type="image/png", created_by="test"),
            orientation=stored_orientation,
        )
        observation = PublicRobotObservation(rgb_views=(view,))
        return load_observation_image_blocks(observation, lambda ref: _png_bytes())

    def test_raw_frames_are_turned_the_right_way_up(self) -> None:
        blocks = self._blocks("raw")

        image = self._decode(blocks[1])

        # _png_bytes marks the top-left corner. The raw buffer differs from the
        # scene by its row order alone, so the mark lands bottom-LEFT. Landing
        # bottom-right would mean the frame was turned 180 degrees, which also
        # mirrors it -- see the dedicated test below.
        assert image.getpixel((0, 1)) == (255, 0, 0)
        assert image.getpixel((0, 0)) == (0, 0, 255)

    def test_correcting_a_raw_frame_never_mirrors_it(self) -> None:
        """Guard the axis, not just the result.

        A top-to-bottom flip and a 180-degree turn both put an upside-down scene
        the right way up, and only the turn also swaps left for right. That is
        the worse failure: the picture then looks correct while every left-right
        relation in it is reversed, and the planner is asked exactly those
        questions -- which object is between two others, which is on the left.
        """

        import numpy
        from PIL import Image

        blocks = self._blocks("raw")
        corrected = numpy.array(self._decode(blocks[1]))
        source = self._decode_bytes(_png_bytes())

        flipped = numpy.array(source.transpose(Image.Transpose.FLIP_TOP_BOTTOM))
        turned = numpy.array(source.rotate(180))
        # The two differ only in whether left and right survive, and the marked
        # corner alone cannot tell them apart on a symmetric image.
        assert not numpy.array_equal(flipped, turned)

        assert numpy.array_equal(corrected, flipped)
        assert not numpy.array_equal(corrected, turned)

    @pytest.mark.parametrize(
        ("stored", "corner"),
        [
            # raw differs from the scene by row order alone, so the mark that
            # starts top-left lands bottom-left.
            ("raw", (0, 1)),
            # rotate_180 is the raw buffer already turned, which cancels the
            # flip and leaves the scene mirrored: undoing it is a left-right
            # flip, and the mark lands top-right. Turning it again would only
            # put it back to raw, still upside down.
            ("rotate_180", (1, 0)),
            ("upright", (0, 0)),
        ],
    )
    def test_every_declared_orientation_lands_the_scene_upright(self, stored, corner) -> None:
        blocks = self._blocks(stored)

        image = self._decode(blocks[1])

        assert image.getpixel(corner) == (255, 0, 0)

    def test_the_corrected_copy_is_announced_as_png(self) -> None:
        """Re-encoding changes the format, so the data URL has to change too.

        The view contract admits any ``image/*``. Re-saving in the source format
        would put a lossy codec in the middle of a model-visible frame, so the
        corrected copy is always PNG -- and a data URL that still claimed the
        stored type would be describing bytes that are no longer that type.
        """

        raw_block = self._blocks("raw")[1]
        untouched_block = self._blocks("upright")[1]

        assert raw_block["image_url"]["url"].startswith("data:image/png;base64,")
        # An untouched frame keeps whatever the artifact declared.
        assert untouched_block["image_url"]["url"].startswith("data:image/png;base64,")

    @staticmethod
    def _high_entropy_jpeg() -> bytes:
        import io

        from PIL import Image

        width = height = 96
        pixels = bytes((index * 73 + index // 11 * 29) % 256 for index in range(width * height * 3))
        buffer = io.BytesIO()
        Image.frombytes("RGB", (width, height), pixels).save(buffer, format="JPEG", quality=85)
        return buffer.getvalue()

    def test_orientation_correction_checks_the_final_inline_image_budget(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A small JPEG may become a much larger lossless corrected frame."""

        import base64

        from alphaapollo.common.environment.robotics import projection
        from alphaapollo.common.execution.robotics.schemas import (
            ArtifactRef,
            PublicRobotObservation,
            PublicRobotRGBView,
            RobotCameraRole,
        )

        stored = self._high_entropy_jpeg()
        corrected = projection._upright_png(stored, "raw")
        assert corrected is not None
        stored_chars = len(base64.b64encode(stored))
        corrected_chars = len(base64.b64encode(corrected))
        assert stored_chars < corrected_chars
        monkeypatch.setattr(
            projection,
            "MAX_MODEL_INLINE_IMAGE_DATA_CHARS",
            corrected_chars - 1,
        )
        view = PublicRobotRGBView(
            name="fixed_camera",
            role=RobotCameraRole.FIXED,
            artifact_ref=ArtifactRef(id="1" * 64, type="image/jpeg", created_by="test"),
            orientation="raw",
        )

        with pytest.raises(ValueError, match="after orientation correction.*inline size limit"):
            projection.load_observation_image_blocks(
                PublicRobotObservation(rgb_views=(view,)),
                lambda _ref: stored,
            )

    def test_all_corrected_views_share_one_final_aggregate_budget(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import base64

        from alphaapollo.common.environment.robotics import projection
        from alphaapollo.common.execution.robotics.schemas import (
            ArtifactRef,
            PublicRobotObservation,
            PublicRobotRGBView,
            RobotCameraRole,
        )

        stored = self._high_entropy_jpeg()
        corrected = projection._upright_png(stored, "raw")
        assert corrected is not None
        encoded_chars = len(base64.b64encode(corrected))
        names = ("fixed_camera", "wrist_camera")
        total_chars = 2 * encoded_chars + sum(len(name.upper()) for name in names)
        monkeypatch.setattr(
            projection,
            "MAX_MODEL_PROJECTED_CONTENT_CHARS",
            total_chars - 1,
        )
        views = tuple(
            PublicRobotRGBView(
                name=name,
                role=role,
                artifact_ref=ArtifactRef(
                    id=str(index) * 64,
                    type="image/jpeg",
                    created_by="test",
                ),
                orientation="raw",
            )
            for index, (name, role) in enumerate(
                (
                    (names[0], RobotCameraRole.FIXED),
                    (names[1], RobotCameraRole.WRIST),
                ),
                start=1,
            )
        )

        with pytest.raises(ValueError, match="aggregate size limit"):
            projection.load_observation_image_blocks(
                PublicRobotObservation(rgb_views=views),
                lambda _ref: stored,
            )

    def test_a_frame_too_large_to_decode_is_refused(self) -> None:
        """Decoding is the one step whose cost the file's contents set.

        A solid 8000x8000 PNG is under 200 KB encoded and over 350 MB once
        decoded and transposed, so the bound is checked before materializing it.
        """

        import io

        from PIL import Image

        buffer = io.BytesIO()
        Image.new("RGB", (8192, 8192), (0, 0, 255)).save(buffer, format="PNG")
        oversized = buffer.getvalue()

        from alphaapollo.common.environment.robotics.projection import (
            load_observation_image_blocks,
        )
        from alphaapollo.common.execution.robotics.schemas import (
            ArtifactRef,
            PublicRobotObservation,
            PublicRobotRGBView,
            RobotCameraRole,
        )

        view = PublicRobotRGBView(
            name="fixed_camera",
            role=RobotCameraRole.FIXED,
            artifact_ref=ArtifactRef(id="1" * 64, type="image/png", created_by="test"),
            orientation="raw",
        )

        with pytest.raises(ValueError, match="over the"):
            load_observation_image_blocks(
                PublicRobotObservation(rgb_views=(view,)),
                lambda ref: oversized,
            )

    def test_upright_frames_are_passed_through_untouched(self) -> None:
        blocks = self._blocks("upright")

        image = self._decode(blocks[1])

        assert image.getpixel((0, 0)) == (255, 0, 0)

    def test_an_undeclared_orientation_is_left_alone(self) -> None:
        """Correcting on a guess is the failure this whole path removes.

        A Backend that declares nothing has not claimed its frames are raw. The
        shipped MuJoCo Backends all declare it; the fake one renders synthetic
        frames with no true orientation.
        """

        blocks = self._blocks(None)

        image = self._decode(blocks[1])

        assert image.getpixel((0, 0)) == (255, 0, 0)

    def test_an_unknown_orientation_is_refused(self) -> None:
        with pytest.raises(ValueError, match="orientation is unsupported"):
            self._blocks("sideways")
