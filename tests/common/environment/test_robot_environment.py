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
)
from alphaapollo.common.execution import ToolError, ToolRequest, ToolResponse
from alphaapollo.common.execution.robotics import (
    BackendRobotEpisode,
    EpisodeResetContext,
    RobotEpisodeStatus,
    RobotResetResult,
    RobotTransition,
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


@pytest.mark.parametrize(
    "tool_id,arguments",
    [
        (
            "inspect_image",
            {"observation_id": 0, "camera": "wrist_camera", "bbox": [0, 0, 0.5, 0.5]},
        ),
        ("review_history", {"observation_ids": [0], "camera": "wrist_camera"}),
    ],
)
def test_observation_tools_reach_continuation_without_acting(tool_id, arguments):
    backend = FakeRobotBackend()
    digest = "1" * 64
    backend._observation = RobotObservation(
        state={"hidden_target": "PRIVATE-CANARY"},
        artifact_refs=(ArtifactRef(id=digest, type="image/png", created_by="test"),),
        backend_metadata={"artifact_roles": {"wrist_camera": digest}},
    )
    bridge = ScriptedBridge([])
    sink = RecordingEnvironmentEventSink()
    env = _environment(
        backend=backend,
        tool_bridge=bridge,
        catalog=ToolCatalog(
            tuple(spec for spec in ROBOTICS_TOOL_SPECS if spec.tool_id != "control_arm")
        ),
        load_artifact=lambda _: _png_bytes(),
        event_sink=sink,
    )
    initial = env.init(_context())
    assert _initial_payload(initial)["observation_id"] == 0
    transition = env.step(_tool_call(tool_id, json.dumps(arguments)))
    assert not transition.done
    assert backend.steps_used == 0
    assert len(backend.reset_calls) == 1
    assert not bridge.dispatched
    assert transition.metadata["turns_used"] == 1
    assert transition.metadata["tool_response"]["exit_code"] == 0
    response = SimpleNamespace(
        content="", tool_calls=(ToolCall(id="c1", name=tool_id, arguments=json.dumps(arguments)),)
    )
    messages = env.continuation_messages(response, transition)
    images = messages[-1]["content"]
    assert "OBSERVATION 0" in images[0]["text"]
    assert images[-1]["type"] == "image_url"
    assert "PRIVATE-CANARY" not in json.dumps(messages)
    assert digest not in json.dumps(messages)
    env.close()
    assert not env._observation_tools._snapshots


def test_observation_tools_are_not_granted_by_default():
    backend = FakeRobotBackend()
    env = _environment(backend=backend, tool_bridge=ScriptedBridge([]))
    env.init(_context())
    transition = env.step(_tool_call("review_history"))
    assert transition.env_action_valid is False
    assert env._observation_tools is None
    env.close()


@pytest.mark.parametrize("instance_count", [2, 10])
def test_segment_overlay_reaches_agent_then_next_turn_returns_to_raw_rgb(instance_count):
    backend = FakeRobotBackend()
    source, overlay = "a" * 64, "b" * 64
    backend._observation = RobotObservation(
        state=[],
        artifact_refs=(ArtifactRef(id=source, type="image/png"),),
        backend_metadata={"artifact_roles": {"fixed_camera": source}},
    )
    request = ToolRequest(call_id="c1", tool_id="segment", arguments={"query": "cup"})
    items = [
        {
            "instance_id": i,
            "label": "cup",
            "score": 0.95,
            "camera": "fixed_camera",
            "box": [10 + i, 20, 60 + i, 90],
            "centroid_pixel": {"x": 35, "y": 55},
            "mask_area_fraction": 0.12,
            "world_xyz": [i * 0.123456789, -0.123456789, 0.87654321],
            "depth_m": 0.7654321,
            "grounding_valid": True,
            "grounding_error": None,
            "grounding_method": "mask_median",
            "grounding_sample_count": 64,
            "grounding_valid_count": 60,
            "grounding_episode_steps_used": 0,
            "grounding_observation_timestamp": "2026-09-11T03:23:30.502998Z",
        }
        for i in range(1, instance_count + 1)
    ]
    output = json.dumps(
        {
            "items": items,
            "query": "cup",
            "instances_omitted": 0,
            "overlay": {
                "camera": "fixed_camera",
                "source_artifact_id": source,
                "artifact_id": overlay,
            },
        }
    )
    result = ToolBridgeResult(
        request=request,
        response=ToolResponse(
            call_id="c1",
            tool_id="segment",
            stdout=output,
            artifacts=(ArtifactRef(id=overlay, type="image/png"),),
        ),
        record=ToolCallRecord(tool_id="segment", stdout=output),
    )
    loaded = []

    def load(ref):
        loaded.append(ref.id)
        return _png_bytes()

    env = _environment(
        backend=backend,
        tool_bridge=ScriptedBridge([result, _ok_result()]),
        catalog=ToolCatalog(
            tuple(spec for spec in ROBOTICS_TOOL_SPECS if spec.tool_id != "control_arm")
        ),
        load_artifact=load,
    )
    env.init(_context())
    transition = env.step(_tool_call("segment", '{"query":"cup"}'))
    assert not transition.done
    assert loaded[-1] == overlay
    response = SimpleNamespace(
        content="", tool_calls=(ToolCall(id="c1", name="segment", arguments='{"query":"cup"}'),)
    )
    messages = env.continuation_messages(response, transition)
    feedback = json.loads(next(m["content"] for m in messages if m["role"] == "tool"))
    projected = feedback["tool"]["result"]
    assert projected["items"] == items
    assert projected.get("items_truncated", 0) == 0
    assert projected["instances_omitted"] == 0
    assert "SEGMENTATION OVERLAY" in json.dumps(messages)
    assert source not in json.dumps(messages) and overlay not in json.dumps(messages)
    assert backend._observation.artifact_refs[0].id == source
    assert backend.steps_used == 0
    env.step(_tool_call("vla_act"))
    assert loaded[-1] == source
    env.close()


def test_history_captures_action_boundaries_and_replays_old_camera():
    backend = FakeRobotBackend()
    first, second = "1" * 64, "2" * 64

    def frame(digest):
        return RobotObservation(
            state=[],
            artifact_refs=(ArtifactRef(id=digest, type="image/png", created_by="test"),),
            backend_metadata={"artifact_roles": {"fixed_camera": digest}},
        )

    class MovingBridge:
        def dispatch(self, action, context):
            backend.steps_used = 5
            backend._observation = frame(second)
            request = ToolRequest(call_id="c1", tool_id="vla_act", arguments={})
            response = ToolResponse(call_id="c1", tool_id="vla_act", stdout="{}")
            return ToolBridgeResult(
                request=request,
                response=response,
                record=ToolCallRecord(tool_id="vla_act", stdout="{}"),
            )

    backend._observation = frame(first)
    loaded = []

    def load(ref):
        loaded.append(ref.id)
        return _png_bytes()

    env = _environment(
        backend=backend,
        tool_bridge=MovingBridge(),
        catalog=ToolCatalog(
            tuple(spec for spec in ROBOTICS_TOOL_SPECS if spec.tool_id != "control_arm")
        ),
        load_artifact=load,
    )
    env.init(_context())
    moved = env.step(_tool_call("vla_act"))
    assert _payload(moved)["observation_id"] == 1
    assert _payload(moved)["episode_steps_used"] == 5
    loaded.clear()
    review = env.step(
        _tool_call(
            "review_history",
            json.dumps(
                {
                    "observation_ids": [0, 1],
                    "camera": "fixed_camera",
                }
            ),
        )
    )
    assert not review.done
    assert loaded == [first, second]
    assert backend.steps_used == 5
    frames = _payload(review)["tool"]["result"]["frames"]
    assert [f["episode_steps_used"] for f in frames] == [0, 5]
    assert frames[1]["preceding_tool"] == "vla_act"
    env.close()


@pytest.mark.parametrize("tool_id", ["inspect_image", "review_history"])
@pytest.mark.parametrize("observation_id", [0, 1, None])
def test_observation_request_survives_expired_current_frame(tool_id, observation_id):
    backend = FakeRobotBackend()
    bridge = ScriptedBridge([])
    first, current = "1" * 64, "2" * 64
    artifacts = {first: _png_bytes(), current: _png_bytes((0, 255, 0))}
    loaded = []

    def frame(digest):
        return RobotObservation(
            state=[],
            artifact_refs=(ArtifactRef(id=digest, type="image/png", created_by="test"),),
            backend_metadata={"artifact_roles": {"fixed_camera": digest}},
        )

    def load(ref):
        loaded.append(ref.id)
        if ref.id not in artifacts:
            raise FileNotFoundError("camera artifact expired")
        return artifacts[ref.id]

    backend._observation = frame(first)
    env = _environment(
        backend=backend,
        tool_bridge=bridge,
        catalog=ToolCatalog(
            tuple(spec for spec in ROBOTICS_TOOL_SPECS if spec.tool_id != "control_arm")
        ),
        load_artifact=load,
    )
    try:
        env.init(_context())
        backend.steps_used = 5
        backend._observation = frame(current)
        assert not env.step("observe the updated state").done
        del artifacts[current]
        loaded.clear()
        arguments = {"camera": "fixed_camera"}
        if tool_id == "inspect_image":
            arguments.update(observation_id=observation_id, bbox=[0, 0, 0.5, 0.5])
        else:
            arguments["observation_ids"] = [observation_id]
        transition = env.step(_tool_call(tool_id, json.dumps(arguments)))

        assert not transition.done
        assert env.state is EnvironmentState.ACTIVE
        assert transition.metadata["turns_used"] == 1
        assert backend.steps_used == 5
        assert not bridge.dispatched
        expected_loads = (
            [] if observation_id is None else [first if observation_id == 0 else current]
        )
        assert loaded == expected_loads
        payload = _payload(transition)
        assert payload["tool"]["ok"] is (observation_id == 0)
        response = SimpleNamespace(
            content="",
            tool_calls=(ToolCall(id="c1", name=tool_id, arguments=json.dumps(arguments)),),
        )
        messages = env.continuation_messages(response, transition)
        if observation_id == 0:
            assert "OBSERVATION 0" in messages[-1]["content"][0]["text"]
            assert messages[-1]["content"][-1]["type"] == "image_url"
        else:
            expected_error = (
                "bad arguments" if observation_id is None else "camera artifact expired"
            )
            assert expected_error in payload["tool"]["error"]
            assert len(messages) == 2

        loaded.clear()
        listing = env.step(_tool_call("review_history"))
        assert not listing.done
        assert _payload(listing)["tool"]["result"]["available_ids"] == [0, 1]
        assert loaded == []

        # A subsequent ordinary turn still loads and publishes the current view.
        artifacts[current] = _png_bytes((0, 255, 0))
        feedback = env.step("observe the current state")
        assert not feedback.done
        assert loaded == [current]
        messages = env.continuation_messages(SimpleNamespace(content="", tool_calls=()), feedback)
        assert messages[-1]["content"][0]["text"] == "FIXED_CAMERA"
    finally:
        env.close()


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


@pytest.mark.parametrize("tool_id", ["vla_act", "unknown_tool"])
def test_text_feedback_does_not_reuse_the_previous_tool_outcome(tool_id: str) -> None:
    bridge = ScriptedBridge([_ok_result()] if tool_id == "vla_act" else [])
    env = _environment(backend=FakeRobotBackend(), tool_bridge=bridge)
    env.init(_context())
    first = env.step(_tool_call(tool_id))
    assert "tool_request" in first.metadata

    transition = env.step("inspect the current scene")
    messages = env.continuation_messages(
        SimpleNamespace(content="inspect the current scene", tool_calls=()), transition
    )

    assert transition.action_valid is True
    assert transition.metadata["turns_used"] == 1
    assert not {"tool_request", "tool_response", "tool_error"}.intersection(transition.metadata)
    assert "tool" not in _payload(transition)
    assert messages[1]["role"] == "user"
    assert messages[1]["content"] == transition.observation
    assert "tool_call_id" not in messages[1]


def test_current_stage_input_retains_only_the_latest_tool_feedback() -> None:
    backend = FakeRobotBackend()
    bridge = ScriptedBridge([_ok_result()])
    env = _environment(backend=backend, tool_bridge=bridge)
    env.init(_context())
    env.step(_tool_call("unknown_tool"))
    transition = env.step(_tool_call("vla_act"))

    current = env.current_input()
    payload = _initial_payload(current)

    assert len(backend.reset_calls) == 1
    assert len(bridge.dispatched) == 1
    assert payload["tool"] == _payload(transition)["tool"]
    assert payload["turns_used"] == 2
    assert "unknown_tool" not in json.dumps(payload)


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
        catalog=ToolCatalog(
            tuple(spec for spec in ROBOTICS_TOOL_SPECS if spec.tool_id != "control_arm")
        ),
    )

    dispatchable = {spec.tool_id for spec in env._catalog.list_specs(include_internal=True)}
    assert "finish" not in dispatchable
    assert "vla_act" in dispatchable


def test_the_shipped_catalog_still_rejects_a_finish_id_naming_an_executable_tool() -> None:
    with pytest.raises(ValueError, match="collides with an executable robotics tool"):
        _environment(
            backend=FakeRobotBackend(),
            tool_bridge=ScriptedBridge([]),
            catalog=ToolCatalog(
                tuple(spec for spec in ROBOTICS_TOOL_SPECS if spec.tool_id != "control_arm")
            ),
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
    assert second.metadata["tool_request"]["call_id"] == "c2"
    assert second.metadata["tool_request"]["tool_id"] == "vla_act"
    assert "tool_response" not in second.metadata
    assert second.metadata["episode_steps_used"] == first.metadata["episode_steps_used"]

    # Bind actual Environment refusals through the unchanged Runtime matcher.
    from alphaapollo.common.generation.base import SamplingOptions
    from alphaapollo.reasoning.runtime.agent_runtime import AgentTask
    from alphaapollo.reasoning.runtime.external_agent_runtime import (
        ExternalEvent,
        ExternalRunOutcome,
        project_outcome,
    )

    events = tuple(
        event
        for call_id in ("c1", "c2")
        for event in (
            ExternalEvent(
                kind="tool_call",
                tool_call=ToolCall(id=call_id, name="vla_act", arguments="{}"),
            ),
            ExternalEvent(kind="tool_result", call_id=call_id, tool_id="vla_act"),
        )
    )
    result = project_outcome(
        AgentTask(task_id="budget", prompt="move", system=""),
        ExternalRunOutcome(final_text="", events=events),
        agent="pi",
        model="test",
        sampling=SamplingOptions(temperature=0.0, max_tokens=128),
        environment_transitions=(first, second),
    )
    assert result.termination_reason == "max_turns_exhausted"
    assert len(result.turns) == 2

    # A refusal must not make unrelated reported tool activity acceptable.
    wrong_events = (
        *events[:2],
        ExternalEvent(
            kind="tool_call",
            tool_call=ToolCall(id="c2", name="segment", arguments="{}"),
        ),
        ExternalEvent(kind="tool_result", call_id="c2", tool_id="segment"),
    )
    with pytest.raises(RuntimeError, match="did not match"):
        project_outcome(
            AgentTask(task_id="budget", prompt="move", system=""),
            ExternalRunOutcome(final_text="", events=wrong_events),
            agent="pi",
            model="test",
            sampling=SamplingOptions(temperature=0.0, max_tokens=128),
            environment_transitions=(first, second),
        )
    env.close()


@pytest.mark.parametrize("action", [_tool_call("vla_act", call_id="blocked"), "stop"])
def test_exhausted_step_budget_preserves_only_received_tool_identity(action: Any) -> None:
    backend = FakeRobotBackend()
    backend.steps_used = 5
    bridge = ScriptedBridge([])
    env = _environment(backend=backend, tool_bridge=bridge, max_episode_steps=5)
    env.init(_context())
    try:
        transition = env.step(action)

        assert transition.done is True
        assert transition.success is False
        assert transition.termination_reason == "max_episode_steps_exhausted"
        assert not bridge.dispatched
        assert transition.metadata["turns_used"] == 0
        assert transition.metadata["episode_steps_used"] == 5
        assert "tool_response" not in transition.metadata
        if isinstance(action, dict):
            assert transition.metadata["tool_request"]["call_id"] == "blocked"
            assert transition.metadata["tool_request"]["tool_id"] == "vla_act"
        else:
            assert "tool_request" not in transition.metadata
    finally:
        env.close()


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


def test_execution_requests_are_unique_before_grant_catalog_and_budget_rejection():
    env = _environment(
        backend=FakeRobotBackend(),
        tool_bridge=ScriptedBridge([]),
        max_turns=2,
        episode_execution_id="controller-attempt",
    )
    env.init(_context())
    denied = env.step(_tool_call("vla_act"), allowed_tool_ids=frozenset())
    unknown = env.step(_tool_call("missing"))
    budget = env.step(_tool_call("vla_act"))
    evidence = env.execution_evidence
    turns = evidence["turns"]
    assert [turn["request_sequence"] for turn in turns] == [1, 2, 3]
    assert len({turn["request_id"] for turn in turns}) == 3
    assert {turn["request"]["call_id"] for turn in turns} == {"c1"}
    assert [turn["disposition"] for turn in turns] == ["rejected", "rejected", "budget_rejected"]
    assert turns[0]["tool_error"]["stage"] == "policy"
    assert turns[1]["tool_error"]["stage"] == "catalog"
    assert turns[2]["structured_turns_before"] == turns[2]["structured_turns_after"] == 2
    assert all("local_handler" not in turn for turn in turns)
    assert evidence["episode_execution_id"] == "controller-attempt"
    for transition, turn in zip((denied, unknown, budget), turns, strict=True):
        assert transition.metadata["robotics_execution"]["turn"] == turn
        assert turn["request_id"] not in str(transition.observation)
    evidence["turns"].clear()
    assert len(env.execution_evidence["turns"]) == 3


def test_malformed_prose_finish_and_local_handlers_have_distinct_evidence():
    env = _environment(
        backend=FakeRobotBackend(),
        tool_bridge=ScriptedBridge([]),
        catalog=ToolCatalog(tuple(s for s in ROBOTICS_TOOL_SPECS if s.tool_id != "control_arm")),
    )
    env.init(_context())
    env.step(_tool_call("vla_act", "invalid-json"))
    env.step("thinking")
    env.step(_tool_call("review_history"))
    env.step(_tool_call("review_history", '{"observation_ids": [999], "camera": "missing"}'))
    env.step(_finish())
    env.close()
    turns = env.execution_evidence["turns"]
    assert [t["normalization"] for t in turns] == [
        "malformed",
        "prose",
        "request",
        "request",
        "request",
    ]
    assert "request_id" not in turns[0] and "request_id" not in turns[1]
    assert turns[2]["local_handler"]["entered"] is True
    assert turns[2]["local_handler"]["outcome"] == "success"
    assert turns[3]["local_handler"]["outcome"] == "failure"
    assert turns[2]["local_handler"]["handler_id"] != turns[3]["local_handler"]["handler_id"]
    assert turns[4]["disposition"] == "finish_claim"
    assert "local_handler" not in turns[4]
    assert all(t["scope"] is None for t in turns)


def test_dispatch_failure_retains_request_without_claiming_b_handler_entry():
    class BrokenBridge(ScriptedBridge):
        def dispatch(self, action, context):
            raise TimeoutError("bridge worker unavailable")

    env = _environment(backend=FakeRobotBackend(), tool_bridge=BrokenBridge([]))
    env.init(_context())
    transition = env.step(_tool_call("vla_act"))
    turn = env.execution_evidence["turns"][0]
    assert transition.termination_reason == "internal_error"
    assert turn["normalization"] == "request"
    assert turn["disposition"] == "dispatch_entered"
    assert turn["completion"] == "failed"
    assert turn["error"]["message"] == "bridge worker unavailable"
    assert "local_handler" not in turn
    assert env.execution_evidence["coverage"] == "partial"


def test_environment_invocation_sequence_is_independent_of_session_step(monkeypatch):
    env = _environment(backend=FakeRobotBackend(), tool_bridge=ScriptedBridge([]))
    env.init(_context())
    original = env._step

    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt("interrupted before session.advance")

    monkeypatch.setattr(env, "_step", interrupted)
    with pytest.raises(KeyboardInterrupt):
        env.step("first")
    monkeypatch.setattr(env, "_step", original)
    env.step("following")
    turns = env.execution_evidence["turns"]
    assert [t["environment_turn"] for t in turns] == [1, 2]
    assert [t["session_step_before"] for t in turns] == [0, 0]
    assert turns[0]["completion"] == "raised"
    assert turns[0]["normalization"] == "unavailable"


def test_environment_evidence_belongs_to_one_non_reinitializable_session():
    env = _environment(backend=FakeRobotBackend(), tool_bridge=ScriptedBridge([]))
    env.init(_context())
    env.step(_finish())
    snapshot = env.execution_evidence
    with pytest.raises(EnvironmentLifecycleError, match="created state"):
        env.init(_context())
    env.close()
    with pytest.raises(EnvironmentLifecycleError, match="created state"):
        env.init(_context())
    assert env.execution_evidence == snapshot
    following = _environment(backend=FakeRobotBackend(), tool_bridge=ScriptedBridge([]))
    following.init(_context())
    assert following.execution_evidence["turns"] == []
    assert (
        following.execution_evidence["environment_execution_id"]
        != snapshot["environment_execution_id"]
    )


def test_in_flight_snapshot_stays_partial_when_late_dispatch_returns():
    from threading import Event, Thread

    entered, release = Event(), Event()

    class BlockedBridge(ScriptedBridge):
        def dispatch(self, action, context):
            entered.set()
            assert release.wait(5)
            raise TimeoutError("late worker failure")

    env = _environment(backend=FakeRobotBackend(), tool_bridge=BlockedBridge([]))
    env.init(_context())
    worker = Thread(target=lambda: env.step(_tool_call("vla_act")))
    worker.start()
    try:
        assert entered.wait(5)
        snapshot = env.execution_evidence
        assert snapshot["turns"][0]["completion"] == "pending"
        assert snapshot["turns"][0]["disposition"] == "dispatch_entered"
    finally:
        release.set()
        worker.join(5)
    assert not worker.is_alive()
    assert snapshot["turns"][0]["completion"] == "pending"
    assert "error" not in snapshot["turns"][0]
    assert env.execution_evidence["turns"][0]["completion"] == "failed"


def test_snapshot_uses_published_rows_while_a_worker_finishes(monkeypatch):
    from threading import Event, Thread

    from alphaapollo.common.environment.robotics import environment as environment_module

    entered, release = Event(), Event()
    copying, finish_copy = Event(), Event()
    copied = []
    copy_errors = []
    original_copy = environment_module.deepcopy

    class BlockedBridge(ScriptedBridge):
        def dispatch(self, action, context):
            entered.set()
            assert release.wait(5)
            raise TimeoutError("original timeout")

    env = _environment(backend=FakeRobotBackend(), tool_bridge=BlockedBridge([]))
    env.init(_context())
    worker = Thread(target=lambda: env.step(_tool_call("vla_act")))
    worker.start()

    def delayed_copy(value):
        # Freeze the snapshot's selected row references, then let the worker
        # finish before copying their contents. Published rows must not mutate.
        if isinstance(value, list):
            copying.set()
            assert finish_copy.wait(5)
        return original_copy(value)

    def snapshot():
        try:
            copied.append(env.execution_evidence)
        except BaseException as exc:
            copy_errors.append(exc)

    reader = Thread(target=snapshot)
    try:
        assert entered.wait(5)
        monkeypatch.setattr(environment_module, "deepcopy", delayed_copy)
        reader.start()
        assert copying.wait(5)
        release.set()
        worker.join(5)
        assert not worker.is_alive()  # no tool/whole-copy lock blocks progress
    finally:
        release.set()
        finish_copy.set()
        worker.join(5)
        if reader.ident is not None:
            reader.join(5)
    assert not copy_errors and not reader.is_alive()
    assert copied[0]["turns"][0]["completion"] == "pending"
    current = env.execution_evidence["turns"][0]
    assert current["completion"] == "failed"
    assert current["error"]["message"] == "original timeout"


def test_review_proposal_reuses_images_until_the_next_motion() -> None:
    backend = FakeRobotBackend()
    before, after = "a" * 64, "b" * 64
    backend._observation = RobotObservation(
        state=[],
        artifact_refs=(ArtifactRef(id=before, type="image/png"),),
        backend_metadata={"artifact_roles": {"fixed_camera": before}},
    )
    output = json.dumps(
        {
            "review_protocol": "gpt6_vla_review_v1",
            "phase": "proposed",
            "simulator_steps_executed": 0,
        }
    )
    proposal = ToolBridgeResult(
        request=ToolRequest(call_id="c1", tool_id="vla_act"),
        response=ToolResponse(call_id="c1", tool_id="vla_act", stdout=output),
        record=ToolCallRecord(tool_id="vla_act", stdout=output),
    )
    loaded = []

    def load(ref):
        loaded.append(ref.id)
        return _png_bytes()

    env = _environment(
        backend=backend,
        tool_bridge=ScriptedBridge([proposal, _ok_result(call_id="c2")]),
        load_artifact=load,
    )
    try:
        env.init(_context())
        proposed = env.step(_tool_call("vla_act"))
        response = SimpleNamespace(
            content="", tool_calls=(ToolCall(id="c1", name="vla_act", arguments="{}"),)
        )
        messages = env.continuation_messages(response, proposed)
        assert not proposed.done
        assert proposed.metadata["episode_steps_used"] == 0
        assert loaded == [before]
        assert all(message["role"] != "user" for message in messages)

        # A subsequent action publishes a different authoritative camera frame.
        backend._observation = RobotObservation(
            state=[],
            artifact_refs=(ArtifactRef(id=after, type="image/png"),),
            backend_metadata={"artifact_roles": {"fixed_camera": after}},
        )
        backend.steps_used = 1
        executed = env.step(_tool_call("vla_act", call_id="c2"))
        assert loaded == [before, after]
        response = SimpleNamespace(
            content="", tool_calls=(ToolCall(id="c2", name="vla_act", arguments="{}"),)
        )
        messages = env.continuation_messages(response, executed)
        assert executed.metadata["episode_steps_used"] == 1
        assert messages[-1]["role"] == "user"
        assert messages[-1]["content"][-1]["type"] == "image_url"
        assert loaded == [before, after]  # Continuation never reloads artifacts.
    finally:
        env.close()


@pytest.mark.parametrize("declared_type", [None, "image/jpeg"])
def test_undeclared_perception_overlay_fails_during_the_environment_step(declared_type):
    backend = FakeRobotBackend()
    source, overlay = "a" * 64, "b" * 64
    backend._observation = RobotObservation(
        state=[],
        artifact_refs=(ArtifactRef(id=source, type="image/png"),),
        backend_metadata={"artifact_roles": {"fixed_camera": source}},
    )
    output = json.dumps(
        {
            "overlay": {
                "camera": "fixed_camera",
                "source_artifact_id": source,
                "artifact_id": overlay,
            }
        }
    )
    result = ToolBridgeResult(
        request=ToolRequest(call_id="c1", tool_id="segment", arguments={"query": "cup"}),
        response=ToolResponse(
            call_id="c1",
            tool_id="segment",
            stdout=output,
            artifacts=(
                () if declared_type is None else (ArtifactRef(id=overlay, type=declared_type),)
            ),
        ),
        record=ToolCallRecord(tool_id="segment", stdout=output),
    )
    loaded = []

    def load(ref):
        loaded.append(ref.id)
        return _png_bytes()

    env = _environment(
        backend=backend,
        tool_bridge=ScriptedBridge([result]),
        load_artifact=load,
    )
    try:
        env.init(_context())
        transition = env.step(_tool_call("segment", '{"query":"cup"}'))
        assert transition.done
        assert transition.termination_reason == "internal_error"
        assert transition.metadata["episode_steps_used"] == 0
        _assert_internal_error_visible(transition, "overlay is not a declared image artifact")
        assert loaded == [source]
    finally:
        env.close()
