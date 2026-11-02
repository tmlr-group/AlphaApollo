"""Semantic robotics tool and provider-adapter contract tests."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Any

import pytest

from alphaapollo.common.environment.default import ExecutorToolBridge
from alphaapollo.common.execution.robotics import (
    BackendRobotEpisode,
    EpisodeResetContext,
    PublicRobotObservation,
    RobotAction,
    RobotEpisodeStatus,
    RobotGroundedPoint,
    RobotObservation,
    RobotResetResult,
    RobotTask,
    RobotTransition,
    to_public_robot_observation,
)
from alphaapollo.common.execution.tools import (
    ExecutionContext,
    ToolCatalog,
    ToolError,
    ToolExecutor,
    ToolRequest,
    ToolResponse,
)
from alphaapollo.common.execution.tools.robotics import (
    ROBOTICS_EXECUTABLE_SPECS,
    ROBOTICS_TOOL_SPECS,
    InspectionTools,
    MCPPerceptionProvider,
    MCPProviderError,
    MCPVLAProvider,
    PerceptionRequest,
    PerceptionResult,
    PerceptionTools,
    PrimitiveTools,
    RoboticsToolExecutor,
    VLAActTool,
    VLARequest,
    VLAResult,
    build_robotics_tool_executors,
)
from alphaapollo.common.execution.tools.robotics import mcp as mcp_adapters


def _observation(*, frame: str = "frame-1") -> RobotObservation:
    return RobotObservation(
        state={"camera": {"artifact_id": f"sha256:{frame}", "media_type": "image/png"}},
        artifact_refs=({"id": frame, "location": f"artifact://{frame}", "type": "image/png"},),
        timestamp="2026-08-16T00:00:00Z",
        backend_metadata={"backend": "fake", "artifact_roles": {"sideview_image": frame}},
    )


def _public_observation(*, frame: str = "frame-1") -> PublicRobotObservation:
    return to_public_robot_observation(_observation(frame=frame))


@dataclass
class _VLAProvider:
    requests: list[VLARequest] = field(default_factory=list)
    closes: int = 0

    def predict(self, request: VLARequest) -> VLAResult:
        self.requests.append(request)
        chunk = (
            RobotAction(
                kind="joint_delta",
                arguments={"values": [0.1, 0.0]},
                provenance={"provider": "fake-vla"},
            ),
            RobotAction(
                kind="set_gripper",
                arguments={"state": "close"},
                provenance={"provider": "fake-vla"},
            ),
        )
        # Real providers bound the chunk they return by the requested
        # max_actions (the tool contract); the fake honors it the same way.
        return VLAResult(
            actions=chunk[: request.max_actions],
            provider="fake-vla",
            model="fake-v1",
            metadata={
                "checkpoint": "artifact://vla/fake-v1",
                "inference_index": len(self.requests),
            },
        )

    def close(self) -> None:
        self.closes += 1


@dataclass
class _OverBudgetVLAProvider(_VLAProvider):
    """Violates the provider contract by ignoring the requested max_actions."""

    def predict(self, request: VLARequest) -> VLAResult:
        return super().predict(
            VLARequest(
                instruction=request.instruction,
                observation=request.observation,
                max_actions=2,
                timeout_s=request.timeout_s,
            )
        )


@dataclass
class _Backend:
    calls: list[RobotAction] = field(default_factory=list)
    closes: int = 0
    terminate_after: int | None = None
    terminal_success: bool = False

    @property
    def terminated(self) -> bool:
        return self.terminate_after is not None and len(self.calls) >= self.terminate_after

    @property
    def truncated(self) -> bool:
        return False

    @property
    def success(self) -> bool | None:
        return self.terminal_success if self.terminated else None

    @property
    def termination_reason(self) -> str | None:
        return "task_success" if self.terminated else None

    @property
    def steps_used(self) -> int:
        return len(self.calls)

    def status(self) -> RobotEpisodeStatus:
        return RobotEpisodeStatus(
            terminated=self.terminated,
            truncated=self.truncated,
            success=self.success,
            termination_reason=self.termination_reason,
            episode_steps_used=self.steps_used,
        )

    def reset(
        self,
        task: RobotTask,
        context: EpisodeResetContext,
    ) -> RobotResetResult:
        return RobotResetResult(observation=self.observe(), info={"task_id": task.task_id})

    def observe(self) -> RobotObservation:
        return _observation()

    def execute(self, action: RobotAction) -> RobotTransition:
        self.calls.append(action)
        terminal = self.terminate_after is not None and len(self.calls) >= self.terminate_after
        return RobotTransition(
            observation=_observation(frame=f"frame-{len(self.calls) + 1}"),
            steps_used=len(self.calls),
            terminated=terminal,
            truncated=False,
            success=self.terminal_success if terminal else None,
            termination_reason="task_success" if terminal else None,
            info={"backend": "fake"},
        )

    def close(self) -> None:
        self.closes += 1


@dataclass
class _PerceptionProvider:
    requests: list[PerceptionRequest] = field(default_factory=list)
    closes: int = 0

    def inspect(self, request: PerceptionRequest) -> PerceptionResult:
        self.requests.append(request)
        item = (
            {
                "label": request.query,
                "mask_ref": "artifact://mask/1",
                "score": 0.9,
                "centroid": [1.0, 2.0],
            }
            if request.operation == "segment"
            else {"label": request.query or "cup", "box": [1, 2, 3, 4], "score": 0.8}
        )
        return PerceptionResult(
            items=(item,),
            provider="fake-perception",
            model="fake-p1",
        )

    def close(self) -> None:
        self.closes += 1


def _episode(backend: Any) -> BackendRobotEpisode:
    episode = BackendRobotEpisode(
        backend=backend,
        task=RobotTask(
            task_id="task-1",
            benchmark="fake",
            instruction="pick the red cube",
            environment_version="test-v1",
        ),
        reset_context=EpisodeResetContext(
            episode_id="episode-1",
            initial_state_index=0,
            simulator_seed=7,
        ),
    )
    episode.reset()
    return episode


def _handlers(
    *, vla=None, perception=None, backend=None
) -> tuple[
    Mapping[str, ToolExecutor],
    _VLAProvider,
    _PerceptionProvider,
    _Backend,
]:
    vla = _VLAProvider() if vla is None else vla
    perception = _PerceptionProvider() if perception is None else perception
    backend = _Backend() if backend is None else backend
    handlers = build_robotics_tool_executors(
        vla_provider=vla,
        perception_provider=perception,
        episode=_episode(backend),
    )
    return handlers, vla, perception, backend


@pytest.mark.parametrize(
    "consumer",
    ("vla", "perception", "inspection", "primitive", "factory"),
)
def test_robotics_consumers_reject_raw_backend_before_dispatch(consumer: str) -> None:
    backend = _Backend()
    vla = _VLAProvider()
    perception = _PerceptionProvider()
    constructors = {
        "vla": lambda: VLAActTool(provider=vla, episode=backend),
        "perception": lambda: PerceptionTools(provider=perception, episode=backend),
        "inspection": lambda: InspectionTools(episode=backend),
        "primitive": lambda: PrimitiveTools(episode=backend),
        "factory": lambda: build_robotics_tool_executors(
            vla_provider=vla,
            perception_provider=perception,
            episode=backend,
        ),
    }

    with pytest.raises(TypeError, match="episode must implement RobotEpisode"):
        constructors[consumer]()

    assert backend.calls == []
    assert backend.closes == 0
    assert vla.requests == []
    assert vla.closes == 0
    assert perception.requests == []
    assert perception.closes == 0


def _invoke(handlers, tool_id, arguments, *, call_id, **limits) -> ToolResponse:
    request = ToolRequest(call_id=call_id, tool_id=tool_id, arguments=arguments)
    resolved = ToolCatalog(ROBOTICS_EXECUTABLE_SPECS).resolve(request)
    assert not isinstance(resolved, ToolError)
    return handlers[tool_id].execute(request, ExecutionContext(session_id="episode-1", **limits))


def _failure_payload(response: ToolResponse) -> dict[str, Any]:
    assert response.exit_code == 1
    assert response.stderr == ""
    payload = json.loads(response.stdout)
    assert isinstance(payload["error"], str)
    if "traceback" in payload:
        assert isinstance(payload["traceback"], str)
    return payload


def test_vla_act_predicts_executes_and_returns_updated_environment_state() -> None:
    handlers, provider, _, backend = _handlers()

    response = _invoke(
        handlers,
        "vla_act",
        {"instruction": "pick up the cup", "max_actions": 4},
        call_id="vla-1",
        timeout_s=12,
    )
    payload = json.loads(response.stdout)

    assert response.exit_code == 0
    first_view = provider.requests[0].observation.rgb_views[0]
    assert first_view.name == "camera_view_1"
    assert first_view.artifact_ref.id == "frame-1"
    # The call-level timeout is one budget shared across re-predictions, so
    # each request sees the remaining allowance, never a fresh 12s.
    assert 0 < provider.requests[0].timeout_s <= 12
    assert provider.requests[1].timeout_s <= provider.requests[0].timeout_s
    # The budget of 4 spans two predict/execute chunks of two actions each,
    # each chunk conditioned on the fresh observation.
    assert len(provider.requests) == 2
    assert provider.requests[1].max_actions == 2
    assert [action.kind for action in backend.calls] == [
        "joint_delta",
        "set_gripper",
        "joint_delta",
        "set_gripper",
    ]
    assert payload["actions_executed"] == 4
    assert payload["simulator_steps_executed"] == 4
    assert payload["vla_inference_calls"] == 2
    assert payload["action_chunks"] == 2
    assert payload["inference_metadata"] == [
        {"checkpoint": "artifact://vla/fake-v1", "inference_index": 1},
        {"checkpoint": "artifact://vla/fake-v1", "inference_index": 2},
    ]
    assert set(payload) == {
        "actions_requested",
        "actions_executed",
        "simulator_steps_executed",
        "vla_inference_calls",
        "action_chunks",
        "inference_metadata",
    }


def test_vla_act_timeout_budget_spans_re_predictions(monkeypatch) -> None:
    from alphaapollo.common.execution.tools.robotics import vla as vla_module

    now = [0.0]
    monkeypatch.setattr(vla_module, "_monotonic", lambda: now[0])
    handlers, provider, _, backend = _handlers()
    execute = backend.execute

    def finish_chunk(action):
        transition = execute(action)
        if len(backend.calls) == 2:
            now[0] = 10.0
        return transition

    monkeypatch.setattr(backend, "execute", finish_chunk)

    response = _invoke(
        handlers,
        "vla_act",
        {"instruction": "pick up the cup", "max_actions": 10},
        call_id="vla-budget",
        timeout_s=10,
    )
    payload = json.loads(response.stdout)

    # One chunk ran inside the budget; the second re-prediction found the
    # deadline spent and returned the partial result instead of paying for
    # another provider round trip.
    assert response.exit_code == 0
    assert len(provider.requests) == 1
    assert payload["vla_inference_calls"] == 1
    assert payload["action_chunks"] == 1
    assert payload["actions_executed"] == len(backend.calls) == 2
    assert payload["inference_metadata"] == [
        {"checkpoint": "artifact://vla/fake-v1", "inference_index": 1}
    ]


@pytest.mark.parametrize("expired_prediction", [1, 2])
def test_vla_act_does_not_execute_a_chunk_returned_after_the_deadline(
    monkeypatch, expired_prediction: int
) -> None:
    from alphaapollo.common.execution.tools.robotics import vla as vla_module

    now = [0.0]
    monkeypatch.setattr(vla_module, "_monotonic", lambda: now[0])
    handlers, provider, _, backend = _handlers()
    predict = provider.predict

    def consume_deadline(request):
        prediction = predict(request)
        if len(provider.requests) == expired_prediction:
            now[0] = 10.0
        return prediction

    monkeypatch.setattr(provider, "predict", consume_deadline)
    response = _invoke(
        handlers,
        "vla_act",
        {"instruction": "pick up the cup", "max_actions": 10},
        call_id="vla-prediction-deadline",
        timeout_s=10,
    )

    payload = json.loads(response.stdout)
    expected_actions = 2 * (expired_prediction - 1)
    assert len(backend.calls) == expected_actions
    assert len(provider.requests) == expired_prediction
    assert payload["actions_executed"] == expected_actions
    assert payload["simulator_steps_executed"] == expected_actions
    assert payload["actions_requested"] == 2 * expired_prediction
    assert payload["vla_inference_calls"] == expired_prediction
    assert payload["action_chunks"] == expired_prediction
    assert len(payload["inference_metadata"]) == expired_prediction
    if expected_actions == 0:
        assert "timeout budget exhausted" in _failure_payload(response)["error"]
        assert payload.get("progress_uncertain", False) is False
    else:
        assert response.exit_code == 0


@pytest.mark.parametrize("expired_action", [1, 3])
def test_vla_act_stops_between_actions_when_the_chunk_exceeds_the_deadline(
    monkeypatch, expired_action: int
) -> None:
    from alphaapollo.common.execution.tools.robotics import vla as vla_module

    now = [0.0]
    monkeypatch.setattr(vla_module, "_monotonic", lambda: now[0])
    handlers, provider, _, backend = _handlers()
    execute = backend.execute

    def consume_deadline(action):
        transition = execute(action)
        if len(backend.calls) == expired_action:
            now[0] = 10.0
        return transition

    monkeypatch.setattr(backend, "execute", consume_deadline)
    response = _invoke(
        handlers,
        "vla_act",
        {"instruction": "pick up the cup", "max_actions": 10},
        call_id="vla-action-deadline",
        timeout_s=10,
    )

    payload = json.loads(response.stdout)
    expected_chunks = (expired_action + 1) // 2
    assert response.exit_code == 0
    assert len(backend.calls) == expired_action
    assert len(provider.requests) == expected_chunks
    assert payload["actions_executed"] == expired_action
    assert payload["simulator_steps_executed"] == expired_action
    assert payload["actions_requested"] == expected_chunks * 2
    assert payload["vla_inference_calls"] == expected_chunks
    assert payload["action_chunks"] == expected_chunks
    assert len(payload["inference_metadata"]) == expected_chunks


def test_vla_act_fails_recoverably_when_budget_expires_before_any_action(
    monkeypatch,
) -> None:
    from alphaapollo.common.execution.tools.robotics import vla as vla_module

    ticks = iter((0.0, 11.0))
    monkeypatch.setattr(vla_module, "_monotonic", lambda: next(ticks))
    handlers, provider, _, _ = _handlers()

    response = _invoke(
        handlers, "vla_act", {"instruction": "pick up the cup"}, call_id="vla-expired", timeout_s=10
    )

    payload = _failure_payload(response)
    assert "timeout budget exhausted" in payload["error"]
    assert "timeout budget exhausted" in payload["traceback"]
    assert payload["inference_metadata"] == []
    assert provider.requests == []


def test_vla_act_refuses_terminal_episode_without_provider_round_trip() -> None:
    handlers, provider, _, backend = _handlers()
    backend.terminate_after = 0

    response = _invoke(
        handlers,
        "vla_act",
        {"instruction": "pick up the cup"},
        call_id="vla-after-end",
        timeout_s=10,
    )

    payload = _failure_payload(response)
    assert "already terminal" in payload["error"]
    assert "already terminal" in payload["traceback"]
    assert payload["inference_metadata"] == []
    assert provider.requests == []


def test_vla_act_stops_chunk_on_backend_terminal_success() -> None:
    handlers, _, _, backend = _handlers()
    backend.terminate_after = 1
    backend.terminal_success = True

    response = _invoke(
        handlers, "vla_act", {"instruction": "pick up the cup"}, call_id="vla-terminal"
    )
    payload = json.loads(response.stdout)

    assert len(backend.calls) == 1
    assert payload["actions_requested"] == 2
    assert payload["actions_executed"] == 1
    assert payload["simulator_steps_executed"] == 1
    assert payload["vla_inference_calls"] == 1
    assert payload["action_chunks"] == 1
    assert payload["inference_metadata"] == [
        {"checkpoint": "artifact://vla/fake-v1", "inference_index": 1}
    ]
    assert set(payload) == {
        "actions_requested",
        "actions_executed",
        "simulator_steps_executed",
        "vla_inference_calls",
        "action_chunks",
        "inference_metadata",
    }


def test_perception_tools_read_observation_without_executing_backend() -> None:
    handlers, _, provider, backend = _handlers()

    segment = _invoke(
        handlers,
        "segment",
        {"query": "red cup", "point": [0.4, 0.6]},
        call_id="segment-1",
        timeout_s=8,
    )
    detections = _invoke(
        handlers, "detect_objects", {"min_score": 0.4}, call_id="detect-1", timeout_s=8
    )

    segment_payload = json.loads(segment.stdout)
    detection_payload = json.loads(detections.stdout)
    assert [request.operation for request in provider.requests] == [
        "segment",
        "detect_objects",
    ]
    assert segment_payload["items"][0]["mask_ref"] == "artifact://mask/1"
    assert segment_payload["items"][0]["world_xyz"] is None
    assert segment_payload["items"][0]["grounding_valid"] is False
    assert segment_payload["query"] == "red cup"
    assert set(segment_payload) == {"operation", "query", "items", "count", "source"}
    assert detection_payload["items"][0]["label"] == "cup"
    assert set(detection_payload) == {"operation", "query", "items", "count", "source"}
    assert backend.calls == []


def test_composite_executor_dispatches_and_closes_shared_handlers_once() -> None:
    handlers, vla, perception, backend = _handlers()
    executor = RoboticsToolExecutor(handlers)

    response = executor.execute(
        ToolRequest(
            call_id="vla-composite",
            tool_id="vla_act",
            arguments={"instruction": "pick up the cup", "max_actions": 2},
        ),
        ExecutionContext(session_id="episode-composite"),
    )
    executor.close()
    executor.close()

    assert response.exit_code == 0
    assert len(backend.calls) == 2
    assert vla.closes == 1
    assert perception.closes == 1
    assert backend.closes == 0


@dataclass
class _MCPClient:
    response: object
    calls: list[tuple[str, dict[str, Any], float | None]] = field(default_factory=list)
    closed: bool = False

    def call_tool(
        self,
        name: str,
        arguments: dict[str, Any],
        *,
        timeout_s: float | None = None,
    ) -> object:
        self.calls.append((name, arguments, timeout_s))
        return self.response

    def close(self) -> None:
        self.closed = True


@dataclass
class _MCPResult:
    structured_content: dict[str, Any] | None = None
    content: tuple[object, ...] = ()


@dataclass
class _TextBlock:
    text: str


def test_mcp_vla_adapter_hides_transport_and_normalizes_structured_result() -> None:
    client = _MCPClient(
        _MCPResult(
            structured_content={
                "actions": [
                    {
                        "kind": "joint_delta",
                        "arguments": {"values": [0.1]},
                        "provenance": {"request_id": "remote-action-1"},
                    }
                ],
                "provider": "untrusted-remote-name",
                "model": "untrusted-remote-model",
                "metadata": {"request_id": "remote-1"},
            }
        )
    )
    provider = MCPVLAProvider(client=client, provider="remote-vla", model="vla-1")

    result = provider.predict(
        VLARequest(
            instruction="move left",
            observation=_public_observation(),
            max_actions=3,
            timeout_s=5,
        )
    )

    assert result.provider == "remote-vla"
    assert result.model == "vla-1"
    assert result.metadata["reported_provider"] == "untrusted-remote-name"
    assert result.metadata["reported_model"] == "untrusted-remote-model"
    assert result.actions[0].to_dict()["arguments"]["values"] == [0.1]
    assert result.actions[0].provenance["provider"] == "remote-vla"
    assert result.actions[0].provenance["transport"] == "mcp"
    assert client.calls[0][0] == "vla_act"
    provider_observation = client.calls[0][1]["observation"]
    assert set(provider_observation) == {"rgb_views", "proprioception"}
    assert provider_observation["rgb_views"] == [
        {
            "name": "camera_view_1",
            "role": "auxiliary_camera",
            "orientation": None,
            "image_handle": {"artifact_id": "frame-1", "media_type": "image/png"},
        }
    ]
    assert all(
        key not in provider_observation
        for key in ("state", "artifact_refs", "timestamp", "backend_metadata")
    )
    assert client.calls[0][2] == 5


def test_mcp_perception_adapter_normalizes_json_text_content() -> None:
    client = _MCPClient(
        _MCPResult(
            content=(
                _TextBlock(
                    json.dumps(
                        {
                            "items": [
                                {
                                    "label": "cup",
                                    "mask_ref": "artifact://mask/remote",
                                }
                            ]
                        }
                    )
                ),
            )
        )
    )
    provider = MCPPerceptionProvider(
        client=client,
        provider="remote-perception",
        segment_tool_name="sam_segment",
    )

    result = provider.inspect(
        PerceptionRequest(
            operation="segment",
            observation=_public_observation(),
            query="cup",
            timeout_s=7,
        )
    )

    assert result.items[0]["mask_ref"] == "artifact://mask/remote"
    assert client.calls[0][0] == "sam_segment"
    assert client.calls[0][2] == 7


def test_mcp_vla_adapter_surfaces_server_error_text() -> None:
    client = _MCPClient(
        _MCPResult(content=(_TextBlock("Error executing tool vla_act: artifact not found"),))
    )
    provider = MCPVLAProvider(client=client, provider="remote-vla")

    with pytest.raises(MCPProviderError, match="server said: Error executing tool vla_act"):
        provider.predict(
            VLARequest(
                instruction="move left",
                observation=_public_observation(),
                max_actions=3,
                timeout_s=5,
            )
        )


def test_mcp_provider_close_releases_owned_client() -> None:
    vla_client = _MCPClient(_MCPResult(structured_content={"actions": []}))
    perception_client = _MCPClient(_MCPResult(structured_content={"items": []}))

    MCPVLAProvider(client=vla_client, provider="remote-vla").close()
    MCPPerceptionProvider(client=perception_client, provider="remote-perception").close()

    assert vla_client.closed is True
    assert perception_client.closed is True


def test_streamable_http_client_owns_one_async_session_and_closes_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []

    class FakeTransport:
        async def __aenter__(self) -> tuple[object, object, None]:
            events.append("transport-enter")
            return object(), object(), None

        async def __aexit__(self, *_args: object) -> None:
            events.append("transport-exit")

    class FakeSession:
        def __init__(self, *_args: object, **_kwargs: object) -> None:
            pass

        async def __aenter__(self) -> FakeSession:
            events.append("session-enter")
            return self

        async def initialize(self) -> None:
            events.append("initialize")

        async def call_tool(
            self,
            name: str,
            arguments: dict[str, Any],
            **_kwargs: object,
        ) -> object:
            events.append(f"call:{name}:{arguments['value']}")
            return {"ok": True}

        async def __aexit__(self, *_args: object) -> None:
            events.append("session-exit")

    monkeypatch.setattr(
        mcp_adapters,
        "_load_mcp_sdk",
        lambda: (FakeSession, lambda _endpoint: FakeTransport()),
    )

    client = mcp_adapters.StreamableHTTPMCPClient("http://mcp.test", default_timeout_s=1)
    assert client.call_tool("probe", {"value": 3}) == {"ok": True}
    client.close()
    client.close()

    assert events == [
        "transport-enter",
        "session-enter",
        "initialize",
        "call:probe:3",
        "session-exit",
        "transport-exit",
    ]


@pytest.mark.parametrize(
    "error",
    [RuntimeError("VLA service unreachable"), TypeError("unsupported instruction shape")],
)
def test_vla_act_converts_provider_failure_into_recoverable_response(error):
    handlers, provider, _, backend = _handlers()

    def boom(request):
        raise error

    provider.predict = boom
    response = _invoke(
        handlers, "vla_act", {"instruction": "pick up the cup"}, call_id="vla-failure", timeout_s=12
    )
    payload = _failure_payload(response)
    assert payload["error"] == str(error)
    assert str(error) in payload["traceback"]
    assert type(error).__name__ in payload["traceback"]
    assert "got" not in payload  # Internal TypeError must not blame the caller's arguments.
    assert payload["actions_executed"] == payload["simulator_steps_executed"] == 0
    assert backend.calls == []


def test_perception_converts_provider_failure_into_recoverable_response() -> None:
    handlers, _, perception, backend = _handlers()

    def boom(request: Any) -> Any:
        raise TimeoutError("segmentation service timed out")

    perception.inspect = boom  # type: ignore[method-assign]
    response = _invoke(
        handlers, "segment", {"query": "black bowl"}, call_id="seg-fail-1", timeout_s=12
    )

    payload = _failure_payload(response)
    assert payload["error"] == "segmentation service timed out"
    assert "segmentation service timed out" in payload["traceback"]
    assert backend.calls == []


@dataclass
class _ServoBackend:
    """Pure-python 7-dim OSC fake: positions/yaw integrate normalized commands."""

    pos: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.8])
    yaw: float = 0.0
    gripper_closed: bool = False
    calls: list[list[float]] = field(default_factory=list)

    terminated = False
    truncated = False
    success = None
    termination_reason = None

    @property
    def steps_used(self) -> int:
        return len(self.calls)

    def status(self) -> RobotEpisodeStatus:
        return RobotEpisodeStatus(
            terminated=self.terminated,
            truncated=self.truncated,
            success=self.success,
            termination_reason=self.termination_reason,
            episode_steps_used=self.steps_used,
        )

    def reset(
        self,
        task: RobotTask,
        context: EpisodeResetContext,
    ) -> RobotResetResult:
        return RobotResetResult(observation=self.observe())

    def observe(self) -> RobotObservation:
        import math as _math

        half = self.yaw / 2.0
        return RobotObservation(
            state={
                "proprio": {
                    "robot0_eef_pos": list(self.pos),
                    "robot0_eef_quat": [0.0, 0.0, _math.sin(half), _math.cos(half)],
                    "robot0_gripper_qpos": [0.0, 0.0] if self.gripper_closed else [0.04, -0.04],
                }
            },
            backend_metadata={
                "environment": {
                    "cameras": {
                        "fixed_camera": {
                            "name": "agentview",
                            "height": 4,
                            "width": 4,
                            "intrinsics": [[1, 0, 2], [0, 1, 2], [0, 0, 1]],
                            "extrinsics": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
                        }
                    }
                }
            },
        )

    def execute(self, action: RobotAction) -> RobotTransition:
        values = [float(v) for v in action.arguments["values"]]
        assert len(values) == 7
        self.calls.append(values)
        for axis in range(3):
            self.pos[axis] += 0.05 * values[axis]
        self.yaw += 0.5 * values[5]
        self.gripper_closed = values[6] > 0
        return RobotTransition(
            observation=self.observe(),
            steps_used=len(self.calls),
            terminated=False,
            truncated=False,
            success=None,
        )

    def back_project(self, *, camera: str, pixel_x: int, pixel_y: int) -> RobotGroundedPoint:
        return RobotGroundedPoint(
            camera=camera,
            pixel_x=pixel_x,
            pixel_y=pixel_y,
            image_width=4,
            image_height=4,
            depth_m=0.5,
            world_xyz=(pixel_x - 2.0, pixel_y - 2.0, 0.5),
            steps_used=self.steps_used,
            observation_timestamp="2026-08-16T00:00:00Z",
        )

    def close(self) -> None:
        return None


@dataclass
class _MismatchedGroundedPointBackend(_ServoBackend):
    def back_project(self, *, camera: str, pixel_x: int, pixel_y: int) -> RobotGroundedPoint:
        point = super().back_project(camera=camera, pixel_x=pixel_x, pixel_y=pixel_y)
        return replace(point, steps_used=point.steps_used + 1)


def _servo_handlers() -> tuple[Mapping[str, ToolExecutor], _ServoBackend]:
    backend = _ServoBackend()
    handlers, _, _, _ = _handlers(vla=_VLAProvider(), backend=backend)
    return handlers, backend


def test_view_env_state_preserves_mobile_robot_proprioception(monkeypatch) -> None:
    from alphaapollo.common.execution.robotics.schemas import PublicRobotProprioception
    from alphaapollo.common.execution.tools.robotics.inspection import InspectionTools

    _, backend = _servo_handlers()
    episode = _episode(backend)
    public = episode.observe()
    mobile = {
        "base_position_m": (1.0, 2.0, 0.0),
        "base_quaternion_xyzw": (0.0, 0.0, 0.0, 1.0),
        "end_effector_position_in_base_m": (0.4, 0.1, 0.8),
        "end_effector_quaternion_in_base_xyzw": (0.0, 0.0, 0.0, 1.0),
    }
    monkeypatch.setattr(
        type(episode),
        "observe",
        lambda self: replace(public, proprioception=PublicRobotProprioception(**mobile)),
    )
    response = InspectionTools(episode=episode).execute(
        ToolRequest(call_id="mobile", tool_id="view_env_state", arguments={}),
        ExecutionContext(session_id="mobile"),
    )
    assert response.exit_code == 0
    payload = json.loads(response.stdout)["proprio"]
    for key, value in mobile.items():
        assert payload[key] == list(value)


def test_back_project_returns_auditable_world_coordinates() -> None:
    handlers, _ = _servo_handlers()
    response = _invoke(
        handlers,
        "back_project",
        {"camera": "fixed_camera", "pixel": {"x": 1, "y": 2}},
        call_id="project-1",
        timeout_s=5,
    )
    payload = json.loads(response.stdout)

    assert response.exit_code == 0
    assert payload["pixel"] == {"x": 1, "y": 2}
    assert payload["world_xyz"] == [-1.0, 0.0, 0.5]
    assert payload["depth_m"] == 0.5
    assert payload["frame"] == "world"


def test_back_project_rejects_counter_mismatch_with_episode_status() -> None:
    backend = _MismatchedGroundedPointBackend()
    handlers, _, _, _ = _handlers(vla=_VLAProvider(), backend=backend)
    response = _invoke(
        handlers,
        "back_project",
        {"camera": "fixed_camera", "pixel": {"x": 1, "y": 2}},
        call_id="project-mismatch",
        timeout_s=5,
    )

    payload = _failure_payload(response)
    assert payload["error"] == "back_project failed for public camera 'fixed_camera'"
    assert "steps_used" not in payload["traceback"]


def test_back_project_fails_recoverably_without_geometry_capability() -> None:
    handlers, _, _, _ = _handlers()
    response = _invoke(
        handlers,
        "back_project",
        {"camera": "camera_view_1", "pixel": {"x": 1, "y": 2}},
        call_id="project-missing",
        timeout_s=5,
    )

    payload = _failure_payload(response)
    assert "live metric depth" in payload["error"]
    assert "live metric depth" in payload["traceback"]


def test_segment_returns_world_xyz_verifiable_by_back_project() -> None:
    handlers, _ = _servo_handlers()
    segment = _invoke(
        handlers, "segment", {"query": "red cup"}, call_id="segment-grounded", timeout_s=5
    )
    projected = _invoke(
        handlers, "back_project", {"pixel": {"x": 1, "y": 2}}, call_id="segment-verify", timeout_s=5
    )

    item = json.loads(segment.stdout)["items"][0]
    point = json.loads(projected.stdout)
    assert item["centroid_pixel"] == {"x": 1, "y": 2}
    assert item["grounding_valid"] is True
    assert item["world_xyz"] == point["world_xyz"]
    assert item["depth_m"] == point["depth_m"]


@pytest.mark.parametrize("invalid", [0, 2, 4])
def test_mask_grounding_uses_valid_surface_median_and_reports_missing_depth(invalid) -> None:
    class MaskBackend(_ServoBackend):
        def back_project(self, *, camera, pixel_x, pixel_y):
            # The centroid lies in a hole; it must never be queried.
            assert (pixel_x, pixel_y) != (1, 1)
            index = pixel_x + pixel_y
            if index < invalid:
                raise ValueError("missing metric depth")
            point = super().back_project(camera=camera, pixel_x=pixel_x, pixel_y=pixel_y)
            return replace(
                point, world_xyz=(float(index), 2.0, 3.0), depth_m=100.0 if index == 3 else 1.0
            )

    tools = PerceptionTools(provider=_PerceptionProvider(), episode=_episode(MaskBackend()))
    item = tools._ground_segment_items(
        (
            {
                "centroid": [1, 1],
                "grounding_pixels": [[0, 0], [1, 0], [2, 0], [3, 0]],
            },
        )
    )[0]
    assert "grounding_pixels" not in item
    assert item["grounding_method"] == "mask_median"
    assert item["grounding_sample_count"] == 4
    assert item["grounding_valid_count"] == 4 - invalid
    assert item["grounding_valid"] is (invalid == 0)
    if invalid == 0:
        assert item["world_xyz"] == [1.5, 2.0, 3.0]
        assert item["depth_m"] == 1.0  # isolated outlier does not dominate
        assert item["grounding_episode_steps_used"] == 0
        assert item["grounding_observation_timestamp"] == "2026-08-16T00:00:00Z"
    else:
        assert item["world_xyz"] is None
        assert "insufficient valid depth" in item["grounding_error"]


def test_perception_rejects_wrong_camera_acknowledgment_before_grounding() -> None:
    class WrongCameraProvider(_PerceptionProvider):
        def inspect(self, request):
            return PerceptionResult(
                items=({"grounding_pixels": [[0, 0]]},),
                provider="test",
                metadata={"camera": "wrist_camera"},
            )

    tools = PerceptionTools(provider=WrongCameraProvider(), episode=_episode(_Backend()))
    response = tools.execute(
        ToolRequest(call_id="mask", tool_id="segment", arguments={"query": "cup"}),
        ExecutionContext(session_id="test"),
    )
    assert response.exit_code != 0
    assert "acknowledge the selected camera" in response.stdout + response.stderr


def test_perception_declares_a_readable_overlay_artifact(tmp_path):
    from alphaapollo.common.execution.workspace import ArtifactStore

    store = ArtifactStore(tmp_path / "artifacts")
    artifact = store.put(b"overlay-bytes", type_="image/png", created_by="test")

    class OverlayProvider:
        def inspect(self, request):
            view = request.observation.rgb_views[0]
            return PerceptionResult(
                provider="test",
                items=(),
                metadata={
                    "camera": view.name,
                    "source_artifact_id": view.artifact_ref.id,
                    "pixel_frame": "planner_visible",
                    "overlay_artifact_id": artifact.id,
                },
            )

    episode = _episode(_Backend())
    camera = episode.observe().rgb_views[0].name
    response = PerceptionTools(provider=OverlayProvider(), episode=episode).execute(
        ToolRequest(
            call_id="overlay", tool_id="segment", arguments={"query": "cup", "camera": camera}
        ),
        ExecutionContext(session_id="test"),
    )
    assert response.exit_code == 0
    assert store.get(response.artifacts[0]) == b"overlay-bytes"


@pytest.mark.parametrize("pixels", [None, [], [[0, 0], [0, 0], [0, 0]], [[1.5, 2]]])
def test_bad_mask_samples_do_not_fall_back_to_a_valid_centroid(pixels) -> None:
    tools = PerceptionTools(provider=_PerceptionProvider(), episode=_episode(_ServoBackend()))
    item = tools._ground_segment_items(
        (
            {
                "centroid": [1, 2],
                "grounding_pixels": pixels,
                "grounding_observation_timestamp": "stale-provider-timestamp",
            },
        )
    )[0]
    assert item["grounding_valid"] is False
    assert item["grounding_method"] == "mask_median"
    assert item["grounding_observation_timestamp"] is None
    assert item["world_xyz"] is None
    assert item["grounding_error"]


def test_perception_rejects_frame_changed_while_provider_was_running() -> None:
    backend = _Backend()
    episode = _episode(backend)

    class StaleProvider:
        def inspect(self, request):
            view = request.observation.rgb_views[0]
            # Same RGB could recur after an action; the step ledger must still
            # invalidate a mask from before that action.
            backend.calls.append(RobotAction(kind="noop", arguments={}))
            return PerceptionResult(
                provider="test",
                items=(),
                metadata={
                    "camera": view.name,
                    "source_artifact_id": view.artifact_ref.id,
                    "pixel_frame": "planner_visible",
                },
            )

    tool = PerceptionTools(provider=StaleProvider(), episode=episode)
    response = tool.execute(
        ToolRequest(
            call_id="stale",
            tool_id="segment",
            arguments={
                "query": "cup",
                "camera": "camera_view_1",
            },
        ),
        ExecutionContext(session_id="test"),
    )
    assert response.exit_code != 0
    assert "observation changed" in response.stdout + response.stderr


def test_set_gripper_holds_the_command_and_reports_state() -> None:
    handlers, backend = _servo_handlers()
    response = _invoke(handlers, "set_gripper", {"open": False}, call_id="grip-1", timeout_s=5)
    payload = json.loads(response.stdout)

    assert payload["gripper"] == "closed"
    assert payload["simulator_steps_executed"] == 8
    assert backend.gripper_closed is True
    assert all(values[6] == 1.0 for values in backend.calls)


def test_move_to_servos_to_the_target_within_tolerance() -> None:
    handlers, backend = _servo_handlers()
    response = _invoke(
        handlers,
        "move_to",
        {"x": 0.12, "y": -0.08, "z": 0.9, "hold_gripper_closed": False},
        call_id="move-1",
        timeout_s=5,
    )
    payload = json.loads(response.stdout)

    assert payload["reached"] is True
    assert payload["error"] <= 0.01
    assert abs(backend.pos[0] - 0.12) < 0.01
    assert abs(backend.pos[2] - 0.9) < 0.01
    assert payload["simulator_steps_executed"] == len(backend.calls)


def test_move_to_respects_the_step_budget() -> None:
    handlers, _ = _servo_handlers()
    response = _invoke(
        handlers,
        "move_to",
        {"x": 2.0, "y": 0.0, "z": 0.8, "max_steps": 3, "hold_gripper_closed": False},
        call_id="move-2",
        timeout_s=5,
    )
    payload = json.loads(response.stdout)

    assert payload["reached"] is False
    assert payload["simulator_steps_executed"] == 3


def test_retreat_lifts_straight_up() -> None:
    handlers, backend = _servo_handlers()
    response = _invoke(
        handlers,
        "retreat",
        {"distance_m": 0.15, "hold_gripper_closed": False},
        call_id="ret-1",
        timeout_s=5,
    )
    payload = json.loads(response.stdout)

    assert payload["reached"] is True
    assert abs(backend.pos[2] - 0.95) < 0.011
    assert abs(backend.pos[0]) < 1e-9 and abs(backend.pos[1]) < 1e-9


def test_rotate_wrist_converges_on_relative_yaw() -> None:
    handlers, backend = _servo_handlers()
    response = _invoke(
        handlers,
        "rotate_wrist",
        {"delta_yaw_rad": 0.6, "hold_gripper_closed": False},
        call_id="rot-1",
        timeout_s=5,
    )
    payload = json.loads(response.stdout)

    assert payload["reached"] is True
    assert abs(backend.yaw - 0.6) <= 0.02


def test_primitives_fail_recoverably_without_proprioception() -> None:
    handlers, _, _, _ = _handlers()
    response = _invoke(
        handlers, "move_to", {"x": 0.1, "y": 0.0, "z": 0.8}, call_id="move-3", timeout_s=5
    )

    payload = _failure_payload(response)
    assert "end-effector position" in payload["error"]
    assert "end-effector position" in payload["traceback"]


def _live_client_threads() -> list[threading.Thread]:
    return [thread for thread in threading.enumerate() if thread.name == "alphaapollo-mcp-client"]


def _wait_until(predicate: Any, *, timeout_s: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return predicate()


def test_streamable_http_client_retires_its_thread_when_the_transport_hangs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A server that accepts the connection and never speaks must leave nothing behind.

    One client is built per provider per episode, so a session that cannot be
    retired costs an event loop, a selector, and an open socket for every
    episode that reaches an unresponsive endpoint. The constructor's own
    cleanup must finish before it raises, not eventually.
    """

    monkeypatch.setattr(mcp_adapters, "_STARTUP_TIMEOUT_S", 0.5)
    monkeypatch.setattr(mcp_adapters, "_SHUTDOWN_TIMEOUT_S", 0.5)
    loops: list[asyncio.AbstractEventLoop] = []
    new_event_loop = asyncio.new_event_loop

    def record_loop() -> asyncio.AbstractEventLoop:
        loop = new_event_loop()
        loops.append(loop)
        return loop

    monkeypatch.setattr(asyncio, "new_event_loop", record_loop)

    class HangingTransport:
        async def __aenter__(self) -> tuple[object, object, None]:
            await asyncio.Event().wait()
            raise AssertionError("unreachable")

        async def __aexit__(self, *_args: object) -> None:
            return None

    monkeypatch.setattr(
        mcp_adapters,
        "_load_mcp_sdk",
        lambda: (object, lambda _endpoint: HangingTransport()),
    )

    with pytest.raises(mcp_adapters.MCPClientError, match="timed out while initializing"):
        mcp_adapters.StreamableHTTPMCPClient("http://mcp.test", default_timeout_s=1)

    assert not _live_client_threads(), "the constructor returned before its loop thread died"
    assert loops and all(loop.is_closed() for loop in loops), "the event loop was never closed"


def test_streamable_http_client_reports_why_a_started_session_ended(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A session that dies after the handshake must not read as "never started"."""

    monkeypatch.setattr(mcp_adapters, "_SHUTDOWN_TIMEOUT_S", 0.5)

    class FakeTransport:
        async def __aenter__(self) -> tuple[object, object, None]:
            return object(), object(), None

        async def __aexit__(self, *_args: object) -> None:
            return None

    class FakeSession:
        def __init__(self, *_args: object, **_kwargs: object) -> None:
            pass

        async def __aenter__(self) -> FakeSession:
            return self

        async def initialize(self) -> None:
            return None

        async def call_tool(self, *_args: object, **_kwargs: object) -> object:
            raise AssertionError("the session is gone")

        async def __aexit__(self, *_args: object) -> None:
            raise RuntimeError("transport dropped mid-episode")

    monkeypatch.setattr(
        mcp_adapters,
        "_load_mcp_sdk",
        lambda: (FakeSession, lambda _endpoint: FakeTransport()),
    )

    client = mcp_adapters.StreamableHTTPMCPClient("http://mcp.test", default_timeout_s=1)
    try:
        loop = client._loop
        stop_event = client._stop_event
        assert loop is not None and stop_event is not None
        loop.call_soon_threadsafe(stop_event.set)
        assert _wait_until(lambda: client._session is None)

        with pytest.raises(mcp_adapters.MCPClientError, match="transport dropped mid-episode"):
            client.call_tool("probe", {})
    finally:
        with pytest.raises(RuntimeError, match="transport dropped mid-episode"):
            client.close()

    assert _wait_until(lambda: not _live_client_threads())


@dataclass
class _AliasedCameraBackend(_ServoBackend):
    """Servo fake publishing multi-camera Backend-owned keys that need aliasing."""

    def observe(self) -> RobotObservation:
        digest_left = "a" * 64
        digest_hand = "b" * 64
        digest_right = "c" * 64
        camera = {
            "height": 4,
            "width": 4,
            "intrinsics": [[1, 0, 2], [0, 1, 2], [0, 0, 1]],
            "extrinsics": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
        }
        return RobotObservation(
            state={"proprio": {"robot0_eef_pos": list(self.pos)}},
            artifact_refs=(
                {"id": digest_left, "type": "image/png", "created_by": "test"},
                {"id": digest_hand, "type": "image/png", "created_by": "test"},
                {"id": digest_right, "type": "image/png", "created_by": "test"},
            ),
            backend_metadata={
                "backend": "aliased-cameras",
                "artifact_roles": {
                    "robot0_agentview_left_image": digest_left,
                    "robot0_eye_in_hand_image": digest_hand,
                    "robot0_agentview_right_image": digest_right,
                },
                "cameras": {
                    "robot0_agentview_left_image": dict(camera, name="agentview_left"),
                    "robot0_eye_in_hand_image": dict(camera, name="eye_in_hand"),
                    "robot0_agentview_right_image": dict(camera, name="agentview_right"),
                },
            },
        )

    def back_project(self, *, camera: str, pixel_x: int, pixel_y: int) -> RobotGroundedPoint:
        # A real Backend only understands its own camera keys.
        if camera not in (
            "robot0_agentview_left_image",
            "robot0_eye_in_hand_image",
            "robot0_agentview_right_image",
        ):
            raise ValueError(f"unknown camera {camera!r}")
        return super().back_project(camera=camera, pixel_x=pixel_x, pixel_y=pixel_y)


def _aliased_camera_handlers() -> tuple[Mapping[str, ToolExecutor], _AliasedCameraBackend]:
    backend = _AliasedCameraBackend()
    handlers, _, _, _ = _handlers(vla=_VLAProvider(), backend=backend)
    return handlers, backend


def test_backend_camera_aliases_round_trip_from_observation_to_back_project() -> None:
    handlers, backend = _aliased_camera_handlers()

    public = to_public_robot_observation(backend.observe())
    assert [(view.name, view.role.value) for view in public.rgb_views] == [
        ("fixed_camera", "fixed_camera"),
        ("wrist_camera", "wrist_camera"),
        ("camera_view_1", "auxiliary_camera"),
    ]
    assert public.rgb_views[0].artifact_ref.id == "a" * 64
    assert public.rgb_views[1].artifact_ref.id == "b" * 64

    meta = _invoke(handlers, "view_camera_meta", {}, call_id="cam-rt-1", timeout_s=5)
    cameras = json.loads(meta.stdout)["cameras"]
    assert sorted(cameras) == ["camera_view_1", "fixed_camera", "wrist_camera"]
    assert "name" not in cameras["fixed_camera"]
    assert "name" not in cameras["wrist_camera"]
    assert cameras["fixed_camera"]["width"] == 4

    # Every name the observation advertised must be a valid back_project input.
    for public_name in ("fixed_camera", "wrist_camera", "camera_view_1"):
        grounded = _invoke(
            handlers,
            "back_project",
            {"camera": public_name, "pixel": {"x": 1, "y": 2}},
            call_id=f"bp-{public_name}",
            timeout_s=5,
        )
        payload = json.loads(grounded.stdout)
        assert grounded.exit_code == 0
        assert payload["camera"] == public_name
        assert payload["world_xyz"] == [-1.0, 0.0, 0.5]

    unknown = _invoke(
        handlers,
        "back_project",
        {"camera": "robot0_agentview_left_image", "pixel": {"x": 1, "y": 2}},
        call_id="bp-unknown",
        timeout_s=5,
    )
    unknown_payload = _failure_payload(unknown)
    assert unknown_payload["error"].startswith("bad arguments for back_project:")
    assert "fixed_camera" in unknown_payload["error"]


def test_segment_grounding_translates_public_camera_names() -> None:
    handlers, backend = _aliased_camera_handlers()
    response = _invoke(
        handlers, "segment", {"query": "black bowl"}, call_id="seg-rt-1", timeout_s=5
    )
    item = json.loads(response.stdout)["items"][0]

    assert response.exit_code == 0
    assert item["camera"] == "fixed_camera"
    assert item["grounding_valid"] is True
    assert item["world_xyz"] == [-1.0, 0.0, 0.5]


@dataclass
class _FlakyVLAProvider(_VLAProvider):
    """Succeeds for the first chunk, then fails the next prediction."""

    fail_after_chunks: int = 1

    def predict(self, request: VLARequest) -> VLAResult:
        if len(self.requests) >= self.fail_after_chunks:
            self.requests.append(request)
            raise RuntimeError("VLA service crashed mid-call")
        return super().predict(request)


@dataclass
class _LostResponseBackend(_Backend):
    """Executes the second action but loses its response and cached progress."""

    fail_on_call: int = 2
    unconfirmed_actions: int = 0

    def execute(self, action: RobotAction) -> RobotTransition:
        if len(self.calls) + 1 >= self.fail_on_call:
            self.unconfirmed_actions += 1
            raise RuntimeError("robot controller response lost after execution")
        return super().execute(action)


@dataclass
class _StaleProgressBackend(_Backend):
    """Returns valid transitions but never advances its cumulative snapshot."""

    @property
    def steps_used(self) -> int:
        return 0


@dataclass
class _SelfCertifyingStaleBackend(_Backend):
    """Moves once while both reported cumulative counters remain stale."""

    @property
    def steps_used(self) -> int:
        return 0

    def execute(self, action: RobotAction) -> RobotTransition:
        return replace(super().execute(action), steps_used=0)


@dataclass
class _JumpingProgressBackend(_Backend):
    """Moves once while both reported cumulative counters jump by two."""

    @property
    def steps_used(self) -> int:
        return len(self.calls) * 2

    def execute(self, action: RobotAction) -> RobotTransition:
        transition = super().execute(action)
        return replace(transition, steps_used=len(self.calls) * 2)


@dataclass
class _OffsetProgressBackend(_Backend):
    """Reports valid one-step progress from a nonzero Episode baseline."""

    offset: int = 7

    @property
    def steps_used(self) -> int:
        return self.offset + len(self.calls)

    def execute(self, action: RobotAction) -> RobotTransition:
        transition = super().execute(action)
        return replace(transition, steps_used=self.steps_used)


@pytest.mark.parametrize("chunks", [0, 1], ids=["before-actions", "after-chunk"])
def test_vla_act_provider_failure_reports_authoritative_counters(chunks):
    provider = _FlakyVLAProvider(fail_after_chunks=chunks)
    backend = _Backend()
    handlers, _, _, _ = _handlers(vla=provider, backend=backend)
    response = _invoke(
        handlers, "vla_act", {"instruction": "pick up the cup"}, call_id="vla-failure", timeout_s=12
    )
    payload = _failure_payload(response)
    assert payload["error"] == "VLA service crashed mid-call"
    assert "traceback" in payload
    assert "progress_uncertain" not in payload
    assert payload["actions_executed"] == payload["actions_requested"] == chunks * 2
    assert payload["simulator_steps_executed"] == backend.steps_used == chunks * 2
    assert payload["vla_inference_calls"] == chunks + 1
    assert payload["action_chunks"] == chunks
    assert payload["inference_metadata"] == [
        {"checkpoint": "artifact://vla/fake-v1", "inference_index": i + 1} for i in range(chunks)
    ]


def test_vla_act_lost_backend_response_marks_progress_uncertain() -> None:
    backend = _LostResponseBackend()
    handlers, _, _, _ = _handlers(vla=_VLAProvider(), backend=backend)
    response = _invoke(
        handlers,
        "vla_act",
        {"instruction": "pick up the cup"},
        call_id="vla-partial-2",
        timeout_s=12,
    )

    payload = _failure_payload(response)
    assert payload["error"] == "robot controller response lost after execution"
    assert payload["progress_uncertain"] is True
    assert "actions_executed" not in payload
    assert "simulator_steps_executed" not in payload
    assert len(backend.calls) == 1
    assert backend.unconfirmed_actions == 1
    assert payload["actions_requested"] == 2
    assert payload["vla_inference_calls"] == 1
    assert payload["action_chunks"] == 1
    assert payload["inference_metadata"] == [
        {"checkpoint": "artifact://vla/fake-v1", "inference_index": 1}
    ]


def test_primitive_lost_backend_response_marks_progress_uncertain() -> None:
    backend = _LostResponseBackend()
    handlers, _, _, _ = _handlers(vla=_VLAProvider(), backend=backend)
    response = _invoke(
        handlers,
        "set_gripper",
        {"open": False, "steps": 8},
        call_id="primitive-partial-1",
        timeout_s=12,
    )

    payload = _failure_payload(response)
    assert payload["error"] == "robot controller response lost after execution"
    assert payload["progress_uncertain"] is True
    assert "simulator_steps_executed" not in payload
    assert backend.unconfirmed_actions == 1
    assert len(backend.calls) == 1


def test_vla_act_retains_result_metadata_before_action_budget_validation() -> None:
    backend = _Backend()
    handlers, _, _, _ = _handlers(vla=_OverBudgetVLAProvider(), backend=backend)

    response = _invoke(
        handlers,
        "vla_act",
        {"instruction": "pick up the cup", "max_actions": 1},
        call_id="vla-invalid-chunk",
        timeout_s=12,
    )

    payload = _failure_payload(response)
    assert payload["error"].endswith("returned 2 actions; limit is 1")
    assert payload["inference_metadata"] == [
        {"checkpoint": "artifact://vla/fake-v1", "inference_index": 1}
    ]
    assert backend.calls == []


def test_vla_act_stale_backend_snapshot_marks_progress_uncertain() -> None:
    backend = _StaleProgressBackend()
    handlers, _, _, _ = _handlers(vla=_FlakyVLAProvider(), backend=backend)
    response = _invoke(
        handlers,
        "vla_act",
        {"instruction": "pick up the cup"},
        call_id="vla-stale-progress",
        timeout_s=12,
    )

    payload = _failure_payload(response)
    # The episode adapter cross-checks every action against the atomic status
    # snapshot, so a stalled cumulative counter fails the first in-flight
    # action; exact counters give way to explicit uncertainty.
    assert "got delta=0" in payload["error"]
    assert payload["progress_uncertain"] is True
    assert "actions_executed" not in payload
    assert "simulator_steps_executed" not in payload
    assert len(backend.calls) == 1


@pytest.mark.parametrize(
    ("backend", "reported"),
    [
        (_SelfCertifyingStaleBackend(), 0),
        (_JumpingProgressBackend(), 2),
    ],
)
def test_vla_act_rejects_invalid_per_action_cumulative_progress(
    backend: _Backend,
    reported: int,
) -> None:
    handlers, _, _, _ = _handlers(vla=_VLAProvider(), backend=backend)
    response = _invoke(
        handlers,
        "vla_act",
        {"instruction": "pick up the cup"},
        call_id="vla-invalid-action-progress",
        timeout_s=12,
    )

    payload = _failure_payload(response)
    assert f"got delta={reported}" in payload["error"]
    assert "exactly one" in payload["error"]
    assert payload["progress_uncertain"] is True
    assert "actions_executed" not in payload
    assert "simulator_steps_executed" not in payload
    assert len(backend.calls) == 1


def test_vla_act_validates_cumulative_progress_from_a_nonzero_baseline() -> None:
    backend = _OffsetProgressBackend()
    handlers, _, _, _ = _handlers(vla=_VLAProvider(), backend=backend)
    response = _invoke(
        handlers,
        "vla_act",
        {"instruction": "pick up the cup", "max_actions": 2},
        call_id="vla-offset-progress",
        timeout_s=12,
    )

    payload = json.loads(response.stdout)
    assert response.exit_code == 0
    assert payload["actions_executed"] == 2
    assert payload["simulator_steps_executed"] == 2
    assert backend.steps_used == 9


def test_environment_step_allowance_clamps_vla_end_to_end() -> None:
    # Environment -> bridge -> vla tool -> episode -> backend: with a one-step
    # episode budget, a three-action request must execute exactly one action
    # and the environment must then report the exhausted budget.
    from alphaapollo.common.environment.base import EnvironmentContext
    from alphaapollo.common.environment.robotics import RobotEnvironment

    unreset = BackendRobotEpisode(
        backend=(inner_backend := _Backend()),
        task=RobotTask(
            task_id="t-allow",
            benchmark="fake",
            instruction="move",
            environment_version="test-v1",
        ),
        reset_context=EpisodeResetContext(
            episode_id="episode-allow",
            initial_state_index=0,
            simulator_seed=7,
        ),
    )
    handlers = build_robotics_tool_executors(
        vla_provider=_VLAProvider(),
        perception_provider=_PerceptionProvider(),
        episode=unreset,
    )
    environment = RobotEnvironment(
        episode=unreset,
        instruction="move",
        task_id="t-allow",
        benchmark="fake",
        tool_bridge=ExecutorToolBridge(RoboticsToolExecutor(handlers)),
        catalog=ToolCatalog(
            tuple(
                spec
                for spec in ROBOTICS_TOOL_SPECS
                if spec.tool_id not in {"control_arm", "control_body", "navigate_to"}
            )
        ),
        max_episode_steps=1,
        load_artifact=lambda _ref: b"camera-frame",
    )
    environment.init(
        EnvironmentContext(
            session_id="episode-allow",
            actor="solver",
            task_id="t-allow",
            user_prompt="move",
            task_payload={
                "benchmark": "fake",
                "environment_version": "test-v1",
                "simulator_seed": 7,
            },
        )
    )
    transition = environment.step(
        {
            "id": "call-1",
            "type": "function",
            "function": {
                "name": "vla_act",
                "arguments": json.dumps({"instruction": "move", "max_actions": 3}),
            },
        }
    )
    environment.close()

    assert len(inner_backend.calls) == 1
    assert transition.done is True
    assert transition.metadata["termination_reason"] == "max_episode_steps_exhausted"


class _SlowServoBackend(_ServoBackend):
    """A backend whose every native step outlives a short tool deadline."""

    step_delay_s: float = 0.03

    def execute(self, action: RobotAction) -> RobotTransition:
        time.sleep(self.step_delay_s)
        return super().execute(action)


def _slow_handlers() -> tuple[Mapping[str, ToolExecutor], _SlowServoBackend]:
    backend = _SlowServoBackend()
    handlers, _, _, _ = _handlers(vla=_VLAProvider(), backend=backend)
    return handlers, backend


def test_primitive_stops_at_the_tool_deadline_instead_of_spending_its_step_budget() -> None:
    """`tool_timeout_s` is a hard policy bound; a primitive may not outrun it."""

    handlers, backend = _slow_handlers()

    response = _invoke(
        handlers,
        "set_gripper",
        {"open": False, "steps": 40},
        call_id="gripper-timeout",
        timeout_s=0.05,
    )
    payload = json.loads(response.stdout)

    # One action is never abandoned mid-flight, so the deadline is observed at
    # the next boundary: a couple of steps, not the requested forty.
    assert response.exit_code == 0
    assert payload["reached"] is False
    assert 0 < payload["simulator_steps_executed"] < 40
    assert payload["stop_reason"] == "timeout"
    assert len(backend.calls) == payload["simulator_steps_executed"]


def test_servo_primitive_also_honours_the_tool_deadline() -> None:
    handlers, backend = _slow_handlers()

    response = _invoke(
        handlers,
        "move_to",
        {"x": 0.9, "y": 0.9, "z": 0.9, "max_steps": 60, "hold_gripper_closed": False},
        call_id="move-timeout",
        timeout_s=0.05,
    )
    payload = json.loads(response.stdout)

    assert response.exit_code == 0
    assert payload["reached"] is False
    assert 0 < payload["simulator_steps_executed"] < 60
    assert payload["stop_reason"] == "timeout"
    assert len(backend.calls) == payload["simulator_steps_executed"]


def _raw_public_observation() -> PublicRobotObservation:
    from alphaapollo.common.execution.robotics.schemas import (
        ArtifactRef,
        PublicRobotRGBView,
        RobotCameraRole,
    )

    return PublicRobotObservation(
        rgb_views=(
            PublicRobotRGBView(
                name="fixed_camera",
                role=RobotCameraRole.FIXED,
                artifact_ref=ArtifactRef(id="e" * 64, type="image/png", created_by="test"),
                orientation="raw",
            ),
        )
    )


def test_mcp_perception_refuses_a_service_that_never_learned_orientation() -> None:
    """Version skew must fail loudly, not return stored pixels labeled visible.

    The orientation transform lives in the remote service -- the one part of
    this path deployed independently of the client. A stale server ignores the
    orientation it is sent and answers in the stored frame; everything
    downstream would read those pixels as planner-visible with nothing failing.
    A server that applies the transform stamps `metadata.pixel_frame`; when a
    view declares a non-identity orientation, the stamp is mandatory.
    """

    client = _MCPClient(_MCPResult(structured_content={"items": [{"label": "cup", "score": 0.9}]}))
    provider = MCPPerceptionProvider(client=client, provider="remote-perception")

    with pytest.raises(MCPProviderError, match="pixel_frame"):
        provider.inspect(
            PerceptionRequest(
                operation="segment",
                observation=_raw_public_observation(),
                query="cup",
                timeout_s=5,
            )
        )


def test_mcp_perception_accepts_a_service_that_acknowledges_the_frame() -> None:
    client = _MCPClient(
        _MCPResult(
            structured_content={
                "items": [{"label": "cup", "score": 0.9}],
                "metadata": {"pixel_frame": "planner_visible"},
            }
        )
    )
    provider = MCPPerceptionProvider(client=client, provider="remote-perception")

    result = provider.inspect(
        PerceptionRequest(
            operation="segment",
            observation=_raw_public_observation(),
            query="cup",
            timeout_s=5,
        )
    )

    assert result.items[0]["label"] == "cup"


def test_mcp_perception_never_demands_the_stamp_for_identity_frames() -> None:
    """An older server is still correct when the two frames coincide.

    Identity orientations leave nothing to transform, so demanding the stamp
    there would break every deployed service retroactively for no safety gain.
    """

    client = _MCPClient(_MCPResult(structured_content={"items": [{"label": "cup", "score": 0.9}]}))
    provider = MCPPerceptionProvider(client=client, provider="remote-perception")

    result = provider.inspect(
        PerceptionRequest(
            operation="segment",
            observation=_public_observation(),
            query="cup",
            timeout_s=5,
        )
    )

    assert result.items[0]["label"] == "cup"


def test_vla_grip_handoff_rejects_unknown_layout_before_inference():
    handlers, provider, _, backend = _handlers()
    response = _invoke(
        handlers,
        "vla_act",
        {"instruction": "lift the cup", "stop_on_gripper_change": "open_to_closed"},
        call_id="unsupported-grip",
    )
    assert response.exit_code != 0
    assert "declared single gripper" in json.loads(response.stdout)["error"]
    assert json.loads(response.stdout)["simulator_steps_executed"] == 0
    assert not provider.requests and not backend.calls
