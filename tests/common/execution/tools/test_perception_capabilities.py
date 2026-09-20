"""Binding declarations constrain schemas and direct perception execution."""

from __future__ import annotations

from dataclasses import FrozenInstanceError, dataclass, field

import pytest

from alphaapollo.common.execution.robotics import RobotObservation
from alphaapollo.common.execution.tools import ExecutionContext, ToolCatalog, ToolError, ToolRequest
from alphaapollo.common.execution.tools.robotics import (
    DETECT_OBJECTS_SPEC,
    SEGMENT_SPEC,
    PerceptionCapabilities,
    PerceptionRequest,
    PerceptionResult,
    build_robotics_tool_executors,
    perception_tool_spec,
)
from tests.common.execution.tools.test_robotics_semantic import (
    _Backend,
    _episode,
    _failure_payload,
)


@dataclass
class _ObservedBackend(_Backend):
    observations: int = 0

    def observe(self):
        self.observations += 1
        return RobotObservation(
            state={},
            artifact_refs=(
                {"id": "frame-1", "location": "artifact://frame-1", "type": "image/png"},
            ),
            timestamp="2026-08-16T00:00:00Z",
            backend_metadata={"artifact_roles": {"wrist_camera": "frame-1"}},
        )


@dataclass
class _Provider:
    requests: list[PerceptionRequest] = field(default_factory=list)

    def inspect(self, request):
        self.requests.append(request)
        view = next(view for view in request.observation.rgb_views if view.name == request.camera)
        return PerceptionResult(
            items=(),
            provider="fixture",
            metadata={
                "camera": request.camera,
                "source_artifact_id": view.artifact_ref.id,
                "pixel_frame": "planner_visible",
            },
        )


def test_capability_declaration_copies_mutable_input_and_is_immutable():
    cameras = ["fixed_camera"]
    capabilities = PerceptionCapabilities(cameras=cameras)
    cameras.append("wrist_camera")
    exported = capabilities.to_dict()
    exported["cameras"].append("side_camera")
    assert capabilities.cameras == ("fixed_camera",)
    with pytest.raises(FrozenInstanceError):
        capabilities.point_prompts = False


@pytest.mark.parametrize("spec", [SEGMENT_SPEC, DETECT_OBJECTS_SPEC])
def test_schema_limits_do_not_mutate_shared_tool_specs(spec):
    assert perception_tool_spec(spec, PerceptionCapabilities()) is spec
    capabilities = PerceptionCapabilities(
        point_prompts=False, cameras=("wrist_camera",), default_camera="wrist_camera"
    )
    bound = perception_tool_spec(spec, capabilities)
    assert "point" not in bound.parameters["properties"]
    assert tuple(bound.parameters["properties"]["camera"]["enum"]) == ("wrist_camera",)
    assert "defaults to wrist_camera" in bound.parameters["properties"]["camera"]["description"]
    assert "enum" not in spec.parameters["properties"]["camera"]
    assert ("point" in spec.parameters["properties"]) is (spec.tool_id == "segment")
    invalid = ToolRequest(
        call_id="unsupported-view",
        tool_id=spec.tool_id,
        arguments={"query": "cup", "camera": "fixed_camera"},
    )
    assert isinstance(ToolCatalog((bound,)).resolve(invalid), ToolError)


@pytest.mark.parametrize("tool_id", ["segment", "detect_objects"])
@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({"query": "cup", "point": [0.2, 0.5]}, "does not support point prompts"),
        ({"query": "cup", "camera": "fixed_camera"}, "does not support camera"),
    ],
)
def test_direct_executor_refuses_unavailable_capabilities_before_observation_or_provider(
    tool_id, arguments, message
):
    backend = _ObservedBackend()
    episode = _episode(backend)
    backend.observations = 0
    provider = _Provider()
    try:
        handlers = build_robotics_tool_executors(
            episode=episode,
            tool_ids=(tool_id,),
            perception_provider=provider,
            perception_capabilities=PerceptionCapabilities(
                point_prompts=False, cameras=("wrist_camera",), default_camera="wrist_camera"
            ),
        )
        response = handlers[tool_id].execute(
            ToolRequest(call_id="direct", tool_id=tool_id, arguments=arguments),
            ExecutionContext(session_id="episode-1"),
        )
        assert message in _failure_payload(response)["error"]
        assert backend.observations == 0
        assert provider.requests == []
        assert backend.calls == []
    finally:
        episode.close()


@pytest.mark.parametrize("tool_id", ["segment", "detect_objects"])
def test_omitted_camera_uses_declared_nonfixed_default(tool_id):
    backend = _ObservedBackend()
    episode = _episode(backend)
    provider = _Provider()
    try:
        handlers = build_robotics_tool_executors(
            episode=episode,
            tool_ids=(tool_id,),
            perception_provider=provider,
            perception_capabilities=PerceptionCapabilities(
                cameras=("wrist_camera",), default_camera="wrist_camera"
            ),
        )
        arguments = {"query": "cup"}
        if tool_id == "segment":
            arguments["point"] = [0.2, 0.5]
        response = handlers[tool_id].execute(
            ToolRequest(call_id="default-view", tool_id=tool_id, arguments=arguments),
            ExecutionContext(session_id="episode-1"),
        )
        assert response.exit_code == 0
        assert len(provider.requests) == 1
        forwarded = provider.requests[0]
        assert forwarded.camera == forwarded.to_payload()["camera"] == "wrist_camera"
        assert forwarded.operation == tool_id
        assert forwarded.point == ((0.2, 0.5) if tool_id == "segment" else None)
        assert backend.calls == []
    finally:
        episode.close()
