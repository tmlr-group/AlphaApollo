"""Binding declarations constrain schemas and direct perception execution."""

from __future__ import annotations

import json
from dataclasses import FrozenInstanceError, dataclass, field

import pytest

from alphaapollo.common.execution.robotics import RobotAction, RobotObservation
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
                "input_transform": "identity",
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
            perception_provider_identity={
                "type": "fixture",
                "config": {"fixture_sha256": "abc123"},
                "identity_verified": True,
            },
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
        source = json.loads(response.stdout)["source"]
        assert source["observation"] == {
            "episode_steps_used": 0,
            "timestamp": "2026-08-16T00:00:00Z",
        }
        assert source["camera"]["name"] == "wrist_camera"
        assert source["camera"]["artifact_id"] == "frame-1"
        assert source["camera"]["provider_pixel_frame"] == "planner_visible"
        assert source["camera"]["declared_stored_to_planner_transform"] == "identity"
        assert source["camera"]["provider_input_transform"] == "identity"
        assert source["provider"]["name"] == "fixture"
        assert source["provider"]["config_identity"] == {
            "type": "fixture",
            "config": {"fixture_sha256": "abc123"},
            "identity_verified": True,
        }
        assert source["provider"]["identity_verified"] is False
        assert source["provider"]["declared_capabilities"] == (
            PerceptionCapabilities(
                cameras=("wrist_camera",), default_camera="wrist_camera"
            ).to_dict()
        )
        assert backend.calls == []
    finally:
        episode.close()


def test_source_step_exposes_that_a_result_became_stale_after_motion():
    backend = _ObservedBackend()
    episode = _episode(backend)
    provider = _Provider()
    try:
        response = build_robotics_tool_executors(
            episode=episode,
            tool_ids=("detect_objects",),
            perception_provider=provider,
        )["detect_objects"].execute(
            ToolRequest(
                call_id="before-motion",
                tool_id="detect_objects",
                arguments={"query": "cup", "camera": "wrist_camera"},
            ),
            ExecutionContext(session_id="episode-1"),
        )
        source_step = json.loads(response.stdout)["source"]["observation"]["episode_steps_used"]

        episode.execute(RobotAction(kind="continuous", arguments={"values": [0.0]}))

        assert source_step == 0
        assert episode.status().episode_steps_used == 1
        assert source_step != episode.status().episode_steps_used
    finally:
        episode.close()


@pytest.mark.parametrize(
    ("capabilities", "message"),
    [
        (PerceptionCapabilities(metric_depth=False), "does not authorize metric depth"),
        (
            PerceptionCapabilities(camera_calibration=False),
            "does not authorize camera calibration",
        ),
    ],
)
def test_2d_result_survives_when_metric_grounding_is_not_authorized(capabilities, message):
    backend = _Backend()
    episode = _episode(backend)

    class Provider:
        def inspect(self, request):
            return PerceptionResult(
                items=({"label": "cup", "centroid_pixel": [1, 2]},),
                provider="fixture",
            )

    try:
        response = build_robotics_tool_executors(
            episode=episode,
            tool_ids=("segment",),
            perception_provider=Provider(),
            perception_capabilities=capabilities,
        )["segment"].execute(
            ToolRequest(call_id="2d-only", tool_id="segment", arguments={"query": "cup"}),
            ExecutionContext(session_id="episode-1"),
        )
        assert response.exit_code == 0
        payload = json.loads(response.stdout)
        assert payload["items"][0]["label"] == "cup"
        assert payload["items"][0]["grounding_valid"] is False
        assert message in payload["items"][0]["grounding_error"]
        assert backend.calls == []
    finally:
        episode.close()
