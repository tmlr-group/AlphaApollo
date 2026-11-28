# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Tests for robotics planner projection: actions, public feedback, and images."""

from __future__ import annotations

import base64
import io
import json
from typing import Any

import pytest
from alphacore.artifacts.schemas import ArtifactRef
from PIL import Image

from alphaapollo.domains.robotics.environment._environment.observation_tools import (
    ObservationTools,
)
from alphaapollo.domains.robotics.environment.projection import (
    agent_tool_response_payload,
    project_model_action,
)
from alphaapollo.domains.robotics.runtime import (
    PlannerImageTransform,
    PublicRobotObservation,
    PublicRobotRGBView,
    RobotImageOrientation,
    RobotObservation,
    planner_image_transform,
    to_public_robot_observation,
    transform_stored_visible_pixel,
)
from alphaapollo.tool_execution import ToolError, ToolRequest, ToolResponse


def test_observation_payload_public_exports_preserve_the_projection(monkeypatch) -> None:
    from alphaapollo.domains.robotics import environment
    from alphaapollo.domains.robotics.environment import observation_to_payload, projection
    from alphaapollo.domains.robotics.environment._projection import observation
    from alphaapollo.domains.robotics.environment.projection import (
        observation_to_payload as projection_payload,
    )

    assert observation_to_payload is projection_payload is observation.observation_to_payload
    assert "observation_to_payload" in environment.__all__
    assert "observation_to_payload" in projection.__all__
    public_observation = PublicRobotObservation(
        rgb_views=(
            PublicRobotRGBView(
                name="fixed_camera",
                role="fixed_camera",
                artifact_ref=ArtifactRef(id="a" * 64, type="image/png"),
            ),
        )
    )
    assert observation_to_payload(public_observation) == {"visible_views": ["fixed_camera"]}
    with pytest.raises(TypeError, match="observation must be a PublicRobotObservation"):
        observation_to_payload(object())

    calls = []
    result = {"visible_views": ["replacement"]}

    def project(value):
        calls.append(value)
        return result

    monkeypatch.setattr(observation, "agent_observation_payload", project)
    assert observation_to_payload(public_observation) is result
    assert calls == [public_observation]


def _png_bytes(top_left: tuple[int, int, int] = (255, 0, 0)) -> bytes:
    """A real 2x2 PNG whose corners differ, so a rotation is detectable."""

    import io

    from PIL import Image

    image = Image.new("RGB", (2, 2), (0, 0, 255))
    image.putpixel((0, 0), top_left)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _vla_tool_call() -> dict[str, Any]:
    return {
        "tool_calls": [
            {
                "id": "c1",
                "type": "function",
                "function": {
                    "name": "vla_act",
                    "arguments": json.dumps({"instruction": "pick the red cube"}),
                },
            }
        ]
    }


def test_overlay_loads_from_real_content_addressed_store(tmp_path):
    import base64

    from alphaapollo.domains.robotics.environment.projection import load_observation_image_blocks
    from alphaapollo.domains.robotics.runtime import PublicRobotObservation, PublicRobotRGBView
    from alphaapollo.tool_execution.workspace import ArtifactStore

    store = ArtifactStore(tmp_path / "artifacts")
    source = store.ref(store.put(_png_bytes(), type_="image/png", created_by="camera"))
    overlay_bytes = _png_bytes((0, 255, 0))
    overlay = store.ref(store.put(overlay_bytes, type_="image/png", created_by="segment"))
    observation = PublicRobotObservation(
        rgb_views=(
            PublicRobotRGBView(name="fixed_camera", role="fixed_camera", artifact_ref=source),
        )
    )
    descriptor = {
        "camera": "fixed_camera",
        "source_artifact_id": source.id,
        "artifact_id": overlay.id,
    }
    blocks = load_observation_image_blocks(observation, store.get, overlay=descriptor)
    assert base64.b64decode(blocks[1]["image_url"]["url"].split(",")[1]) == overlay_bytes
    assert observation.rgb_views[0].artifact_ref == source
    (store.root / overlay.id[:2] / overlay.id).write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="content hash mismatch"):
        load_observation_image_blocks(observation, store.get, overlay=descriptor)


def test_overlay_replaces_only_selected_image_without_second_orientation_transform() -> None:
    import base64

    from alphaapollo.domains.robotics.environment.projection import load_observation_image_blocks
    from alphaapollo.domains.robotics.runtime import (
        PublicRobotObservation,
        PublicRobotRGBView,
        RobotCameraRole,
    )

    views = tuple(
        PublicRobotRGBView(
            name=name,
            role=role,
            artifact_ref=ArtifactRef(id=digest, type="image/png"),
            orientation="raw",
        )
        for name, role, digest in (
            ("fixed_camera", RobotCameraRole.FIXED, "a" * 64),
            ("wrist_camera", RobotCameraRole.WRIST, "b" * 64),
        )
    )
    observation = PublicRobotObservation(rgb_views=views)
    overlay_bytes = _png_bytes((0, 255, 0))
    loaded = []

    def load(ref):
        loaded.append(ref.id)
        return overlay_bytes if ref.id == "c" * 64 else _png_bytes()

    overlay = {"camera": "wrist_camera", "source_artifact_id": "b" * 64, "artifact_id": "c" * 64}
    blocks = load_observation_image_blocks(observation, load, overlay=overlay)
    assert len(blocks) == 4
    assert loaded == ["a" * 64, "c" * 64]
    assert "SEGMENTATION OVERLAY" in blocks[2]["text"]
    assert base64.b64decode(blocks[3]["image_url"]["url"].split(",")[1]) == overlay_bytes
    assert observation.rgb_views[1].artifact_ref.id == "b" * 64
    with pytest.raises(ValueError, match="does not match the current camera frame"):
        load_observation_image_blocks(
            observation,
            load,
            overlay={
                **overlay,
                "source_artifact_id": "d" * 64,
            },
        )


def test_project_model_action_does_not_treat_python_tags_as_robot_tools() -> None:
    assert project_model_action("<python_code>print('inspect')</python_code>") is None
    assert project_model_action({"content": "<python_code>print('inspect')</python_code>"}) is None


def test_structured_robot_call_ignores_python_tags_in_assistant_content() -> None:
    action = {
        "content": "<python_code>print('reasoning only')</python_code>",
        **_vla_tool_call(),
    }

    projected = project_model_action(action)

    assert isinstance(projected, ToolRequest)
    assert projected.tool_id == "vla_act"


def test_agent_observation_payload_is_a_fail_closed_allowlist() -> None:
    from alphaapollo.domains.robotics.environment.projection import agent_observation_payload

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
    payload = agent_observation_payload(public_observation)

    assert payload == {"visible_views": ["camera_view_1"]}
    encoded = json.dumps(payload, sort_keys=True)
    assert all(canary not in encoded for canary in canaries.values())
    internal = json.dumps(observation.to_dict(), sort_keys=True)
    assert all(canary in internal for canary in canaries.values())


def test_view_env_state_preserves_mobile_robot_frames_without_private_state() -> None:
    from alphaapollo.domains.robotics.environment.projection import agent_tool_response_payload

    mobile_state = {
        "base_position_m": [1.0, 2.0, 0.0],
        "base_quaternion_xyzw": [0.0, 0.0, 0.0, 1.0],
        "end_effector_position_in_base_m": [0.2, 0.3, 0.4],
        "end_effector_quaternion_in_base_xyzw": [0.0, 0.0, 0.0, 1.0],
    }
    response = ToolResponse(
        call_id="state",
        tool_id="view_env_state",
        stdout=json.dumps({"proprio": {**mobile_state, "object_positions": "PRIVATE"}}),
    )
    payload = agent_tool_response_payload(response)
    assert payload["result"]["proprio"] == mobile_state
    assert "PRIVATE" not in json.dumps(payload)


def test_agent_tool_result_exposes_only_the_vla_outcome_allowlist() -> None:
    from alphaapollo.domains.robotics.environment.projection import agent_tool_response_payload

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
    from alphaapollo.domains.robotics.environment.projection import agent_tool_response_payload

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


def test_agent_tool_counter_projection_uses_explicit_delta_and_cumulative_names() -> None:
    from alphaapollo.domains.robotics.environment.projection import agent_tool_response_payload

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


@pytest.mark.parametrize("tool_id", ["control_arm", "control_body"])
def test_direct_command_completion_survives_projection(tool_id):
    from alphaapollo.domains.robotics.environment.projection import agent_tool_response_payload

    result = {
        "simulator_steps_executed": 2,
        "episode_steps_used": 12,
        "command_completed": False,
        "stop_reason": "timeout",
    }
    response = ToolResponse(call_id="partial", tool_id=tool_id, stdout=json.dumps(result))
    assert agent_tool_response_payload(response)["result"] == result


def test_agent_tool_failures_keep_exception_details_private() -> None:
    from alphaapollo.domains.robotics.environment.projection import agent_tool_response_payload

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

    assert canary not in json.dumps({"failed": failed, "rejected": rejected}, sort_keys=True)
    assert failed["error"] == "robotics tool failed"
    assert "traceback" not in failed
    assert failed["isError"] is True
    assert unstructured["error"] == "robotics tool failed"
    assert raw_stream_canary not in json.dumps(unstructured, sort_keys=True)
    assert rejected["error"] == "unknown robotics tool: choose an available tool"
    assert rejected["isError"] is True


def test_agent_tool_payloads_preserve_the_retained_feedback_size_bound() -> None:
    from alphaapollo.domains.robotics.environment.projection import (
        MAX_PERCEPTION_RESULT_BYTES,
        agent_tool_response_payload,
    )
    from alphaapollo.tool_execution.environments.default.projection import (
        MAX_OBSERVATION_STREAM_BYTES,
    )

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
    assert len(encoded) <= MAX_PERCEPTION_RESULT_BYTES + 512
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
    assert "traceback" not in failure
    assert failure["error"] == "robotics tool failed"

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
    from alphaapollo.domains.robotics.environment.projection import agent_tool_response_payload
    from alphaapollo.tool_execution.environments.default.projection import (
        MAX_OBSERVATION_STREAM_BYTES,
    )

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
    from alphaapollo.domains.robotics.environment.projection import (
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

    def _blocks(self, stored_orientation):
        from alphacore.environments.robotics.schemas import (
            ArtifactRef,
            PublicRobotObservation,
            PublicRobotRGBView,
            RobotCameraRole,
        )

        from alphaapollo.domains.robotics.environment.projection import (
            load_observation_image_blocks,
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

    @pytest.mark.parametrize(
        ("stored", "expected"),
        [
            ("raw", [(0, 0, 255), (0, 0, 255), (255, 0, 0), (0, 0, 255)]),
            ("rotate_180", [(0, 0, 255), (255, 0, 0), (0, 0, 255), (0, 0, 255)]),
            ("upright", [(255, 0, 0), (0, 0, 255), (0, 0, 255), (0, 0, 255)]),
            (None, [(255, 0, 0), (0, 0, 255), (0, 0, 255), (0, 0, 255)]),
        ],
    )
    def test_every_declared_orientation_matches_the_complete_raster(self, stored, expected):
        # The asymmetric raster distinguishes vertical flips from rotations and mirroring.
        block = self._blocks(stored)[1]
        assert block["image_url"]["url"].startswith("data:image/png;base64,")
        image = self._decode(block)
        assert [
            image.getpixel((x, y)) for y in range(image.height) for x in range(image.width)
        ] == expected
        if stored in (None, "upright"):
            assert base64.b64decode(block["image_url"]["url"].split(",", 1)[1]) == _png_bytes()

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

        from alphacore.environments.robotics.schemas import (
            ArtifactRef,
            PublicRobotObservation,
            PublicRobotRGBView,
            RobotCameraRole,
        )

        from alphaapollo.domains.robotics.environment import projection

        stored = self._high_entropy_jpeg()
        corrected = projection.upright_png(stored, "raw")
        assert corrected is not None
        stored_chars = len(base64.b64encode(stored))
        corrected_chars = len(base64.b64encode(corrected))
        assert stored_chars < corrected_chars
        from alphaapollo.domains.robotics.environment._projection import images

        monkeypatch.setattr(
            images,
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

        from alphacore.environments.robotics.schemas import (
            ArtifactRef,
            PublicRobotObservation,
            PublicRobotRGBView,
            RobotCameraRole,
        )

        from alphaapollo.domains.robotics.environment import projection

        stored = self._high_entropy_jpeg()
        corrected = projection.upright_png(stored, "raw")
        assert corrected is not None
        encoded_chars = len(base64.b64encode(corrected))
        names = ("fixed_camera", "wrist_camera")
        total_chars = 2 * encoded_chars + sum(len(name.upper()) for name in names)
        from alphaapollo.domains.robotics.environment._projection import images

        monkeypatch.setattr(
            images,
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

        from alphacore.environments.robotics.schemas import (
            ArtifactRef,
            PublicRobotObservation,
            PublicRobotRGBView,
            RobotCameraRole,
        )

        from alphaapollo.domains.robotics.environment.projection import (
            load_observation_image_blocks,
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

    def test_an_unknown_orientation_is_refused(self) -> None:
        with pytest.raises(ValueError, match="orientation is unsupported"):
            self._blocks("sideways")


def _history_observation(orientation=None):
    return PublicRobotObservation(
        rgb_views=(
            PublicRobotRGBView(
                name="fixed_camera",
                role="fixed_camera",
                orientation=orientation,
                artifact_ref=ArtifactRef(id="a" * 64, type="image/png", created_by="test"),
            ),
        )
    )


def _history_call(history, name="review_history", **arguments):
    return history.execute(ToolRequest(call_id="test", tool_id=name, arguments=arguments))


@pytest.mark.parametrize(
    "orientation,bbox",
    [
        (None, [0, 0, 0.5, 0.5]),
        ("raw", [0, 0.5, 0.5, 1]),
        ("rotate_180", [0.5, 0, 1, 0.5]),
    ],
)
def test_crop_uses_planner_coordinates(orientation, bbox):
    source = _png_bytes()
    history = ObservationTools(lambda _: source)
    history.record(_history_observation(orientation), 0)
    result, blocks = _history_call(
        history, "inspect_image", observation_id=0, camera="fixed_camera", bbox=bbox
    )
    assert result.exit_code == 0
    data = base64.b64decode(blocks[-1]["image_url"]["url"].split(",")[1])
    with Image.open(io.BytesIO(data)) as image:
        assert image.size == (512, 512)
        assert image.getpixel((250, 250)) == (255, 0, 0)
    assert source == _png_bytes()


def test_history_is_bounded_and_readonly_calls_do_not_evict():
    history = ObservationTools(lambda _: _png_bytes())
    for step in range(40):
        assert history.record(_history_observation(), step) == step
    for _ in range(50):
        assert history.record(_history_observation(), 39) == 39
        result, _ = _history_call(history)
    assert json.loads(result.stdout)["available_ids"] == list(range(8, 40))
    result, _ = _history_call(history, "inspect_image", observation_id=0, camera="fixed_camera")
    assert result.exit_code == 1
    assert "available" in result.stdout
    history.close()
    assert json.loads(_history_call(history)[0].stdout)["available_ids"] == []


@pytest.mark.parametrize(
    "arguments",
    [
        {"observation_ids": []},
        {"observation_ids": [0, 0], "camera": "fixed_camera"},
        {"observation_ids": [True], "camera": "fixed_camera"},
        {"observation_ids": [0]},
        {"camera": "fixed_camera"},
        {"observation_ids": [0], "camera": "missing"},
    ],
)
def test_invalid_history_requests_are_recoverable(arguments):
    history = ObservationTools(lambda _: _png_bytes())
    history.record(_history_observation(), 0)
    result, blocks = _history_call(history, **arguments)
    assert result.exit_code == 1
    assert not blocks


@pytest.mark.parametrize(
    "bbox", [[0, 0, 0, 1], [1, 0, 0, 1], [-1, 0, 1, 1], [0, 0, 2, 1], [False, 0, 1, 1], [0, 1]]
)
def test_invalid_crop_is_recoverable(bbox):
    history = ObservationTools(lambda _: _png_bytes())
    history.record(_history_observation(), 0)
    result, blocks = _history_call(
        history, "inspect_image", observation_id=0, camera="fixed_camera", bbox=bbox
    )
    assert result.exit_code == 1
    assert not blocks


def test_history_resolves_the_old_artifact_and_labels_steps():
    loaded = []

    def load(ref):
        loaded.append(ref.id)
        return _png_bytes()

    history = ObservationTools(load)
    history.record(_history_observation(), 0)
    history.record(PublicRobotObservation(), 100, ToolRequest(call_id="act", tool_id="vla_act"))
    response, blocks = _history_call(history, observation_ids=[0], camera="fixed_camera")
    assert response.exit_code == 0
    assert loaded == ["a" * 64]
    assert "step 0" in blocks[0]["text"]
    assert json.loads(response.stdout)["frames"][0]["episode_steps_used"] == 0


def test_missing_artifact_and_aggregate_image_limit(monkeypatch):
    history = ObservationTools(lambda _: b"")
    history.record(_history_observation(), 0)
    assert _history_call(history, observation_ids=[0], camera="fixed_camera")[0].exit_code == 1
    monkeypatch.setattr(
        "alphaapollo.domains.robotics.environment._environment.observation_tools.MAX_MODEL_PROJECTED_CONTENT_CHARS",
        10,
    )
    history = ObservationTools(lambda _: _png_bytes())
    history.record(_history_observation(), 0)
    response, blocks = _history_call(history, observation_ids=[0], camera="fixed_camera")
    assert response.exit_code == 1
    assert not blocks


def test_full_candidate_is_public_and_provider_provenance_is_not():
    output = {
        "review_protocol": "gpt6_vla_review_v1",
        "phase": "proposed",
        "proposal_id": "current-observation-proposal",
        "episode_steps_used": 0,
        "simulator_steps_executed": 0,
        "candidate_actions": [
            {
                "kind": "continuous",
                "values": [0.123456] * 6 + [1],
                "provenance": {"bddl_file": "PRIVATE-CANARY"},
            }
            for _ in range(50)
        ],
        "preview": {
            "kind": "controller_targets",
            "frame": "world",
            "limitations": "Reference targets only, without contact prediction.",
            "steps": [
                {
                    "position": [0.123456 * i, 0.3, 0.4],
                    "quaternion_xyzw": [0, 0, 0, 1],
                    "gripper_closed": True,
                    "hidden_objects": "PRIVATE-CANARY",
                }
                for i in range(50)
            ],
            "backend_metadata": "PRIVATE-CANARY",
        },
        "previous_result": {
            "mode": "student",
            "actions_executed": 2,
            "assessment": {
                "execution_status": "progressing",
                "task_progress": {
                    "verified_completed": [],
                    "currently_attempting": "reach",
                    "remaining": ["grasp"],
                    "private_state": "PRIVATE-CANARY",
                },
                "backend_metadata": "PRIVATE-CANARY",
            },
            "inference_metadata": "PRIVATE-CANARY",
            "previous_result": {"private": "PRIVATE-CANARY"},
        },
        "inference_metadata": [{"hidden_state": "PRIVATE-CANARY"}],
    }
    response = ToolResponse(call_id="proposal", tool_id="vla_act", stdout=json.dumps(output))
    payload = agent_tool_response_payload(response)
    result = payload["result"]
    assert isinstance(result, dict)
    assert len(json.dumps(result)) > 1024
    assert len(result["candidate_actions"]) == len(result["preview"]["steps"]) == 50
    assert result["simulator_steps_executed"] == 0
    assert result["previous_result"]["assessment"]["task_progress"]["remaining"] == ["grasp"]
    assert "PRIVATE-CANARY" not in json.dumps(payload)


@pytest.mark.parametrize(
    ("orientation", "expected"),
    [
        (None, PlannerImageTransform.IDENTITY),
        (RobotImageOrientation.UPRIGHT, PlannerImageTransform.IDENTITY),
        ("upright", PlannerImageTransform.IDENTITY),
        (RobotImageOrientation.RAW, PlannerImageTransform.FLIP_TOP_BOTTOM),
        ("rotate_180", PlannerImageTransform.FLIP_LEFT_RIGHT),
    ],
)
def test_planner_image_transform_is_the_canonical_orientation_decision(
    orientation: RobotImageOrientation | str | None,
    expected: PlannerImageTransform,
) -> None:
    assert planner_image_transform(orientation) is expected


@pytest.mark.parametrize(
    ("orientation", "expected"),
    [
        (None, (6, 1)),
        (RobotImageOrientation.UPRIGHT, (6, 1)),
        (RobotImageOrientation.RAW, (6, 6)),
        (RobotImageOrientation.ROTATE_180, (1, 1)),
    ],
)
def test_pixel_transform_matches_the_planner_visible_raster(
    orientation: RobotImageOrientation | None,
    expected: tuple[int, int],
) -> None:
    assert (
        transform_stored_visible_pixel(
            pixel_x=6,
            pixel_y=1,
            image_width=8,
            image_height=8,
            orientation=orientation,
        )
        == expected
    )


@pytest.mark.parametrize("orientation", list(RobotImageOrientation) + [None])
def test_pixel_transform_is_its_own_inverse(
    orientation: RobotImageOrientation | None,
) -> None:
    visible_x, visible_y = transform_stored_visible_pixel(
        pixel_x=2,
        pixel_y=7,
        image_width=11,
        image_height=13,
        orientation=orientation,
    )

    assert transform_stored_visible_pixel(
        pixel_x=visible_x,
        pixel_y=visible_y,
        image_width=11,
        image_height=13,
        orientation=orientation,
    ) == (2, 7)


@pytest.mark.parametrize(
    ("field", "value", "error", "message"),
    [
        ("pixel_x", True, TypeError, "pixel_x must be an int"),
        ("pixel_x", 1.0, TypeError, "pixel_x must be an int"),
        ("pixel_y", False, TypeError, "pixel_y must be an int"),
        ("pixel_y", "1", TypeError, "pixel_y must be an int"),
        ("image_width", True, TypeError, None),
        ("image_height", 3.0, TypeError, None),
        ("image_width", 0, ValueError, None),
        ("image_height", -1, ValueError, None),
        ("pixel_x", -1, ValueError, "pixel must lie inside the image"),
        ("pixel_x", 4, ValueError, "pixel must lie inside the image"),
        ("pixel_y", -1, ValueError, "pixel must lie inside the image"),
        ("pixel_y", 3, ValueError, "pixel must lie inside the image"),
    ],
)
def test_pixel_transform_rejects_invalid_coordinates(field, value, error, message):
    arguments = dict(pixel_x=1, pixel_y=1, image_width=4, image_height=3, orientation="raw")
    arguments[field] = value
    with pytest.raises(error, match=message):
        transform_stored_visible_pixel(**arguments)


def test_planner_image_transform_rejects_unknown_orientation() -> None:
    with pytest.raises(ValueError, match="image orientation is unsupported"):
        planner_image_transform("sideways")


def test_three_camera_calibrations_remain_structured_and_private_fields_are_removed():
    # Three full-precision camera matrices exceed the generic 1 KiB allowance.
    cameras = {
        name: {
            "width": 256,
            "height": 256,
            "intrinsics": [[0.1234567890123456] * 3 for _ in range(3)],
            "extrinsics": [[0.1234567890123456] * 4 for _ in range(4)],
            "hidden_object_positions": "PRIVATE_CANARY",
        }
        for name in ("fixed_camera", "wrist_camera", "camera_view_1")
    }
    payload = agent_tool_response_payload(
        ToolResponse(
            call_id="calibration",
            tool_id="view_camera_meta",
            stdout=json.dumps({"cameras": cameras}),
        )
    )
    assert isinstance(payload["result"], dict)
    assert 1024 < len(json.dumps(payload["result"]).encode("utf-8")) < 8 * 1024
    assert payload["result"]["cameras"] == [
        {
            "view": name,
            **{key: value for key, value in camera.items() if key != "hidden_object_positions"},
        }
        for name, camera in cameras.items()
    ]
    assert "PRIVATE_CANARY" not in json.dumps(payload)


def test_single_back_projected_point_fits_ordinary_result_budget():
    from alphaapollo.domains.robotics.runtime import RobotGroundedPoint

    # Constructed numeric stress case, not a simulator capture: even large
    # dimensions/counters and full-width float representations fit comfortably.
    result = RobotGroundedPoint(
        camera="camera_view_1000",
        pixel_x=2**31 - 2,
        pixel_y=2**31 - 2,
        image_width=2**31 - 1,
        image_height=2**31 - 1,
        depth_m=1.7976931348623157e308,
        world_xyz=(-1.7976931348623157e308, 1.2345678901234567e-200, 1.2345678901234567),
        steps_used=2**63 - 1,
        observation_timestamp="PRIVATE_TIMESTAMP",
    ).to_dict()
    payload = agent_tool_response_payload(
        ToolResponse(call_id="point", tool_id="back_project", stdout=json.dumps(result))
    )
    result.pop("observation_timestamp")
    assert len(json.dumps(result).encode("utf-8")) < 1024
    assert payload["result"] == result


@pytest.mark.parametrize(
    ("tool_id", "output", "exit_code", "field"),
    [
        ("back_project", {"camera": "x" * 1500}, 0, "result"),
        ("view_env_state", {"proprio": {"end_effector_frame": "x" * 1500}}, 0, "result"),
        ("view_camera_meta", {"error": "x" * 1500}, 1, "error"),
        (
            "view_camera_meta",
            {"cameras": {"fixed_camera": {"intrinsics": "x" * 9000}}},
            0,
            "result",
        ),
    ],
)
def test_geometry_allowance_does_not_unbound_other_results_or_failures(
    tool_id, output, exit_code, field
):
    payload = agent_tool_response_payload(
        ToolResponse(
            call_id="oversized", tool_id=tool_id, stdout=json.dumps(output), exit_code=exit_code
        )
    )
    assert isinstance(payload[field], str)
    if exit_code:
        assert payload[field] == "robotics tool failed"
    else:
        assert "truncated" in payload[field]
    assert len(payload[field].encode("utf-8")) < 1500


@pytest.mark.parametrize("private_message", ["PRIVATE-RUNTIME-A", "PRIVATE-RUNTIME-B"])
def test_runtime_failure_projection_excludes_all_private_error_fields(private_message):
    from alphaapollo.domains.robotics.environment.projection import agent_tool_response_payload

    response = ToolResponse(
        call_id="same-call",
        tool_id="vla_act",
        exit_code=1,
        stdout=json.dumps(
            {
                "error": private_message,
                "traceback": private_message,
                "state_capture_error": private_message,
                "got": {"private": private_message},
                "actions_executed": 2,
                "simulator_steps_executed": 6,
            }
        ),
    )
    projected = agent_tool_response_payload(response)
    assert private_message not in json.dumps(projected)
    assert projected["error"] == "robotics tool failed"
    assert projected["actions_executed"] == 2
    assert projected["simulator_steps_executed"] == 6
    assert private_message in response.stdout


def test_long_vla_receipt_keeps_step_accounting_and_marks_omitted_arms():
    from alphaapollo.tool_execution.environments.default.projection import (
        MAX_OBSERVATION_STREAM_BYTES,
    )

    rows = [
        {
            "arm": f"arm{i}",
            "frame": "world",
            "eef_delta_m": [0.012345678901234] * 3,
            "gripper_opening_normalized": [0.987654321012345, 0.654321098765432],
        }
        for i in range(8)
    ]
    accounting = {
        "stop_reason": "step_limit",
        "simulator_steps_executed": 3,
        "episode_steps_before": 7,
        "episode_steps_used": 10,
        "requested_max_actions": 5,
        "effective_max_actions": 3,
    }
    output = {**accounting, "measured_motion": rows, "inference_metadata": [{"private": True}]}
    response = ToolResponse(tool_id="vla_act", call_id="many-arms", stdout=json.dumps(output))
    result = agent_tool_response_payload(response)["result"]
    kept = len(result["measured_motion"])
    assert 0 < kept < len(rows)
    assert result == {
        **accounting,
        "measured_motion": rows[:kept],
        "measured_motion_truncated": len(rows) - kept,
    }
    assert len(json.dumps(result, sort_keys=True).encode()) <= MAX_OBSERVATION_STREAM_BYTES
