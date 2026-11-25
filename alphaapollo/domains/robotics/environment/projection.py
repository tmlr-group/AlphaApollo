# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Agent-visible robotics projection and multimodal view assembly.

Backend observations and robotics tool responses are rich internal records. This
module owns the narrower, fail-closed projection sent to a planner: resolved RGB
content, public view labels, normalized tool outcomes, termination signals,
and budget counters. Backend state and provenance remain available to the
execution and trajectory layers without becoming model-visible by default.
Initial and continuation messages are assembled here from already-loaded image
blocks; episode state and artifact-loading failure timing remain with the caller.
"""

from __future__ import annotations

import base64
import json
import math
import re
from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from typing import Any

from alphacore.artifacts.schemas import ArtifactRef
from alphacore.media import (
    MAX_MODEL_CONTENT_BLOCKS,
    MAX_MODEL_INLINE_IMAGE_DATA_CHARS,
    MAX_MODEL_PROJECTED_CONTENT_CHARS,
)

from alphaapollo.domains.robotics.runtime import (
    PlannerImageTransform,
    PublicRobotObservation,
    RobotImageOrientation,
    planner_image_transform,
)
from alphaapollo.domains.robotics.tools._shared import GripperCommandPreconditionResponse
from alphaapollo.tool_execution import ToolError, ToolRequest, ToolResponse
from alphaapollo.tool_execution.environments.default.projection import (
    MAX_OBSERVATION_STREAM_BYTES,
    FeedbackMode,
    bound_observation_stream,
    normalize,
    tool_response_payload,
)

__all__ = [
    "agent_observation_payload",
    "agent_tool_response_payload",
    "continuation_from_response",
    "format_observation",
    "initial_model_content",
    "is_review_proposal",
    "load_observation_image_blocks",
    "observation_payload",
    "observation_to_payload",
    "perception_overlay",
    "project_model_action",
    "project_model_response",
    "robot_continuation_messages",
    "tool_call_payload",
]


# Model actions and messages.


def project_model_action(action: Any) -> ToolRequest | ToolError | None:
    """Return one structured robotics call without interpreting prose as code."""

    if isinstance(action, str):
        return None
    return normalize(_without_text_tool_syntax(action))


def initial_model_content(
    *,
    instruction: str,
    observation_text: str,
    image_blocks: tuple[Mapping[str, Any], ...],
) -> str | list[dict[str, Any]]:
    """Combine the public instruction, observation text and already-loaded images."""

    if not image_blocks:
        return f"{instruction}\n\n{observation_text}"
    return [
        {"type": "text", "text": instruction},
        {"type": "text", "text": observation_text},
        *[dict(block) for block in image_blocks],
    ]


def project_model_response(response: object) -> Any:
    """Project a generation into the message shape ``normalize`` accepts."""

    tool_calls = getattr(response, "tool_calls", ())
    if tool_calls:
        projected: dict[str, Any] = {
            "content": getattr(response, "content", "") or "",
            "tool_calls": [tool_call_payload(call) for call in tool_calls],
        }
        reasoning = getattr(response, "reasoning_content", None)
        if isinstance(reasoning, str):
            projected["reasoning_content"] = reasoning
        return projected
    return getattr(response, "content", "") or ""


def continuation_from_response(
    response: object,
    *,
    observation_text: str,
    image_blocks: Sequence[Mapping[str, Any]] = (),
    call_id: str | None = None,
) -> tuple[Mapping[str, Any], ...]:
    """Pair a planner response with feedback using its single matching tool call."""

    assistant: dict[str, Any] = {
        "role": "assistant",
        "content": getattr(response, "content", "") or "",
    }
    reasoning = getattr(response, "reasoning_content", None)
    if isinstance(reasoning, str):
        assistant["reasoning_content"] = reasoning
    raw_calls = getattr(response, "tool_calls", ())
    tool_calls = [tool_call_payload(call) for call in raw_calls] if raw_calls else []
    matching_calls = [call for call in tool_calls if call.get("id") == call_id]
    call_id = call_id if len(matching_calls) == 1 else None
    if call_id is not None:
        assistant["tool_calls"] = matching_calls
    return robot_continuation_messages(
        assistant_message=assistant,
        observation_text=observation_text,
        image_blocks=image_blocks,
        call_id=call_id,
    )


def robot_continuation_messages(
    *,
    assistant_message: Mapping[str, Any],
    observation_text: str,
    image_blocks: Sequence[Mapping[str, Any]] = (),
    call_id: str | None = None,
) -> tuple[Mapping[str, Any], ...]:
    """Return the assistant turn, tool result, and preloaded scene images."""

    if not isinstance(observation_text, str):
        raise TypeError("observation_text must be a string")
    tool_message: dict[str, Any] = (
        {"role": "tool", "tool_call_id": call_id, "content": observation_text}
        if call_id
        else {"role": "user", "content": observation_text}
    )
    messages: list[Mapping[str, Any]] = [dict(assistant_message), tool_message]
    if image_blocks:
        messages.append({"role": "user", "content": [dict(block) for block in image_blocks]})
    return tuple(messages)


def _without_text_tool_syntax(action: Any) -> Any:
    """Keep structured calls while preventing coding-only tags from becoming tools."""

    raw: Any = action
    if not isinstance(raw, Mapping):
        model_dump = getattr(action, "model_dump", None)
        if not callable(model_dump):
            return action
        try:
            raw = model_dump()
        except (TypeError, ValueError):
            return action
    if not isinstance(raw, Mapping):
        return action

    payload = dict(raw)
    choices = payload.get("choices")
    if (
        isinstance(choices, Sequence)
        and not isinstance(choices, (str, bytes, bytearray))
        and len(choices) == 1
        and isinstance(choices[0], Mapping)
    ):
        choice = dict(choices[0])
        message = choice.get("message")
        if isinstance(message, Mapping):
            choice["message"] = {**dict(message), "content": ""}
            payload["choices"] = [choice]
        return payload
    message = payload.get("message")
    if isinstance(message, Mapping):
        payload["message"] = {**dict(message), "content": ""}
    else:
        payload["content"] = ""
    return payload


def tool_call_payload(call: object) -> dict[str, Any]:
    """Project one generation tool call into the shape ``normalize`` accepts."""

    return {
        "id": getattr(call, "id", ""),
        "type": "function",
        "function": {
            "name": getattr(call, "name", ""),
            "arguments": getattr(call, "arguments", ""),
        },
    }


# Planner feedback. Raw observations and tool output cross an explicit allowlist.


def agent_observation_payload(observation: PublicRobotObservation) -> dict[str, Any]:
    """Return the complete allowlist for an implicitly model-visible observation.

    Image bytes are attached as separate content blocks. The JSON record names
    those blocks without exposing artifact identifiers or any generic Backend
    state, timestamp, or metadata.
    """

    if not isinstance(observation, PublicRobotObservation):
        raise TypeError("observation must be a PublicRobotObservation")
    return {"visible_views": [view.name for view in observation.rgb_views]}


def observation_to_payload(observation: PublicRobotObservation) -> dict[str, Any]:
    """Compatibility name for the Agent-visible observation projection."""

    return agent_observation_payload(observation)


def direct_pose_proprioception(observation: PublicRobotObservation) -> dict[str, Any]:
    """Expose only the robot measurements needed to choose an absolute EEF target."""

    if observation.arms:
        return {
            "arms": {
                name: {
                    "joint_positions_rad": list(arm.joint_positions_rad),
                    "end_effector_position_m": list(arm.end_effector_position_m),
                    "end_effector_quaternion_xyzw": list(arm.end_effector_quaternion_xyzw),
                    "end_effector_frame": arm.end_effector_frame,
                    "gripper_opening": arm.gripper_opening,
                }
                for name, arm in observation.arms.items()
            }
        }
    proprio = observation.proprioception
    if (
        proprio is None
        or proprio.end_effector_position_m is None
        or proprio.end_effector_quaternion_xyzw is None
    ):
        raise ValueError("control_arm requires measured EEF position and orientation in feedback")
    result = {
        "end_effector_position_m": list(proprio.end_effector_position_m),
        "end_effector_quaternion_xyzw": list(proprio.end_effector_quaternion_xyzw),
        "end_effector_frame": proprio.end_effector_frame,
        "gripper_joint_positions_m": (
            None
            if proprio.gripper_joint_positions_m is None
            else list(proprio.gripper_joint_positions_m)
        ),
    }
    for name in (
        "base_position_m",
        "base_quaternion_xyzw",
        "torso_joint_positions_m",
        "torso_joint_limits_m",
    ):
        value = getattr(proprio, name)
        if value is not None:
            result[name] = list(value)
    if proprio.gripper_closed is not None:
        result["gripper_closed"] = proprio.gripper_closed
    return result


def agent_tool_response_payload(
    result: ToolResponse | ToolError,
    *,
    request: ToolRequest | None = None,
    feedback_mode: FeedbackMode = "differentiated",
    externalize_public_result: Callable[[str, dict[str, Any]], dict[str, Any] | None] | None = None,
) -> dict[str, Any]:
    """Project a raw robotics result into the planner's explicit allowlist.

    Successful results expose only tool-specific public fields. Failures expose
    fixed messages and validated execution counters. Raw exception messages,
    tracebacks and provider responses remain in private execution records.
    """

    raw = tool_response_payload(result, request=request, feedback_mode=feedback_mode)
    payload = {
        key: deepcopy(raw[key])
        for key in ("ok", "call_id", "tool_id", "status", "exit_code", "attempted")
        if key in raw
    }
    if isinstance(result, ToolResponse) and result.tool_id in _WORKSPACE_TOOL_IDS:
        # Workspace files are public by construction and answer in plain text,
        # including the workspace's own fixed refusal messages.
        if result.exit_code == 0:
            payload["result"] = {"text": result.stdout}
        else:
            payload["error"] = result.stderr or "workspace operation failed"
            payload["isError"] = True
        return _bound_agent_payload(payload)
    if isinstance(result, ToolResponse):
        from alphaapollo.domains.robotics.tools.default_toolset import ToolsetResponse

        if isinstance(result, ToolsetResponse):
            payload["result"] = deepcopy(result.public_receipt)
            if result.exit_code:
                payload["isError"] = True
            return _bound_agent_payload(payload)
        if result.tool_id == "locate":
            from alphaapollo.domains.robotics.tools.locate_tool import LocateResponse

            if isinstance(result, LocateResponse):
                payload["result"] = deepcopy(result.public_receipt)
                if result.exit_code:
                    payload["isError"] = True
                return _bound_agent_payload(payload)
        if result.tool_id == "act":
            from alphaapollo.domains.robotics.tools.act import ActResponse

            if isinstance(result, ActResponse):
                payload["result"] = deepcopy(result.public_receipt)
                if result.exit_code:
                    payload["isError"] = True
                return _bound_agent_payload(payload)
        # Parse the output once. Missing structured output stays distinct from
        # an empty object: a successful perception call must not invent results.
        try:
            decoded = json.loads(result.stdout)
        except (ValueError, TypeError):
            # Includes CPython's integer string conversion limit.
            decoded = None
        output: Mapping[str, Any] | None = decoded if isinstance(decoded, Mapping) else None
        if result.exit_code == 0:
            public_result = _project_tool_result(
                result.tool_id, output, bound_rows=externalize_public_result is None
            )
            if externalize_public_result is not None:
                replacement = externalize_public_result(result.tool_id, public_result)
                public_result = (
                    replacement
                    if replacement is not None
                    else _project_tool_result(result.tool_id, output)
                )
            if public_result:
                payload["result"] = public_result
        else:
            payload.update(_project_tool_failure(result.tool_id, output))
            if isinstance(result, GripperCommandPreconditionResponse):
                payload.update(
                    error="Explicit gripper commands are required before this action.",
                    code="gripper_command_required",
                    required_parameters=list(result.required_parameters),
                )
            if result.tool_id == "execute_grasp" and output and "stages" in output:
                payload["result"] = _project_tool_result(result.tool_id, output)
            payload["isError"] = True
        return _bound_agent_payload(payload)

    if result.code == "invalid_arguments" and request is not None:
        payload["error"] = f"bad arguments for {request.tool_id}: check the tool schema"
        payload["got"] = deepcopy(request.arguments)
    elif result.code == "unknown_tool":
        payload["error"] = "unknown robotics tool: choose an available tool"
    elif (
        result.stage == "policy"
        and result.tool_id in _WORKSPACE_TOOL_IDS
        and result.code in _WORKSPACE_REFUSAL_CODES
    ):
        # Workspace refusals are fixed, task-independent text the agent can act
        # on (for example a missing current SHA-256 when replacing a note).
        # Listed by code so a new policy message is never forwarded unreviewed.
        payload["error"] = result.message
    else:
        payload["error"] = "robotics tool request rejected"
    payload["isError"] = True
    return _bound_agent_payload(payload)


def attach_action_feedback(payload: dict[str, Any], feedback: Mapping[str, Any]) -> None:
    """Attach only the Environment-owned feedback fields, never arbitrary tool stdout."""
    tool = payload.get("tool")
    if not isinstance(tool, dict):
        return
    execution = feedback.get("execution", {})
    outcome = feedback.get("outcome", {})
    attempt = feedback.get("attempt", {})
    public_outcome = _copy_fields(outcome, {"grasp", "matched", "reason", "basis"})
    expected = outcome.get("expected")
    public_outcome["expected"] = (
        _copy_fields(
            expected,
            {
                "description",
                "arm",
                "frame",
                "position_m",
                "position_tolerance_m",
                "jaw_opening_m",
                "jaw_tolerance_m",
                "grasp",
            },
        )
        if isinstance(expected, Mapping)
        else None
    )
    public_outcome["checks"] = [
        _copy_fields(
            item, {"criterion", "matched", "position_error_m", "measured_jaw_opening_m", "observed"}
        )
        for item in outcome.get("checks", [])
        if isinstance(item, Mapping)
    ][:3]
    public_attempt = _copy_fields(
        attempt,
        {
            "sequence",
            "fingerprint",
            "previous_same_attempt",
            "retained_same_attempts",
            "retained_definite_failures",
            "measured_pose_progress",
            "history_evicted_groups",
        },
    )
    public_attempt["recent_same_attempts"] = [
        _copy_fields(
            item, {"sequence", "execution", "matched", "known_incomplete_outcome", "steps_used"}
        )
        for item in attempt.get("recent_same_attempts", [])
        if isinstance(item, Mapping)
    ][-4:]
    warning = attempt.get("warning")
    public_attempt["warning"] = (
        _copy_fields(warning, {"code", "previous_attempt", "definite_failures", "message"})
        if isinstance(warning, Mapping)
        else None
    )
    tool["feedback"] = {
        "schema_version": 1,
        "execution": _copy_fields(
            execution,
            {
                "status",
                "stop_reason",
                "acknowledged",
                "action_executed",
                "steps_used",
                "episode_steps_used",
                "remaining_steps",
            },
        ),
        "outcome": public_outcome,
        "attempt": public_attempt,
    }


def observation_payload(
    result: ToolResponse | ToolError | None,
    *,
    request: ToolRequest | None = None,
    observation: PublicRobotObservation | None = None,
    environment_terminated: bool,
    environment_success: bool | None,
    next_action_required: bool,
    feedback_mode: FeedbackMode = "differentiated",
    externalize_public_result: Callable[[str, dict[str, Any]], dict[str, Any] | None] | None = None,
) -> dict[str, Any]:
    """Build the JSON-safe observation recorded after one planner action.

    ``result`` is None for initial observations, planner text and advisory calls.
    With a request but no result, the tool is recorded as advisory (``finish``).
    The environment fields describe the episode; ``tool`` describes only the
    current operation. ``environment_success`` is retained as an input for
    compatibility, but task verdicts are evaluator evidence and never appear
    in model-visible feedback, including after native termination.
    """

    payload: dict[str, Any] = {
        "environment_terminated": bool(environment_terminated),
        "environment_success": None,
        "next_action_required": bool(next_action_required),
    }
    if result is not None:
        payload["tool"] = agent_tool_response_payload(
            result,
            request=request,
            feedback_mode=feedback_mode,
            externalize_public_result=externalize_public_result,
        )
    elif request is not None:
        payload["tool"] = {
            "ok": True,
            "call_id": request.call_id,
            "tool_id": request.tool_id,
            "advisory": True,
        }
    if observation is not None:
        payload["observation"] = agent_observation_payload(observation)
    return payload


def format_observation(payload: Mapping[str, Any]) -> str:
    """Encode one observation payload for the next planner turn."""

    if not isinstance(payload, Mapping):
        raise TypeError("observation payload must be a mapping")
    return json.dumps(dict(payload), sort_keys=True)


# Public fields are defined beside the tool-specific projections that use them.
_VLA_TOOL_ID = "vla_act"
_PERCEPTION_TOOL_IDS = frozenset({"segment", "detect_objects"})
# Ten fully grounded SAM3 instances from the captured RoboCasa probe require
# about 6 KiB. Keep their per-instance contract intact within a bounded 8 KiB
# result. Camera calibration and proposal review have separate budgets below;
# errors and ordinary tool results retain the shared 1 KiB stream limit.
MAX_PERCEPTION_RESULT_BYTES = 8 * 1024
# Episode-workspace pages are at most 8 KiB of UTF-8 text, or 50 KB with Pi's own
# file tools (pi_file_tools.py); the bound is measured on that text.
MAX_WORKSPACE_RESULT_BYTES = 64 * 1024
_WORKSPACE_TOOL_IDS = frozenset({"read", "ls", "grep", "find", "write", "edit", "bash"})
# Workspace executor preflight codes whose messages are fixed strings.
_WORKSPACE_REFUSAL_CODES = frozenset(
    {
        "content_limit",
        "duplicate_call",
        "invalid_arguments",
        "invalid_content",
        "invalid_pattern",
        "path_forbidden",
        "path_unavailable",
        "protocol_limit",
        "snapshot_mismatch",
        "tool_call_limit",
        "workspace_busy",
        "workspace_quota",
    }
)
# Three full-precision camera calibrations need about 2 KiB. Keep their matrices
# structured within 8 KiB; a single back-projected point fits the shared 1 KiB.
MAX_CAMERA_META_RESULT_BYTES = 8 * 1024
MAX_REVIEW_RESULT_BYTES = 64 * 1024
_PRIMITIVE_TOOL_IDS = frozenset({"set_gripper", "retreat", "move_to", "rotate_wrist"})

_PUBLIC_PROPRIO_FIELDS = frozenset(
    {
        "joint_positions_rad",
        "gripper_joint_positions_m",
        "gripper_closed",
        "end_effector_position_m",
        "end_effector_quaternion_xyzw",
        "end_effector_frame",
        "base_position_m",
        "base_quaternion_xyzw",
        "torso_joint_positions_m",
        "torso_joint_limits_m",
        "end_effector_position_in_base_m",
        "end_effector_quaternion_in_base_xyzw",
    }
)
_PERCEPTION_ITEM_FIELDS = frozenset(
    {
        "instance_id",
        "label",
        "score",
        "box",
        "bbox",
        "camera",
        "centroid",
        "centroid_pixel",
        "mask_area_fraction",
        "world_xyz",
        "depth_m",
        "grounding_valid",
        "grounding_episode_steps_used",
        "grounding_observation_timestamp",
        "grounding_method",
        "grounding_sample_count",
        "grounding_valid_count",
        "grounding_error",
    }
)
_CAMERA_FIELDS = frozenset({"width", "height", "intrinsics", "extrinsics"})
_PRIMITIVE_RESULT_FIELDS = frozenset(
    {
        "profile",
        "arm",
        "gripper_opening_normalized",
        "jaw_opening_m",
        "stop_reason",
        "episode_steps_used",
        "error_unit",
        "position_error_m",
        "orientation_error_rad",
        "position_hold_satisfied",
        "max_position_drift_m",
        "primitive",
        "reached",
        "error",
        "simulator_steps_executed",
        "gripper",
        "target",
        "final_eef_pos",
        "initial_eef_pos",
        "eef_delta_m",
        "final_yaw_rad",
        "no_motion",
    }
)
_BACK_PROJECT_FIELDS = frozenset(
    {
        "offset_target_world_xyz",
        "camera",
        "pixel",
        "image_size",
        "depth_m",
        "world_xyz",
        "frame",
        "episode_steps_used",
    }
)


def _project_tool_result(
    tool_id: str, output: Mapping[str, Any] | None, *, bound_rows: bool = True
) -> dict[str, Any]:
    """Select each tool's public fields; absent output exposes no result."""

    if output is None:
        return {}

    if tool_id == "read_robotics_skill":
        return _copy_fields(output, {"name", "document", "version", "simulator_steps_executed"})
    if tool_id in {_VLA_TOOL_ID, "control_arm", "control_body"}:
        if output.get("review_protocol") == "gpt6_vla_review_v1":
            return _project_review_result(output)
        if tool_id in {"control_arm", "control_body"}:
            return _copy_fields(
                output,
                {
                    "simulator_steps_executed",
                    "episode_steps_used",
                    "stop_reason",
                    "command_completed",
                    "repeated_hold",
                },
            )
        result = _copy_fields(
            output,
            {
                "actions_executed",
                "simulator_steps_executed",
                "episode_steps_used",
                "stop_reason",
                "requested_max_actions",
                "effective_max_actions",
                "episode_steps_before",
                "holding_arm",
                "min_vla_actions",
            },
        )
        if isinstance(output.get("chunk_motion"), Mapping):
            result["chunk_motion"] = _project_chunk_motion(output["chunk_motion"])
        if isinstance(output.get("measured_motion"), list):
            result["measured_motion"] = [
                _copy_fields(
                    arm,
                    {
                        "arm",
                        "frame",
                        "eef_delta_m",
                        "gripper_joint_positions_m",
                        "gripper_opening_normalized",
                        "jaw_opening_m",
                    },
                )
                for arm in output["measured_motion"]
                if isinstance(arm, Mapping)
            ]
            return (
                _bound_result_rows(result, "measured_motion", MAX_OBSERVATION_STREAM_BYTES)
                if bound_rows
                else result
            )
        return result
    if tool_id == "grasp_plan":
        result = _copy_fields(
            output,
            {
                "arm",
                "frame",
                "pose_point",
                "measured_span_m",
                "stop_reason",
                "edge_check",
                "target_to_edge_midpoint_m",
            },
        )
        result["candidates"] = [
            _copy_fields(
                item,
                {
                    "candidate_id",
                    "pregrasp_position_m",
                    "grasp_position_m",
                    "quaternion_xyzw",
                    "jaw_width_m",
                },
            )
            for item in output.get("candidates", [])
            if isinstance(item, Mapping)
        ]
        return result
    if tool_id == "execute_grasp":
        result = _copy_fields(
            output,
            {
                "attempts",
                "execution_status",
                "edge_check",
                "target_to_edge_midpoint_m",
                "measured_span_m",
                "arm",
                "stop_reason",
                "simulator_steps_executed",
                "episode_steps_used",
                "progress_uncertain",
            },
        )
        result["stages"] = [
            _copy_fields(
                item,
                {
                    "attempt",
                    "stage",
                    "stop_reason",
                    "reached",
                    "simulator_steps_executed",
                    "position_error_m",
                    "jaw_opening_m",
                    "source_surface_displacement_m",
                    "grasp_evidence",
                    "requested_gripper_closed",
                    "requested_lift_m",
                    "measured_lift_m",
                    "verification_lift_satisfied",
                },
            )
            for item in output.get("stages", [])
            if isinstance(item, Mapping)
        ]
        outcome = output.get("grasp_outcome")
        if isinstance(outcome, Mapping):
            result["grasp_outcome"] = _copy_fields(
                outcome, {"state", "evidence", "held_evidence_available", "closure_obstructed"}
            )
        for raw, stage in zip(
            (item for item in output.get("stages", []) if isinstance(item, Mapping)),
            result["stages"],
            strict=True,
        ):
            for key in ("measured_before", "measured_after"):
                measured = raw.get(key)
                if isinstance(measured, Mapping):
                    stage[key] = _copy_fields(
                        measured,
                        {
                            "episode_steps_used",
                            "observation_timestamp",
                            "jaw_opening_m",
                            "tool_point_position_m",
                        },
                    )
        return result
    if tool_id == "read_feedback":
        return _copy_fields(
            output,
            {
                "artifact_id",
                "offset",
                "next_offset",
                "total_characters",
                "text",
                "untrusted_tool_data",
            },
        )
    if tool_id in {"inspect_image", "review_history"}:
        return _copy_fields(output, {"available_ids", "frames", "camera", "bbox"})
    if tool_id in _PERCEPTION_TOOL_IDS:
        items = output.get("items")
        public_items = (
            [
                _copy_fields(item, _PERCEPTION_ITEM_FIELDS)
                for item in items
                if isinstance(item, Mapping)
            ]
            if isinstance(items, list)
            else []
        )
        result = {
            "operation": tool_id,
            "query": deepcopy(output.get("query")),
            "items": public_items,
            "count": len(public_items),
        }
        if "overlay" in output:
            result["overlay"] = _copy_fields(output["overlay"], {"camera"})
            result["instances_omitted"] = output.get("instances_omitted", 0)
        return (
            _bound_result_rows(result, "items", MAX_PERCEPTION_RESULT_BYTES)
            if bound_rows
            else result
        )
    if tool_id == "navigate_to":
        return _copy_fields(
            output,
            {
                "reached",
                "stop_reason",
                "position_error_m",
                "final_base_xy_m",
                "simulator_steps_executed",
                "episode_steps_used",
            },
        )
    if tool_id in _PRIMITIVE_TOOL_IDS:
        return _copy_fields(output, _PRIMITIVE_RESULT_FIELDS)
    if tool_id == "view_env_state":
        proprio = output.get("proprio")
        return {
            "proprio": (
                _copy_fields(proprio, _PUBLIC_PROPRIO_FIELDS)
                if isinstance(proprio, Mapping)
                else {}
            ),
            **_copy_fields(output, {"episode_steps_used"}),
        }
    if tool_id == "view_camera_meta":
        cameras = output.get("cameras")
        return {"cameras": _agent_camera_views(cameras) if isinstance(cameras, Mapping) else []}
    if tool_id == "pick_place":
        return _copy_fields(
            output,
            {
                "primitive",
                "arm",
                "outcome",
                "stages",
                "gripper_opening",
                "handover_point_xy",
                "other_arm",
                "measured_targets",
                "reach_check",
                "repeated_failure",
                "thin_object",
                "turn_limited",
                "landed",
                "note",
                "place_shift",
                "retry",
                "arm_switch",
                "relay",
                "camera",
                "table_z_m",
                "image_size",
                "regions",
                "moves",
                "not_attempted",
                "simulator_steps_executed",
                "episode_steps_used",
                "stop_reason",
            },
        )
    if tool_id == "locate_objects":
        return _copy_fields(
            output, {"camera", "episode_steps_used", "table_z_m", "image_size", "regions"}
        )
    if tool_id == "back_project":
        result = _copy_fields(output, _BACK_PROJECT_FIELDS)
        if isinstance(output.get("surface_pair"), Mapping):
            result["surface_pair"] = _copy_fields(
                output["surface_pair"],
                {
                    "second_pixel",
                    "second_world_xyz",
                    "midpoint_world_xyz",
                    "span_m",
                    "unit_direction_world",
                },
            )
        if "target_ref" in output:
            result["target_ref"] = _copy_fields(result, {"camera", "pixel", "episode_steps_used"})
        return result
    return {}


_GRASP_SELECTION_HINTS = {
    "missing_target": "No grasp target. Supply either a fresh target or a current candidate_id.",
    "ambiguous_target": "Both target and candidate_id were supplied. Remove one and retry.",
    "unknown_candidate": (
        "Unknown candidate_id. Choose an ID from the latest grasp plan or measure a fresh target."
    ),
    "stale_candidate": (
        "The grasp plan is no longer current. Measure a fresh target and submit it directly "
        "or plan again before choosing a candidate_id."
    ),
}


def _project_chunk_motion(summary: Mapping[str, Any]) -> dict[str, Any]:
    """Expose only the public counters and per-arm measurement arrays."""
    result = {}
    if type(summary.get("chunks")) is int:
        result["chunks"] = summary["chunks"]
    actions = summary.get("chunk_actions")
    if isinstance(actions, list) and all(type(n) is int for n in actions):
        result["chunk_actions"] = actions
    arms = summary.get("arms")
    if isinstance(arms, list):
        rows = []
        for arm in arms:
            if not isinstance(arm, Mapping) or "arm" not in arm:
                continue
            name = arm["arm"]
            if name is not None and not isinstance(name, str):
                continue
            row = {"arm": name}
            for field, types in (
                ("eef_displacement_m", (int, float, type(None))),
                ("gripper_closed", (bool, type(None))),
                ("gripper_changes", (int,)),
            ):
                values = arm.get(field)
                if isinstance(values, list) and all(type(value) in types for value in values):
                    row[field] = values
            rows.append(row)
        result["arms"] = rows
    return result


def _project_tool_failure(tool_id: str, output: Mapping[str, Any] | None) -> dict[str, Any]:
    """Retain execution evidence without exposing untrusted exception details."""

    raw = output if output is not None else {}
    failure: dict[str, Any] = {"error": "robotics tool failed"}
    progress_uncertain = raw.get("progress_uncertain") is True
    if progress_uncertain:
        # An in-flight Backend action may have moved before its response was
        # lost. Exact execution counters and uncertainty are mutually exclusive.
        failure["progress_uncertain"] = True
    else:
        selection = raw.get("selection_error")
        if (
            tool_id == "execute_grasp"
            and isinstance(selection, str)
            and selection in _GRASP_SELECTION_HINTS
        ):
            failure["error"] = _GRASP_SELECTION_HINTS[selection]
        elif tool_id == "execute_grasp" and raw.get("stop_reason") == "status_read_failed":
            failure["error"] = "Could not read episode status after the confirmed grasp stage."
        # Stdout is tool-controlled data, so only non-boolean, non-negative
        # integers may cross the projection boundary as exact counters.
        for key in _EXECUTION_COUNTER_KEYS:
            value = raw.get(key)
            if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
                failure[key] = value
    return failure


_PUBLIC_CAMERA_NAME = re.compile(
    r"^(?:fixed_camera|(?:left_|right_)?wrist_camera|camera_view_\d+)$"
)
_EXECUTION_COUNTER_KEYS = ("actions_executed", "simulator_steps_executed")
_BOUNDED_PAYLOAD_KEYS = (
    "result",
    "error",
    "got",
    "traceback",
    "state_capture_error",
    # Validated integer counters are tiny, but an adversarial arbitrary-
    # precision int would still serialize large; the shared budget backstops
    # everything the failure envelope retains.
    *_EXECUTION_COUNTER_KEYS,
)


def _bound_result_rows(result: dict[str, Any], field: str, limit: int) -> dict[str, Any]:
    """Keep the largest fitting prefix, preserving fixed fields and the omitted row count."""

    def size(value: Mapping[str, Any]) -> int:
        return len(json.dumps(value, sort_keys=True).encode("utf-8"))

    rows = result[field]
    if size(result) <= limit:
        return result
    omitted = f"{field}_truncated"
    low, high = 0, len(rows)
    while low < high:
        keep = (low + high + 1) // 2
        probe = {**result, field: rows[:keep], omitted: len(rows) - keep}
        if size(probe) <= limit:
            low = keep
        else:
            high = keep - 1
    result[field] = rows[:low]
    result[omitted] = len(rows) - low
    return result


def _project_review_result(output: Mapping[str, Any]) -> dict[str, Any]:
    """Expose candidate control and review evidence, never provider provenance."""
    result = _copy_fields(
        output,
        {
            "review_protocol",
            "phase",
            "proposal_id",
            "episode_steps_used",
            "simulator_steps_executed",
            "mode",
            "reason",
            "actions_requested",
            "actions_executed",
            "source",
            "discarded_proposal_steps",
        },
    )
    if "candidate_actions" in output:
        result["candidate_actions"] = [
            _copy_fields(action, {"kind", "values"})
            for action in output["candidate_actions"]
            if isinstance(action, Mapping)
        ]
    preview = output.get("preview")
    if isinstance(preview, Mapping):
        result["preview"] = _copy_fields(preview, {"kind", "frame", "limitations"})
        result["preview"]["steps"] = [
            _copy_fields(
                step,
                {
                    "position",
                    "quaternion_xyzw",
                    "gripper_closed",
                    "arm_command",
                    "base_command",
                    "torso_command",
                    "base_mode",
                },
            )
            for step in preview.get("steps", ())
            if isinstance(step, Mapping)
        ]
    assessment = output.get("assessment")
    if isinstance(assessment, Mapping):
        result["assessment"] = _copy_fields(
            assessment,
            {
                "current_subgoal",
                "execution_status",
                "execution_evidence",
                "expected_next_intent",
                "predicted_next_intent",
                "intent_status",
                "intent_evidence",
            },
        )
        progress = assessment.get("task_progress")
        if isinstance(progress, Mapping):
            result["assessment"]["task_progress"] = _copy_fields(
                progress, {"verified_completed", "currently_attempting", "remaining"}
            )
    previous = output.get("previous_result")
    if isinstance(previous, Mapping):
        # Only one previous decision is needed; never carry recursively nested history.
        result["previous_result"] = _project_review_result(
            {key: value for key, value in previous.items() if key != "previous_result"}
        )
    elif "previous_result" in output:
        result["previous_result"] = None
    if len(json.dumps(result, sort_keys=True).encode("utf-8")) > MAX_REVIEW_RESULT_BYTES:
        raise ValueError("GPT-6 review result exceeds the complete proposal feedback budget")
    return result


def _bound_agent_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Limit retained feedback fields in place and return the same payload dict.

    The agent projection reparses the tool's raw stdout, so without this bound
    a large provider result or traceback could grow the retained planner
    context without limit. Successful perception, camera calibration and proposal
    review results have bounded allowances; other fields keep the shared 1 KiB.
    Oversized descriptive fields are replaced by their serialized form truncated
    with the standard visible marker; execution
    counters are dropped instead so their integer-only contract stays intact.
    ``truncate_tail`` keeps the end, where an error or traceback carries its
    conclusion.
    """

    for key in _BOUNDED_PAYLOAD_KEYS:
        if key not in payload:
            continue
        value = payload[key]
        text = value if isinstance(value, str) else json.dumps(value, sort_keys=True)
        limit = MAX_OBSERVATION_STREAM_BYTES
        if (
            key == "result"
            and isinstance(value, Mapping)
            and value.get("review_protocol") == "gpt6_vla_review_v1"
            and payload.get("exit_code") == 0
        ):
            limit = MAX_REVIEW_RESULT_BYTES
        if (
            key == "result"
            and payload.get("tool_id") in {*_PERCEPTION_TOOL_IDS, "locate_objects", "pick_place"}
            and payload.get("exit_code") == 0
        ):
            limit = MAX_PERCEPTION_RESULT_BYTES
        elif (
            key == "result"
            and payload.get("tool_id") == "view_camera_meta"
            and payload.get("exit_code") == 0
        ):
            limit = MAX_CAMERA_META_RESULT_BYTES
        elif (
            key == "result"
            and payload.get("tool_id") in _WORKSPACE_TOOL_IDS
            and payload.get("exit_code") == 0
        ):
            limit = MAX_WORKSPACE_RESULT_BYTES
            if isinstance(value, Mapping) and isinstance(value.get("text"), str):
                # The worker bounds a page in UTF-8 bytes. Measuring its
                # ASCII-escaped JSON instead would cut a non-ASCII page and
                # lose its next-offset marker.
                text = value["text"]
        elif key == "error" and payload.get("tool_id") == "bash":
            # A failing command's output is what the agent asked for: Pi's own
            # 50 KB bound applies to it, not the 1 KiB of an error message.
            limit = MAX_WORKSPACE_RESULT_BYTES
        elif key == "result" and payload.get("tool_id") == "act":
            # At most sixteen resolved waypoints plus their measured receipts.
            limit = 16 * 1024
        elif key == "result" and payload.get("tool_id") in {"grasp_plan", "execute_grasp"}:
            # Two proposals or up to ten stage receipts need to stay structured.
            limit = 8192 if payload.get("tool_id") == "execute_grasp" else 4096
        elif key == "result" and payload.get("tool_id") == "read_feedback":
            limit = 8 * 1024
        if len(text.encode("utf-8")) <= limit:
            continue
        if key in _EXECUTION_COUNTER_KEYS:
            # Counter fields keep an integer-only contract. Dropping an
            # implausibly large integer is safer than replacing it with a
            # truncated string that looks like an exact execution count.
            del payload[key]
        else:
            payload[key] = bound_observation_stream(key, text)
    return payload


def _agent_camera_views(cameras: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Project camera calibration, keeping only public camera names.

    ``InspectionTools`` keys its result by the current observation's public
    camera map, so public names pass through unchanged and stay valid inputs
    while that Backend camera set is unchanged. Any other name is a
    Backend-owned key from a producer that skipped the translation; it is
    re-aliased defensively so it never reaches the planner.
    """

    views: list[dict[str, Any]] = []
    taken = {name for name in cameras if _PUBLIC_CAMERA_NAME.match(str(name))}
    generic_index = 0
    for name, value in cameras.items():
        if not isinstance(value, Mapping):
            continue
        if _PUBLIC_CAMERA_NAME.match(str(name)):
            role = str(name)
        else:
            generic_index += 1
            while f"camera_view_{generic_index}" in taken:
                generic_index += 1
            role = f"camera_view_{generic_index}"
            taken.add(role)
        views.append({"view": role, **_copy_fields(value, _CAMERA_FIELDS)})
    return views


def _copy_fields(value: Mapping[str, Any], fields: set[str] | frozenset[str]) -> dict[str, Any]:
    return {key: deepcopy(value[key]) for key in fields if key in value}


# Feedback image selection, loading, and orientation correction.


def is_review_proposal(outcome: ToolResponse | ToolError | None) -> bool:
    """Keep the already-supplied observation for a proposal that has not acted."""

    if (
        not isinstance(outcome, ToolResponse)
        or outcome.tool_id != "vla_act"
        or outcome.exit_code != 0
    ):
        return False
    output = json.loads(outcome.stdout)
    return (
        output.get("review_protocol") == "gpt6_vla_review_v1"
        and output.get("phase") == "proposed"
        and output.get("simulator_steps_executed") == 0
    )


def perception_overlay(outcome: ToolResponse | ToolError | None) -> Mapping[str, Any] | None:
    """Select only an overlay declared among the successful tool's PNG artifacts."""

    if (
        not isinstance(outcome, ToolResponse)
        or outcome.tool_id not in _PERCEPTION_TOOL_IDS
        or outcome.exit_code != 0
    ):
        return None
    output = json.loads(outcome.stdout)
    overlay = output.get("overlay")
    if overlay is not None and not any(
        ref.id == overlay.get("artifact_id") and ref.type == "image/png"
        for ref in outcome.artifacts
    ):
        raise ValueError("perception overlay is not a declared image artifact")
    return overlay


def load_observation_image_blocks(
    observation: PublicRobotObservation,
    load_artifact: Callable[[Any], bytes],
    *,
    bbox: list[float] | None = None,
    overlay: Mapping[str, Any] | None = None,
    image_frame: str = "upright",
) -> tuple[Mapping[str, Any], ...]:
    """Resolve image artifacts while the environment can isolate failures.

    Artifact loading is intentionally separate from continuation assembly. A
    missing mid-episode frame must fail the owning environment step instead of
    escaping later from the Runtime's batch-wide transcript projection.
    Final encoded blocks are checked against the shared model-content budget,
    including the aggregate across every camera view.
    """

    if not isinstance(observation, PublicRobotObservation):
        raise TypeError("observation must be a PublicRobotObservation")
    if not callable(load_artifact):
        raise TypeError("load_artifact must be callable")
    if image_frame not in {"upright", "libero_policy"}:
        raise ValueError("image_frame must be 'upright' or 'libero_policy'")
    if image_frame == "libero_policy" and (bbox is not None or overlay is not None):
        raise ValueError("libero_policy feedback does not support pixel crops or overlays")
    if overlay is not None and not any(
        v.name == overlay.get("camera") and v.artifact_ref.id == overlay.get("source_artifact_id")
        for v in observation.rgb_views
    ):
        raise ValueError("perception overlay does not match the current camera frame")
    block_count = 2 * len(observation.rgb_views)
    if block_count > MAX_MODEL_CONTENT_BLOCKS:
        raise ValueError(
            f"model-visible image content requires {block_count} blocks, over the "
            f"{MAX_MODEL_CONTENT_BLOCKS} block limit"
        )
    blocks: list[dict[str, Any]] = []
    projected_chars = 0
    for view in observation.rgb_views:
        ref = view.artifact_ref
        role = view.name
        orientation = view.orientation
        if overlay is not None and role == overlay["camera"]:
            ref = ArtifactRef(
                id=overlay["artifact_id"], hash=overlay["artifact_id"], type="image/png"
            )
            orientation = None  # SAM3 already drew on the planner-visible raster.
            role += " (SEGMENTATION OVERLAY; NUMBERS ARE INSTANCE_ID)"
        media_type = ref.type or ""
        data = load_artifact(ref)
        if not isinstance(data, bytes):
            raise TypeError(f"image artifact {ref.id!r} loader must return bytes")
        if not data:
            raise ValueError(f"image artifact {ref.id!r} is empty")
        corrected = (
            _libero_policy_png(data, orientation)
            if image_frame == "libero_policy"
            else _upright_png(data, orientation)
        )
        if corrected is not None:
            # The corrected copy is a PNG regardless of what was stored, so the
            # data URL has to say so rather than repeat the artifact's type.
            data, media_type = corrected, "image/png"
        if bbox is not None:
            data, media_type = _crop_png(data, bbox), "image/png"
        role_label = role.upper()
        encoded = base64.b64encode(data).decode("ascii")
        if len(encoded) > MAX_MODEL_INLINE_IMAGE_DATA_CHARS:
            raise ValueError(
                f"model-visible frame {role!r} is {len(encoded)} base64 characters after "
                "orientation correction, over the inline size limit"
            )
        projected_chars += len(role_label) + len(encoded)
        if projected_chars > MAX_MODEL_PROJECTED_CONTENT_CHARS:
            raise ValueError(
                "model-visible image blocks exceed the aggregate size limit after encoding"
            )
        blocks.append({"type": "text", "text": role_label})
        blocks.append(
            {
                "type": "image_url",
                "image_url": {"url": f"data:{media_type};base64,{encoded}"},
            }
        )
    return tuple(blocks)


def region_overview_blocks(
    observation: PublicRobotObservation,
    load_artifact: Callable[[Any], bytes],
    outcome: ToolResponse | ToolError | None,
    identify: Callable[[str], Mapping[int, str] | None] | None = None,
) -> tuple[Mapping[str, Any], ...] | None:
    """Show a successful ``locate_objects`` result on the view it measured.

    The planner matches measured regions to what it sees. Drawing each region's
    bbox and id on an enlarged copy of the same frame replaces three unchanged
    camera views with the one image that carries the ids. Returns ``None`` when
    the outcome is not a successful region measurement, so the caller keeps the
    ordinary feedback views.
    """

    if (
        not isinstance(outcome, ToolResponse)
        or outcome.tool_id not in {"locate_objects", "pick_place"}
        or outcome.exit_code != 0
    ):
        return None
    output = json.loads(outcome.stdout)
    regions = output.get("regions")
    view = next((v for v in observation.rgb_views if v.name == output.get("camera")), None)
    if view is None or not isinstance(regions, list) or not regions:
        return None
    import io

    from PIL import Image, ImageDraw

    data = load_artifact(view.artifact_ref)
    data = _upright_png(data, view.orientation) or data
    scale = 2
    with Image.open(io.BytesIO(data)) as image:
        _reject_oversized_frame(data, size=image.size)
        source = image.convert("RGB")
    canvas = source.resize((source.width * scale, source.height * scale), Image.Resampling.BICUBIC)
    draw = ImageDraw.Draw(canvas)
    for region in regions:
        left, top, right, bottom = (scale * int(v) for v in region["bbox"])
        draw.rectangle((left - 2, top - 2, right + 2, bottom + 2), outline=(255, 0, 255), width=2)
        label = str(region["id"])
        anchor = (left - 2, max(0, top - 14))
        box = draw.textbbox(anchor, label)
        draw.rectangle((box[0] - 2, box[1] - 1, box[2] + 2, box[3] + 1), fill=(255, 0, 255))
        draw.text(anchor, label, fill=(255, 255, 255))
    # Pi delivers tool images in a separate message, away from their text captions,
    # so each image also says what it is.
    canvas = _with_header(
        canvas, "FULL VIEW: REGION POSITIONS AND IDS (do not read small symbols here)"
    )
    buffer = io.BytesIO()
    canvas.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    if len(encoded) > MAX_MODEL_INLINE_IMAGE_DATA_CHARS:
        return None
    blocks: list[Mapping[str, Any]] = [
        {
            "type": "text",
            "text": (
                f"{view.name.upper()} WITH NUMBERED REGIONS (enlarged {scale}x; each box is a "
                "region's bbox and the number is its id)"
            ),
        },
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{encoded}"}},
    ]
    closeups = _region_closeups(source, regions)
    if closeups is not None:
        # The tiles come first: shown after the full view they were overruled by the
        # first impression of a turned object (measured with the planner model).
        blocks[0:0] = (
            {
                "type": "text",
                "text": (
                    "CLOSE-UPS OF SMALL REGIONS (number = region id). An elongated one is "
                    "turned so that its long axis is vertical, by the smaller of the two "
                    "possible turns, and its label gives that turn in degrees "
                    "(counter-clockwise seen from above, the sign convention of a place "
                    "turn). Such a tile shows the object as it would look after that turn, "
                    "not as it lies: a symbol that reads upright in a tile labelled turned "
                    "+40 lies turned 40 degrees clockwise from upright and needs a turn of "
                    "+40 to stand upright. These tiles are the evidence for what each small "
                    "thing is: read every symbol or shape here, one tile at a time. Where "
                    "a tile and your impression from a full view disagree, the tile is "
                    "right, because a turned object is easy to misread in a full view."
                ),
            },
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{closeups}"}},
        )
        labels = identify(closeups) if identify is not None else None
        known = {region["id"] for region in regions}
        listed = "; ".join(
            f"{region_id}: {label}"
            for region_id, label in sorted((labels or {}).items())
            if region_id in known
        )
        if listed:
            blocks.insert(
                2,
                {
                    "type": "text",
                    "text": (
                        "REGION IDENTITIES, read from the close-ups by a separate fresh call "
                        f"to the planner model (id: what it is): {listed}. Use these for what "
                        "each region is; check a doubtful one in its close-up."
                    ),
                },
            )
    return tuple(blocks)


def _with_header(image: Any, text: str) -> Any:
    """Return the image with a caption band on top, drawn at twice the default font size."""

    from PIL import Image, ImageDraw

    probe = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    box = probe.textbbox((0, 0), text)
    label = Image.new("RGB", (box[2] + 6, box[3] + 6), (0, 0, 0))
    ImageDraw.Draw(label).text((3, 3), text, fill=(255, 255, 255))
    label = label.resize((label.width * 2, label.height * 2), Image.Resampling.NEAREST)
    width = max(image.width, label.width)
    framed = Image.new("RGB", (width, image.height + label.height), (0, 0, 0))
    framed.paste(label, (0, 0))
    framed.paste(image, (0, label.height))
    return framed


_CLOSEUP_TILE_PX = 168
_CLOSEUP_MAX_BBOX_PX = 90
_CLOSEUP_MAX_TILES = 12
_CLOSEUP_MIN_HEIGHT_M = 0.008  # flat mats and pads carry nothing to read


def _region_closeups(source: Any, regions: Sequence[Mapping[str, Any]]) -> str | None:
    """Tile enlarged, long-axis-vertical crops of the small elongated regions."""

    import io

    from PIL import Image, ImageDraw

    tiles = []
    for region in regions:
        yaw = region.get("long_axis_yaw_deg")
        left, top, right, bottom = (int(v) for v in region["bbox"])
        extent = max(right - left, bottom - top)
        height = float((region.get("size_m") or (0.0, 0.0, 1.0))[2])
        if (
            region.get("touches_image_edge")
            or extent > _CLOSEUP_MAX_BBOX_PX
            or height < _CLOSEUP_MIN_HEIGHT_M
        ):
            continue
        # World x is image right and world y is image up for the fixed view, so the
        # world yaw of the long axis is also its angle in the image.
        turn = 0.0 if yaw is None else (90.0 - float(yaw) + 90.0) % 180.0 - 90.0
        # Crop wide enough that the turned object still fits, then keep the centre.
        half = max(8, int(1.1 * extent))
        cx, cy = (left + right) // 2, (top + bottom) // 2
        full = int(_CLOSEUP_TILE_PX / 0.7)
        crop = source.crop((cx - half, cy - half, cx + half, cy + half))
        crop = crop.resize((full, full), Image.Resampling.BICUBIC)
        crop = crop.rotate(turn, resample=Image.Resampling.BICUBIC)
        inset = (full - _CLOSEUP_TILE_PX) // 2
        crop = crop.crop((inset, inset, inset + _CLOSEUP_TILE_PX, inset + _CLOSEUP_TILE_PX))
        draw = ImageDraw.Draw(crop)
        # The tile shows the object as it would look after this turn, so the turn
        # is part of the evidence about how the object lies.
        label = str(region["id"]) + (f"  turned {turn:+.0f}" if abs(turn) >= 0.5 else "")
        box = draw.textbbox((3, 2), label)
        draw.rectangle((box[0] - 2, box[1] - 1, box[2] + 2, box[3] + 1), fill=(255, 0, 255))
        draw.text((3, 2), label, fill=(255, 255, 255))
        tiles.append(crop)
        if len(tiles) == _CLOSEUP_MAX_TILES:
            break
    if not tiles:
        return None
    columns = min(6, len(tiles))
    rows = (len(tiles) + columns - 1) // columns
    gap = 4
    sheet = Image.new(
        "RGB",
        (columns * (_CLOSEUP_TILE_PX + gap) - gap, rows * (_CLOSEUP_TILE_PX + gap) - gap),
        (255, 255, 255),
    )
    for index, tile in enumerate(tiles):
        sheet.paste(
            tile,
            (
                (index % columns) * (_CLOSEUP_TILE_PX + gap),
                (index // columns) * (_CLOSEUP_TILE_PX + gap),
            ),
        )
    sheet = _with_header(sheet, "CLOSE-UPS: READ WHAT EACH REGION IS HERE (label = region id)")
    buffer = io.BytesIO()
    sheet.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return encoded if len(encoded) <= MAX_MODEL_INLINE_IMAGE_DATA_CHARS else None


def _libero_policy_png(data: bytes, orientation: RobotImageOrientation | None) -> bytes:
    """Match the standalone GPT Direct script: raw[::-1, ::-1] on both cameras.

    This opt-in model feedback frame is distinct from the upright calibration
    frame used by pixel-based perception tools. Never relabel stored artifacts.
    """
    import io

    from PIL import Image

    if orientation != RobotImageOrientation.RAW:
        raise ValueError("libero_policy feedback requires explicitly raw LIBERO frames")
    _reject_oversized_frame(data)
    with Image.open(io.BytesIO(data)) as image:
        _reject_oversized_frame(data, size=image.size)
        result = image.transpose(Image.Transpose.ROTATE_180).convert("RGB")
        buffer = io.BytesIO()
        result.save(buffer, format="PNG")
    return buffer.getvalue()


def _crop_png(data: bytes, bbox: list[float]) -> bytes:
    """Crop the already upright frame; normalized bounds round outwards."""
    import io

    from PIL import Image

    from alphaapollo.domains.robotics.tools._shared import ToolArgumentError

    if (
        not isinstance(bbox, list)
        or len(bbox) != 4
        or any(
            isinstance(v, bool)
            or not isinstance(v, (int, float))
            or not math.isfinite(v)
            or not 0 <= v <= 1
            for v in bbox
        )
        or bbox[0] >= bbox[2]
        or bbox[1] >= bbox[3]
    ):
        raise ToolArgumentError(
            "bbox must be [left, top, right, bottom] with "
            "0 <= left < right <= 1 and 0 <= top < bottom <= 1"
        )
    _reject_oversized_frame(data)
    with Image.open(io.BytesIO(data)) as image:
        _reject_oversized_frame(data, size=image.size)
        width, height = image.size
        cropped = image.crop(
            (
                math.floor(bbox[0] * width),
                math.floor(bbox[1] * height),
                math.ceil(bbox[2] * width),
                math.ceil(bbox[3] * height),
            )
        )
        scale = 512 / max(cropped.size)
        cropped = cropped.convert("RGB").resize(
            tuple(max(1, round(edge * scale)) for edge in cropped.size),
            Image.Resampling.BICUBIC,
        )
        output = io.BytesIO()
        cropped.save(output, format="PNG")
    return output.getvalue()


#: Bounds on a model-visible frame this projection will decode. A camera frame
#: is small; these exist because decoding is the one step whose cost is set by
#: the file's contents rather than its size. A solid 8000x8000 PNG is under
#: 200 KB encoded and over 350 MB decoded and transposed.
_MAX_FRAME_BYTES = 32 * 1024 * 1024
_MAX_FRAME_PIXELS = 8 * 1024 * 1024
_MAX_FRAME_EDGE = 8192


def _reject_oversized_frame(data: bytes, *, size: tuple[int, int] | None = None) -> None:
    """Bound a frame before it is materialized, by bytes and then by pixels."""

    if size is None:
        if len(data) > _MAX_FRAME_BYTES:
            raise ValueError(
                f"model-visible frame is {len(data)} bytes, over the {_MAX_FRAME_BYTES} byte limit"
            )
        return
    width, height = size
    if width > _MAX_FRAME_EDGE or height > _MAX_FRAME_EDGE:
        raise ValueError(
            f"model-visible frame is {width}x{height}, over the {_MAX_FRAME_EDGE} pixel edge limit"
        )
    if width * height > _MAX_FRAME_PIXELS:
        raise ValueError(
            f"model-visible frame is {width * height} pixels, over the "
            f"{_MAX_FRAME_PIXELS} pixel limit"
        )


def _upright_png(
    data: bytes,
    orientation: RobotImageOrientation | str | None,
) -> bytes | None:
    """Return an upright PNG, or None when the original bytes need no correction.

    OpenGL ``raw`` frames have bottom-up rows: flip vertically, without
    mirroring left and right. Frames stored as ``rotate_180`` instead need a
    horizontal flip. ``planner_image_transform`` owns this orientation mapping.

    Keep this separate from the VLA's training-specific image transform: the
    planner needs the scene's true spatial layout. Re-encode corrections as PNG
    to avoid introducing lossy defaults from the original codec (such as WebP).
    """

    transform = planner_image_transform(orientation)
    if transform is PlannerImageTransform.IDENTITY:
        return None
    try:
        import io

        from PIL import Image
    except ImportError as exc:  # pragma: no cover - Pillow ships with the image path
        raise RuntimeError("model-visible image orientation requires Pillow") from exc
    _reject_oversized_frame(data)
    with Image.open(io.BytesIO(data)) as image:
        _reject_oversized_frame(data, size=image.size)
        if transform is PlannerImageTransform.FLIP_TOP_BOTTOM:
            corrected = image.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        else:  # FLIP_LEFT_RIGHT
            corrected = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        buffer = io.BytesIO()
        corrected.convert("RGB").save(buffer, format="PNG")
    return buffer.getvalue()
