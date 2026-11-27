# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Fail-closed robotics tool-result projection, failure redaction, and byte budgeting."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping
from copy import deepcopy
from typing import Any

from alphaapollo.domains.robotics.tools._shared import GripperCommandPreconditionResponse
from alphaapollo.tool_execution import ToolError, ToolRequest, ToolResponse
from alphaapollo.tool_execution.environments.default.projection import (
    MAX_OBSERVATION_STREAM_BYTES,
    FeedbackMode,
    bound_observation_stream,
    tool_response_payload,
)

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


_CONTROL_OR_VLA_TOOL_IDS = frozenset({_VLA_TOOL_ID, "control_arm", "control_body"})
_CONTROL_RESULT_FIELDS = frozenset(
    {
        "simulator_steps_executed",
        "episode_steps_used",
        "stop_reason",
        "command_completed",
        "repeated_hold",
    }
)
_VLA_RESULT_FIELDS = frozenset(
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
    }
)
_MEASURED_MOTION_FIELDS = frozenset(
    {
        "arm",
        "frame",
        "eef_delta_m",
        "gripper_joint_positions_m",
        "gripper_opening_normalized",
        "jaw_opening_m",
    }
)
_SURFACE_PAIR_FIELDS = frozenset(
    {
        "second_pixel",
        "second_world_xyz",
        "midpoint_world_xyz",
        "span_m",
        "unit_direction_world",
    }
)
_SIMPLE_TOOL_RESULT_FIELDS: dict[str, frozenset[str]] = {
    "read_robotics_skill": frozenset({"name", "document", "version", "simulator_steps_executed"}),
    "read_feedback": frozenset(
        {
            "artifact_id",
            "offset",
            "next_offset",
            "total_characters",
            "text",
            "untrusted_tool_data",
        }
    ),
    "inspect_image": frozenset({"available_ids", "frames", "camera", "bbox"}),
    "review_history": frozenset({"available_ids", "frames", "camera", "bbox"}),
    "navigate_to": frozenset(
        {
            "reached",
            "stop_reason",
            "position_error_m",
            "final_base_xy_m",
            "simulator_steps_executed",
            "episode_steps_used",
        }
    ),
    **{tool_id: _PRIMITIVE_RESULT_FIELDS for tool_id in _PRIMITIVE_TOOL_IDS},
}


def _project_control_or_vla_result(
    tool_id: str, output: Mapping[str, Any], *, bound_rows: bool
) -> dict[str, Any]:
    if output.get("review_protocol") == "gpt6_vla_review_v1":
        return _project_review_result(output)
    if tool_id in {"control_arm", "control_body"}:
        return _copy_fields(output, _CONTROL_RESULT_FIELDS)
    result = _copy_fields(output, _VLA_RESULT_FIELDS)
    if isinstance(output.get("chunk_motion"), Mapping):
        result["chunk_motion"] = _project_chunk_motion(output["chunk_motion"])
    if isinstance(output.get("measured_motion"), list):
        result["measured_motion"] = [
            _copy_fields(arm, _MEASURED_MOTION_FIELDS)
            for arm in output["measured_motion"]
            if isinstance(arm, Mapping)
        ]
        return (
            _bound_result_rows(result, "measured_motion", MAX_OBSERVATION_STREAM_BYTES)
            if bound_rows
            else result
        )
    return result


def _project_perception_result(
    tool_id: str, output: Mapping[str, Any], *, bound_rows: bool
) -> dict[str, Any]:
    items = output.get("items")
    public_items = (
        [_copy_fields(item, _PERCEPTION_ITEM_FIELDS) for item in items if isinstance(item, Mapping)]
        if isinstance(items, list)
        else []
    )
    result: dict[str, Any] = {
        "operation": tool_id,
        "query": deepcopy(output.get("query")),
        "items": public_items,
        "count": len(public_items),
    }
    if "overlay" in output:
        result["overlay"] = _copy_fields(output["overlay"], {"camera"})
        result["instances_omitted"] = output.get("instances_omitted", 0)
    return (
        _bound_result_rows(result, "items", MAX_PERCEPTION_RESULT_BYTES) if bound_rows else result
    )


def _project_env_state_result(output: Mapping[str, Any]) -> dict[str, Any]:
    proprio = output.get("proprio")
    return {
        "proprio": (
            _copy_fields(proprio, _PUBLIC_PROPRIO_FIELDS) if isinstance(proprio, Mapping) else {}
        ),
        **_copy_fields(output, {"episode_steps_used"}),
    }


def _project_back_project_result(output: Mapping[str, Any]) -> dict[str, Any]:
    result = _copy_fields(output, _BACK_PROJECT_FIELDS)
    if isinstance(output.get("surface_pair"), Mapping):
        result["surface_pair"] = _copy_fields(output["surface_pair"], _SURFACE_PAIR_FIELDS)
    if "target_ref" in output:
        result["target_ref"] = _copy_fields(result, {"camera", "pixel", "episode_steps_used"})
    return result


def _project_tool_result(
    tool_id: str, output: Mapping[str, Any] | None, *, bound_rows: bool = True
) -> dict[str, Any]:
    """Select each tool's public fields; absent output exposes no result."""

    if output is None:
        return {}
    if tool_id in _CONTROL_OR_VLA_TOOL_IDS:
        return _project_control_or_vla_result(tool_id, output, bound_rows=bound_rows)
    if tool_id in _PERCEPTION_TOOL_IDS:
        return _project_perception_result(tool_id, output, bound_rows=bound_rows)
    if tool_id == "view_env_state":
        return _project_env_state_result(output)
    if tool_id == "view_camera_meta":
        cameras = output.get("cameras")
        return {"cameras": _agent_camera_views(cameras) if isinstance(cameras, Mapping) else []}
    if tool_id == "back_project":
        return _project_back_project_result(output)
    fields = _SIMPLE_TOOL_RESULT_FIELDS.get(tool_id)
    if fields is not None:
        return _copy_fields(output, fields)
    return {}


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
        # Stdout is tool-controlled data, so only non-boolean, non-negative
        # integers may cross the projection boundary as exact counters.
        for key in _EXECUTION_COUNTER_KEYS:
            value = raw.get(key)
            if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
                failure[key] = value
    return failure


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
            and payload.get("tool_id") in _PERCEPTION_TOOL_IDS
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
