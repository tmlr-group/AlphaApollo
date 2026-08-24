# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Agent-visible robotics projection and multimodal view assembly.

``RobotObservation`` and robotics tool responses are rich internal records. This
module owns the narrower, fail-closed projection sent to a planner: resolved RGB
content, public view labels, normalized tool outcomes, authoritative episode
truth, and budget counters. Backend state and provenance remain available to the
execution and trajectory layers without becoming model-visible by default.
"""

from __future__ import annotations

import base64
import json
from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from typing import Any

from alphaapollo.common.environment.default.projection import (
    FeedbackMode,
    normalize,
    tool_response_payload,
)
from alphaapollo.common.execution import ToolError, ToolRequest, ToolResponse
from alphaapollo.common.execution.robotics import RobotObservation

__all__ = [
    "agent_observation_payload",
    "agent_tool_response_payload",
    "format_observation",
    "load_observation_image_blocks",
    "observation_payload",
    "observation_to_payload",
    "project_model_action",
    "robot_continuation_messages",
    "tool_call_payload",
]

_PUBLIC_IMAGE_ROLES = frozenset({"fixed_camera", "wrist_camera"})
_VLA_TOOL_ID = "vla_act"
_PERCEPTION_TOOL_IDS = frozenset({"segment", "detect_objects"})
_PRIMITIVE_TOOL_IDS = frozenset({"set_gripper", "retreat", "move_to", "rotate_wrist"})
_PUBLIC_PROPRIO_FIELDS = frozenset(
    {
        "robot0_joint_pos",
        "robot0_gripper_qpos",
        "robot0_eef_pos",
        "robot0_eef_quat",
        "joint_pos",
        "gripper_qpos",
        "eef_pos",
        "eef_quat",
    }
)
_PERCEPTION_ITEM_FIELDS = frozenset(
    {
        "label",
        "score",
        "box",
        "bbox",
        "camera",
        "centroid",
        "centroid_pixel",
        "world_xyz",
        "depth_m",
        "grounding_valid",
        "grounding_steps_used",
    }
)
_CAMERA_FIELDS = frozenset({"width", "height", "intrinsics", "extrinsics"})
_PRIMITIVE_RESULT_FIELDS = frozenset(
    {
        "primitive",
        "reached",
        "error",
        "steps_used",
        "gripper",
        "target",
        "final_eef_pos",
        "final_yaw_rad",
    }
)
_BACK_PROJECT_FIELDS = frozenset(
    {"camera", "pixel", "image_size", "depth_m", "world_xyz", "frame", "steps_used"}
)


def project_model_action(action: Any) -> ToolRequest | ToolError | None:
    """Return one structured robotics call without interpreting prose as code."""

    if isinstance(action, str):
        return None
    return normalize(_without_text_tool_syntax(action))


def agent_observation_payload(observation: RobotObservation) -> dict[str, Any]:
    """Return the complete allowlist for an implicitly model-visible observation.

    Image bytes are attached as separate content blocks. The JSON record names
    those blocks without exposing artifact identifiers or any generic Backend
    state, timestamp, or metadata.
    """

    if not isinstance(observation, RobotObservation):
        raise TypeError("observation must be a RobotObservation")
    return {"visible_views": _agent_image_labels(observation)}


def observation_to_payload(observation: RobotObservation) -> dict[str, Any]:
    """Compatibility name for the Agent-visible observation projection."""

    return agent_observation_payload(observation)


def agent_tool_response_payload(
    result: ToolResponse | ToolError,
    *,
    request: ToolRequest | None = None,
    feedback_mode: FeedbackMode = "differentiated",
) -> dict[str, Any]:
    """Project a raw robotics result into the planner's explicit allowlist.

    Successful results expose only tool-specific public fields.  Failures use
    the RPent-style debugging payload produced by the robotics handlers: the
    exception text and traceback are intentionally model-visible, but raw
    observations, artifacts, provider responses, and successful stdout remain
    outside the planner boundary.
    """

    raw = tool_response_payload(result, request=request, feedback_mode=feedback_mode)
    payload = {
        key: deepcopy(raw[key])
        for key in ("ok", "call_id", "tool_id", "status", "exit_code", "attempted")
        if key in raw
    }
    if isinstance(result, ToolResponse):
        if result.exit_code == 0:
            public_result = _agent_tool_result(result)
            if public_result:
                payload["result"] = public_result
        else:
            payload.update(_agent_runtime_failure(result))
            payload["isError"] = True
        return payload

    error = raw.get("error")
    message = error.get("message") if isinstance(error, Mapping) else result.message
    if result.code == "invalid_arguments" and request is not None:
        payload["error"] = f"bad arguments for {request.tool_id}: {message}"
        payload["got"] = deepcopy(request.arguments)
    else:
        payload["error"] = message
    payload["isError"] = True
    return payload


def observation_payload(
    result: ToolResponse | ToolError | None,
    *,
    request: ToolRequest | None = None,
    observation: RobotObservation | None = None,
    environment_terminated: bool,
    environment_success: bool | None,
    next_action_required: bool,
    feedback_mode: FeedbackMode = "differentiated",
) -> dict[str, Any]:
    """Build the JSON-safe observation recorded after one planner action.

    ``result`` is ``None`` only for an advisory action such as ``finish`` that the
    environment records without executing. The three environment fields describe
    the episode; the ``tool`` field describes only the current operation.
    """

    payload: dict[str, Any] = {
        "environment_terminated": bool(environment_terminated),
        "environment_success": (None if environment_success is None else bool(environment_success)),
        "next_action_required": bool(next_action_required),
    }
    if result is not None:
        payload["tool"] = agent_tool_response_payload(
            result,
            request=request,
            feedback_mode=feedback_mode,
        )
    elif request is not None:
        payload["tool"] = {
            "ok": True,
            "call_id": request.call_id,
            "tool_id": request.tool_id,
            "advisory": True,
        }
    if observation is not None:
        payload["observation"] = observation_to_payload(observation)
    return payload


def format_observation(payload: Mapping[str, Any]) -> str:
    """Encode one observation payload for the next planner turn."""

    if not isinstance(payload, Mapping):
        raise TypeError("observation payload must be a mapping")
    return json.dumps(dict(payload), sort_keys=True)


def load_observation_image_blocks(
    observation: RobotObservation,
    load_artifact: Callable[[Any], bytes],
) -> tuple[Mapping[str, Any], ...]:
    """Resolve image artifacts while the environment can isolate failures.

    Artifact loading is intentionally separate from continuation assembly. A
    missing mid-episode frame must fail the owning environment step instead of
    escaping later from the Runtime's batch-wide transcript projection.
    """

    if not isinstance(observation, RobotObservation):
        raise TypeError("observation must be a RobotObservation")
    if not callable(load_artifact):
        raise TypeError("load_artifact must be callable")
    return tuple(_image_blocks(observation, load_artifact))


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


def _image_blocks(
    observation: RobotObservation,
    load_artifact: Callable[[Any], bytes],
) -> list[dict[str, Any]]:
    blocks: list[dict[str, Any]] = []
    image_refs = [ref for ref in observation.artifact_refs if (ref.type or "").startswith("image/")]
    for ref, role in zip(image_refs, _agent_image_labels(observation), strict=True):
        media_type = ref.type or ""
        data = load_artifact(ref)
        if not isinstance(data, bytes):
            raise TypeError(f"image artifact {ref.id!r} loader must return bytes")
        if not data:
            raise ValueError(f"image artifact {ref.id!r} is empty")
        blocks.append({"type": "text", "text": role.upper()})
        encoded = base64.b64encode(data).decode("ascii")
        blocks.append(
            {
                "type": "image_url",
                "image_url": {"url": f"data:{media_type};base64,{encoded}"},
            }
        )
    return blocks


def _agent_image_labels(observation: RobotObservation) -> list[str]:
    """Name image artifacts without publishing Backend-controlled role text."""

    roles = observation.backend_metadata.get("artifact_roles", {})
    public_role_by_id = (
        {
            artifact_id: role
            for role, artifact_id in roles.items()
            if role in _PUBLIC_IMAGE_ROLES and isinstance(artifact_id, str)
        }
        if isinstance(roles, Mapping)
        else {}
    )
    labels: list[str] = []
    generic_index = 0
    for ref in observation.artifact_refs:
        if not (ref.type or "").startswith("image/"):
            continue
        role = public_role_by_id.get(ref.id)
        if role is None:
            generic_index += 1
            role = f"camera_view_{generic_index}"
        labels.append(role)
    return labels


def _agent_tool_result(response: ToolResponse) -> dict[str, Any]:
    try:
        raw = json.loads(response.stdout)
    except (json.JSONDecodeError, TypeError):
        return {}
    if not isinstance(raw, Mapping):
        return {}

    tool_id = response.tool_id
    if tool_id == _VLA_TOOL_ID:
        return _copy_fields(
            raw,
            {"actions_executed", "simulator_steps_executed"},
        )
    if tool_id in _PERCEPTION_TOOL_IDS:
        items = raw.get("items")
        public_items = (
            [
                _copy_fields(item, _PERCEPTION_ITEM_FIELDS)
                for item in items
                if isinstance(item, Mapping)
            ]
            if isinstance(items, list)
            else []
        )
        return {
            "operation": tool_id,
            "query": deepcopy(raw.get("query")),
            "items": public_items,
            "count": len(public_items),
        }
    if tool_id in _PRIMITIVE_TOOL_IDS:
        return _copy_fields(raw, _PRIMITIVE_RESULT_FIELDS)
    if tool_id == "view_env_state":
        proprio = raw.get("proprio")
        return {
            "proprio": (
                _copy_fields(proprio, _PUBLIC_PROPRIO_FIELDS)
                if isinstance(proprio, Mapping)
                else {}
            ),
            **_copy_fields(raw, {"steps_used"}),
        }
    if tool_id == "view_camera_meta":
        cameras = raw.get("cameras")
        return {"cameras": _agent_camera_views(cameras) if isinstance(cameras, Mapping) else []}
    if tool_id == "back_project":
        return _copy_fields(raw, _BACK_PROJECT_FIELDS)
    return {}


def _agent_runtime_failure(response: ToolResponse) -> dict[str, Any]:
    """Return only the explicit RPent error envelope from failed stdout."""

    try:
        raw = json.loads(response.stdout)
    except (json.JSONDecodeError, TypeError):
        raw = {}
    if not isinstance(raw, Mapping):
        raw = {}
    failure = {
        key: deepcopy(raw[key])
        for key in ("error", "got", "traceback", "state_capture_error")
        if key in raw
    }
    if "error" not in failure:
        # Arbitrary stdout/stderr are logs, not an Agent-facing contract. Only
        # the structured RPent envelope above may cross the projection boundary.
        failure["error"] = "robotics tool failed"
    return failure


def _agent_camera_views(cameras: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Project camera calibration while replacing Backend-owned camera names."""

    views: list[dict[str, Any]] = []
    generic_index = 0
    for name, value in cameras.items():
        if not isinstance(value, Mapping):
            continue
        if name in _PUBLIC_IMAGE_ROLES:
            role = name
        else:
            generic_index += 1
            role = f"camera_view_{generic_index}"
        views.append({"view": role, **_copy_fields(value, _CAMERA_FIELDS)})
    return views


def _copy_fields(value: Mapping[str, Any], fields: set[str] | frozenset[str]) -> dict[str, Any]:
    return {key: deepcopy(value[key]) for key in fields if key in value}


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
