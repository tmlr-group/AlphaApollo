# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Projection between planner output and robot tool calls, plus multimodal views.

Tool-call normalization and tool-result formatting are shared with the coding
environment. What is robot-specific here is the observation payload: it always
carries the environment's authoritative ``environment_terminated``,
``environment_success``, and ``next_action_required`` fields, plus the updated
backend observation, so a planner can recover inside the episode.
"""

from __future__ import annotations

import base64
import json
import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from alphaapollo.common.artifacts.schemas import ArtifactRef
from alphaapollo.common.environment.default.projection import (
    FeedbackMode,
    normalize,
    tool_response_payload,
)
from alphaapollo.common.execution import ToolError, ToolRequest, ToolResponse
from alphaapollo.common.execution.robotics import RobotObservation

__all__ = [
    "format_observation",
    "observation_payload",
    "observation_to_payload",
    "project_model_action",
    "robot_continuation_messages",
]


def project_model_action(action: Any) -> ToolRequest | ToolError | None:
    """Return the requested tool call, a typed rejection, or ``None`` for plain text."""

    return normalize(action)


def observation_to_payload(observation: RobotObservation) -> dict[str, Any]:
    """Serialize one observation to a JSON-safe, transport-independent record."""

    return {
        "state": _json_value(observation.state),
        "artifact_refs": [ref.model_dump(mode="json") for ref in observation.artifact_refs],
        "timestamp": observation.timestamp,
        "backend_metadata": _json_value(observation.backend_metadata),
    }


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
        # Three-valued: null means the environment has not decided yet, which
        # the planner must not read as failure.
        "environment_success": None if environment_success is None else bool(environment_success),
        "next_action_required": bool(next_action_required),
    }
    if result is not None:
        payload["tool"] = tool_response_payload(
            result,
            request=request,
            feedback_mode=feedback_mode,
        )
    elif request is not None:
        payload["tool"] = {
            "ok": True,
            "call_id": request.call_id,
            "tool_id": request.tool_id,
            "arguments": request.arguments,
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


_REJECTED_CALL_TEXT = json.dumps(
    {
        "ok": False,
        "error": "single-turn execution accepts exactly one tool call; this call was not executed",
    },
    sort_keys=True,
)


def robot_continuation_messages(
    *,
    assistant_message: Mapping[str, Any],
    observation_text: str,
    observation: RobotObservation | None = None,
    load_artifact: Callable[[Any], bytes] | None = None,
    call_id: str | None = None,
    rejected_call_ids: Sequence[str] = (),
) -> tuple[Mapping[str, Any], ...]:
    """Return the assistant turn plus the tool result and the scene images.

    Camera frames live in an artifact store; they are resolved to base64 blocks
    only here, at the generation boundary, so stored observations keep references
    rather than image bytes.

    OpenAI-compatible providers reject any assistant ``tool_calls`` entry that
    is not followed by a matching ``role:"tool"`` message, so every id the
    assistant message echoes must be answered: ``rejected_call_ids`` receive a
    short structured refusal.
    """

    if not isinstance(observation_text, str):
        raise TypeError("observation_text must be a string")
    tool_message: dict[str, Any] = (
        {"role": "tool", "tool_call_id": call_id, "content": observation_text}
        if call_id
        else {"role": "user", "content": observation_text}
    )
    messages: list[Mapping[str, Any]] = [dict(assistant_message), tool_message]
    for rejected_id in rejected_call_ids:
        messages.append(
            {"role": "tool", "tool_call_id": rejected_id, "content": _REJECTED_CALL_TEXT}
        )
    if observation is not None and load_artifact is not None:
        image_blocks = _image_blocks(observation.artifact_refs, load_artifact)
        if image_blocks:
            messages.append({"role": "user", "content": image_blocks})
    return tuple(messages)


def _image_blocks(
    refs: Sequence[ArtifactRef],
    load_artifact: Callable[[Any], bytes],
) -> list[dict[str, Any]]:
    blocks: list[dict[str, Any]] = []
    for ref in refs:
        media_type = ref.type or ""
        if not media_type.startswith("image/"):
            continue
        data = load_artifact(ref)
        if not isinstance(data, bytes) or not data:
            continue
        encoded = base64.b64encode(data).decode("ascii")
        blocks.append(
            {
                "type": "image_url",
                "image_url": {"url": f"data:{media_type};base64,{encoded}"},
            }
        )
    return blocks


def _json_value(value: Any) -> Any:
    """Convert one observation value to a JSON-safe representation."""

    if isinstance(value, float) and not math.isfinite(value):
        # NaN/Infinity are not RFC-JSON; a MuJoCo instability must not make
        # the persisted transcript unparseable. null is the honest stand-in.
        return None
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        return _json_value(tolist())
    raise TypeError(f"observation value is not JSON-safe: {type(value).__name__}")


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
