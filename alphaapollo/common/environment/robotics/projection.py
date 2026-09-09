# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Agent-visible robotics projection and multimodal view assembly.

Backend observations and robotics tool responses are rich internal records. This
module owns the narrower, fail-closed projection sent to a planner: resolved RGB
content, public view labels, normalized tool outcomes, authoritative episode
truth, and budget counters. Backend state and provenance remain available to the
execution and trajectory layers without becoming model-visible by default.
Initial and continuation messages are assembled here from already-loaded image
blocks; episode state and artifact-loading failure timing remain with the caller.
"""

from __future__ import annotations

import base64
import json
import re
from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from typing import Any

from alphaapollo.common.environment.default.projection import (
    MAX_OBSERVATION_STREAM_BYTES,
    FeedbackMode,
    bound_observation_stream,
    normalize,
    tool_response_payload,
)
from alphaapollo.common.environment.model_content import (
    MAX_MODEL_CONTENT_BLOCKS,
    MAX_MODEL_INLINE_IMAGE_DATA_CHARS,
    MAX_MODEL_PROJECTED_CONTENT_CHARS,
)
from alphaapollo.common.execution import ToolError, ToolRequest, ToolResponse
from alphaapollo.common.execution.robotics import (
    PlannerImageTransform,
    PublicRobotObservation,
    RobotImageOrientation,
    planner_image_transform,
)

__all__ = [
    "agent_observation_payload",
    "agent_tool_response_payload",
    "continuation_from_response",
    "format_observation",
    "initial_model_content",
    "load_observation_image_blocks",
    "observation_payload",
    "observation_to_payload",
    "project_model_action",
    "project_model_response",
    "robot_continuation_messages",
    "tool_call_payload",
]


_VLA_TOOL_ID = "vla_act"
_PERCEPTION_TOOL_IDS = frozenset({"segment", "detect_objects"})
_PRIMITIVE_TOOL_IDS = frozenset({"set_gripper", "retreat", "move_to", "rotate_wrist"})

_PUBLIC_PROPRIO_FIELDS = frozenset(
    {
        "joint_positions_rad",
        "gripper_joint_positions_m",
        "end_effector_position_m",
        "end_effector_quaternion_xyzw",
        "end_effector_frame",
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
        "mask_area_fraction",
        "world_xyz",
        "depth_m",
        "grounding_valid",
        "grounding_episode_steps_used",
    }
)
_CAMERA_FIELDS = frozenset({"width", "height", "intrinsics", "extrinsics"})
_PRIMITIVE_RESULT_FIELDS = frozenset(
    {
        "primitive",
        "reached",
        "error",
        "simulator_steps_executed",
        "gripper",
        "target",
        "final_eef_pos",
        "final_yaw_rad",
    }
)
_BACK_PROJECT_FIELDS = frozenset(
    {
        "camera",
        "pixel",
        "image_size",
        "depth_m",
        "world_xyz",
        "frame",
        "episode_steps_used",
    }
)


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
        return _bound_agent_payload(payload)

    error = raw.get("error")
    message = error.get("message") if isinstance(error, Mapping) else result.message
    if result.code == "invalid_arguments" and request is not None:
        payload["error"] = f"bad arguments for {request.tool_id}: {message}"
        payload["got"] = deepcopy(request.arguments)
    else:
        payload["error"] = message
    payload["isError"] = True
    return _bound_agent_payload(payload)


def observation_payload(
    result: ToolResponse | ToolError | None,
    *,
    request: ToolRequest | None = None,
    observation: PublicRobotObservation | None = None,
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
    observation: PublicRobotObservation,
    load_artifact: Callable[[Any], bytes],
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
    """Turn a stored frame the right way up for a model that reads images.

    A MuJoCo backend stores the raw render buffer and says so, and the planner
    read those bytes unchanged: it was shown an upside-down scene while being
    asked spatial questions about it -- which object is *between* two others,
    which is *on* the cabinet. Nothing failed; the answers were just worse than
    they should have been.

    ``raw`` is corrected by flipping top to bottom, and only that. The buffer is
    OpenGL's, whose rows run bottom-up while columns are untouched, so a flip is
    the whole difference; robosuite converts the same buffer for human display
    with a single-axis ``img[::-1]`` (``IMAGE_CONVENTION_MAPPING``). Turning it
    180 degrees instead would land the scene right way up and mirrored, which is
    worse than leaving it alone: the picture then looks correct while every
    left-right relation in it is reversed, and left-right relations are what
    these questions are about.

    ``rotate_180`` names a frame already stored as the raw buffer turned 180
    degrees, which is the scene mirrored left to right and nothing else -- the
    turn cancels the raw flip. Undoing that is a left-right flip, not another
    turn; turning it again would only put it back to raw, still upside down.

    This is deliberately not the transform the VLA adapter applies. That one is
    pinned to ``rotate_180`` because it reproduces how the OpenPI policy was
    trained; the policy is self-consistent on mirrored-looking frames and breaks
    if that changes. A model that reads a picture has no such training pin, so
    the two consumers correct differently on purpose.

    The corrected copy is always re-encoded as PNG. Re-saving in the source
    format would put a lossy codec in the middle of a model-visible frame: the
    view contract admits any ``image/*``, so a lossless WebP is legal input and
    Pillow would write it back with lossy defaults.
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


def _image_blocks(
    observation: PublicRobotObservation,
    load_artifact: Callable[[Any], bytes],
) -> list[dict[str, Any]]:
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
        media_type = ref.type or ""
        data = load_artifact(ref)
        if not isinstance(data, bytes):
            raise TypeError(f"image artifact {ref.id!r} loader must return bytes")
        if not data:
            raise ValueError(f"image artifact {ref.id!r} is empty")
        corrected = _upright_png(data, view.orientation)
        if corrected is not None:
            # The corrected copy is a PNG regardless of what was stored, so the
            # data URL has to say so rather than repeat the artifact's type.
            data, media_type = corrected, "image/png"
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
    return blocks


def _agent_tool_result(response: ToolResponse) -> dict[str, Any]:
    # ValueError covers both malformed JSON and CPython's integer string
    # conversion limit: a hostile stdout with a >4300-digit number must fail
    # closed instead of escaping the projection as an exception.
    try:
        raw = json.loads(response.stdout)
    except (ValueError, TypeError):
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
        return _bound_perception_items(
            {
                "operation": tool_id,
                "query": deepcopy(raw.get("query")),
                "items": public_items,
                "count": len(public_items),
            }
        )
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
            **_copy_fields(raw, {"episode_steps_used"}),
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
    except (ValueError, TypeError):
        raw = {}
    if not isinstance(raw, Mapping):
        raw = {}
    failure = {
        key: deepcopy(raw[key])
        for key in ("error", "got", "traceback", "state_capture_error")
        if key in raw
    }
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
    if "error" not in failure:
        # Arbitrary stdout/stderr are logs, not an Agent-facing contract. Only
        # the structured RPent envelope above may cross the projection boundary.
        failure["error"] = "robotics tool failed"
    return failure


_PUBLIC_CAMERA_NAME = re.compile(r"^(?:fixed_camera|wrist_camera|camera_view_\d+)$")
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


def _bound_perception_items(result: dict[str, Any]) -> dict[str, Any]:
    """Drop trailing perception items until the serialized result fits the bound.

    ``count`` keeps the full provider item count and ``items_truncated`` names
    how many items were dropped, so a cut result is always visible as such.
    The largest fitting prefix is found by binary search: serialized size is
    monotone in the kept-item count, and re-serializing a provider-sized
    result once per dropped item would be quadratic.
    """

    def _size(value: Mapping[str, Any]) -> int:
        return len(json.dumps(value, sort_keys=True).encode("utf-8"))

    items = result["items"]
    if _size(result) <= MAX_OBSERVATION_STREAM_BYTES:
        return result
    total = len(items)
    low, high = 0, total
    while low < high:
        keep = (low + high + 1) // 2
        probe = {**result, "items": items[:keep], "items_truncated": total - keep}
        if _size(probe) <= MAX_OBSERVATION_STREAM_BYTES:
            low = keep
        else:
            high = keep - 1
    result["items"] = items[:low]
    result["items_truncated"] = total - low
    return result


def _bound_agent_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Bound every retained planner-facing field to the observation stream budget.

    The agent projection reparses the tool's raw stdout, so without this bound
    a large provider result or traceback would bypass the 1 KiB stream limit
    the base ``tool_response_payload`` applies and grow the retained planner
    context without limit. Oversized descriptive fields are replaced by their
    serialized form truncated with the standard visible marker; execution
    counters are dropped instead so their integer-only contract stays intact.
    ``truncate_tail`` keeps the end, where an error or traceback carries its
    conclusion.
    """

    for key in _BOUNDED_PAYLOAD_KEYS:
        if key not in payload:
            continue
        value = payload[key]
        text = value if isinstance(value, str) else json.dumps(value, sort_keys=True)
        if len(text.encode("utf-8")) <= MAX_OBSERVATION_STREAM_BYTES:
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
