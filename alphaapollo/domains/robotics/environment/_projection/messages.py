# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Model action normalization and multimodal turn assembly for robotics."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from alphaapollo.tool_execution import ToolError, ToolRequest
from alphaapollo.tool_execution.environments.default.projection import normalize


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
