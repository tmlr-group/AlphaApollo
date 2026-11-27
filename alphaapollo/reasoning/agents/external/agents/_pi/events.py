# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Pi assistant/tool event projection, image-placeholder stripping, and usage aggregation."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from alphacore.generation.base import ToolCall

from alphaapollo.reasoning.agents.external_agent_runtime import (
    ExternalEvent,
    encode_arguments,
    flatten_content_blocks,
)


def _aggregate_usage(usages: Sequence[Any], *, costs: bool = False) -> dict[str, Any]:
    """Sum Pi's per-message counts; unavailable contributors remain explicit."""

    records = [usage if isinstance(usage, Mapping) else {} for usage in usages]
    totals: dict[str, Any] = {}
    for key in sorted({key for record in records for key in record}):
        values = [record.get(key) for record in records]
        if key == "cost" and not costs:
            totals[key] = _aggregate_usage(values, costs=True)
            continue
        valid = all(
            isinstance(value, (int, float) if costs else int)
            and not isinstance(value, bool)
            and value >= 0
            and (not isinstance(value, float) or math.isfinite(value))
            for value in values
        )
        totals[key] = sum(values) if valid else None
    return totals


def _project_assistant(
    message: Mapping[str, Any], events: list[ExternalEvent], seen_call_ids: set[str]
) -> str:
    content = message.get("content")
    if isinstance(content, str):
        if content:
            events.append(ExternalEvent(kind="message", content=content, raw=message))
        return content
    if not isinstance(content, Sequence):
        return ""
    text = ""
    for block in content:
        if not isinstance(block, Mapping):
            continue
        block_type = str(block.get("type") or "")
        if block_type == "text":
            value = str(block.get("text") or "")
            if value:
                events.append(ExternalEvent(kind="message", content=value, raw=block))
                text = value
        elif block_type == "thinking":
            value = str(block.get("thinking") or block.get("text") or "")
            if value:
                events.append(ExternalEvent(kind="reasoning", content=value, raw=block))
        elif block_type in {"toolCall", "tool_call"}:
            call_id = str(block.get("id") or "").strip() or "call"
            if call_id in seen_call_ids:
                continue
            seen_call_ids.add(call_id)
            events.append(
                ExternalEvent(
                    kind="tool_call",
                    tool_call=ToolCall(
                        id=call_id,
                        name=str(block.get("name") or "").strip() or "tool",
                        arguments=encode_arguments(block.get("arguments", block.get("input", {}))),
                    ),
                    raw=block,
                )
            )
    return text


def _tool_call_event(record: Mapping[str, Any]) -> ExternalEvent:
    return ExternalEvent(
        kind="tool_call",
        tool_call=ToolCall(
            id=str(record.get("toolCallId") or "").strip() or "call",
            name=str(record.get("toolName") or "").strip() or "tool",
            arguments=encode_arguments(record.get("args", {})),
        ),
        raw=record,
    )


def _tool_result_event(record: Mapping[str, Any]) -> ExternalEvent:
    result = record.get("result")
    content = result.get("content") if isinstance(result, Mapping) else result
    recorded_content = _without_inline_image_data(content)
    recorded_raw = dict(record)
    if isinstance(result, Mapping) and "content" in result:
        recorded_raw["result"] = {**dict(result), "content": recorded_content}
    elif not isinstance(result, Mapping) and "result" in record:
        recorded_raw["result"] = recorded_content
    call_id = str(record.get("toolCallId") or "").strip() or None
    tool_id = str(record.get("toolName") or "").strip() or None
    return ExternalEvent(
        kind="tool_result",
        content=flatten_content_blocks(recorded_content),
        call_id=call_id,
        tool_id=tool_id,
        failed=bool(record.get("isError")),
        raw=recorded_raw,
    )


def _without_inline_image_data(content: Any) -> Any:
    """Keep Pi event diagnostics without copying base64 pixels into trajectories."""

    if isinstance(content, Mapping) and content.get("type") == "image":
        return _image_event_placeholder(content)
    if isinstance(content, Sequence) and not isinstance(content, (str, bytes, bytearray)):
        return [
            (
                _image_event_placeholder(block)
                if isinstance(block, Mapping) and block.get("type") == "image"
                else block
            )
            for block in content
        ]
    return content


def _image_event_placeholder(block: Mapping[str, Any]) -> dict[str, Any]:
    summary: dict[str, Any] = {"type": "image", "dataOmitted": True}
    mime_type = block.get("mimeType")
    if isinstance(mime_type, str):
        summary["mimeType"] = mime_type
    data = block.get("data")
    if isinstance(data, str):
        summary["base64Chars"] = len(data)
    return summary
