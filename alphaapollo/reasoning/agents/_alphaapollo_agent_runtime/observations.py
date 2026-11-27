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

"""Multimodal image-history windowing and per-episode tool schema indexing."""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from typing import Any

from alphaapollo.reasoning.agents.agent_runtime import AgentTask

_IMAGE_BLOCK_TYPES = frozenset({"image_url", "input_image", "image"})
_OMITTED_IMAGES_TEXT = "[earlier image content omitted]"


def _message_has_images(message: Mapping[str, Any]) -> bool:
    content = message.get("content")
    if isinstance(content, (str, bytes)) or not isinstance(content, Sequence):
        return False
    return any(
        isinstance(block, Mapping) and block.get("type") in _IMAGE_BLOCK_TYPES for block in content
    )


def _strip_image_blocks(message: dict[str, Any]) -> dict[str, Any]:
    content = message.get("content")
    assert isinstance(content, Sequence) and not isinstance(content, (str, bytes))
    # Responses pairs input_image with input_text; Chat-style messages use text.
    placeholder_type = (
        "input_text"
        if any(
            isinstance(block, Mapping) and block.get("type") == "input_image" for block in content
        )
        else "text"
    )
    kept = [
        block
        for block in content
        if not (isinstance(block, Mapping) and block.get("type") in _IMAGE_BLOCK_TYPES)
    ]
    kept.append({"type": placeholder_type, "text": _OMITTED_IMAGES_TEXT})
    message["content"] = kept
    return message


def _window_image_history(
    messages: Sequence[Mapping[str, Any]],
    keep: int | None,
) -> tuple[Mapping[str, Any], ...]:
    """Keep image blocks only in the newest ``keep`` image-bearing messages.

    Long multimodal episodes accumulate image-bearing messages, and providers
    bound the images accepted in a single request. Older messages keep their
    text (tool results, observations) and get a neutral omission placeholder;
    the stored trajectory is unaffected because this runs on the per-request
    snapshot only. ``keep=None`` preserves the historical unbounded behavior.
    """

    if keep is None:
        return tuple(messages)
    remaining = keep
    windowed: list[Mapping[str, Any]] = []
    for message in reversed(messages):
        if _message_has_images(message):
            if remaining > 0:
                remaining -= 1
            else:
                message = _strip_image_blocks(dict(message))
        windowed.append(message)
    windowed.reverse()
    return tuple(windowed)


def _uses_episode_schemas(task: AgentTask) -> bool:
    return bool(task.tools) and task.metadata.get("agent_tool_schemas_from_environment") is True


def _episode_schemas(environment: Any) -> dict[str, dict[str, Any]]:
    describe = getattr(environment, "tool_specs", None)
    specs = describe() if callable(describe) else None
    if specs is None:
        raise ValueError("episode tool schemas require Environment.tool_specs()")
    return _index_tool_schemas(tuple(spec.to_openai_tool() for spec in specs if spec.model_visible))


def _index_tool_schemas(
    schemas: Sequence[Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Index available OpenAI-compatible schemas without granting them to a task."""

    indexed: dict[str, dict[str, Any]] = {}
    for index, schema in enumerate(schemas):
        function = schema.get("function")
        if schema.get("type") != "function" or not isinstance(function, Mapping):
            raise ValueError(f"tools[{index}] must be an OpenAI-compatible function tool schema")
        name = function.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"tools[{index}].function.name must be a non-empty string")
        if name in indexed:
            raise ValueError(f"tool schemas must not contain duplicate name {name!r}")
        indexed[name] = copy.deepcopy(dict(schema))
    return indexed


def validate_task_tool_grants(
    tasks: Sequence[AgentTask],
    tool_schemas_by_name: Mapping[str, Mapping[str, Any]],
) -> None:
    available = tool_schemas_by_name.keys()
    for task in tasks:
        unknown = sorted(set(task.tools).difference(available))
        if unknown:
            raise ValueError(
                f"AgentTask {task.task_id!r} grants tools without Runtime schemas: {unknown}"
            )
