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

"""Data contracts, constants, protocols, and encoding helpers for external runtimes."""

from __future__ import annotations

import copy
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from alphacore.generation.base import ToolCall

from alphaapollo.reasoning.agents.agent_runtime import AgentTask

#: Marks a trajectory whose text was produced by an agent we do not control.
POLICY_SOURCE_EXTERNAL_AGENT = "external_agent"

#: ``message``/``reasoning``/``tool_call`` describe what the agent produced;
#: ``tool_result``/``error`` describe what came back to it.
EVENT_KINDS = frozenset({"message", "reasoning", "tool_call", "tool_result", "error"})

TERMINATION_REASONS = frozenset({"final", "truncated", "external_error", "cancelled", "timeout"})

FINAL_RESPONSE_MODES = ("final_response", "final_response_with_tools")
ENVIRONMENT_MODES = ("tool_loop", *FINAL_RESPONSE_MODES)

_GENERATION_KINDS = frozenset({"message", "reasoning", "tool_call"})


def _plain_json_mapping(value: Any, *, name: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping")
    return copy.deepcopy(dict(value))


def _validate_environment_mode(mode: str) -> None:
    if mode not in ENVIRONMENT_MODES:
        raise ValueError(f"environment_mode must be one of {ENVIRONMENT_MODES}")


@dataclass(frozen=True, slots=True)
class ExternalEvent:
    """One normalized event an external agent already emitted.

    ``raw`` keeps the provider record verbatim so a projection bug never destroys
    the only copy of what actually happened.
    """

    kind: str
    content: str = ""
    tool_call: ToolCall | None = None
    call_id: str | None = None
    tool_id: str | None = None
    failed: bool = False
    raw: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.kind not in EVENT_KINDS:
            raise ValueError(f"kind must be one of {sorted(EVENT_KINDS)}, got {self.kind!r}")
        if not isinstance(self.content, str):
            raise TypeError("content must be a string")
        if self.kind == "tool_call":
            if not isinstance(self.tool_call, ToolCall):
                raise TypeError("tool_call events require a ToolCall record")
        elif self.tool_call is not None:
            raise ValueError("tool_call is only valid on a tool_call event")
        for name in ("call_id", "tool_id"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"{name} must be a non-empty string when provided")
        if not isinstance(self.failed, bool):
            raise TypeError("failed must be a bool")
        object.__setattr__(self, "raw", _plain_json_mapping(self.raw, name="raw"))


@dataclass(frozen=True, slots=True)
class ExternalRunOutcome:
    """Everything one external agent invocation is known to have produced."""

    final_text: str
    events: tuple[ExternalEvent, ...] = ()
    termination_reason: str = "final"
    usage: Mapping[str, Any] = field(default_factory=dict)
    provider_metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.final_text, str):
            raise TypeError("final_text must be a string")
        events = tuple(self.events)
        if any(not isinstance(event, ExternalEvent) for event in events):
            raise TypeError("events must contain ExternalEvent records")
        if self.termination_reason not in TERMINATION_REASONS:
            raise ValueError(
                f"termination_reason must be one of {sorted(TERMINATION_REASONS)}, "
                f"got {self.termination_reason!r}"
            )
        object.__setattr__(self, "events", events)
        object.__setattr__(self, "usage", _plain_json_mapping(self.usage, name="usage"))
        object.__setattr__(
            self,
            "provider_metadata",
            _plain_json_mapping(self.provider_metadata, name="provider_metadata"),
        )


class ExternalAuxiliaryError(RuntimeError):
    """An unsuccessful planning attempt with observed evidence for the search journal.

    An absent outcome is represented by response=None and empty usage/events;
    it is never projected as a successful or trainable generation.
    """

    def __init__(self, message: str, *, evidence: Mapping[str, Any]) -> None:
        super().__init__(message)
        self.evidence = copy.deepcopy(dict(evidence))


@runtime_checkable
class ExternalAgentSession(Protocol):
    """One external agent invocation channel, owned by :class:`ExternalAgentRuntime`.

    A session may declare ``episode_options: EnvironmentEpisodeOptions`` and
    accept ``episode`` in run() to use Runtime-owned continuation and recall.
    This opt-in leaves ordinary CLI invocation/resume semantics unchanged.
    """

    def run(self, task: AgentTask, *, workspace: Path) -> ExternalRunOutcome: ...

    def close(self) -> None: ...


def encode_arguments(value: Any) -> str:
    """Encode structured tool arguments the way ``ToolCall.arguments`` expects."""

    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)


def flatten_content_blocks(content: Any) -> str:
    """Flatten MCP-style content blocks into the text an observation carries.

    Claude Code tool results and Codex MCP tool results share this shape, so a
    non-text block is preserved as JSON instead of being dropped.
    """

    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, Sequence) and not isinstance(content, (bytes, bytearray)):
        parts: list[str] = []
        for block in content:
            if isinstance(block, Mapping) and block.get("type") == "text":
                parts.append(str(block.get("text") or ""))
            else:
                parts.append(json.dumps(copy.deepcopy(block), ensure_ascii=False, default=str))
        return "\n".join(parts)
    return str(content)
