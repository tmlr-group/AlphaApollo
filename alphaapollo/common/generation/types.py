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

"""Runtime records for backend-neutral text generation.

These are in-process records, not frozen trajectory/schema models. Promoting
them to persistent cross-version contracts requires schema-owner review.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class SamplingOptions:
    """Small provider-neutral sampling surface selected by the owning caller."""

    temperature: float
    max_tokens: int
    n: int = 1

    def __post_init__(self) -> None:
        if (
            isinstance(self.temperature, bool)
            or not isinstance(self.temperature, (int, float))
            or not math.isfinite(self.temperature)
        ):
            raise ValueError("temperature must be finite")
        if isinstance(self.max_tokens, bool) or not isinstance(self.max_tokens, int):
            raise TypeError("max_tokens must be an int")
        if self.max_tokens <= 0:
            raise ValueError("max_tokens must be positive")
        if isinstance(self.n, bool) or not isinstance(self.n, int):
            raise TypeError("n must be an int")
        if self.n <= 0:
            raise ValueError("n must be positive")


@dataclass(frozen=True)
class RequestContext:
    """Optional per-request routing metadata a fleet-aware backend may use.

    Plain single-endpoint backends ignore it. ``capabilities`` drives model
    selection, ``priority`` biases replica choice under load, ``routing_key``
    enables session affinity, and ``task_id`` labels telemetry. All fields are
    advisory: a request without context routes to the fleet's default model.
    """

    capabilities: Sequence[str] = ()
    priority: int = 0
    routing_key: str = ""
    task_id: str = ""

    def __post_init__(self) -> None:
        if isinstance(self.priority, bool) or not isinstance(self.priority, int):
            raise TypeError("priority must be an int")


@dataclass(frozen=True)
class ToolCallRequest:
    """One structured tool call a model asked for, kept provider-neutral.

    This is the transport-level record: it preserves the provider's call
    identity, the tool name, and the raw argument JSON exactly as returned.
    Deciding what the call *means* belongs to the tool ingress
    (:func:`alphaapollo.common.execution.tools.normalize`), not to Common
    transport, so ``arguments`` stays the provider's own string and is not
    decoded, re-encoded, or validated here.
    """

    id: str
    name: str
    arguments: str
    type: str = "function"

    def __post_init__(self) -> None:
        for field_name in ("id", "name", "type"):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"tool call {field_name} must be non-empty")
        if not isinstance(self.arguments, str):
            raise TypeError("tool call arguments must be the raw provider JSON string")

    def to_openai_tool_call(self) -> dict[str, Any]:
        """Render the call back in the wire shape an assistant message needs."""
        return {
            "id": self.id,
            "type": self.type,
            "function": {"name": self.name, "arguments": self.arguments},
        }


@dataclass(frozen=True)
class GenerationRequest:
    """One chat-generation request.

    ``tools`` carries OpenAI-compatible function schemas. It is empty unless the
    calling policy decided this role may use tools; Common neither selects tools
    nor infers the permission.

    ``provider_options`` is an explicit escape hatch for API extensions such as
    vLLM chat-template kwargs. It cannot override the standard request keys.
    ``context`` carries optional routing metadata; backends that are not
    fleet-aware ignore it, so adding it is behaviour-preserving.
    """

    model: str
    messages: Sequence[Mapping[str, Any]]
    sampling: SamplingOptions
    tools: Sequence[Mapping[str, Any]] = field(default_factory=tuple)
    tool_choice: str | None = None
    provider_options: Mapping[str, Any] = field(default_factory=dict)
    context: RequestContext | None = None

    def __post_init__(self) -> None:
        if not self.model.strip():
            raise ValueError("model must be non-empty")
        if not self.messages:
            raise ValueError("messages must be non-empty")
        if isinstance(self.tools, (str, bytes)) or not isinstance(self.tools, Sequence):
            raise TypeError("tools must be a sequence of tool schemas")
        if any(not isinstance(tool, Mapping) for tool in self.tools):
            raise TypeError("each tool schema must be a mapping")
        if self.tool_choice is not None and (
            not isinstance(self.tool_choice, str) or not self.tool_choice.strip()
        ):
            raise ValueError("tool_choice must be non-empty when provided")
        if self.tool_choice is not None and not self.tools:
            raise ValueError("tool_choice requires at least one tool schema")


@dataclass(frozen=True)
class GenerationCandidate:
    """One validated candidate returned by a generation backend.

    ``content`` is guaranteed to be a string but may be empty, for example when
    a provider returns reasoning-only output, or a tool call with no prose.
    ``tool_calls`` retains any structured call the model made, so the agent loop
    can hand the provider's own call identity and arguments to the tool ingress
    instead of re-deriving them from text. ``finish_reason`` is preserved so the
    owning policy can decide whether ``length`` or safety truncation is
    acceptable. Common transport deliberately does not make that policy choice.
    """

    content: str
    reasoning_content: str | None = None
    finish_reason: str | None = None
    tool_calls: tuple[ToolCallRequest, ...] = ()

    def __post_init__(self) -> None:
        if any(not isinstance(call, ToolCallRequest) for call in self.tool_calls):
            raise TypeError("tool_calls must contain ToolCallRequest records")

    @property
    def has_tool_calls(self) -> bool:
        return bool(self.tool_calls)


@dataclass(frozen=True)
class GenerationResponse:
    """Validated candidates plus optional provider usage metadata."""

    candidates: tuple[GenerationCandidate, ...]
    usage: Mapping[str, Any] = field(default_factory=dict)
    backend_metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.candidates:
            raise ValueError("generation response must contain at least one candidate")

    @property
    def first(self) -> GenerationCandidate:
        return self.candidates[0]


__all__ = [
    "GenerationCandidate",
    "GenerationRequest",
    "GenerationResponse",
    "RequestContext",
    "SamplingOptions",
    "ToolCallRequest",
]
