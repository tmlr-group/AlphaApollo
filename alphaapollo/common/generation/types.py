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
class GenerationRequest:
    """One chat-generation request.

    ``provider_options`` is an explicit escape hatch for API extensions such as
    vLLM chat-template kwargs. It cannot override the standard request keys.
    ``context`` carries optional routing metadata; backends that are not
    fleet-aware ignore it, so adding it is behaviour-preserving.
    """

    model: str
    messages: Sequence[Mapping[str, Any]]
    sampling: SamplingOptions
    provider_options: Mapping[str, Any] = field(default_factory=dict)
    context: RequestContext | None = None

    def __post_init__(self) -> None:
        if not self.model.strip():
            raise ValueError("model must be non-empty")
        if not self.messages:
            raise ValueError("messages must be non-empty")


@dataclass(frozen=True)
class GenerationCandidate:
    """One validated text candidate returned by a generation backend.

    ``content`` is guaranteed to be a string but may be empty, for example when
    a provider returns reasoning-only output. ``finish_reason`` is preserved so
    the owning policy can decide whether ``length`` or safety truncation is
    acceptable. Common transport deliberately does not make that policy choice.
    """

    content: str
    reasoning_content: str | None = None
    finish_reason: str | None = None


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
]
