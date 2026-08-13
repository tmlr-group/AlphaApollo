"""Legacy evaluation telemetry reduction over provider usage metadata.

Token usage cannot ride the frozen ``CandidateSubmission``, so the solver writes a
provider-neutral ``GenerationTelemetry`` record to an injected ``TelemetrySink`` and
the loop drains the sink to fill a trajectory event's ``cost_delta``. This module is
the neutral seam both sides agree on: Yiming emits in ``solver.py``, Jinbo drains in
``loop.py``; each edits their own file and both build against this frozen shape.

Wiring (how the two slices use this, so they do not collide):
- One ``InMemoryTelemetrySink`` is created per session at the composition root and
  injected into *both* the solver and the loop (same instance).
- The solver calls ``sink.emit(GenerationTelemetry.from_usage(response.usage))`` after
  each backend generation (once per propose/revise; more if a turn makes several calls).
- The loop calls ``sink.drain()`` immediately after each ``propose``/``revise`` returns
  and folds the result via ``to_cost_delta`` into that round's event ``cost_delta``.
- The sink is single-threaded per session; concurrent emit/drain is not supported.

``GenerationTelemetry.from_usage`` normalizes the usage mapping ``OpenAICompatibleBackend``
returns in ``GenerationResponse.usage``. Missing or malformed fields degrade to zero
(usage is best-effort provider metadata, not a guaranteed contract). The provider's own
``total_tokens`` is preferred when present, because a provider may report a total that
differs from prompt+completion, or report only a total.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from alphaapollo.schema import CostProgressRecord

__all__ = [
    "GenerationTelemetry",
    "InMemoryTelemetrySink",
    "TelemetrySink",
    "to_cost_delta",
]


def _nonneg_int(value: Any) -> int:
    """Parse a provider token count to a non-negative int; anything else -> 0.

    Rejects bools, non-integral floats, NaN/inf, and negatives rather than
    truncating or raising, so a malformed usage field never crashes or miscounts.
    """

    if isinstance(value, bool):
        return 0
    if isinstance(value, int):
        return value if value >= 0 else 0
    if isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer() or value < 0:
            return 0
        return int(value)
    return 0


@dataclass(frozen=True)
class GenerationTelemetry:
    """One generation's token usage, emitted by the solver, drained by the loop.

    ``reasoning_tokens`` is a subset of ``completion_tokens`` for thinking models and
    is reported separately for visibility. ``total_tokens`` prefers the provider's own
    total and falls back to prompt + completion, so reasoning is never double-counted.

    Fields must be non-negative ints; construct via ``from_usage`` for provider data.
    Direct construction with a bad value is a programming error and raises.
    """

    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    provider_total_tokens: int = 0

    def __post_init__(self) -> None:
        for name in (
            "prompt_tokens",
            "completion_tokens",
            "reasoning_tokens",
            "provider_total_tokens",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative int, got {value!r}")

    @property
    def total_tokens(self) -> int:
        return self.provider_total_tokens or (self.prompt_tokens + self.completion_tokens)

    @classmethod
    def from_usage(cls, usage: Mapping[str, Any] | None) -> GenerationTelemetry:
        usage = usage if isinstance(usage, Mapping) else {}
        details = usage.get("completion_tokens_details")
        details = details if isinstance(details, Mapping) else {}
        reasoning = details.get("reasoning_tokens")
        if reasoning is None:
            reasoning = usage.get("reasoning_tokens")
        return cls(
            prompt_tokens=_nonneg_int(usage.get("prompt_tokens")),
            completion_tokens=_nonneg_int(usage.get("completion_tokens")),
            reasoning_tokens=_nonneg_int(reasoning),
            provider_total_tokens=_nonneg_int(usage.get("total_tokens")),
        )


@runtime_checkable
class TelemetrySink(Protocol):
    """Side-channel the solver writes and the loop drains. Injected into both."""

    def emit(self, record: GenerationTelemetry) -> None: ...

    def drain(self) -> list[GenerationTelemetry]: ...


class InMemoryTelemetrySink:
    """Ordered, single-threaded sink: solver ``emit``s, the loop ``drain``s.

    ``drain`` returns the accumulated records and clears the buffer by swapping in a
    fresh list, so a returned list is never mutated by a later ``emit``.
    """

    def __init__(self) -> None:
        self._records: list[GenerationTelemetry] = []

    def emit(self, record: GenerationTelemetry) -> None:
        if not isinstance(record, GenerationTelemetry):
            raise TypeError("emit expects a GenerationTelemetry")
        self._records.append(record)

    def drain(self) -> list[GenerationTelemetry]:
        drained = self._records
        self._records = []
        return drained


def to_cost_delta(records: Iterable[GenerationTelemetry]) -> CostProgressRecord:
    """Fold drained telemetry into a ``CostProgressRecord`` for an event's cost_delta."""

    total = 0
    reasoning = 0
    for record in records:
        total += record.total_tokens
        reasoning += record.reasoning_tokens
    return CostProgressRecord(tokens=total, reasoning_tokens=reasoning)
