"""Artifact-neutral message-model contracts shared by search methods."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

BATCH_EXECUTION_SEQUENTIAL = "sequential"


@runtime_checkable
class MessageLLM(Protocol):
    """Lightweight chat seam used by optimizer model calls."""

    def propose(self, messages: list[dict[str, str]]) -> str: ...


@runtime_checkable
class BatchMessageLLM(MessageLLM, Protocol):
    """Optional ordered batch extension for optimizer transports."""

    def propose_batch(
        self,
        messages: Sequence[list[dict[str, str]]],
    ) -> list[str]: ...


class MessageLLMError(RuntimeError):
    """Raised when an optimizer backend does not return clean visible text."""


@dataclass(frozen=True, slots=True)
class MessageLLMResult:
    """Visible optimizer text plus its transport identity and observations."""

    text: str
    request_id: str
    backend_metadata: Mapping[str, Any] = field(default_factory=dict)


__all__ = [
    "BatchMessageLLM",
    "BATCH_EXECUTION_SEQUENTIAL",
    "MessageLLM",
    "MessageLLMError",
    "MessageLLMResult",
]
