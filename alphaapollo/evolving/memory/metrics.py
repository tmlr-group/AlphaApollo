"""Matched memory-on/off effect metrics for AIME and Bio evaluations."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class RunSummary:
    redundant_weighted: float
    accuracy: float
    tokens: int

    def __post_init__(self) -> None:
        if not math.isfinite(float(self.redundant_weighted)) or self.redundant_weighted < 0:
            raise ValueError("redundant_weighted must be finite and non-negative")
        if not math.isfinite(float(self.accuracy)) or not 0.0 <= self.accuracy <= 1.0:
            raise ValueError("accuracy must be finite and within [0, 1]")
        if isinstance(self.tokens, bool) or not isinstance(self.tokens, int) or self.tokens < 0:
            raise ValueError("tokens must be a non-negative integer")


@dataclass(frozen=True, slots=True)
class MemoryEffect:
    rrr: float
    delta_acc: float
    delta_token: int

    @property
    def passes_gate(self) -> bool:
        return self.rrr > 0.0 and self.delta_acc >= 0.0 and self.delta_token < 0


def memory_effect(*, memory_on: RunSummary, no_memory: RunSummary) -> MemoryEffect:
    base = no_memory.redundant_weighted
    return MemoryEffect(
        rrr=0.0 if base == 0.0 else 1.0 - memory_on.redundant_weighted / base,
        delta_acc=memory_on.accuracy - no_memory.accuracy,
        delta_token=memory_on.tokens - no_memory.tokens,
    )


__all__ = ["MemoryEffect", "RunSummary", "memory_effect"]
