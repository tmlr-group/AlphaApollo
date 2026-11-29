"""Shared timing events without importing an agent or training implementation.

Producers retain their concrete task records. The generic event only carries
those identities across the observation boundary and does not schedule work.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from typing import Generic, TypeVar

TaskT = TypeVar("TaskT")


class RuntimeStage(str, Enum):
    """Generation and environment lifecycle stages observed by consumers."""

    INIT = "init"
    GENERATE = "generate"
    ENVIRONMENT_STEP = "environment_step"


@dataclass(frozen=True, slots=True)
class RuntimeStageEvent(Generic[TaskT]):
    """One measured batch stage retaining the producer's task identities."""

    stage: RuntimeStage
    tasks: tuple[TaskT, ...]
    seconds: float


RuntimeObserver = Callable[[RuntimeStageEvent], None]

__all__ = ["RuntimeObserver", "RuntimeStage", "RuntimeStageEvent"]
