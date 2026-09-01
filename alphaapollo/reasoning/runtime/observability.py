"""Optional observability for Reasoning-owned rollout stages."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum

from alphaapollo.reasoning.runtime.agent_runtime import AgentTask


class RuntimeStage(StrEnum):
    """Stages whose work is owned by the Reasoning runtime."""

    INIT = "init"
    GENERATE = "generate"
    ENVIRONMENT_STEP = "environment_step"


@dataclass(frozen=True, slots=True)
class RuntimeStageEvent:
    """One measured shared-batch stage over explicit task identities."""

    stage: RuntimeStage
    tasks: tuple[AgentTask, ...]
    seconds: float


RuntimeObserver = Callable[[RuntimeStageEvent], None]


__all__ = ["RuntimeObserver", "RuntimeStage", "RuntimeStageEvent"]
