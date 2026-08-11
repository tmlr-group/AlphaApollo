"""Canonical single-episode ALFWorld environment."""

from __future__ import annotations

from typing import Any

from alphaapollo.common.environment.alfworld.projection import alfworld_projection
from alphaapollo.common.environment.base import BaseEnvironment
from alphaapollo.common.environment.types import (
    EnvironmentContext,
    EnvironmentInitResult,
    EnvironmentTransition,
)


class AlfWorldEnvironment(BaseEnvironment[str, str]):
    """Adapt one ALFWorld worker to the common environment contract."""

    def __init__(self, worker: Any, *, max_steps: int | None = None) -> None:
        self._worker = worker
        self._max_steps = max_steps
        self._steps = 0
        self._active = False
        self._closed = False
        self._admissible_commands: list[str] = []

    def init(self, context: EnvironmentContext) -> EnvironmentInitResult:
        if self._active or self._closed:
            raise RuntimeError("ALFWorld environment cannot be initialized in its current state")
        observation, info = self._worker.reset(context.seed)
        metadata = dict(info or {})
        self._admissible_commands = list(metadata.get("admissible_commands") or [])
        self._steps = 0
        self._active = True
        return EnvironmentInitResult(observation=str(observation), metadata=metadata)

    def step(self, action: str) -> EnvironmentTransition:
        if not self._active or self._closed:
            raise RuntimeError("ALFWorld environment must be active before step")
        projected, _, format_valid, env_valid = alfworld_projection(
            [action],
            [self._admissible_commands] if self._admissible_commands else None,
            return_validity_details=True,
        )
        observation, reward, done, info = self._worker.step(projected[0])
        metadata = dict(info or {})
        self._admissible_commands = list(metadata.get("admissible_commands") or [])
        self._steps += 1
        if self._max_steps is not None and self._steps >= self._max_steps and not done:
            done = True
            metadata["termination_reason"] = "max_steps"
        success = bool(metadata.get("won", False)) if done else None
        reason = _termination_reason(metadata, success) if done else None
        if done:
            self._active = False
        return EnvironmentTransition(
            observation=str(observation),
            reward=reward,
            done=bool(done),
            success=success,
            response_format_valid=bool(format_valid[0]),
            env_action_valid=bool(env_valid[0]),
            termination_reason=reason,
            metadata=metadata,
        )

    def terminate(self, reason: str = "runtime_requested") -> None:
        super().terminate(reason)
        self._active = False

    def close(self) -> None:
        if not self._closed:
            close = getattr(self._worker, "close", None)
            if callable(close):
                close()
            self._active = False
            self._closed = True


def _termination_reason(metadata: dict[str, Any], success: bool | None) -> str:
    return str(metadata.get("termination_reason") or ("success" if success else "task_terminated"))


__all__ = ["AlfWorldEnvironment"]
