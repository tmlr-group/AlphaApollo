"""Canonical single-episode Search environment."""

from __future__ import annotations

from alphaapollo.common.environment.base import BaseEnvironment
from alphaapollo.common.environment.search.envs import SearchSession
from alphaapollo.common.environment.search.projection import search_projection
from alphaapollo.common.environment.types import (
    EnvironmentContext,
    EnvironmentInitResult,
    EnvironmentTransition,
)


class SearchEnvironment(BaseEnvironment[str, str]):
    """Adapt one Search session to the common environment contract."""

    def __init__(self, session: SearchSession) -> None:
        self._session = session
        self._active = False
        self._closed = False

    def init(self, context: EnvironmentContext) -> EnvironmentInitResult:
        if self._active or self._closed:
            raise RuntimeError("Search environment cannot be initialized in its current state")
        payload = dict(context.task_payload)
        payload.setdefault("question", context.user_prompt)
        observation, info = self._session.reset(payload)
        self._active = True
        return EnvironmentInitResult(observation=observation, metadata=info)

    def step(self, action: str) -> EnvironmentTransition:
        if not self._active or self._closed:
            raise RuntimeError("Search environment must be active before step")
        projected, _, format_valid, env_valid = search_projection(
            [action], return_validity_details=True
        )
        observation, reward, done, info = self._session.step(projected[0])
        metadata = dict(info or {})
        success = bool(metadata.get("won", False)) if done else None
        reason = metadata.get("termination_reason") or ("success" if success else "task_terminated")
        if done:
            self._active = False
        return EnvironmentTransition(
            observation=observation,
            reward=reward,
            done=bool(done),
            success=success,
            response_format_valid=bool(format_valid[0]),
            env_action_valid=bool(env_valid[0]),
            termination_reason=str(reason) if done else None,
            metadata=metadata,
        )

    def terminate(self, reason: str = "runtime_requested") -> None:
        super().terminate(reason)
        self._active = False

    def close(self) -> None:
        if not self._closed:
            self._session.close()
            self._active = False
            self._closed = True


__all__ = ["SearchEnvironment"]
