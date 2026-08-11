"""Canonical single-episode WebShop environment."""

from __future__ import annotations

from typing import Any

from alphaapollo.common.environment.base import BaseEnvironment
from alphaapollo.common.environment.types import (
    EnvironmentContext,
    EnvironmentInitResult,
    EnvironmentTransition,
)
from alphaapollo.common.environment.webshop.client import WebShopClient
from alphaapollo.common.environment.webshop.projection import webshop_projection


class WebShopEnvironment(BaseEnvironment[str, str]):
    """Adapt one isolated WebShop client to the common environment contract."""

    def __init__(self, client: WebShopClient) -> None:
        self._client = client
        self._active = False
        self._closed = False
        self._available_actions: dict[str, Any] | None = None

    def init(self, context: EnvironmentContext) -> EnvironmentInitResult:
        if self._active or self._closed:
            raise RuntimeError("WebShop environment cannot be initialized in its current state")
        payload = context.task_payload
        observation, info = self._client.reset(
            goal_idx=payload.get("goal_idx"),
            seed=context.seed or 0,
            split=str(payload.get("split", "train")),
        )
        metadata = dict(info or {})
        self._available_actions = metadata.get("available_actions")
        self._active = True
        return EnvironmentInitResult(observation=observation, metadata=metadata)

    def step(self, action: str) -> EnvironmentTransition:
        if not self._active or self._closed:
            raise RuntimeError("WebShop environment must be active before step")
        projected, _, format_valid, env_valid = webshop_projection(
            [action],
            [self._available_actions] if self._available_actions is not None else None,
            return_validity_details=True,
        )
        observation, reward, done, info = self._client.step(projected[0])
        metadata = dict(info or {})
        self._available_actions = metadata.get("available_actions")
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
            self._client.close()
            self._active = False
            self._closed = True


__all__ = ["WebShopEnvironment"]
