# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""The robotics episode environment (issue #252).

Owns initialization and reset, agent-visible observations, both budgets
(``max_primitive_calls`` for tool/primitive invocations and
``max_simulator_steps`` for backend low-level steps), tool/action
projection, and the authoritative ``done``/``success``/termination reason.
A model's prose or claimed success is never the oracle: success comes from
the backend's environment-derived signal. Complete episode trajectories are
assembled for later evaluation and learning.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from alphaapollo.common.environment.base import (
    BaseEnvironment,
    EnvironmentContext,
    EnvironmentInitResult,
    EnvironmentTransition,
)
from alphaapollo.common.environment.robotics.projection import robotics_projection
from alphaapollo.common.execution.robotics.base import RobotBackend
from alphaapollo.common.execution.robotics.schemas import RobotEpisodeSpec

__all__ = ["RoboticsEnvironment"]

DEFAULT_MAX_PRIMITIVE_CALLS = 8
DEFAULT_MAX_SIMULATOR_STEPS = 2000


class RoboticsEnvironment(BaseEnvironment[Any, str]):
    """One robot episode over a ``RobotBackend``, under two budgets."""

    def __init__(
        self,
        backend: RobotBackend,
        *,
        max_primitive_calls: int = DEFAULT_MAX_PRIMITIVE_CALLS,
        max_simulator_steps: int = DEFAULT_MAX_SIMULATOR_STEPS,
        require_think: bool = True,
    ) -> None:
        if max_primitive_calls < 1 or max_simulator_steps < 1:
            raise ValueError("robotics budgets must be positive")
        self._backend = backend
        self._max_primitive_calls = int(max_primitive_calls)
        self._max_simulator_steps = int(max_simulator_steps)
        self._require_think = bool(require_think)
        self._active = False
        self._closed = False
        self._primitive_calls = 0
        self._simulator_steps = 0
        self._trajectory: list[dict[str, Any]] = []

    # -- BaseEnvironment contract --

    def init(self, context: EnvironmentContext) -> EnvironmentInitResult:
        if self._active or self._closed:
            raise RuntimeError("robotics environment cannot be initialized in its current state")
        payload = dict(context.task_payload or {})
        spec = RobotEpisodeSpec(
            task_name=str(payload.get("task_name", "")),
            layout_id=payload.get("layout_id"),
            style_id=payload.get("style_id"),
            scene_seed=payload.get("scene_seed"),
            config=dict(payload.get("config", {})),
        )
        if not spec.task_name:
            raise ValueError("robotics episode requires task_name in the task payload")
        reset = self._backend.reset(spec)
        self._primitive_calls = 0
        self._simulator_steps = 0
        self._trajectory = []
        self._active = True
        return EnvironmentInitResult(observation=reset.observation, metadata=dict(reset.info))

    def step(self, action: str) -> EnvironmentTransition:
        if not self._active or self._closed:
            raise RuntimeError("robotics environment must be active before step")
        actions, _valids, format_valid, env_valid = robotics_projection(
            [action],
            signatures=dict(self._backend.action_signatures),
            require_think=self._require_think,
            return_validity_details=True,
        )
        projected = actions[0]
        response_format_valid = bool(format_valid[0])
        env_action_valid = bool(env_valid[0])
        if projected is None or not env_action_valid:
            # A malformed or inadmissible turn burns a primitive call but
            # never touches the backend; validity reaches the trainer.
            self._primitive_calls += 1
            self._record(action, None, response_format_valid, env_action_valid, 0.0, False, None, 0)
            transition = EnvironmentTransition(
                observation=self._backend.get_observation(),
                reward=0.0,
                done=False,
                success=None,
                response_format_valid=response_format_valid,
                env_action_valid=env_action_valid,
                termination_reason=None,
                metadata={
                    **dict(self._backend.get_observation().state),
                    "primitive_calls": self._primitive_calls,
                    "simulator_steps": self._simulator_steps,
                },
            )
            self._maybe_close_budget()
            if not self._active:
                transition = self._terminate_transition(transition, "budget_exhausted")
            return transition

        backend_transition = self._backend.execute(projected)
        self._primitive_calls += 1
        self._simulator_steps += int(backend_transition.steps_used)
        done = bool(backend_transition.done)
        reason = backend_transition.termination_reason
        if not done and self._budget_exhausted():
            done = True
            reason = "budget_exhausted"
        if done:
            self._active = False
        self._record(
            action,
            projected,
            response_format_valid,
            env_action_valid,
            backend_transition.reward,
            done,
            reason,
            backend_transition.steps_used,
        )
        return EnvironmentTransition(
            observation=backend_transition.observation,
            reward=float(backend_transition.reward),
            done=done,
            success=bool(backend_transition.success) if done else None,
            response_format_valid=response_format_valid,
            env_action_valid=env_action_valid,
            termination_reason=str(reason)
            if done and reason
            else ("task_terminated" if done else None),
            metadata={
                **dict(backend_transition.info),
                "primitive_calls": self._primitive_calls,
                "simulator_steps": self._simulator_steps,
            },
        )

    def terminate(self, reason: str = "runtime_requested") -> None:
        super().terminate(reason)
        self._active = False

    def close(self) -> None:
        if not self._closed:
            self._backend.close()
            self._active = False
            self._closed = True

    # -- episode accounting --

    @property
    def primitive_calls(self) -> int:
        return self._primitive_calls

    @property
    def simulator_steps(self) -> int:
        return self._simulator_steps

    def trajectory(self) -> tuple[Mapping[str, Any], ...]:
        """The complete episode record: actions, validity, outcomes, provenance."""

        return tuple(self._trajectory)

    def _budget_exhausted(self) -> bool:
        return (
            self._primitive_calls >= self._max_primitive_calls
            or self._simulator_steps >= self._max_simulator_steps
        )

    def _maybe_close_budget(self) -> None:
        if self._budget_exhausted():
            self._active = False

    def _terminate_transition(
        self, transition: EnvironmentTransition, reason: str
    ) -> EnvironmentTransition:
        return EnvironmentTransition(
            observation=transition.observation,
            reward=transition.reward,
            done=True,
            success=False,
            response_format_valid=transition.response_format_valid,
            env_action_valid=transition.env_action_valid,
            termination_reason=reason,
            metadata=dict(transition.metadata),
        )

    def _record(
        self,
        action: str,
        projected: Any,
        response_format_valid: bool,
        env_action_valid: bool,
        reward: float,
        done: bool,
        reason: str | None,
        steps_used: int,
    ) -> None:
        self._trajectory.append(
            {
                "action": action,
                "command": getattr(projected, "command", None),
                "args": dict(getattr(projected, "args", {}) or {}),
                "response_format_valid": response_format_valid,
                "env_action_valid": env_action_valid,
                "reward": reward,
                "done": done,
                "termination_reason": reason,
                "steps_used": steps_used,
                "primitive_calls": self._primitive_calls,
                "simulator_steps": self._simulator_steps,
            }
        )
