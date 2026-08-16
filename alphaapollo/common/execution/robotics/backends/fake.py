# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""A deterministic fake RobotBackend for CI and contract tests.

No simulator is installed or imported. The backend counts executed actions
and reports success once the configured command has been executed the
configured number of times, so budget enforcement, authoritative
termination, and trajectory assembly can be tested deterministically.
"""

from __future__ import annotations

from alphaapollo.common.execution.robotics.schemas import (
    RobotAction,
    RobotEpisodeSpec,
    RobotObservation,
    RobotResetResult,
    RobotTransition,
)

__all__ = ["FakeRobotBackend"]

ACTION_SIGNATURES: dict[str, tuple[str, ...]] = {
    "pick_place": ("object", "location"),
    "grasp": ("object",),
    "place": ("location",),
}


class FakeRobotBackend:
    """Deterministic backend: ``succeed_on`` executions of ``succeed_with`` win."""

    action_signatures = ACTION_SIGNATURES

    def __init__(
        self,
        *,
        succeed_with: str = "pick_place",
        succeed_on: int = 1,
        steps_per_action: int = 10,
    ) -> None:
        self.succeed_with = succeed_with
        self.succeed_on = succeed_on
        self.steps_per_action = steps_per_action
        self.executed: list[RobotAction] = []
        self.resets: list[RobotEpisodeSpec] = []
        self.closed = False

    def reset(self, spec: RobotEpisodeSpec) -> RobotResetResult:
        self.resets.append(spec)
        self.executed.clear()
        return RobotResetResult(
            observation=RobotObservation(
                text=f"task={spec.task_name} | scene ready",
                task_name=spec.task_name,
            ),
            info={"data_source": "fake"},
        )

    def get_observation(self) -> RobotObservation:
        if not self.resets:
            raise RuntimeError("fake backend must be reset before observation")
        calls = len(self.executed)
        return RobotObservation(
            text=f"task={self.resets[-1].task_name if self.resets else 'unknown'} | "
            f"after {calls} action(s)",
            task_name=self.resets[-1].task_name if self.resets else None,
        )

    def execute(self, action: RobotAction) -> RobotTransition:
        if action.command not in self.action_signatures:
            raise ValueError(f"Unknown fake skill: {action.command!r}")
        self.executed.append(action)
        won = (
            action.command == self.succeed_with
            and len([a for a in self.executed if a.command == self.succeed_with]) >= self.succeed_on
        )
        observation = RobotObservation(
            text=f"task={self.resets[-1].task_name} | executed {action.command}",
            task_name=self.resets[-1].task_name,
        )
        return RobotTransition(
            observation=observation,
            reward=float(won),
            done=won,
            success=bool(won) if won else None,
            termination_reason="success" if won else None,
            steps_used=self.steps_per_action,
            info={"data_source": "fake", "action_is_effective": True},
        )

    def close(self) -> None:
        self.closed = True

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"FakeRobotBackend(succeed_with={self.succeed_with!r}, succeed_on={self.succeed_on})"
