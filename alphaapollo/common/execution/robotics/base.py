# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Backend-neutral robot execution contract."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from alphaapollo.common.execution.robotics.schemas import (
    RobotAction,
    RobotObservation,
    RobotResetResult,
    RobotTask,
    RobotTransition,
)


@runtime_checkable
class RobotBackend(Protocol):
    """Own robot reset, observation, action execution, and cleanup."""

    def reset(self, task: RobotTask) -> RobotResetResult: ...

    def observe(self) -> RobotObservation: ...

    def execute(self, action: RobotAction) -> RobotTransition: ...

    def close(self) -> None: ...


__all__ = ["RobotBackend"]
