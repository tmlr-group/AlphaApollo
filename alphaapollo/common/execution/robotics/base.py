# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""The RobotBackend contract: how an episode talks to one robot execution domain.

A backend owns backend interaction only — reset, observation retrieval,
action execution, transition reporting, and session cleanup (issue #252).
Episode lifecycle, budgets, agent-visible state, and authoritative
termination belong to ``common/environment/robotics``. LIBERO, RoboCasa,
and a physical robot are interchangeable behind this protocol; a fake
implementation backs CI without any simulator installed.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Protocol, runtime_checkable

from alphaapollo.common.execution.robotics.schemas import (
    RobotAction,
    RobotEpisodeSpec,
    RobotObservation,
    RobotResetResult,
    RobotTransition,
)

__all__ = ["RobotBackend"]


@runtime_checkable
class RobotBackend(Protocol):
    """Backend interaction for one robot execution domain."""

    #: Admissible commands and their argument names; the environment layer
    #: reads this to project and validate model output.
    action_signatures: Mapping[str, tuple[str, ...]]

    def reset(self, spec: RobotEpisodeSpec) -> RobotResetResult: ...

    def get_observation(self) -> RobotObservation: ...

    def execute(self, action: RobotAction) -> RobotTransition: ...

    def close(self) -> None: ...
