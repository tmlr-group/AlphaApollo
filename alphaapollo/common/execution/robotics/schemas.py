# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Dataclass schemas shared by robot backends and the robotics environment.

These are deliberately dependency-light (stdlib + ``Mapping`` types only):
they cross the backend boundary, where a fake, a simulator wrapper, and a
physical robot must all speak the same shapes without dragging simulator
imports into the contract.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "RobotAction",
    "RobotEpisodeSpec",
    "RobotObservation",
    "RobotResetResult",
    "RobotTransition",
]


@dataclass(frozen=True, slots=True)
class RobotEpisodeSpec:
    """One episode's resolved task: what the backend must build."""

    task_name: str
    layout_id: int | None = None
    style_id: int | None = None
    scene_seed: int | None = None
    config: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class RobotAction:
    """One primitive invocation addressed to the backend."""

    command: str
    args: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class RobotObservation:
    """Agent-visible state after a reset or an executed action."""

    text: str = ""
    images: Mapping[str, Any] = field(default_factory=dict)
    state: Mapping[str, Any] = field(default_factory=dict)
    task_name: str | None = None


@dataclass(frozen=True, slots=True)
class RobotResetResult:
    observation: RobotObservation
    info: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class RobotTransition:
    """The authoritative outcome of one executed action.

    ``success`` is only defined on terminal transitions; ``steps_used``
    reports the backend's low-level cost so the environment can enforce its
    simulator-step budget.
    """

    observation: RobotObservation
    reward: float
    done: bool
    success: bool | None = None
    termination_reason: str | None = None
    steps_used: int = 0
    info: Mapping[str, Any] = field(default_factory=dict)
