# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Public robot action facts, independent of tools and evaluation policy."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from inspect import getattr_static
from typing import Protocol, runtime_checkable

_MISSING = object()


def _non_empty(value: object, *, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _identities(value: object, *, name: str) -> tuple[str, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError(f"{name} must be a sequence of strings")
    normalized = tuple(_non_empty(item, name=f"{name} item") for item in value)
    if not normalized:
        raise ValueError(f"{name} must not be empty")
    if len(set(normalized)) != len(normalized):
        raise ValueError(f"{name} must contain unique identities")
    return normalized


@dataclass(frozen=True, slots=True)
class RobotActionComponent:
    """One ordered part of a native action vector."""

    name: str
    width: int
    representation: str
    unit: str
    frame: str
    value_range: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        for name in ("name", "representation", "unit", "frame"):
            object.__setattr__(self, name, _non_empty(getattr(self, name), name=name))
        if isinstance(self.width, bool) or not isinstance(self.width, int) or self.width < 1:
            raise ValueError("width must be a positive integer")
        if self.value_range is None:
            return
        if not isinstance(self.value_range, tuple) or len(self.value_range) != 2:
            raise TypeError("value_range must be a two-value tuple or None")
        lower, upper = self.value_range
        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            for value in (lower, upper)
        ):
            raise ValueError("value_range must contain finite numbers")
        if lower >= upper:
            raise ValueError("value_range lower bound must be smaller than its upper bound")
        object.__setattr__(self, "value_range", (float(lower), float(upper)))

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "width": self.width,
            "representation": self.representation,
            "unit": self.unit,
            "frame": self.frame,
            "value_range": None if self.value_range is None else list(self.value_range),
        }


@dataclass(frozen=True, slots=True)
class RobotActionLayout:
    """Complete semantics of one native vector accepted by a robot controller."""

    layout_id: str
    action_kind: str
    controller_type: str
    control_mode: str
    components: tuple[RobotActionComponent, ...] | Sequence[RobotActionComponent]
    robot_ids: tuple[str, ...] | Sequence[str]
    end_effector_ids: tuple[str, ...] | Sequence[str]

    def __post_init__(self) -> None:
        for name in ("layout_id", "action_kind", "controller_type", "control_mode"):
            object.__setattr__(self, name, _non_empty(getattr(self, name), name=name))
        if isinstance(self.components, (str, bytes)) or not isinstance(self.components, Sequence):
            raise TypeError("components must be a sequence of RobotActionComponent values")
        components = tuple(self.components)
        if not components or any(not isinstance(item, RobotActionComponent) for item in components):
            raise ValueError("components must contain RobotActionComponent values")
        names = tuple(item.name for item in components)
        if len(set(names)) != len(names):
            raise ValueError("action component names must be unique")
        object.__setattr__(self, "components", components)
        object.__setattr__(self, "robot_ids", _identities(self.robot_ids, name="robot_ids"))
        object.__setattr__(
            self,
            "end_effector_ids",
            _identities(self.end_effector_ids, name="end_effector_ids"),
        )

    @property
    def dimensions(self) -> int:
        return sum(component.width for component in self.components)

    def to_dict(self) -> dict[str, object]:
        return {
            "layout_id": self.layout_id,
            "action_kind": self.action_kind,
            "dimensions": self.dimensions,
            "controller_type": self.controller_type,
            "control_mode": self.control_mode,
            "components": [component.to_dict() for component in self.components],
            "robot_ids": list(self.robot_ids),
            "end_effector_ids": list(self.end_effector_ids),
        }


@dataclass(frozen=True, slots=True)
class RobotActionCapabilities:
    """Action facts published by one reset robot episode."""

    native_layout: RobotActionLayout | None = None
    semantic_actions: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        if self.native_layout is not None and not isinstance(self.native_layout, RobotActionLayout):
            raise TypeError("native_layout must be RobotActionLayout or None")
        if isinstance(self.semantic_actions, (str, bytes)):
            raise TypeError("semantic_actions must be a collection of strings")
        semantic_actions = frozenset(
            _non_empty(value, name="semantic action") for value in self.semantic_actions
        )
        object.__setattr__(self, "semantic_actions", semantic_actions)

    def to_dict(self) -> dict[str, object]:
        return {
            "native_layout": (None if self.native_layout is None else self.native_layout.to_dict()),
            "semantic_actions": sorted(self.semantic_actions),
        }


@runtime_checkable
class RobotActionCapabilityProvider(Protocol):
    """Optional extension; it is not part of the required RobotEpisode methods."""

    def action_capabilities(self) -> RobotActionCapabilities | None: ...


def read_robot_action_capabilities(value: object) -> RobotActionCapabilities | None:
    """Read the optional capability extension without requiring it on third parties."""

    member = getattr_static(value, "action_capabilities", _MISSING)
    if member is _MISSING:
        return None
    operation = getattr(value, "action_capabilities", None)
    if not callable(operation):
        raise TypeError("action_capabilities must be callable")
    capabilities = operation()
    if capabilities is None:
        return None
    if not isinstance(capabilities, RobotActionCapabilities):
        raise TypeError("action_capabilities() must return RobotActionCapabilities or None")
    return capabilities


__all__ = [
    "RobotActionCapabilities",
    "RobotActionCapabilityProvider",
    "RobotActionComponent",
    "RobotActionLayout",
    "read_robot_action_capabilities",
]
