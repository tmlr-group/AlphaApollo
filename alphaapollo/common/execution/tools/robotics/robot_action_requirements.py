# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Robot action requirements shared by Robotics tools and Direct evaluation."""

from __future__ import annotations

from dataclasses import dataclass, field

from alphaapollo.common.execution.robotics.robot_action_capabilities import (
    RobotActionCapabilities,
    RobotActionComponent,
    RobotActionLayout,
)

EEF_POSE_WORLD_ACTION = "eef_pose.world_m.quaternion_xyzw.gripper_closed_bool.v1"

PRIMITIVE_ACTION_LAYOUT = RobotActionLayout(
    layout_id="osc_pose_delta_7d.v1",
    action_kind="continuous",
    controller_type="osc_pose",
    control_mode="delta_achieved_goal",
    components=(
        RobotActionComponent(
            name="position",
            width=3,
            representation="delta_xyz",
            unit="normalized_command",
            frame="world",
            value_range=(-1.0, 1.0),
        ),
        RobotActionComponent(
            name="rotation",
            width=3,
            representation="axis_angle_delta",
            unit="normalized_command",
            frame="world",
            value_range=(-1.0, 1.0),
        ),
        RobotActionComponent(
            name="gripper",
            width=1,
            representation="binary_close_positive",
            unit="normalized_command",
            frame="gripper",
            value_range=(-1.0, 1.0),
        ),
    ),
    robot_ids=("primary",),
    end_effector_ids=("primary",),
)


@dataclass(frozen=True, slots=True)
class RobotActionRequirements:
    """Action semantics required before one consumer may issue actions."""

    source: str
    native_layout: RobotActionLayout | None = None
    semantic_actions: frozenset[str] = field(default_factory=frozenset)
    declared: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.source, str) or not self.source.strip():
            raise ValueError("source must be a non-empty string")
        if self.native_layout is not None and not isinstance(self.native_layout, RobotActionLayout):
            raise TypeError("native_layout must be RobotActionLayout or None")
        if isinstance(self.semantic_actions, (str, bytes)):
            raise TypeError("semantic_actions must be a collection of strings")
        semantic_actions = frozenset(self.semantic_actions)
        if any(not isinstance(item, str) or not item.strip() for item in semantic_actions):
            raise ValueError("semantic_actions must contain non-empty strings")
        if not isinstance(self.declared, bool):
            raise TypeError("declared must be a bool")
        if not self.declared and (self.native_layout is not None or semantic_actions):
            raise ValueError("undeclared requirements cannot contain action claims")
        object.__setattr__(self, "semantic_actions", semantic_actions)


@dataclass(frozen=True, slots=True)
class ActionCapabilityMatch:
    compatible: bool
    code: str | None = None
    reason: str | None = None
    mismatches: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.compatible:
            if self.code is not None or self.reason is not None or self.mismatches:
                raise ValueError("a compatible match cannot contain rejection details")
            return
        if not isinstance(self.code, str) or not self.code:
            raise ValueError("an incompatible match requires a code")
        if not isinstance(self.reason, str) or not self.reason:
            raise ValueError("an incompatible match requires a reason")


class ActionCapabilityError(RuntimeError):
    """A stable refusal raised before a consumer issues its first action."""

    def __init__(self, match: ActionCapabilityMatch) -> None:
        if not isinstance(match, ActionCapabilityMatch) or match.compatible:
            raise TypeError("match must be an incompatible ActionCapabilityMatch")
        self.code = match.code
        self.mismatches = match.mismatches
        super().__init__(f"{match.code}: {match.reason}")


PRIMITIVE_ACTION_REQUIREMENTS = RobotActionRequirements(
    source="robotics manipulation primitives",
    native_layout=PRIMITIVE_ACTION_LAYOUT,
)

CONTROL_ARM_ACTION_REQUIREMENTS = RobotActionRequirements(
    source="control_arm",
    semantic_actions=frozenset({EEF_POSE_WORLD_ACTION}),
)


def vla_action_requirements(value: object, *, source: str = "vla_act") -> RobotActionRequirements:
    """Read an adapter/provider declaration without making it a required protocol member."""

    layout = getattr(value, "action_layout", None)
    if layout is None:
        return RobotActionRequirements(source=source, declared=False)
    if not isinstance(layout, RobotActionLayout):
        raise TypeError("action_layout must be RobotActionLayout when provided")
    return RobotActionRequirements(source=source, native_layout=layout)


def merge_action_requirements(
    first: RobotActionRequirements,
    second: RobotActionRequirements,
    *,
    source: str,
) -> RobotActionRequirements:
    """Combine requirements for one handler that performs both action contracts."""

    if not isinstance(first, RobotActionRequirements) or not isinstance(
        second, RobotActionRequirements
    ):
        raise TypeError("requirements must be RobotActionRequirements")
    if not first.declared or not second.declared:
        return RobotActionRequirements(source=source, declared=False)
    native_layout = first.native_layout or second.native_layout
    if (
        first.native_layout is not None
        and second.native_layout is not None
        and first.native_layout != second.native_layout
    ):
        raise ValueError("cannot merge two different native action layouts")
    return RobotActionRequirements(
        source=source,
        native_layout=native_layout,
        semantic_actions=first.semantic_actions | second.semantic_actions,
    )


def _mismatch(path: str, expected: object, actual: object) -> str:
    return f"{path}: expected {expected!r}, got {actual!r}"


def _layout_mismatches(
    expected: RobotActionLayout,
    actual: RobotActionLayout,
) -> tuple[str, ...]:
    mismatches: list[str] = []
    for name in ("action_kind", "controller_type", "control_mode"):
        wanted, offered = getattr(expected, name), getattr(actual, name)
        if wanted != offered:
            mismatches.append(_mismatch(f"native_layout.{name}", wanted, offered))
    if expected.dimensions != actual.dimensions:
        mismatches.append(
            _mismatch("native_layout.dimensions", expected.dimensions, actual.dimensions)
        )
    if expected.robot_ids != actual.robot_ids:
        mismatches.append(
            _mismatch("native_layout.robot_ids", expected.robot_ids, actual.robot_ids)
        )
    if expected.end_effector_ids != actual.end_effector_ids:
        mismatches.append(
            _mismatch(
                "native_layout.end_effector_ids",
                expected.end_effector_ids,
                actual.end_effector_ids,
            )
        )
    expected_by_name = {component.name: component for component in expected.components}
    actual_by_name = {component.name: component for component in actual.components}
    if tuple(expected_by_name) != tuple(actual_by_name):
        mismatches.append(
            _mismatch(
                "native_layout.component_order",
                tuple(expected_by_name),
                tuple(actual_by_name),
            )
        )
    for name, component in expected_by_name.items():
        offered = actual_by_name.get(name)
        if offered is None:
            continue
        for field_name in ("width", "representation", "unit", "frame", "value_range"):
            wanted, actual_value = getattr(component, field_name), getattr(offered, field_name)
            if wanted != actual_value:
                mismatches.append(
                    _mismatch(
                        f"native_layout.components.{name}.{field_name}",
                        wanted,
                        actual_value,
                    )
                )
    return tuple(mismatches)


def match_action_capabilities(
    requirements: RobotActionRequirements,
    capabilities: RobotActionCapabilities | None,
) -> ActionCapabilityMatch:
    """Compare declared semantics; vector width alone never establishes compatibility."""

    if not isinstance(requirements, RobotActionRequirements):
        raise TypeError("requirements must be RobotActionRequirements")
    if not requirements.declared:
        return ActionCapabilityMatch(
            compatible=False,
            code="action_requirements_unavailable",
            reason=f"{requirements.source} did not declare its action requirements",
        )
    if capabilities is None:
        return ActionCapabilityMatch(
            compatible=False,
            code="robot_action_capabilities_unavailable",
            reason=(
                f"{requirements.source} requires robot action capabilities, but the episode "
                "did not publish them"
            ),
        )
    if not isinstance(capabilities, RobotActionCapabilities):
        raise TypeError("capabilities must be RobotActionCapabilities or None")

    mismatches: list[str] = []
    if requirements.native_layout is not None:
        if capabilities.native_layout is None:
            mismatches.append("native_layout: required but not supported")
        else:
            mismatches.extend(
                _layout_mismatches(requirements.native_layout, capabilities.native_layout)
            )
    missing_semantic = sorted(requirements.semantic_actions - capabilities.semantic_actions)
    if missing_semantic:
        mismatches.append(f"semantic_actions: unsupported {missing_semantic!r}")
    if mismatches:
        return ActionCapabilityMatch(
            compatible=False,
            code="robot_action_capability_mismatch",
            reason=f"{requirements.source} is incompatible: {'; '.join(mismatches)}",
            mismatches=tuple(mismatches),
        )
    return ActionCapabilityMatch(compatible=True)


def require_action_capabilities(
    requirements: RobotActionRequirements,
    capabilities: RobotActionCapabilities | None,
) -> None:
    match = match_action_capabilities(requirements, capabilities)
    if not match.compatible:
        raise ActionCapabilityError(match)


__all__ = [
    "ActionCapabilityError",
    "ActionCapabilityMatch",
    "CONTROL_ARM_ACTION_REQUIREMENTS",
    "EEF_POSE_WORLD_ACTION",
    "PRIMITIVE_ACTION_LAYOUT",
    "PRIMITIVE_ACTION_REQUIREMENTS",
    "RobotActionRequirements",
    "match_action_capabilities",
    "merge_action_requirements",
    "require_action_capabilities",
    "vla_action_requirements",
]
