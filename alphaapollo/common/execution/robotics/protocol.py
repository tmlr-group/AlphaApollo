# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Backend-neutral robot execution contract."""

from __future__ import annotations

from collections.abc import Mapping
from inspect import getattr_static
from typing import Any, ClassVar, Final, Literal, Protocol, TypeGuard, runtime_checkable

from alphaapollo.common.execution.robotics.schemas import (
    ActionCapabilityMatch,
    EpisodeResetContext,
    PublicRobotObservation,
    PublicRobotResetResult,
    PublicRobotTransition,
    RobotAction,
    RobotActionCapabilities,
    RobotActionLayout,
    RobotActionRequirements,
    RobotEpisodeStatus,
    RobotGroundedPoint,
    RobotObservation,
    RobotResetResult,
    RobotTask,
    RobotTransition,
)

ROBOT_EPISODE_CAPABILITY: Final[Literal["alphaapollo.robot_episode.v1"]] = (
    "alphaapollo.robot_episode.v1"
)
_ROBOT_EPISODE_MARKER = "_alphaapollo_robot_episode_capability"
_ROBOT_EPISODE_METHODS = ("reset", "observe", "execute", "status", "close")
_ROBOT_INSPECTION_METHODS = ("camera_metadata", "camera_names", "back_project")
_MISSING = object()
EEF_POSE_NAMED_ARMS_ACTION = (
    "eef_pose.named_arms.environment_origin_m.quaternion_xyzw.gripper_closed_bool.v1"
)


class RobotProtocolError(RuntimeError):
    """A backend detected that the requested Episode violates the protocol."""


class RobotEvidenceError(RuntimeError):
    """A backend cannot produce required evidence for the requested Episode."""


@runtime_checkable
class RobotBackend(Protocol):
    """Own robot execution and expose authoritative cumulative episode state.

    Semantic tools call :meth:`execute`; the environment observes the resulting
    episode state through the properties below.  ``steps_used`` is cumulative
    since the latest successful :meth:`reset`, not the delta from the last
    transition.
    """

    def reset(
        self,
        task: RobotTask,
        context: EpisodeResetContext,
    ) -> RobotResetResult: ...

    def observe(self) -> RobotObservation: ...

    def execute(self, action: RobotAction) -> RobotTransition: ...

    def status(self) -> RobotEpisodeStatus: ...

    def close(self) -> None: ...

    @property
    def terminated(self) -> bool: ...

    @property
    def truncated(self) -> bool: ...

    @property
    def success(self) -> bool | None: ...

    @property
    def termination_reason(self) -> str | None: ...

    @property
    def steps_used(self) -> int: ...


def implements_robot_backend(value: object) -> TypeGuard[RobotBackend]:
    """Check backend structure without evaluating live-state properties."""

    members = (
        "reset",
        "observe",
        "execute",
        "status",
        "close",
        "terminated",
        "truncated",
        "success",
        "termination_reason",
        "steps_used",
    )
    return all(getattr_static(value, name, _MISSING) is not _MISSING for name in members)


@runtime_checkable
class RobotGeometryBackend(Protocol):
    """Optional live-scene grounding in the backend's stored image frame.

    A backend that declares a non-identity stored image orientation must also
    publish positive integer camera ``width`` and ``height`` metadata for the
    current observation, so the public Episode can map planner-visible pixels
    without guessing. V1 backends with upright or undeclared orientation may
    omit calibration metadata because their pixel coordinates are unchanged.
    """

    def back_project(
        self,
        *,
        camera: str,
        pixel_x: int,
        pixel_y: int,
    ) -> RobotGroundedPoint: ...


class RobotEpisode(Protocol):
    """Public, episode-bound capability consumed by environments and tools.

    The class-level marker deliberately makes this contract structurally
    disjoint from :class:`RobotBackend`. Runtime Protocol checks compare
    member names rather than signatures, and the two execution surfaces
    otherwise expose the same five method names.
    """

    _alphaapollo_robot_episode_capability: ClassVar[Literal["alphaapollo.robot_episode.v1"]]

    def reset(self) -> PublicRobotResetResult: ...

    def observe(self) -> PublicRobotObservation: ...

    def execute(self, action: RobotAction) -> PublicRobotTransition: ...

    def status(self) -> RobotEpisodeStatus: ...

    def close(self) -> None: ...


class RobotInspectionEpisode(RobotEpisode, Protocol):
    """Optional public inspection using planner-visible image coordinates."""

    def camera_metadata(self) -> Mapping[str, Any]: ...

    def camera_names(self) -> tuple[str, ...]: ...

    def back_project(
        self,
        *,
        camera: str,
        pixel_x: int,
        pixel_y: int,
    ) -> RobotGroundedPoint: ...


def _has_static_callable_member(value: object, name: str) -> bool:
    member = getattr_static(value, name, _MISSING)
    if isinstance(member, (classmethod, staticmethod)):
        member = member.__func__
    return callable(member)


def is_robot_episode(value: object) -> TypeGuard[RobotEpisode]:
    """Recognize an explicit public episode without evaluating descriptors."""

    marker = getattr_static(type(value), _ROBOT_EPISODE_MARKER, _MISSING)
    if type(marker) is not str or marker != ROBOT_EPISODE_CAPABILITY:
        return False
    return all(_has_static_callable_member(value, name) for name in _ROBOT_EPISODE_METHODS)


def is_robot_inspection_episode(value: object) -> TypeGuard[RobotInspectionEpisode]:
    """Recognize the optional public inspection surface without live reads."""

    return is_robot_episode(value) and all(
        _has_static_callable_member(value, name) for name in _ROBOT_INSPECTION_METHODS
    )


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


class ActionCapabilityError(RuntimeError):
    """A stable refusal raised before a consumer issues its first action."""

    def __init__(self, match: ActionCapabilityMatch) -> None:
        if not isinstance(match, ActionCapabilityMatch) or match.compatible:
            raise TypeError("match must be an incompatible ActionCapabilityMatch")
        self.code = match.code
        self.mismatches = match.mismatches
        super().__init__(f"{match.code}: {match.reason}")


def vla_action_requirements(value: object, *, source: str = "vla_act") -> RobotActionRequirements:
    """Read an adapter/provider declaration without making it a required protocol member."""

    layout = getattr(value, "action_layout", None)
    if layout is None:
        return RobotActionRequirements(source=source, declared=False)
    if not isinstance(layout, RobotActionLayout):
        raise TypeError("action_layout must be RobotActionLayout when provided")
    return RobotActionRequirements(source=source, native_layout=layout)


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
    "RobotActionCapabilityProvider",
    "read_robot_action_capabilities",
    "ActionCapabilityError",
    "match_action_capabilities",
    "require_action_capabilities",
    "vla_action_requirements",
    "ROBOT_EPISODE_CAPABILITY",
    "RobotBackend",
    "RobotEpisode",
    "RobotEvidenceError",
    "RobotGeometryBackend",
    "RobotInspectionEpisode",
    "RobotProtocolError",
    "is_robot_episode",
    "is_robot_inspection_episode",
]
