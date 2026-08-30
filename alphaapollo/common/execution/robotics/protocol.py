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
    EpisodeResetContext,
    PublicRobotObservation,
    PublicRobotResetResult,
    PublicRobotTransition,
    RobotAction,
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


__all__ = [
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
