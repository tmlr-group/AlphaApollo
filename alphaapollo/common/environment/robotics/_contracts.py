# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Local mirror of the frozen #252 robotics execution contract.

This module is a *temporary* stand-in for ``alphaapollo.common.execution.robotics``
(owned by @flylemon-boop, see issue #252). It declares only the surface
:class:`RobotEnvironment` needs -- the ``RobotBackend`` protocol and the
task/observation/action/transition value records -- and reuses the shared
``ArtifactRef`` contract. When the canonical execution package lands, delete this
module and import those types from it instead.

The authoritative episode state is exposed as properties on the backend (not only
on ``execute``'s return value) because the environment observes the episode after
every tool call but does not itself call ``execute``: the ``vla_act`` tool owns
``execute``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from alphaapollo.common.artifacts.schemas import ArtifactRef

__all__ = [
    "RobotAction",
    "RobotBackend",
    "RobotObservation",
    "RobotResetResult",
    "RobotTask",
    "RobotTransition",
]


def _nonempty(value: object, *, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _mapping(value: object, *, name: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping")
    return dict(value)


@dataclass(frozen=True, slots=True)
class RobotTask:
    """One backend-resettable manipulation task."""

    task_id: str
    benchmark: str
    instruction: str
    environment_version: str = ""
    backend_metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("task_id", "benchmark", "instruction"):
            _nonempty(getattr(self, name), name=name)
        if not isinstance(self.environment_version, str):
            raise TypeError("environment_version must be a string")
        object.__setattr__(
            self,
            "backend_metadata",
            _mapping(self.backend_metadata, name="backend_metadata"),
        )


@dataclass(frozen=True, slots=True)
class RobotObservation:
    """Transport-independent observation: state plus durable artifact references."""

    state: Any
    artifact_refs: tuple[ArtifactRef, ...] = ()
    timestamp: str = ""
    backend_metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if isinstance(self.artifact_refs, (str, bytes)):
            raise TypeError("artifact_refs must be a sequence of ArtifactRef")
        refs = tuple(self.artifact_refs)
        if any(not isinstance(ref, ArtifactRef) for ref in refs):
            raise TypeError("artifact_refs must contain ArtifactRef values")
        if not isinstance(self.timestamp, str):
            raise TypeError("timestamp must be a string")
        object.__setattr__(self, "artifact_refs", refs)
        object.__setattr__(
            self,
            "backend_metadata",
            _mapping(self.backend_metadata, name="backend_metadata"),
        )


@dataclass(frozen=True, slots=True)
class RobotAction:
    """One robot action; ``kind`` names the provider-neutral semantic primitive."""

    kind: str
    arguments: Mapping[str, Any] = field(default_factory=dict)
    provenance: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _nonempty(self.kind, name="kind")
        object.__setattr__(self, "arguments", _mapping(self.arguments, name="arguments"))
        object.__setattr__(self, "provenance", _mapping(self.provenance, name="provenance"))


@dataclass(frozen=True, slots=True)
class RobotTransition:
    """Backend result after applying one action: updated observation and episode state."""

    observation: RobotObservation
    steps_used: int = 0
    terminated: bool = False
    truncated: bool = False
    success: bool | None = None
    termination_reason: str | None = None
    info: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.observation, RobotObservation):
            raise TypeError("observation must be RobotObservation")
        if (
            isinstance(self.steps_used, bool)
            or not isinstance(self.steps_used, int)
            or self.steps_used < 0
        ):
            raise ValueError("steps_used must be a non-negative integer")
        if not isinstance(self.terminated, bool) or not isinstance(self.truncated, bool):
            raise TypeError("terminated and truncated must be bools")
        if self.success is not None and not isinstance(self.success, bool):
            raise TypeError("success must be a bool when provided")
        if self.termination_reason is not None and not isinstance(self.termination_reason, str):
            raise TypeError("termination_reason must be a string when provided")
        object.__setattr__(self, "info", _mapping(self.info, name="info"))

    @property
    def done(self) -> bool:
        return self.terminated or self.truncated


@dataclass(frozen=True, slots=True)
class RobotResetResult:
    """The initial observation plus backend reset metadata."""

    observation: RobotObservation
    info: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.observation, RobotObservation):
            raise TypeError("observation must be RobotObservation")
        object.__setattr__(self, "info", _mapping(self.info, name="info"))


@runtime_checkable
class RobotBackend(Protocol):
    """Backend-neutral episode seam the environment drives.

    ``execute`` is exercised by tools (``vla_act``), not by the environment; the
    environment reads the authoritative episode state through the properties.
    """

    def reset(self, task: RobotTask) -> RobotResetResult: ...

    def observe(self) -> RobotObservation: ...

    def execute(self, action: RobotAction) -> RobotTransition: ...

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
