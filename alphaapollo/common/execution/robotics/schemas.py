# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Transport-independent records exchanged with robot execution backends."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

from alphaapollo.common.artifacts.schemas import require_json_value


def _non_empty(value: object, *, path: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{path} must be a non-empty string")
    return value


def _json_mapping(value: Mapping[str, Any], *, path: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{path} must be a mapping")
    copied = deepcopy(dict(value))
    require_json_value(copied, path=path)
    return copied


def _freeze_json(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze_json(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(_freeze_json(item) for item in value)
    return value


def _thaw_json(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _thaw_json(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_thaw_json(item) for item in value]
    return deepcopy(value)


def _freeze_mapping(value: Mapping[str, Any], *, path: str) -> Mapping[str, Any]:
    return _freeze_json(_json_mapping(value, path=path))


def _freeze_refs(
    values: Sequence[Mapping[str, Any]],
) -> tuple[Mapping[str, Any], ...]:
    if isinstance(values, (str, bytes, bytearray)) or not isinstance(values, Sequence):
        raise TypeError("$.artifact_refs must be a sequence of mappings")
    return tuple(
        _freeze_mapping(value, path=f"$.artifact_refs[{index}]")
        for index, value in enumerate(values)
    )


@dataclass(frozen=True, slots=True)
class RobotTask:
    """One prepared benchmark task passed to a robot backend."""

    task_id: str
    benchmark: str
    instruction: str
    environment_version: str
    backend_metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("task_id", "benchmark", "instruction", "environment_version"):
            object.__setattr__(self, name, _non_empty(getattr(self, name), path=f"$.{name}"))
        object.__setattr__(
            self,
            "backend_metadata",
            _freeze_mapping(self.backend_metadata, path="$.backend_metadata"),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "benchmark": self.benchmark,
            "instruction": self.instruction,
            "environment_version": self.environment_version,
            "backend_metadata": _thaw_json(self.backend_metadata),
        }


@dataclass(frozen=True, slots=True)
class RobotObservation:
    """One backend observation with transport-independent artifact references."""

    state: Mapping[str, Any]
    timestamp: str
    artifact_refs: tuple[Mapping[str, Any], ...] = ()
    backend_metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "state", _freeze_mapping(self.state, path="$.state"))
        object.__setattr__(self, "timestamp", _non_empty(self.timestamp, path="$.timestamp"))
        object.__setattr__(self, "artifact_refs", _freeze_refs(self.artifact_refs))
        object.__setattr__(
            self,
            "backend_metadata",
            _freeze_mapping(self.backend_metadata, path="$.backend_metadata"),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "state": _thaw_json(self.state),
            "artifact_refs": [_thaw_json(ref) for ref in self.artifact_refs],
            "timestamp": self.timestamp,
            "backend_metadata": _thaw_json(self.backend_metadata),
        }


@dataclass(frozen=True, slots=True)
class RobotAction:
    """One backend-neutral action with provider provenance."""

    kind: str
    arguments: Mapping[str, Any] = field(default_factory=dict)
    provenance: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "kind", _non_empty(self.kind, path="$.kind"))
        object.__setattr__(
            self,
            "arguments",
            _freeze_mapping(self.arguments, path="$.arguments"),
        )
        object.__setattr__(
            self,
            "provenance",
            _freeze_mapping(self.provenance, path="$.provenance"),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "arguments": _thaw_json(self.arguments),
            "provenance": _thaw_json(self.provenance),
        }


@dataclass(frozen=True, slots=True)
class RobotResetResult:
    """Initial observation and backend provenance returned by ``reset``."""

    observation: RobotObservation
    info: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.observation, RobotObservation):
            raise TypeError("observation must be a RobotObservation")
        object.__setattr__(self, "info", _freeze_mapping(self.info, path="$.info"))

    def to_dict(self) -> dict[str, Any]:
        return {
            "observation": self.observation.to_dict(),
            "info": _thaw_json(self.info),
        }


@dataclass(frozen=True, slots=True)
class RobotTransition:
    """Authoritative backend result of executing one robot action."""

    observation: RobotObservation
    steps_used: int
    terminated: bool
    truncated: bool
    success: bool
    termination_reason: str | None = None
    info: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.observation, RobotObservation):
            raise TypeError("observation must be a RobotObservation")
        if isinstance(self.steps_used, bool) or not isinstance(self.steps_used, int):
            raise TypeError("steps_used must be an int")
        if self.steps_used < 0:
            raise ValueError("steps_used must be non-negative")
        for name in ("terminated", "truncated", "success"):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be a bool")
        if self.success and not self.done:
            raise ValueError("success requires a terminal transition")
        if self.done and self.termination_reason is None:
            raise ValueError("a terminal transition requires termination_reason")
        if not self.done and self.termination_reason is not None:
            raise ValueError("a non-terminal transition cannot have termination_reason")
        if self.termination_reason is not None:
            object.__setattr__(
                self,
                "termination_reason",
                _non_empty(self.termination_reason, path="$.termination_reason"),
            )
        object.__setattr__(self, "info", _freeze_mapping(self.info, path="$.info"))

    @property
    def done(self) -> bool:
        """Return whether the backend ended the episode for any reason."""

        return self.terminated or self.truncated

    def to_dict(self) -> dict[str, Any]:
        return {
            "observation": self.observation.to_dict(),
            "steps_used": self.steps_used,
            "terminated": self.terminated,
            "truncated": self.truncated,
            "success": self.success,
            "termination_reason": self.termination_reason,
            "info": _thaw_json(self.info),
        }


__all__ = [
    "RobotAction",
    "RobotObservation",
    "RobotResetResult",
    "RobotTask",
    "RobotTransition",
]
