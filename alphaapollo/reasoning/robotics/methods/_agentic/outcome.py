# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.


"""The Agentic run outcome contract and its validation primitives."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from alphaapollo.common.artifacts.schemas import require_json_value

if TYPE_CHECKING:
    pass


class AgenticRunFailure(RuntimeError):
    """Agent episode failure carrying the JSON evidence completed before it failed."""

    def __init__(self, message: str, *, evidence: Mapping[str, Any]) -> None:
        if not isinstance(message, str) or not message.strip():
            raise ValueError("AgenticRunFailure message must be non-empty")
        self.evidence = MappingProxyType(
            _json_mapping(evidence, path="$.agentic_run_failure.evidence")
        )
        super().__init__(message.strip())


def _non_negative_int(value: object, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


def _positive_int(value: object, *, name: str) -> int:
    normalized = _non_negative_int(value, name=name)
    if normalized == 0:
        raise ValueError(f"{name} must be positive")
    return normalized


def _json_mapping(value: Mapping[str, Any], *, path: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{path} must be a mapping")
    copied = deepcopy(dict(value))
    require_json_value(copied, path=path)
    return copied


@dataclass(frozen=True, slots=True)
class AgenticRunOutcome:
    """Reasoning-independent result of one injected Agent episode runner."""

    termination_reason: str
    usage: Mapping[str, int] = field(default_factory=dict)
    evidence: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.termination_reason, str) or not self.termination_reason.strip():
            raise ValueError("termination_reason must be a non-empty string")
        if not isinstance(self.usage, Mapping):
            raise TypeError("usage must be a mapping")
        usage: dict[str, int] = {}
        for key, value in self.usage.items():
            if not isinstance(key, str) or not key.strip():
                raise ValueError("usage keys must be non-empty strings")
            usage[key] = _non_negative_int(value, name=f"usage.{key}")
        evidence = _json_mapping(self.evidence, path="$.evidence")
        object.__setattr__(self, "termination_reason", self.termination_reason.strip())
        object.__setattr__(self, "usage", MappingProxyType(usage))
        object.__setattr__(self, "evidence", MappingProxyType(evidence))
