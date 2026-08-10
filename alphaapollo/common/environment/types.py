# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Task-agnostic values exchanged by AlphaApollo environments."""

from __future__ import annotations

import copy
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True, slots=True)
class EnvironmentContext:
    """Resolved input required to initialize one environment episode."""

    session_id: str
    actor: str
    task_id: str | None = None
    branch_id: str = "main"
    round_index: int = 0
    seed: int | None = None
    system_prompt: str = ""
    user_prompt: str = ""
    task_payload: dict[str, Any] = field(default_factory=dict)
    environment_config: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("session_id", "actor", "branch_id"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        if self.task_id is not None and not isinstance(self.task_id, str):
            raise TypeError("task_id must be a string when provided")
        if (
            isinstance(self.round_index, bool)
            or not isinstance(self.round_index, int)
            or self.round_index < 0
        ):
            raise ValueError("round_index must be a non-negative integer")
        if self.seed is not None and (
            isinstance(self.seed, bool) or not isinstance(self.seed, int)
        ):
            raise TypeError("seed must be an integer when provided")
        for name in ("system_prompt", "user_prompt"):
            if not isinstance(getattr(self, name), str):
                raise TypeError(f"{name} must be a string")
        for name in ("task_payload", "environment_config", "metadata"):
            value = getattr(self, name)
            if not isinstance(value, dict):
                raise TypeError(f"{name} must be a dict")
            object.__setattr__(self, name, copy.deepcopy(value))


@dataclass(frozen=True, slots=True)
class EnvironmentInitResult:
    """Initial observation and public metadata for one episode."""

    observation: Any
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.metadata, dict):
            raise TypeError("metadata must be a dict")
        object.__setattr__(self, "metadata", copy.deepcopy(self.metadata))

    def __iter__(self) -> Iterator[Any]:
        """Preserve tuple unpacking at the current Runtime boundary."""

        yield self.observation
        yield self.metadata


@dataclass(frozen=True, slots=True)
class EnvironmentTransition(Mapping[str, Any]):
    """One raw environment transition, before Learning assigns credit."""

    observation: Any
    reward: float
    done: bool
    success: bool | None = None
    response_format_valid: bool = True
    env_action_valid: bool = True
    termination_reason: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.done, bool):
            raise TypeError("done must be a bool")
        if self.done and not self.termination_reason:
            raise ValueError("terminal transitions require termination_reason")
        if not self.done and self.termination_reason is not None:
            raise ValueError("non-terminal transitions cannot have termination_reason")
        if not self.done and self.success is not None:
            raise ValueError("success is defined only for terminal transitions")
        if self.success is not None and not isinstance(self.success, bool):
            raise TypeError("success must be a bool when provided")
        if not isinstance(self.metadata, dict):
            raise TypeError("metadata must be a dict")
        object.__setattr__(self, "reward", float(self.reward))
        object.__setattr__(self, "metadata", copy.deepcopy(self.metadata))

    @property
    def action_valid(self) -> bool:
        """Backward-compatible combined validity flag."""

        return self.response_format_valid and self.env_action_valid

    def to_legacy_output(self) -> dict[str, Any]:
        """Project the canonical transition onto the current Runtime Env seam."""

        metadata = copy.deepcopy(self.metadata)
        metadata.update(
            success=self.success,
            response_format_valid=self.response_format_valid,
            env_action_valid=self.env_action_valid,
            action_valid=self.action_valid,
            termination_reason=self.termination_reason,
        )
        return {
            "observations": self.observation,
            "reward": self.reward,
            "done": self.done,
            "metadata": metadata,
        }

    def __getitem__(self, key: str) -> Any:
        return self.to_legacy_output()[key]

    def __iter__(self) -> Iterator[str]:
        return iter(("observations", "reward", "done", "metadata"))

    def __len__(self) -> int:
        return 4


__all__ = ["EnvironmentContext", "EnvironmentInitResult", "EnvironmentTransition"]
