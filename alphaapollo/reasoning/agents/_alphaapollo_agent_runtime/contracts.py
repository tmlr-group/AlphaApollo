# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Protocols, immutable transition records, and boundary validators for native runtime."""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, is_dataclass
from typing import Any, Protocol, runtime_checkable

from alphaapollo.reasoning._immutable import _freeze_json_mapping
from alphaapollo.reasoning.agents.agent_runtime import AgentTask
from alphaapollo.reasoning.agents.environment_lifecycle import (
    EnvironmentInitialization,
    normalize_environment_init,
)

# Preserve the existing private test/debugging name while shared lifecycle code
# owns the implementation.
_EnvironmentInit = EnvironmentInitialization
_normalize_init = normalize_environment_init


@runtime_checkable
class _GenerationBatch(Protocol):
    """Structural subset of Common ``GenerationBackend`` consumed here."""

    def generate_batch(self, requests: Sequence[Any]) -> Sequence[Any]: ...


@runtime_checkable
class EnvironmentProjector(Protocol):
    """Environment-owned Generation interaction boundary.

    ``project_response`` may inspect structured tool calls and choose the
    Environment action.  ``continuation_messages`` owns the inverse projection
    from the response plus transition back to model input, including exact tool
    call ID echoing.  Runtime treats both return values as opaque structures.
    """

    def project_response(self, response: Any) -> Any: ...

    def continuation_messages(
        self, response: Any, transition: Any
    ) -> Sequence[Mapping[str, Any]]: ...


@runtime_checkable
class _EnvironmentBatch(Protocol):
    def init(self, tasks: Sequence[AgentTask]) -> Sequence[Any]: ...

    def step(
        self,
        actions: Sequence[Any | None],
        active_mask: Sequence[bool],
    ) -> Sequence[Any | None]: ...

    def terminate(self, active_mask: Sequence[bool], reason: str) -> None: ...

    def close(self) -> None: ...


@runtime_checkable
class _EnvironmentProjectionSource(Protocol):
    """Optional batch hook for selecting a slot's Environment projector."""

    def projector(self, slot_index: int) -> EnvironmentProjector: ...


@dataclass(frozen=True, slots=True)
class _EnvironmentTransition:
    """Canonical lossless-enough projection of a legacy ``Env`` mapping."""

    observation: Any
    reward: float
    done: bool
    success: bool | None = None
    response_format_valid: bool = True
    env_action_valid: bool = True
    termination_reason: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)
    previous_observation: Any | None = None
    raw_observation: Any | None = None
    executed_action: Any | None = None

    @property
    def action_valid(self) -> bool:
        return self.response_format_valid and self.env_action_valid

    def __post_init__(self) -> None:
        if not isinstance(self.done, bool):
            raise TypeError("Environment transition done must be a bool")
        reward = _transition_reward(self.reward)
        if self.success is not None and not isinstance(self.success, bool):
            raise TypeError("Environment transition success must be a bool when provided")
        if not self.done and self.success is not None:
            raise ValueError("success is defined only for terminal Environment transitions")
        for name in ("response_format_valid", "env_action_valid"):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"Environment transition {name} must be a bool")
        if self.done:
            if not isinstance(self.termination_reason, str) or not self.termination_reason.strip():
                raise ValueError("terminal Environment transitions require a termination reason")
        elif self.termination_reason is not None:
            raise ValueError(
                "non-terminal Environment transitions cannot have a termination reason"
            )
        if not isinstance(self.metadata, Mapping):
            raise TypeError("Environment transition metadata must be a mapping")
        object.__setattr__(self, "reward", reward)
        object.__setattr__(
            self,
            "metadata",
            _freeze_json_mapping(self.metadata, where="Environment transition metadata"),
        )


def _close_best_effort(resource: Any) -> None:
    """Release a rejected resource without hiding its contract error."""

    try:
        close = getattr(resource, "close", None)
        if callable(close):
            close()
    except Exception:
        pass


def _require_projector(value: Any) -> EnvironmentProjector:
    if not isinstance(value, EnvironmentProjector):
        raise TypeError(
            "Environment projector must expose project_response() and continuation_messages()"
        )
    return value


def _require_finite_number(value: Any, *, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be finite")


def _validate_tasks(tasks: Sequence[AgentTask]) -> tuple[AgentTask, ...]:
    if isinstance(tasks, (str, bytes)) or not isinstance(tasks, Sequence):
        raise TypeError("tasks must be a sequence of AgentTask records")
    result = tuple(tasks)
    if any(not isinstance(task, AgentTask) for task in result):
        raise TypeError("tasks must contain AgentTask records")
    task_ids = [task.task_id for task in result]
    if len(set(task_ids)) != len(task_ids):
        raise ValueError("task_id values must be unique within one run_batch call")
    return result


def _normalize_transition(result: Any) -> _EnvironmentTransition:
    """Project an Environment transition through one strict compatibility adapter.

    Current Environments return either the legacy mapping contract or an object
    record matching ``EnvironmentTransition``.  Runtime never retains either
    object directly: both paths validate every lifecycle field and produce the
    same private transition record.  Once every Environment returns the
    canonical transition record, this adapter can be replaced by an exact
    canonical type check at this single boundary.
    """

    if result is None:
        raise RuntimeError("active Environment slot returned no transition")
    if isinstance(result, _EnvironmentTransition):
        return result
    if is_dataclass(result) and not isinstance(result, type):
        return _adapt_transition_record(result)
    if isinstance(result, Mapping):
        return _adapt_legacy_transition(result)
    return _adapt_transition_record(result)


def _adapt_legacy_transition(result: Mapping[str, Any]) -> _EnvironmentTransition:
    """Validate and convert the one supported legacy mapping contract."""

    try:
        observation = result["observations"]
        reward = result["reward"]
        done = result["done"]
    except KeyError as exc:
        raise TypeError("legacy Environment transition is malformed") from exc
    metadata_value = result.get("metadata")
    metadata_value = {} if metadata_value is None else metadata_value
    if not isinstance(metadata_value, Mapping):
        raise TypeError("Environment transition metadata must be a mapping")
    metadata = copy.deepcopy(dict(metadata_value))
    termination_reason = metadata.get("termination_reason")
    if done and not termination_reason:
        termination_reason = "completed"
    return _EnvironmentTransition(
        observation=copy.deepcopy(observation),
        reward=reward,
        done=done,
        success=metadata.get("success"),
        response_format_valid=metadata.get("response_format_valid", True),
        env_action_valid=metadata.get("env_action_valid", True),
        termination_reason=termination_reason,
        metadata=metadata,
        previous_observation=metadata.get("previous_observation"),
        raw_observation=metadata.get("raw_observation"),
        executed_action=metadata.get("executed_action"),
    )


def _adapt_transition_record(result: Any) -> _EnvironmentTransition:
    """Strictly adapt the current object record without retaining a duck type."""

    if isinstance(result, type) or not is_dataclass(result):
        raise TypeError("Environment step must return a typed transition record or legacy mapping")
    required = (
        "observation",
        "reward",
        "done",
        "success",
        "response_format_valid",
        "env_action_valid",
        "termination_reason",
        "metadata",
    )
    missing = [name for name in required if not hasattr(result, name)]
    if missing:
        raise TypeError("Environment transition record is missing field(s): " + ", ".join(missing))
    return _EnvironmentTransition(
        observation=copy.deepcopy(result.observation),
        reward=result.reward,
        done=result.done,
        success=result.success,
        response_format_valid=result.response_format_valid,
        env_action_valid=result.env_action_valid,
        termination_reason=result.termination_reason,
        metadata=result.metadata,
        previous_observation=copy.deepcopy(getattr(result, "previous_observation", None)),
        raw_observation=copy.deepcopy(getattr(result, "raw_observation", None)),
        executed_action=copy.deepcopy(getattr(result, "executed_action", None)),
    )


def _transition_reward(value: Any) -> float:
    if isinstance(value, (bool, str, bytes)):
        raise TypeError("Environment transition reward must be a finite number")
    try:
        reward = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise TypeError("Environment transition reward must be a finite number") from exc
    if not math.isfinite(reward):
        raise ValueError("Environment transition reward must be finite")
    return reward


def _normalize_messages(messages: Any) -> tuple[Mapping[str, Any], ...]:
    if isinstance(messages, (str, bytes)) or not isinstance(messages, Sequence):
        raise TypeError("Environment continuation_messages must return a sequence of mappings")
    result: list[Mapping[str, Any]] = []
    for message in messages:
        if not isinstance(message, Mapping):
            raise TypeError("Environment continuation messages must be mappings")
        result.append(copy.deepcopy(dict(message)))
    return tuple(result)
