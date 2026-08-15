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

"""Stable contracts for complete Reasoning agent trajectories.

An :class:`AgentRuntime` owns the model-to-Environment loop for one configured
agent role.  Its primary operation is batched: one input task produces one
ordered :class:`AgentResult`, and every :class:`AgentTurn` retains the complete
single-generation request/response and the Environment transition that followed
it.  Durable persistence is deliberately outside this in-process contract.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from alphaapollo.reasoning._immutable import _freeze_json_mapping

__all__ = [
    "AgentResult",
    "AgentRuntime",
    "AgentTask",
    "AgentTurn",
]


def _require_non_negative_int(value: int, *, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")


def _validate_transition_shape(value: Any) -> None:
    """Validate the stable transition facts retained by a public ``AgentTurn``."""

    required = ("observation", "reward", "done", "termination_reason", "metadata")
    if any(not hasattr(value, name) for name in required):
        raise TypeError(
            "environment_transition must satisfy the EnvironmentTransition shape"
        )
    if not isinstance(value.done, bool):
        raise TypeError("environment_transition.done must be a bool")
    reward = value.reward
    if isinstance(reward, (bool, str, bytes)):
        raise TypeError("environment_transition.reward must be a finite number")
    try:
        normalized_reward = float(reward)
    except (TypeError, ValueError, OverflowError) as exc:
        raise TypeError(
            "environment_transition.reward must be a finite number"
        ) from exc
    if not math.isfinite(normalized_reward):
        raise ValueError("environment_transition.reward must be finite")
    reason = value.termination_reason
    if value.done:
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError(
                "terminal environment transitions require a termination reason"
            )
    elif reason is not None:
        raise ValueError(
            "non-terminal environment transitions cannot have a termination reason"
        )
    if not isinstance(value.metadata, Mapping):
        raise TypeError("environment_transition.metadata must be a mapping")


@dataclass(frozen=True, slots=True)
class AgentTask:
    """One ground-truth-free role invocation.

    ``task_id`` is the stable identity echoed by :class:`AgentResult`. ``system``
    and ``prompt`` are the initial chat turns. Model routing, Workflow branch,
    round, sample, seed, and granted tool names are explicit policy fields; an
    empty ``tools`` tuple grants no tools, regardless of which schemas the Runtime
    has available. Environment payload and seed are explicit inputs that are
    passed to ``Environment.init`` but never echoed into ``AgentResult.metadata``.
    General metadata remains ground-truth-free attribution context.
    """

    task_id: str
    system: str
    prompt: str
    model: str | None = None
    routing_key: str = ""
    tools: tuple[str, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)
    branch_id: str = "main"
    round_index: int = 0
    sample_id: int = 0
    sampling_seed: int | None = None
    environment_slot: int = 0
    environment_seed: int | None = None
    environment_payload: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.task_id, str) or not self.task_id.strip():
            raise ValueError("task_id must be a non-empty string")
        for name in ("system", "prompt"):
            if not isinstance(getattr(self, name), str):
                raise TypeError(f"{name} must be a string")
        if self.model is not None and (
            not isinstance(self.model, str) or not self.model.strip()
        ):
            raise ValueError("model must be a non-empty string when provided")
        if not isinstance(self.routing_key, str):
            raise TypeError("routing_key must be a string")
        if not isinstance(self.branch_id, str) or not self.branch_id.strip():
            raise ValueError("branch_id must be a non-empty string")
        _require_non_negative_int(self.round_index, name="round_index")
        _require_non_negative_int(self.sample_id, name="sample_id")
        if self.sampling_seed is not None and (
            isinstance(self.sampling_seed, bool)
            or not isinstance(self.sampling_seed, int)
        ):
            raise TypeError("sampling_seed must be an integer when provided")
        _require_non_negative_int(self.environment_slot, name="environment_slot")
        if self.environment_seed is not None and (
            isinstance(self.environment_seed, bool)
            or not isinstance(self.environment_seed, int)
        ):
            raise TypeError("environment_seed must be an integer when provided")
        if isinstance(self.tools, (str, bytes)) or not isinstance(self.tools, Sequence):
            raise TypeError("tools must be a sequence of names")
        tools = tuple(self.tools)
        if any(not isinstance(tool, str) or not tool.strip() for tool in tools):
            raise ValueError("tools must contain non-empty strings")
        if len(set(tools)) != len(tools):
            raise ValueError("tools must not contain duplicate names")
        if not isinstance(self.metadata, Mapping):
            raise TypeError("metadata must be a mapping")
        if not isinstance(self.environment_payload, Mapping):
            raise TypeError("environment_payload must be a mapping")
        object.__setattr__(self, "tools", tools)
        object.__setattr__(
            self,
            "metadata",
            _freeze_json_mapping(self.metadata, where="metadata"),
        )
        object.__setattr__(
            self,
            "environment_payload",
            _freeze_json_mapping(
                self.environment_payload,
                where="environment_payload",
            ),
        )


@dataclass(frozen=True, slots=True)
class AgentTurn:
    """One complete ``Generation -> Environment`` trajectory step.

    The request and response are intentionally retained as the concrete objects
    exchanged with the injected Generation backend.  This avoids reducing token
    traces, tool calls, provider metadata, or future backend-specific provenance
    to a lossy text-only record.  ``environment_transition`` is normalized to the
    canonical current Common value even when a legacy ``Env`` was adapted.
    """

    index: int
    generation_request: Any
    generation_response: Any
    environment_transition: Any

    def __post_init__(self) -> None:
        _require_non_negative_int(self.index, name="index")
        _validate_transition_shape(self.environment_transition)


@dataclass(frozen=True, slots=True)
class AgentResult:
    """One task's terminal outcome, immutable metadata, and ordered trajectory."""

    task_id: str
    final_text: str
    turns: tuple[AgentTurn, ...] = ()
    termination_reason: str = "final"
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.task_id, str) or not self.task_id.strip():
            raise ValueError("task_id must be a non-empty string")
        if not isinstance(self.final_text, str):
            raise TypeError("final_text must be a string")
        turns = tuple(self.turns)
        if any(not isinstance(turn, AgentTurn) for turn in turns):
            raise TypeError("turns must contain AgentTurn records")
        if tuple(turn.index for turn in turns) != tuple(range(len(turns))):
            raise ValueError("turn indices must be contiguous and start at zero")
        if (
            not isinstance(self.termination_reason, str)
            or not self.termination_reason.strip()
        ):
            raise ValueError("termination_reason must be a non-empty string")
        if not isinstance(self.metadata, Mapping):
            raise TypeError("metadata must be a mapping")
        object.__setattr__(self, "turns", turns)
        object.__setattr__(
            self,
            "metadata",
            _freeze_json_mapping(self.metadata, where="metadata"),
        )


class AgentRuntime(ABC):
    """Interface implemented by AlphaApollo-managed and external agent runtimes."""

    @abstractmethod
    def run_batch(self, tasks: Sequence[AgentTask]) -> list[AgentResult]:
        """Run one complete trajectory per task, preserving input order."""

    def run(self, task: AgentTask) -> AgentResult:
        """Batch-size-one convenience operation with the same validation semantics."""

        if not isinstance(task, AgentTask):
            raise TypeError("task must be AgentTask")
        results = self.run_batch((task,))
        if len(results) != 1:
            raise RuntimeError(
                f"run_batch returned {len(results)} results for one task; expected exactly one"
            )
        result = results[0]
        if not isinstance(result, AgentResult):
            raise TypeError("run_batch must return AgentResult records")
        if result.task_id != task.task_id:
            raise RuntimeError(
                f"run_batch returned task_id {result.task_id!r}; expected {task.task_id!r}"
            )
        return result
