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

import copy
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "AgentResult",
    "AgentRuntime",
    "AgentTask",
    "AgentTurn",
    "TokenUsage",
]


def _require_non_negative_int(value: int, *, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")


@dataclass(frozen=True, slots=True)
class TokenUsage:
    """Best-effort token counts for one Generation or a complete trajectory.

    A zero value means that the backend did not report a count; callers must not
    interpret it as proof that a request consumed no tokens.
    """

    prompt_tokens: int = 0
    completion_tokens: int = 0

    def __post_init__(self) -> None:
        _require_non_negative_int(self.prompt_tokens, name="prompt_tokens")
        _require_non_negative_int(self.completion_tokens, name="completion_tokens")

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def __add__(self, other: TokenUsage) -> TokenUsage:
        if not isinstance(other, TokenUsage):
            return NotImplemented
        return TokenUsage(
            prompt_tokens=self.prompt_tokens + other.prompt_tokens,
            completion_tokens=self.completion_tokens + other.completion_tokens,
        )


@dataclass(frozen=True, slots=True)
class AgentTask:
    """One ground-truth-free role invocation.

    ``task_id`` is the stable identity echoed by :class:`AgentResult`.  ``system``
    and ``prompt`` are the initial chat turns.  Metadata is attribution and
    Environment context only; it must not be used to smuggle answer keys into a
    Runtime.
    """

    task_id: str
    system: str
    prompt: str
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.task_id, str) or not self.task_id.strip():
            raise ValueError("task_id must be a non-empty string")
        for name in ("system", "prompt"):
            if not isinstance(getattr(self, name), str):
                raise TypeError(f"{name} must be a string")
        if not isinstance(self.metadata, Mapping):
            raise TypeError("metadata must be a mapping")
        object.__setattr__(self, "metadata", copy.deepcopy(dict(self.metadata)))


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
    usage: TokenUsage = field(default_factory=TokenUsage)

    def __post_init__(self) -> None:
        _require_non_negative_int(self.index, name="index")
        required = ("observation", "reward", "done", "termination_reason", "metadata")
        if any(not hasattr(self.environment_transition, name) for name in required):
            raise TypeError("environment_transition must satisfy the EnvironmentTransition shape")
        if not isinstance(self.usage, TokenUsage):
            raise TypeError("usage must be TokenUsage")


@dataclass(frozen=True, slots=True)
class AgentResult:
    """One task's terminal outcome and complete ordered trajectory."""

    task_id: str
    final_text: str
    turns: tuple[AgentTurn, ...] = ()
    termination_reason: str = "final"
    usage: TokenUsage = field(default_factory=TokenUsage)
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.task_id, str) or not self.task_id.strip():
            raise ValueError("task_id must be a non-empty string")
        if not isinstance(self.final_text, str):
            raise TypeError("final_text must be a string")
        if any(not isinstance(turn, AgentTurn) for turn in self.turns):
            raise TypeError("turns must contain AgentTurn records")
        if not isinstance(self.termination_reason, str) or not self.termination_reason.strip():
            raise ValueError("termination_reason must be a non-empty string")
        if not isinstance(self.usage, TokenUsage):
            raise TypeError("usage must be TokenUsage")
        if not isinstance(self.metadata, Mapping):
            raise TypeError("metadata must be a mapping")
        object.__setattr__(self, "metadata", copy.deepcopy(dict(self.metadata)))

    @property
    def trajectory(self) -> tuple[AgentTurn, ...]:
        """Return the complete trajectory without introducing a duplicate wrapper."""

        return self.turns

    @property
    def tool_calls(self) -> int:
        return sum(_tool_attempted(turn.environment_transition) for turn in self.turns)

    @property
    def tool_failures(self) -> int:
        return sum(_tool_failed(turn.environment_transition) for turn in self.turns)

    @property
    def tool_repairs(self) -> int:
        attempts = [
            _tool_failed(turn.environment_transition)
            for turn in self.turns
            if _tool_attempted(turn.environment_transition)
        ]
        return sum(
            failed and not following_failed
            for failed, following_failed in zip(attempts, attempts[1:], strict=False)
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


def _tool_attempted(transition: Any) -> int:
    return int(transition.metadata.get("tool_request") is not None)


def _tool_failed(transition: Any) -> int:
    return int(
        transition.metadata.get("tool_request") is not None
        and transition.metadata.get("tool_error") is not None
    )
