"""Prompt-task sampling contracts and compatibility message-model exports."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from alphahebe.search.sampling import (
    BATCH_EXECUTION_SEQUENTIAL,
    BatchMessageLLM,
    MessageLLM,
    MessageLLMError,
    MessageLLMResult,
)


@dataclass(frozen=True, slots=True)
class TaskSample:
    """A task completion plus auditable outcome fields supplied by composition."""

    completion: str
    termination_reason: str = "final"
    trajectory_location: str | None = None
    usage: Mapping[str, int] = field(default_factory=dict)
    tool_exchanges: tuple[Mapping[str, Any], ...] = ()
    runtime_result: Any | None = field(default=None, repr=False, compare=False)


@runtime_checkable
class TaskSampler(Protocol):
    def sample(self, system_prompt: str, problem: str) -> TaskSample: ...


class UnscorableTaskSample(RuntimeError):
    """Raised after persisting a task result that is not clean enough to score."""

    def __init__(self, reason: str, trajectory_location: str) -> None:
        super().__init__(f"task sample is not scoreable: {reason}")
        self.reason = reason
        self.trajectory_location = trajectory_location


class ProposeTaskSampler:
    """Compatibility adapter for deterministic unit fakes exposing ``propose``."""

    def __init__(self, llm: MessageLLM) -> None:
        self._llm = llm

    def sample(self, system_prompt: str, problem: str) -> TaskSample:
        completion = self._llm.propose(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": problem},
            ]
        )
        return TaskSample(completion=completion)


def as_task_sampler(value: TaskSampler | MessageLLM) -> TaskSampler:
    """Accept a runtime sampler or adapt a small ``propose`` fake for tests."""

    if isinstance(value, TaskSampler):
        return value
    if isinstance(value, MessageLLM):
        return ProposeTaskSampler(value)
    raise TypeError("task model must implement sample() or propose()")


__all__ = [
    "BatchMessageLLM",
    "BATCH_EXECUTION_SEQUENTIAL",
    "MessageLLM",
    "MessageLLMError",
    "MessageLLMResult",
    "ProposeTaskSampler",
    "TaskSample",
    "TaskSampler",
    "UnscorableTaskSample",
    "as_task_sampler",
]
