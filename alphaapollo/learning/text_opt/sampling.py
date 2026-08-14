"""Product-neutral task and reflection sampling seams for text optimization."""

from __future__ import annotations

import math
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Any, Protocol, runtime_checkable

from alphaapollo.common.generation import (
    GenerationBackend,
    GenerationRequest,
    SamplingOptions,
)


@runtime_checkable
class MessageLLM(Protocol):
    """Lightweight chat seam used only for optimizer reflection calls."""

    def propose(self, messages: list[dict[str, str]]) -> str: ...


class MessageLLMError(RuntimeError):
    """Raised when a reflection backend does not return clean visible text."""


class GenerationMessageLLM:
    """Adapt a common ``GenerationBackend`` to the reflection ``MessageLLM`` seam."""

    def __init__(
        self,
        backend: GenerationBackend,
        *,
        model: str,
        temperature: float,
        max_tokens: int,
        provider_options: Mapping[str, Any] | None = None,
        strip_inline_thinking: bool = False,
        request_timeout_s: float | None = None,
    ) -> None:
        self._backend = backend
        self._model = model
        self._sampling = SamplingOptions(
            temperature=temperature,
            max_tokens=max_tokens,
        )
        self._provider_options = dict(provider_options or {})
        self._strip_inline_thinking = strip_inline_thinking
        if request_timeout_s is not None and (
            isinstance(request_timeout_s, bool)
            or not isinstance(request_timeout_s, (int, float))
            or not math.isfinite(request_timeout_s)
            or request_timeout_s <= 0
        ):
            raise ValueError("request_timeout_s must be finite and positive")
        self._request_timeout_s = (
            float(request_timeout_s) if request_timeout_s is not None else None
        )

    def propose(self, messages: list[dict[str, str]]) -> str:
        return self._propose(messages, timeout_s=self._request_timeout_s)

    def propose_with_timeout(
        self,
        messages: list[dict[str, str]],
        *,
        timeout_s: float,
    ) -> str:
        """Cap one provider request by the remaining run-level deadline."""

        if (
            isinstance(timeout_s, bool)
            or not isinstance(timeout_s, (int, float))
            or not math.isfinite(timeout_s)
            or timeout_s <= 0
        ):
            raise ValueError("timeout_s must be finite and positive")
        effective = float(timeout_s)
        if self._request_timeout_s is not None:
            effective = min(effective, self._request_timeout_s)
        return self._propose(messages, timeout_s=effective)

    def _propose(
        self,
        messages: list[dict[str, str]],
        *,
        timeout_s: float | None,
    ) -> str:
        provider_options = dict(self._provider_options)
        if timeout_s is not None:
            # ``timeout`` is the OpenAI client per-request deadline. It is kept
            # outside ``extra_body`` so it is enforced by the transport rather
            # than forwarded to the model server as a generation parameter.
            provider_options["timeout"] = timeout_s
        response = self._backend.generate(
            GenerationRequest(
                request_id=uuid.uuid4().hex,
                model=self._model,
                messages=messages,
                sampling=self._sampling,
                provider_options=provider_options,
            )
        )
        if response.finish_reason == "length":
            raise MessageLLMError("reflection completion was truncated")
        if response.finish_reason not in (None, "", "stop", "tool_calls"):
            raise MessageLLMError(f"reflection completion stopped with {response.finish_reason}")
        content = response.content
        if self._strip_inline_thinking and "</think>" in content:
            content = content.rsplit("</think>", 1)[1]
        elif self._strip_inline_thinking and content.lstrip().startswith("<think>"):
            raise MessageLLMError("reflection completion has unclosed thinking")
        visible = content.strip()
        if not visible:
            raise MessageLLMError("reflection completion has no visible text")
        return visible


class ProviderOptionsBackend:
    """Attach fixed provider options before forwarding to a common backend."""

    def __init__(
        self,
        backend: GenerationBackend,
        provider_options: Mapping[str, Any],
    ) -> None:
        self._backend = backend
        self._provider_options = dict(provider_options)

    def generate(self, request: GenerationRequest):
        merged = dict(self._provider_options)
        merged.update(request.provider_options)
        return self._backend.generate(replace(request, provider_options=merged))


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
    "GenerationMessageLLM",
    "MessageLLM",
    "MessageLLMError",
    "ProviderOptionsBackend",
    "ProposeTaskSampler",
    "TaskSample",
    "TaskSampler",
    "UnscorableTaskSample",
    "as_task_sampler",
]
