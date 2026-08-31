"""Product-neutral task and reflection sampling seams for text optimization."""

from __future__ import annotations

import hashlib
import json
import math
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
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


@runtime_checkable
class BatchMessageLLM(MessageLLM, Protocol):
    """Optional ordered batch extension for reflection transports."""

    def propose_batch(
        self,
        messages: Sequence[list[dict[str, str]]],
    ) -> list[str]: ...


class MessageLLMError(RuntimeError):
    """Raised when a reflection backend does not return clean visible text."""


@dataclass(frozen=True, slots=True)
class MessageLLMResult:
    """Visible optimizer text plus its transport identity and observations."""

    text: str
    request_id: str
    backend_metadata: Mapping[str, Any] = field(default_factory=dict)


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

    @property
    def capabilities(self):  # noqa: ANN201 - common generation contract is forwarded
        return self._backend.capabilities

    def propose_batch(
        self,
        messages: Sequence[list[dict[str, str]]],
    ) -> list[str]:
        return self._propose_batch(messages, timeout_s=self._request_timeout_s)

    def propose_with_timeout(
        self,
        messages: list[dict[str, str]],
        *,
        timeout_s: float,
    ) -> str:
        """Cap one provider request by the remaining run-level deadline."""

        effective = self._effective_timeout(timeout_s)
        return self._propose(messages, timeout_s=effective)

    def propose_batch_with_timeout(
        self,
        messages: Sequence[list[dict[str, str]]],
        *,
        timeout_s: float,
    ) -> list[str]:
        """Cap every request in one provider batch by the run-level deadline."""

        effective = self._effective_timeout(timeout_s)
        return self._propose_batch(messages, timeout_s=effective)

    def _propose(
        self,
        messages: list[dict[str, str]],
        *,
        timeout_s: float | None,
    ) -> str:
        return self._propose_observed(messages, timeout_s=timeout_s).text

    def _propose_batch(
        self,
        messages: Sequence[list[dict[str, str]]],
        *,
        timeout_s: float | None,
    ) -> list[str]:
        return [
            result.text for result in self._propose_batch_observed(messages, timeout_s=timeout_s)
        ]

    def propose_observed_with_timeout(
        self,
        messages: list[dict[str, str]],
        *,
        timeout_s: float,
    ) -> MessageLLMResult:
        """Return visible text together with client-observable transport facts."""

        return self._propose_observed(messages, timeout_s=self._effective_timeout(timeout_s))

    def propose_batch_observed_with_timeout(
        self,
        messages: Sequence[list[dict[str, str]]],
        *,
        timeout_s: float,
    ) -> list[MessageLLMResult]:
        """Observed ordered batch form used by concurrency-safe budget accounting."""

        return self._propose_batch_observed(
            messages,
            timeout_s=self._effective_timeout(timeout_s),
        )

    def _propose_observed(
        self,
        messages: list[dict[str, str]],
        *,
        timeout_s: float | None,
    ) -> MessageLLMResult:
        response = self._backend.generate(self._request(messages, timeout_s=timeout_s))
        return MessageLLMResult(
            text=self._visible_text(response),
            request_id=response.request_id,
            backend_metadata=dict(response.backend_metadata),
        )

    def _propose_batch_observed(
        self,
        messages: Sequence[list[dict[str, str]]],
        *,
        timeout_s: float | None,
    ) -> list[MessageLLMResult]:
        requests = [self._request(item, timeout_s=timeout_s) for item in messages]
        if not requests:
            return []
        responses = list(self._backend.generate_batch(requests))
        if len(responses) != len(requests):
            raise MessageLLMError(
                f"reflection batch returned {len(responses)} responses for {len(requests)} requests"
            )
        return [
            MessageLLMResult(
                text=self._visible_text(response),
                request_id=response.request_id,
                backend_metadata=dict(response.backend_metadata),
            )
            for response in responses
        ]

    def _request(
        self,
        messages: list[dict[str, str]],
        *,
        timeout_s: float | None,
    ) -> GenerationRequest:
        provider_options = dict(self._provider_options)
        if timeout_s is not None:
            # This transport option is enforced by the client rather than sent
            # to the model server as a generation parameter.
            provider_options["timeout"] = timeout_s
        return GenerationRequest(
            request_id=uuid.uuid4().hex,
            model=self._model,
            messages=messages,
            sampling=self._sampling,
            provider_options=provider_options,
        )

    def _effective_timeout(self, timeout_s: float) -> float:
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
        return effective

    def _visible_text(self, response: Any) -> str:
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

    @property
    def run_identity(self) -> dict[str, Any]:
        """Return non-secret result-affecting model settings for resume identity."""

        capabilities = getattr(self._backend, "capabilities", None)
        return {
            "model": self._model,
            "temperature": self._sampling.temperature,
            "max_tokens": self._sampling.max_tokens,
            "top_p": self._sampling.top_p,
            "strip_inline_thinking": self._strip_inline_thinking,
            "request_timeout_s": self._request_timeout_s,
            "provider_options_sha256": _identity_digest(self._provider_options),
            "backend": getattr(
                self._backend,
                "run_identity",
                {"type": f"{type(self._backend).__module__}.{type(self._backend).__qualname__}"},
            ),
            "backend_capabilities": (
                asdict(capabilities) if capabilities is not None else "UNKNOWN"
            ),
        }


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

    @property
    def capabilities(self):  # noqa: ANN201 - exact backend capability type is forwarded
        return self._backend.capabilities

    @property
    def run_identity(self) -> dict[str, Any]:
        return {
            "backend": getattr(
                self._backend,
                "run_identity",
                {"type": f"{type(self._backend).__module__}.{type(self._backend).__qualname__}"},
            ),
            "provider_options_sha256": _identity_digest(self._provider_options),
        }

    def generate_batch(self, requests: Sequence[GenerationRequest]):
        bound = []
        for request in requests:
            merged = dict(self._provider_options)
            merged.update(request.provider_options)
            bound.append(replace(request, provider_options=merged))
        return self._backend.generate_batch(bound)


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


def _identity_digest(value: Any) -> str:
    try:
        payload = json.dumps(
            value,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        )
    except (TypeError, ValueError) as exc:
        raise TypeError("generation run identity requires deterministic JSON options") from exc
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


__all__ = [
    "BatchMessageLLM",
    "GenerationMessageLLM",
    "MessageLLM",
    "MessageLLMError",
    "MessageLLMResult",
    "ProviderOptionsBackend",
    "ProposeTaskSampler",
    "TaskSample",
    "TaskSampler",
    "UnscorableTaskSample",
    "as_task_sampler",
]
