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

"""Generation backend lifecycle wrappers, transient retries, and deterministic fake backend."""

from __future__ import annotations

import json
import signal
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from alphaapollo.workflows.setup import lifecycle as lifecycle_resources

# Provider failures worth another attempt: gateway/replica errors, rate limits,
# connection resets and read timeouts (no response, so nothing partial is lost).
_TRANSIENT_STATUS_CODES = frozenset({429, 502, 503, 504})
_RETRY_BASE_S = 5.0
_RETRY_CAP_S = 30.0


@dataclass(frozen=True, slots=True)
class _FakeResponse:
    request_id: str
    group_id: str
    sample_id: int
    content: str
    usage: Mapping[str, int]
    backend_metadata: Mapping[str, Any]
    finish_reason: str = "stop"
    reasoning_content: str | None = None
    tool_calls: tuple[object, ...] = ()


class _FakeBackend:
    """Deterministic GenerationBackend with verifier-aware structured output."""

    def __init__(
        self,
        *,
        verifier_formats: Mapping[str, str],
        text: str | None,
        verdict: str,
        feedback: str,
    ) -> None:
        self._verifier_formats = dict(verifier_formats)
        self._text = text
        self._verdict = verdict
        self._feedback = feedback
        self._closed = False

    def generate_batch(self, requests: Sequence[object]) -> list[_FakeResponse]:
        if self._closed:
            raise RuntimeError("fake backend is closed")
        materialized = _validate_generation_requests(requests)
        responses = [self._generate_one(request) for request in materialized]
        _validate_generation_response_identity(materialized, responses, backend="fake")
        return responses

    def _generate_one(self, request: object) -> _FakeResponse:
        request_id, group_id, sample_id = _generation_identity(request)
        messages = getattr(request, "messages", ())
        system = _message_content(messages, "system")
        prompt = _last_message_content(messages, "user")
        output_format = self._verifier_formats.get(system)
        if output_format == "json":
            content = json.dumps(
                {
                    "verdict": self._verdict,
                    "feedback": self._feedback,
                    "details": {"backend": "fake"},
                },
                ensure_ascii=False,
                sort_keys=True,
            )
        elif output_format == "verdict-line":
            content = f"VERDICT: {self._verdict.upper()}\nFEEDBACK: {self._feedback}"
        else:
            content = self._text if self._text is not None else f"fake response: {prompt}"
        prompt_tokens = sum(len(str(message.get("content", ""))) for message in messages) // 4
        completion_tokens = max(1, len(content) // 4)
        return _FakeResponse(
            request_id=request_id,
            group_id=group_id,
            sample_id=sample_id,
            content=content,
            usage={
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
            backend_metadata={"backend": "fake"},
        )

    def terminate(self, _reason: str = "workflow_shutdown") -> None:
        return None

    def close(self) -> None:
        self._closed = True


def _is_transient_generation_error(error: BaseException) -> bool:
    try:
        import openai
    except ImportError:  # pragma: no cover - only the OpenAI transport raises these
        return False
    if isinstance(error, openai.APIStatusError):
        return error.status_code in _TRANSIENT_STATUS_CODES
    return isinstance(error, openai.APIConnectionError)


def _remaining_clock_s(execution_control: object | None) -> float | None:
    """Seconds left on the run control or the episode's real-time alarm, if any."""

    remaining = []
    if execution_control is not None:
        value = execution_control.remaining_seconds()  # type: ignore[attr-defined]
        if value is not None:
            remaining.append(value)
    # Robotics episodes enforce their wall clock with ITIMER_REAL.
    alarm = signal.getitimer(signal.ITIMER_REAL)[0]
    if alarm > 0:
        remaining.append(alarm)
    return min(remaining) if remaining else None


class _OwnedGenerationBackend:
    """Own a canonical GenerationBackend and its transport client lifecycle.

    With ``transient_retries`` it retries a batch that failed transiently, with
    exponential backoff that never outlasts the remaining run or episode clock,
    and records every retry in each response's ``backend_metadata``.
    """

    def __init__(
        self,
        backend: object,
        *,
        transient_retries: int = 0,
        execution_control: object | None = None,
    ) -> None:
        self._backend = backend
        self._closed = False
        self._transient_retries = transient_retries
        self._execution_control = execution_control

    @property
    def capabilities(self) -> object:
        return self._backend.capabilities  # type: ignore[attr-defined]

    def generate_batch(self, requests: Sequence[object]) -> object:
        if self._closed:
            raise RuntimeError("OpenAI-compatible backend is closed")
        retries: list[dict[str, Any]] = []
        while True:
            try:
                responses = self._backend.generate_batch(requests)  # type: ignore[attr-defined]
                break
            except Exception as error:
                delay = min(_RETRY_CAP_S, _RETRY_BASE_S * 2 ** len(retries))
                remaining = _remaining_clock_s(self._execution_control)
                if (
                    len(retries) >= self._transient_retries
                    or not _is_transient_generation_error(error)
                    or (remaining is not None and delay >= remaining)
                ):
                    if retries:
                        note = f"after transient generation retries: {retries}"
                        if sys.version_info >= (3, 11):
                            error.add_note(note)
                        else:
                            error.__notes__ = [*getattr(error, "__notes__", ()), note]
                    raise
                retries.append(
                    {
                        "retry": len(retries) + 1,
                        "error": type(error).__name__,
                        "status_code": getattr(error, "status_code", None),
                        "backoff_s": delay,
                    }
                )
                time.sleep(delay)
        if not retries:
            return responses
        from alphacore.generation.base import with_backend_metadata

        return [
            with_backend_metadata(response, {"transient_retries": list(retries)})
            for response in responses
        ]

    def terminate(self, reason: str = "workflow_shutdown") -> None:
        terminate = getattr(self._backend, "terminate", None)
        if callable(terminate):
            lifecycle_resources._terminate_resource(terminate, reason=reason)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        close = getattr(self._backend, "close", None)
        if callable(close):
            close()
            return
        client = getattr(self._backend, "_client", None)
        client_close = getattr(client, "close", None)
        if callable(client_close):
            client_close()


def _validate_generation_requests(requests: Sequence[object]) -> tuple[object, ...]:
    if isinstance(requests, (str, bytes)) or not isinstance(requests, Sequence):
        raise TypeError("generation requests must be a sequence")
    materialized = tuple(requests)
    request_ids: set[str] = set()
    sample_ids: set[tuple[str, int]] = set()
    for request in materialized:
        request_id, group_id, sample_id = _generation_identity(request)
        if request_id in request_ids:
            raise RuntimeError(f"duplicate generation request_id {request_id!r}")
        sample_identity = (group_id, sample_id)
        if group_id and sample_identity in sample_ids:
            raise RuntimeError(
                f"duplicate generation sample identity ({group_id!r}, {sample_id!r})"
            )
        request_ids.add(request_id)
        if group_id:
            sample_ids.add(sample_identity)
    return materialized


def _generation_identity(value: object) -> tuple[str, str, int]:
    request_id = getattr(value, "request_id", None)
    group_id = getattr(value, "group_id", None)
    sample_id = getattr(value, "sample_id", None)
    if not isinstance(request_id, str) or not request_id.strip():
        raise RuntimeError("generation request_id must be a non-empty string")
    if not isinstance(group_id, str):
        raise RuntimeError("generation group_id must be a string")
    if isinstance(sample_id, bool) or not isinstance(sample_id, int) or sample_id < 0:
        raise RuntimeError("generation sample_id must be a non-negative int")
    return request_id, group_id, sample_id


def _validate_generation_response_identity(
    requests: Sequence[object],
    responses: Sequence[object],
    *,
    backend: str,
) -> None:
    if len(responses) != len(requests):
        raise RuntimeError(
            f"{backend} backend returned {len(responses)} responses for {len(requests)} requests"
        )
    for index, (request, response) in enumerate(zip(requests, responses, strict=True)):
        expected = _generation_identity(request)
        actual = _generation_identity(response)
        if actual != expected:
            raise RuntimeError(
                f"{backend} backend changed generation identity at index {index}: "
                f"expected {expected!r}, got {actual!r}"
            )


def _message_content(messages: object, role: str) -> str:
    if isinstance(messages, (str, bytes)) or not isinstance(messages, Sequence):
        return ""
    for message in messages:
        if isinstance(message, Mapping) and message.get("role") == role:
            content = message.get("content", "")
            return content if isinstance(content, str) else str(content)
    return ""


def _last_message_content(messages: object, role: str) -> str:
    if isinstance(messages, (str, bytes)) or not isinstance(messages, Sequence):
        return ""
    for message in reversed(messages):
        if isinstance(message, Mapping) and message.get("role") == role:
            content = message.get("content", "")
            return content if isinstance(content, str) else str(content)
    return ""
