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

"""OpenAI-compatible transport shared by API and Reasoning facades."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

from alphaapollo.common.generation.types import (
    GenerationCandidate,
    GenerationRequest,
    GenerationResponse,
    ToolCallRequest,
)

_STANDARD_REQUEST_KEYS = {
    "model",
    "messages",
    "temperature",
    "max_tokens",
    "n",
    "tools",
    "tool_choice",
}


class GenerationError(RuntimeError):
    """Raised when an API backend cannot return a valid text candidate."""


class OpenAICompatibleBackend:
    """Small synchronous adapter over ``chat.completions.create``.

    The OpenAI package is imported lazily. API credentials are passed directly
    to the client and are not retained or logged by this adapter.
    """

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str = "EMPTY",
        max_retries: int = 3,
        timeout: float = 300.0,
        client_factory: Callable[..., Any] | None = None,
    ) -> None:
        if client_factory is None:
            try:
                from openai import OpenAI
            except ImportError as exc:  # pragma: no cover - installation concern
                raise ImportError(
                    "openai package required for OpenAICompatibleBackend: pip install openai"
                ) from exc
            client_factory = OpenAI

        self._client = client_factory(
            api_key=api_key,
            base_url=base_url,
            max_retries=max_retries,
            timeout=timeout,
        )

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        conflicts = _STANDARD_REQUEST_KEYS.intersection(request.provider_options)
        if conflicts:
            names = ", ".join(sorted(conflicts))
            raise GenerationError(f"provider_options cannot override standard keys: {names}")

        kwargs: dict[str, Any] = {
            "model": request.model,
            "messages": request.messages,
            "temperature": request.sampling.temperature,
            "max_tokens": request.sampling.max_tokens,
            "n": request.sampling.n,
        }
        # Absent tools must stay absent: an empty ``tools`` list is a different
        # request to some providers than no tool surface at all.
        if request.tools:
            kwargs["tools"] = list(request.tools)
            if request.tool_choice is not None:
                kwargs["tool_choice"] = request.tool_choice
        kwargs.update(request.provider_options)

        # Preserve provider exception types for owner adapters. Common validates
        # response shape but does not turn provider/network failures into a
        # lossy universal exception.
        raw_response = self._client.chat.completions.create(**kwargs)

        raw_choices = getattr(raw_response, "choices", None)
        if not raw_choices:
            raise GenerationError("generation response contained no choices")

        candidates: list[GenerationCandidate] = []
        for index, choice in enumerate(raw_choices):
            message = getattr(choice, "message", None)
            content = getattr(message, "content", None)
            reasoning = getattr(message, "reasoning_content", None)
            if reasoning is None:
                reasoning = getattr(message, "reasoning", None)
            reasoning_content = reasoning if isinstance(reasoning, str) else None
            tool_calls = _tool_calls_of(message, index)
            # A structured tool call legitimately carries no prose, so an absent
            # content field is only an error when the choice said nothing at all.
            if content is None and (reasoning_content is not None or tool_calls):
                content = ""
            if not isinstance(content, str):
                raise GenerationError(f"choice {index} contained no text content")
            finish_reason = getattr(choice, "finish_reason", None)
            candidates.append(
                GenerationCandidate(
                    content=content,
                    reasoning_content=reasoning_content,
                    finish_reason=(str(finish_reason) if finish_reason is not None else None),
                    tool_calls=tool_calls,
                )
            )

        return GenerationResponse(
            candidates=tuple(candidates),
            usage=_object_mapping(getattr(raw_response, "usage", None)),
            backend_metadata={
                "response_id": getattr(raw_response, "id", None),
                "model": getattr(raw_response, "model", None),
            },
        )


def _tool_calls_of(message: Any, index: int) -> tuple[ToolCallRequest, ...]:
    """Retain the provider's structured calls verbatim.

    The transport does not decode ``arguments`` or judge how many calls are
    acceptable: the tool ingress owns both, and it already rejects multiple calls
    with a typed parse error. Dropping or merging them here would destroy the
    call identity the agent loop must echo back.
    """
    raw_calls = getattr(message, "tool_calls", None)
    if raw_calls is None:
        return ()
    if isinstance(raw_calls, (str, bytes)) or not isinstance(raw_calls, Sequence):
        raise GenerationError(f"choice {index} returned a malformed tool_calls field")

    calls: list[ToolCallRequest] = []
    for call in raw_calls:
        function = getattr(call, "function", None)
        name = getattr(function, "name", None)
        arguments = getattr(function, "arguments", None)
        call_id = getattr(call, "id", None)
        if not isinstance(call_id, str) or not isinstance(name, str):
            raise GenerationError(f"choice {index} returned a tool call without an id or name")
        if arguments is None:
            arguments = ""
        if not isinstance(arguments, str):
            raise GenerationError(f"choice {index} returned non-string tool call arguments")
        call_type = getattr(call, "type", None)
        calls.append(
            ToolCallRequest(
                id=call_id,
                name=name,
                arguments=arguments,
                type=call_type if isinstance(call_type, str) and call_type.strip() else "function",
            )
        )
    return tuple(calls)


def _object_mapping(value: Any) -> Mapping[str, Any]:
    if value is None:
        return {}
    if isinstance(value, Mapping):
        return dict(value)
    model_dump = getattr(value, "model_dump", None)
    if callable(model_dump):
        dumped = model_dump()
        return dumped if isinstance(dumped, Mapping) else {}
    raw = getattr(value, "__dict__", None)
    return dict(raw) if isinstance(raw, dict) else {}


__all__ = ["GenerationError", "OpenAICompatibleBackend"]
