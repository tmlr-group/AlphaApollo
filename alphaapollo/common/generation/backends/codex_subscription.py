# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Use a logged-in Codex subscription as a text-generation backend."""

from __future__ import annotations

import atexit
import json
import math
import shutil
import tempfile
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from alphaapollo.common.generation.base import (
    BATCH_EXECUTION_CLIENT_CONCURRENT,
    BATCH_EXECUTION_SEQUENTIAL,
    POLICY_SOURCE_REMOTE_ENGINE,
    BackendCapabilities,
    GenerationBackend,
    GenerationError,
    GenerationRequest,
    GenerationResponse,
    with_backend_metadata,
)

CODEX_SDK_VERSION = "0.147.0"
_BASE_INSTRUCTIONS = "Return only the requested response as text. Do not call tools."
_ALLOWED_PROVIDER_OPTIONS = frozenset({"seed", "timeout"})


@dataclass(frozen=True, slots=True)
class CodexTurnOutcome:
    """The small result surface the backend needs from the Codex SDK."""

    content: str | None
    status: str
    usage: Mapping[str, int]


class CodexTurnTransport(Protocol):
    def run(
        self,
        *,
        model: str,
        reasoning_effort: str,
        developer_instructions: str,
        input_text: str,
        cwd: Path,
        timeout_s: float,
    ) -> CodexTurnOutcome: ...


class _OfficialCodexSDKTransport:
    """One long-lived official SDK client, shared by task and reflection calls."""

    def __init__(self) -> None:
        try:
            import openai_codex
            from openai_codex import Codex, CodexConfig
        except ImportError as exc:  # pragma: no cover - optional install concern
            raise ImportError(
                "CodexSubscriptionGenerationBackend requires openai-codex==0.147.0; "
                "install alphaapollo[codex-subscription]"
            ) from exc
        if openai_codex.__version__ != CODEX_SDK_VERSION:
            raise RuntimeError(
                f"openai-codex=={CODEX_SDK_VERSION} is required, got {openai_codex.__version__}"
            )
        installed_cli = shutil.which("codex")
        config = CodexConfig(codex_bin=installed_cli) if installed_cli is not None else None
        self._sdk = Codex(config)

    def close(self) -> None:
        self._sdk.close()

    def run(
        self,
        *,
        model: str,
        reasoning_effort: str,
        developer_instructions: str,
        input_text: str,
        cwd: Path,
        timeout_s: float,
    ) -> CodexTurnOutcome:
        from openai_codex import ApprovalMode, Sandbox

        thread = self._sdk.thread_start(
            approval_mode=ApprovalMode.deny_all,
            base_instructions=_BASE_INSTRUCTIONS,
            cwd=str(cwd),
            developer_instructions=developer_instructions or None,
            ephemeral=True,
            model=model,
            sandbox=Sandbox.read_only,
        )
        turn = thread.turn(
            input_text,
            approval_mode=ApprovalMode.deny_all,
            cwd=str(cwd),
            effort=reasoning_effort,
            model=model,
            sandbox=Sandbox.read_only,
        )
        timed_out = threading.Event()

        def interrupt() -> None:
            timed_out.set()
            try:
                turn.interrupt()
            except Exception:
                pass

        timer = threading.Timer(timeout_s, interrupt)
        timer.daemon = True
        timer.start()
        try:
            result = turn.run()
        finally:
            timer.cancel()
        if timed_out.is_set():
            raise TimeoutError(f"Codex turn exceeded {timeout_s:g} seconds")
        return CodexTurnOutcome(
            content=result.final_response,
            status=str(getattr(result.status, "value", result.status)),
            usage=_usage_mapping(result.usage),
        )


def _usage_mapping(usage: Any) -> dict[str, int]:
    breakdown = getattr(usage, "last", None)
    if breakdown is None:
        return {}
    prompt = _count(getattr(breakdown, "input_tokens", 0))
    cached = _count(getattr(breakdown, "cached_input_tokens", 0))
    completion = _count(getattr(breakdown, "output_tokens", 0))
    return {
        "prompt_tokens": prompt,
        "cached_input_tokens": cached,
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
    }


def _count(value: Any) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else 0


_shared_transport: _OfficialCodexSDKTransport | None = None
_shared_transport_lock = threading.Lock()


def _default_transport() -> CodexTurnTransport:
    global _shared_transport
    with _shared_transport_lock:
        if _shared_transport is None:
            _shared_transport = _OfficialCodexSDKTransport()
        return _shared_transport


def _close_shared_transport() -> None:
    global _shared_transport
    with _shared_transport_lock:
        transport = _shared_transport
        _shared_transport = None
    if transport is not None:
        transport.close()


atexit.register(_close_shared_transport)


@dataclass(frozen=True, slots=True)
class _SerializedMessages:
    developer_instructions: str
    input_text: str


def serialize_codex_messages(messages: Sequence[Mapping[str, Any]]) -> _SerializedMessages:
    """Use direct system/user input when possible; preserve multi-turn history."""

    normalized: list[tuple[str, str]] = []
    for index, message in enumerate(messages):
        role = message.get("role")
        content = message.get("content")
        if role not in {"system", "developer", "user", "assistant", "tool"}:
            raise GenerationError(f"message {index} has unsupported role {role!r}")
        if not isinstance(content, str):
            raise GenerationError(f"message {index} content must be text")
        normalized.append((str(role), content))

    prefix: list[str] = []
    cursor = 0
    while cursor < len(normalized) and normalized[cursor][0] in {"system", "developer"}:
        role, content = normalized[cursor]
        prefix.append(f"[{role}]\n{content}")
        cursor += 1
    if cursor == len(normalized) - 1 and normalized[cursor][0] == "user":
        developer = "\n\n".join(prefix)
        input_text = normalized[cursor][1]
    else:
        developer = ""
        input_text = (
            "Continue this role-tagged conversation with the next assistant response:\n"
            + json.dumps(
                [{"role": role, "content": content} for role, content in normalized],
                ensure_ascii=False,
                separators=(",", ":"),
            )
        )
    return _SerializedMessages(developer, input_text)


class CodexSubscriptionGenerationBackend(GenerationBackend):
    """Thin text-only adapter for Codex-powered task and RSI calls."""

    def __init__(
        self,
        *,
        timeout_s: float = 1200.0,
        max_retries: int = 0,
        max_concurrency: int = 1,
        reasoning_effort: str = "medium",
        transport_factory: Callable[[], CodexTurnTransport] | None = None,
    ) -> None:
        if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)):
            raise TypeError("timeout_s must be a number")
        if not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("timeout_s must be finite and positive")
        if isinstance(max_retries, bool) or not isinstance(max_retries, int) or max_retries < 0:
            raise ValueError("max_retries must be a non-negative integer")
        if (
            isinstance(max_concurrency, bool)
            or not isinstance(max_concurrency, int)
            or max_concurrency < 1
        ):
            raise ValueError("max_concurrency must be a positive integer")
        if reasoning_effort not in {"low", "medium", "high", "xhigh", "max", "ultra"}:
            raise ValueError("invalid reasoning_effort")
        self._timeout_s = float(timeout_s)
        self._max_retries = max_retries
        self._max_concurrency = max_concurrency
        self._reasoning_effort = reasoning_effort
        self._transport_factory = transport_factory or _default_transport
        self._transport: CodexTurnTransport | None = None
        self._transport_lock = threading.Lock()

    @property
    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(
            token_native=False,
            logprobs=False,
            tool_calls=False,
            policy_source=POLICY_SOURCE_REMOTE_ENGINE,
            batch_execution=(
                BATCH_EXECUTION_CLIENT_CONCURRENT
                if self._max_concurrency > 1
                else BATCH_EXECUTION_SEQUENTIAL
            ),
            max_concurrency=self._max_concurrency,
        )

    @property
    def run_identity(self) -> dict[str, Any]:
        return {
            "type": "codex_subscription",
            "reasoning_effort": self._reasoning_effort,
        }

    def _get_transport(self) -> CodexTurnTransport:
        with self._transport_lock:
            if self._transport is None:
                self._transport = self._transport_factory()
            return self._transport

    def _generate_batch(self, requests: Sequence[GenerationRequest]) -> list[GenerationResponse]:
        materialized = list(requests)
        if self._max_concurrency == 1 or len(materialized) <= 1:
            return [self._one(request) for request in materialized]
        with ThreadPoolExecutor(
            max_workers=min(self._max_concurrency, len(materialized)),
            thread_name_prefix="alphaapollo-codex",
        ) as executor:
            futures = [executor.submit(self._one, request) for request in materialized]
            return [future.result() for future in futures]

    def _one(self, request: GenerationRequest) -> GenerationResponse:
        if request.tools or request.tool_choice is not None:
            raise GenerationError("Codex subscription backend does not support requested tools")
        unknown = sorted(set(request.provider_options) - _ALLOWED_PROVIDER_OPTIONS)
        if unknown:
            raise GenerationError(f"unsupported Codex provider_options: {unknown}")
        serialized = serialize_codex_messages(request.messages)
        transport = self._get_transport()
        request_timeout = request.provider_options.get("timeout", self._timeout_s)
        if (
            isinstance(request_timeout, bool)
            or not isinstance(request_timeout, (int, float))
            or not math.isfinite(request_timeout)
            or request_timeout <= 0
        ):
            raise GenerationError("Codex request timeout must be finite and positive")
        timeout_s = min(self._timeout_s, float(request_timeout))
        attempts = 0
        while True:
            attempts += 1
            try:
                with tempfile.TemporaryDirectory(prefix="alphaapollo-codex-") as cwd:
                    outcome = transport.run(
                        model=request.model,
                        reasoning_effort=self._reasoning_effort,
                        developer_instructions=serialized.developer_instructions,
                        input_text=serialized.input_text,
                        cwd=Path(cwd),
                        timeout_s=timeout_s,
                    )
                if outcome.status != "completed":
                    raise RuntimeError(f"Codex status {outcome.status}")
                if not isinstance(outcome.content, str) or not outcome.content.strip():
                    raise RuntimeError("Codex returned no text")
                break
            except Exception as exc:
                if attempts >= self._max_retries + 1:
                    raise GenerationError(
                        f"request {request.request_id!r}: Codex generation failed: {exc}"
                    ) from exc
        response = GenerationResponse(
            request_id=request.request_id,
            group_id=request.group_id,
            sample_id=request.sample_id,
            content=outcome.content,
            finish_reason="stop",
            usage=dict(outcome.usage),
            backend_metadata={
                "backend": "codex_subscription",
                "model": request.model,
                "reasoning_effort": self._reasoning_effort,
            },
        )
        return with_backend_metadata(
            response,
            {
                "logical_dispatches": 1,
                "request_timing": {"completed_monotonic_s": time.monotonic()},
            },
        )


__all__ = [
    "CODEX_SDK_VERSION",
    "CodexSubscriptionGenerationBackend",
    "CodexTurnOutcome",
    "CodexTurnTransport",
    "serialize_codex_messages",
]
