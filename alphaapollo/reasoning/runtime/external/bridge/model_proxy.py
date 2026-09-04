# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Host-owned model access for isolated external agents.

The sandbox gets an authenticated task-socket descriptor and this closed,
language-neutral protocol.  The trusted host freezes the provider, model, and
logical endpoint identity and owns credentials, retry policy, provider clients,
and error mapping.  A client can send only bounded text/image messages; there
is deliberately no escape hatch for a URL, key, header, retry count, or opaque
provider body.

``ModelProviderHandler`` is the dependency-injection seam for the bounded-content
provider adapter.  Version 1 remains intentionally *not* a lossless OpenAI
Responses transport: it has no tool schemas, tool choice, reasoning controls,
previous-response identity, or provider stream-event passthrough.

The separately scoped Responses v2 authority is re-exported here from
``responses_model_proxy``.  It preserves reviewed raw HTTP/SSE bytes and uses
distinct version, scope, frame kinds, descriptor names, and request types.
Version 1 and version 2 frames are never accepted by the other's endpoint.
Neither protocol implements an agent loop.
"""

from __future__ import annotations

import base64
import binascii
import math
import queue
import re
import secrets
import threading
import time
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, TypeAlias

from alphaapollo.common.environment.model_content import (
    MAX_MODEL_CONTENT_BLOCKS,
    MAX_MODEL_INLINE_IMAGE_DATA_CHARS,
    MAX_MODEL_PROJECTED_CONTENT_CHARS,
)
from alphaapollo.reasoning.runtime.external.bridge.responses_model_proxy import (
    RESPONSES_MODEL_BODY_KIND,
    RESPONSES_MODEL_CANCEL_KIND,
    RESPONSES_MODEL_CANCELLED_KIND,
    RESPONSES_MODEL_END_KIND,
    RESPONSES_MODEL_ERROR_KIND,
    RESPONSES_MODEL_PROXY_DESCRIPTOR_NAME,
    RESPONSES_MODEL_PROXY_PROTOCOL_SCOPE,
    RESPONSES_MODEL_PROXY_PROTOCOL_VERSION,
    RESPONSES_MODEL_PROXY_SOCKET_NAME,
    RESPONSES_MODEL_REQUEST_KIND,
    RESPONSES_MODEL_START_KIND,
    FixedHttpResponsesTransport,
    HostResponsesModelProxy,
    ResponsesFunctionTool,
    ResponsesModelProxyError,
    ResponsesModelProxyFatalError,
    ResponsesModelProxyLimits,
    ResponsesModelProxyProtocolError,
    ResponsesUpstreamRequest,
    ResponsesUpstreamResponse,
    ResponsesUpstreamTransport,
)
from alphaapollo.reasoning.runtime.external.bridge.task_socket import (
    AuthenticatedTaskSocketClient,
    AuthenticatedTaskSocketServer,
)

__all__ = [
    "MODEL_PROXY_DESCRIPTOR_NAME",
    "MODEL_PROXY_SOCKET_NAME",
    "PROTOCOL_SCOPE",
    "PROTOCOL_VERSION",
    "RESPONSES_MODEL_BODY_KIND",
    "RESPONSES_MODEL_CANCEL_KIND",
    "RESPONSES_MODEL_CANCELLED_KIND",
    "RESPONSES_MODEL_END_KIND",
    "RESPONSES_MODEL_ERROR_KIND",
    "RESPONSES_MODEL_PROXY_DESCRIPTOR_NAME",
    "RESPONSES_MODEL_PROXY_PROTOCOL_SCOPE",
    "RESPONSES_MODEL_PROXY_PROTOCOL_VERSION",
    "RESPONSES_MODEL_PROXY_SOCKET_NAME",
    "RESPONSES_MODEL_REQUEST_KIND",
    "RESPONSES_MODEL_START_KIND",
    "FixedHttpResponsesTransport",
    "HostResponsesModelProxy",
    "HostModelProxy",
    "ModelImageContent",
    "ModelMessage",
    "ModelProviderError",
    "ModelProviderHandler",
    "ModelProxyCancelledError",
    "ModelProxyChunkEvent",
    "ModelProxyCompleteEvent",
    "ModelProxyErrorEvent",
    "ModelProxyHostError",
    "ModelProxyIdentity",
    "ModelProxyProtocolError",
    "ModelProxyRemoteError",
    "ModelProxyRequest",
    "ModelProxyResult",
    "ModelTextContent",
    "ModelTokenUsage",
    "ResponsesFunctionTool",
    "ResponsesModelProxyError",
    "ResponsesModelProxyFatalError",
    "ResponsesModelProxyLimits",
    "ResponsesModelProxyProtocolError",
    "ResponsesUpstreamRequest",
    "ResponsesUpstreamResponse",
    "ResponsesUpstreamTransport",
    "ProviderChunk",
    "ProviderComplete",
    "SandboxModelProxyClient",
]

MODEL_PROXY_DESCRIPTOR_NAME = ".alphaapollo-model.json"
MODEL_PROXY_SOCKET_NAME = ".alphaapollo-model.sock"
PROTOCOL_VERSION = 1
PROTOCOL_SCOPE = "bounded-text-image-content"

_MAX_FRAME_BYTES = MAX_MODEL_PROJECTED_CONTENT_CHARS + 1024 * 1024
_MAX_MESSAGES = 256
_MAX_REQUESTS_PER_EPISODE = 4096
_MAX_CONCURRENT_REQUESTS = 1
_PROVIDER_QUEUE_MAX_EVENTS = 4
_MAX_ID_BYTES = 512
_MAX_IDENTITY_BYTES = 512
_MAX_FINISH_REASON_BYTES = 128
_MAX_TIMEOUT_S = 60 * 60
_CANCEL_RETRY_S = 0.2
_POLL_S = 0.01
_IMAGE_MIME_PATTERN = re.compile(r"image/[A-Za-z0-9.+-]+")
_ENDPOINT_IDENTITY_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,255}")
_REQUEST_ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,255}")
_MESSAGE_ROLES = frozenset({"system", "user", "assistant", "tool"})
_FATAL_PROXY_CODES = frozenset(
    {
        "provider_cleanup_incomplete",
        "provider_handler_failed",
        "provider_protocol_error",
        "response_too_large",
        "client_disconnected",
        "delivery_failed",
    }
)

_PROVIDER_ERRORS: dict[str, tuple[str, str, bool]] = {
    "authentication": (
        "provider_authentication_failed",
        "The host model provider rejected its credential",
        False,
    ),
    "invalid_request": (
        "provider_rejected_request",
        "The host model provider rejected the model request",
        False,
    ),
    "quota": (
        "provider_quota_exhausted",
        "The host model provider quota is exhausted",
        False,
    ),
    "rate_limited": (
        "provider_rate_limited",
        "The host model provider is rate limited",
        True,
    ),
    "unavailable": (
        "provider_unavailable",
        "The host model provider is temporarily unavailable",
        True,
    ),
}


class ModelProxyProtocolError(ValueError):
    """The model-proxy peer violated the closed wire contract."""


class ModelProxyCancelledError(RuntimeError):
    """A client-side cancellation was already set before a request began."""


class ModelProxyRemoteError(RuntimeError):
    """A validated terminal error returned by the trusted model proxy."""

    def __init__(
        self,
        *,
        request_id: str,
        code: str,
        message: str,
        retryable: bool,
    ) -> None:
        self.request_id = request_id
        self.code = code
        self.retryable = retryable
        super().__init__(f"model proxy request {request_id!r} failed ({code}): {message}")


class ModelProviderError(RuntimeError):
    """Classify a provider failure without carrying its possibly-secret text.

    ``kind`` is intentionally closed.  The proxy, not the provider adapter or
    sandbox client, decides the public code, message, and retry behavior.
    """

    def __init__(self, kind: str) -> None:
        if kind not in _PROVIDER_ERRORS:
            raise ValueError(f"unsupported model provider error kind: {kind!r}")
        self.kind = kind
        super().__init__("host model provider failed")


@dataclass(frozen=True, slots=True)
class ModelProxyIdentity:
    """The public, stable model route frozen for one Episode."""

    provider: str
    model: str
    endpoint_identity: str

    def __post_init__(self) -> None:
        _require_public_identity(self.provider, "provider")
        _require_public_identity(self.model, "model")
        if (
            not isinstance(self.endpoint_identity, str)
            or _ENDPOINT_IDENTITY_PATTERN.fullmatch(self.endpoint_identity) is None
        ):
            raise ValueError("endpoint_identity must be an opaque public label, not a URL or path")

    def as_record(self) -> dict[str, str]:
        return {
            "provider": self.provider,
            "model": self.model,
            "endpoint_identity": self.endpoint_identity,
        }

    @classmethod
    def from_record(cls, value: Any) -> ModelProxyIdentity:
        if not isinstance(value, Mapping):
            raise ModelProxyProtocolError("model identity must be an object")
        if set(value) != {"provider", "model", "endpoint_identity"}:
            raise ModelProxyProtocolError("model identity fields do not match the protocol")
        try:
            return cls(
                provider=value["provider"],
                model=value["model"],
                endpoint_identity=value["endpoint_identity"],
            )
        except (TypeError, ValueError) as exc:
            raise ModelProxyProtocolError("model identity is invalid") from exc


@dataclass(frozen=True, slots=True)
class ModelTextContent:
    text: str

    def __post_init__(self) -> None:
        if not isinstance(self.text, str):
            raise TypeError("model text content must be a string")

    def as_record(self) -> dict[str, str]:
        return {"type": "text", "text": self.text}


@dataclass(frozen=True, slots=True)
class ModelImageContent:
    data: str
    mime_type: str

    def __post_init__(self) -> None:
        if (
            not isinstance(self.mime_type, str)
            or _IMAGE_MIME_PATTERN.fullmatch(self.mime_type) is None
        ):
            raise ValueError("model image content must have an image MIME type")
        if not isinstance(self.data, str) or not self.data:
            raise ValueError("model image content must contain base64 data")
        if len(self.data) > MAX_MODEL_INLINE_IMAGE_DATA_CHARS:
            raise ValueError("model image content exceeds the inline size limit")
        try:
            decoded = base64.b64decode(self.data, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise ValueError("model image content contains invalid base64 data") from exc
        if not decoded:
            raise ValueError("model image content is empty")

    def as_record(self) -> dict[str, str]:
        return {"type": "image", "data": self.data, "mime_type": self.mime_type}


ModelContentBlock: TypeAlias = ModelTextContent | ModelImageContent


@dataclass(frozen=True, slots=True)
class ModelMessage:
    role: str
    content: Sequence[ModelContentBlock | Mapping[str, Any]]

    def __post_init__(self) -> None:
        if self.role not in _MESSAGE_ROLES:
            raise ValueError(f"model message role must be one of {sorted(_MESSAGE_ROLES)}")
        blocks = _content_blocks(self.content)
        object.__setattr__(self, "content", blocks)

    def as_record(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "content": [block.as_record() for block in self.content],
        }


@dataclass(frozen=True, slots=True)
class ModelTokenUsage:
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None

    def __post_init__(self) -> None:
        for name in ("input_tokens", "output_tokens", "total_tokens"):
            value = getattr(self, name)
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or value < 0
            ):
                raise ValueError(f"{name} must be a non-negative int or None")

    def as_record(self) -> dict[str, int | None]:
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
        }

    @classmethod
    def from_record(cls, value: Any) -> ModelTokenUsage:
        if not isinstance(value, Mapping):
            raise ModelProxyProtocolError("model usage must be an object")
        if set(value) != {"input_tokens", "output_tokens", "total_tokens"}:
            raise ModelProxyProtocolError("model usage fields do not match the protocol")
        try:
            return cls(
                input_tokens=value["input_tokens"],
                output_tokens=value["output_tokens"],
                total_tokens=value["total_tokens"],
            )
        except (TypeError, ValueError) as exc:
            raise ModelProxyProtocolError("model usage is invalid") from exc


@dataclass(frozen=True, slots=True)
class ModelProxyRequest:
    """One bounded-content request delivered only to the trusted provider handler.

    This is not a complete projection of an upstream Codex Responses request.
    In particular, callers must not use it while dropping tools, tool choice,
    reasoning, continuation identity, or provider-specific stream events.
    """

    episode_id: str
    request_id: str
    identity: ModelProxyIdentity
    messages: Sequence[ModelMessage | Mapping[str, Any]]
    stream: bool
    timeout_s: float

    def __post_init__(self) -> None:
        _require_id(self.episode_id, "episode_id")
        _require_id(self.request_id, "request_id")
        if not isinstance(self.identity, ModelProxyIdentity):
            raise TypeError("identity must be a ModelProxyIdentity")
        normalized = _messages(self.messages)
        object.__setattr__(self, "messages", normalized)
        if not isinstance(self.stream, bool):
            raise TypeError("stream must be a bool")
        object.__setattr__(self, "timeout_s", _timeout_seconds(self.timeout_s))


@dataclass(frozen=True, slots=True)
class ProviderChunk:
    """One trusted provider chunk before request/sequence framing is applied."""

    content: Sequence[ModelContentBlock | Mapping[str, Any]]

    def __post_init__(self) -> None:
        object.__setattr__(self, "content", _content_blocks(self.content))


@dataclass(frozen=True, slots=True)
class ProviderComplete:
    """Trusted provider completion metadata; absence is synthesized as ``stop``."""

    finish_reason: str | None = "stop"
    usage: ModelTokenUsage = ModelTokenUsage()

    def __post_init__(self) -> None:
        _validate_finish_reason(self.finish_reason)
        if not isinstance(self.usage, ModelTokenUsage):
            raise TypeError("provider completion usage must be ModelTokenUsage")


ProviderEvent: TypeAlias = ProviderChunk | ProviderComplete


class ModelProviderHandler(Protocol):
    """Host-only provider seam; implementations retain clients and credentials."""

    def generate(
        self,
        request: ModelProxyRequest,
        cancel: threading.Event,
    ) -> Iterable[ProviderEvent]:
        """Yield provider chunks and optionally one final completion."""


@dataclass(frozen=True, slots=True)
class ModelProxyChunkEvent:
    request_id: str
    sequence: int
    content: tuple[ModelContentBlock, ...]


@dataclass(frozen=True, slots=True)
class ModelProxyCompleteEvent:
    request_id: str
    sequence: int
    finish_reason: str | None
    usage: ModelTokenUsage


@dataclass(frozen=True, slots=True)
class ModelProxyErrorEvent:
    request_id: str
    sequence: int
    code: str
    message: str
    retryable: bool


ModelProxyEvent: TypeAlias = ModelProxyChunkEvent | ModelProxyCompleteEvent | ModelProxyErrorEvent


@dataclass(frozen=True, slots=True)
class ModelProxyResult:
    request_id: str
    content: tuple[ModelContentBlock, ...]
    finish_reason: str | None
    usage: ModelTokenUsage


@dataclass(frozen=True, slots=True)
class ModelProxyHostError:
    """A secret-free host audit record; original provider text is never retained."""

    request_id: str
    code: str


@dataclass(slots=True)
class _RequestState:
    cancel: threading.Event


@dataclass(frozen=True, slots=True)
class _AttemptFailure:
    error: BaseException


class _ProviderOutputTooLargeError(RuntimeError):
    """The provider crossed the host-owned aggregate response boundary."""


class _TerminalFailure(Exception):
    def __init__(self, code: str, message: str, *, retryable: bool = False) -> None:
        self.code = code
        self.safe_message = message
        self.retryable = retryable
        super().__init__(message)


_ATTEMPT_DONE = object()


class HostModelProxy:
    """Own one Episode's fixed model route, provider lifecycle, and UDS server."""

    def __init__(
        self,
        *,
        episode_id: str,
        descriptor_path: Path | str,
        identity: ModelProxyIdentity,
        provider_handler: ModelProviderHandler | Callable[..., Iterable[ProviderEvent]],
        request_timeout_s: float,
        max_attempts: int = 3,
        retry_backoff_s: float = 0.0,
        socket_path: Path | str | None = None,
        public_socket_path: Path | str | None = None,
        close_timeout_s: float = 2.0,
    ) -> None:
        _require_id(episode_id, "episode_id")
        if not isinstance(identity, ModelProxyIdentity):
            raise TypeError("identity must be a ModelProxyIdentity")
        if not callable(provider_handler) and not callable(
            getattr(provider_handler, "generate", None)
        ):
            raise TypeError("provider_handler must be callable or expose generate()")
        timeout_s = _timeout_seconds(request_timeout_s)
        if isinstance(max_attempts, bool) or not isinstance(max_attempts, int) or max_attempts < 1:
            raise ValueError("max_attempts must be a positive int")
        backoff_s = _non_negative_seconds(retry_backoff_s, "retry_backoff_s")
        provider_cleanup_timeout_s = _positive_seconds(close_timeout_s, "close_timeout_s")

        self._episode_id = episode_id
        self._identity = identity
        self._provider_handler = provider_handler
        self._request_timeout_s = timeout_s
        self._timeout_ms = _timeout_milliseconds(timeout_s)
        self._max_attempts = max_attempts
        self._retry_backoff_s = backoff_s
        self._provider_cleanup_timeout_s = provider_cleanup_timeout_s
        self._state_lock = threading.Lock()
        self._attempts_changed = threading.Condition(self._state_lock)
        self._active: dict[str, _RequestState] = {}
        self._seen: set[str] = set()
        self._attempts: set[threading.Thread] = set()
        self._errors: list[ModelProxyHostError] = []
        self._sealed_reason: str | None = None
        self._close_lock = threading.Lock()
        self._closed = False
        self._cleanup_complete = False
        self._provider_close_attempted = False
        self._provider_close_failure: str | None = None
        descriptor = Path(descriptor_path).absolute()
        actual_socket_path = (
            Path(socket_path).absolute()
            if socket_path is not None
            else descriptor.with_name(MODEL_PROXY_SOCKET_NAME)
        )
        try:
            self._server = AuthenticatedTaskSocketServer(
                episode_id=episode_id,
                descriptor_path=descriptor,
                socket_path=actual_socket_path,
                public_socket_path=public_socket_path,
                handler_factory=lambda: _ModelProxyConnection(self),
                max_message_bytes=_MAX_FRAME_BYTES,
                close_timeout_s=close_timeout_s,
            )
        except BaseException:
            _close_provider_bounded(provider_handler, provider_cleanup_timeout_s)
            raise

    @property
    def identity(self) -> ModelProxyIdentity:
        return self._identity

    @property
    def descriptor_path(self) -> Path:
        """Return trusted orchestration material; never include it in run metadata."""

        return self._server.descriptor_path

    @property
    def socket_path(self) -> Path:
        """Return the host inode for an explicit sandbox bind mount."""

        return self._server.socket_path

    @property
    def metadata(self) -> dict[str, Any]:
        """Return the complete safe public identity and policy projection."""

        return {
            "protocol_version": PROTOCOL_VERSION,
            "protocol_scope": PROTOCOL_SCOPE,
            "episode_id": self._episode_id,
            "identity": self._identity.as_record(),
            "request_timeout_ms": self._timeout_ms,
            "max_attempts": self._max_attempts,
            "max_concurrent_requests": _MAX_CONCURRENT_REQUESTS,
            "max_content_blocks": MAX_MODEL_CONTENT_BLOCKS,
            "max_content_chars": MAX_MODEL_PROJECTED_CONTENT_CHARS,
        }

    @property
    def errors(self) -> tuple[ModelProxyHostError, ...]:
        with self._state_lock:
            return tuple(self._errors)

    @property
    def rejected_authentications(self) -> int:
        return self._server.rejected_authentications

    @property
    def is_alive(self) -> bool:
        return not self._closed and self._server.is_alive

    def close(self) -> None:
        """Idempotently revoke the socket and prove provider attempts stopped.

        Provider ``close()`` is called only after every tracked handler thread
        has exited.  An adapter that ignores cancellation makes cleanup fail
        loudly; it is never raced with provider close and never reported as a
        successful Episode teardown.
        """

        with self._close_lock:
            if self._cleanup_complete:
                return
            with self._state_lock:
                self._closed = True
                states = tuple(self._active.values())
            for state in states:
                state.cancel.set()
            failures: list[str] = []
            try:
                self._server.close()
            except BaseException:  # noqa: BLE001 - cleanup records only a safe code
                failures.append("task_socket_close_failed")

            attempts_stopped = self._wait_for_attempts(self._provider_cleanup_timeout_s)
            if not attempts_stopped:
                failures.append("provider_cleanup_incomplete")
            elif not self._provider_close_attempted:
                self._provider_close_attempted = True
                self._provider_close_failure = _close_provider_bounded(
                    self._provider_handler,
                    self._provider_cleanup_timeout_s,
                )
            if self._provider_close_failure is not None:
                failures.append(self._provider_close_failure)

            for code in dict.fromkeys(failures):
                self._record_error("close", code)
            if failures:
                primary = (
                    "provider_cleanup_incomplete"
                    if "provider_cleanup_incomplete" in failures
                    else failures[0]
                )
                raise RuntimeError(f"model proxy cleanup incomplete ({primary})") from None
            self._cleanup_complete = True

    def __enter__(self) -> HostModelProxy:
        return self

    def __exit__(self, _exc_type: object, _exc: object, _traceback: object) -> bool:
        self.close()
        return False

    def _parse_request(self, message: Mapping[str, Any]) -> ModelProxyRequest:
        expected = {
            "version",
            "kind",
            "episode_id",
            "identity",
            "request_id",
            "stream",
            "timeout_ms",
            "messages",
        }
        if set(message) != expected:
            raise _TerminalFailure(
                "invalid_request",
                "Model proxy request fields do not match the protocol",
            )
        if message.get("version") != PROTOCOL_VERSION or message.get("kind") != "generate":
            raise _TerminalFailure(
                "protocol_mismatch",
                "Model proxy protocol version or operation is unsupported",
            )
        episode_id = message.get("episode_id")
        if not isinstance(episode_id, str) or not secrets.compare_digest(
            episode_id, self._episode_id
        ):
            raise _TerminalFailure(
                "episode_mismatch",
                "Model proxy request belongs to another Episode",
            )
        try:
            identity = ModelProxyIdentity.from_record(message.get("identity"))
        except ModelProxyProtocolError as exc:
            raise _TerminalFailure("invalid_request", "Model proxy identity is invalid") from exc
        if identity != self._identity:
            raise _TerminalFailure(
                "identity_mismatch",
                "Model proxy provider/model/endpoint identity does not match the Episode",
            )
        request_id = _wire_request_id(message.get("request_id"))
        timeout_ms = message.get("timeout_ms")
        if timeout_ms != self._timeout_ms:
            raise _TerminalFailure(
                "timeout_mismatch",
                "Model proxy timeout does not match the Episode policy",
            )
        try:
            return ModelProxyRequest(
                episode_id=self._episode_id,
                request_id=request_id,
                identity=self._identity,
                messages=_messages_from_wire(message.get("messages")),
                stream=message.get("stream"),
                timeout_s=self._request_timeout_s,
            )
        except (TypeError, ValueError, ModelProxyProtocolError) as exc:
            raise _TerminalFailure(
                "invalid_request",
                "Model proxy request content is malformed or exceeds its bounds",
            ) from exc

    def _reserve(self, request_id: str) -> _RequestState:
        with self._state_lock:
            if self._closed:
                raise _TerminalFailure("proxy_closed", "Model proxy is closed")
            if self._sealed_reason is not None:
                raise _TerminalFailure(
                    "proxy_failed",
                    "Model proxy was sealed after a fatal provider failure",
                )
            if request_id in self._seen:
                raise _TerminalFailure(
                    "duplicate_request",
                    "Model proxy request_id was already used in this Episode",
                )
            if len(self._active) >= _MAX_CONCURRENT_REQUESTS:
                raise _TerminalFailure(
                    "request_in_progress",
                    "Model proxy Episode already has an active model request",
                )
            if len(self._seen) >= _MAX_REQUESTS_PER_EPISODE:
                raise _TerminalFailure(
                    "request_limit_exhausted",
                    "Model proxy Episode request limit is exhausted",
                )
            state = _RequestState(cancel=threading.Event())
            self._seen.add(request_id)
            self._active[request_id] = state
            return state

    def _finish(self, request_id: str, state: _RequestState) -> None:
        with self._state_lock:
            if self._active.get(request_id) is state:
                self._active.pop(request_id, None)

    def _cancel(self, request_id: str) -> str:
        with self._state_lock:
            state = self._active.get(request_id)
            if state is not None:
                state.cancel.set()
                return "cancel_requested"
            return "request_already_terminal" if request_id in self._seen else "unknown_request"

    def _record_error(self, request_id: str, code: str) -> None:
        with self._state_lock:
            self._errors.append(ModelProxyHostError(request_id=request_id, code=code))
            if code in _FATAL_PROXY_CODES and self._sealed_reason is None:
                self._sealed_reason = code

    def _start_attempt(
        self,
        request: ModelProxyRequest,
        state: _RequestState,
        output: queue.Queue[ProviderEvent | _AttemptFailure | object],
    ) -> threading.Thread | None:
        thread = threading.Thread(
            target=self._run_tracked_attempt,
            args=(request, state.cancel, output),
            name="alphaapollo-model-provider",
            daemon=True,
        )
        with self._attempts_changed:
            # This shares the same lock as close(): a reserved request cannot
            # start using credentials after teardown has begun.
            if self._closed or state.cancel.is_set():
                return None
            self._attempts.add(thread)
            try:
                thread.start()
            except BaseException:
                self._attempts.discard(thread)
                self._attempts_changed.notify_all()
                raise
        return thread

    def _run_tracked_attempt(
        self,
        request: ModelProxyRequest,
        cancel: threading.Event,
        output: queue.Queue[ProviderEvent | _AttemptFailure | object],
    ) -> None:
        try:
            _run_provider_attempt(self._provider_handler, request, cancel, output)
        finally:
            with self._attempts_changed:
                self._attempts.discard(threading.current_thread())
                self._attempts_changed.notify_all()

    def _join_attempt(self, thread: threading.Thread) -> bool:
        thread.join(timeout=self._provider_cleanup_timeout_s)
        return not thread.is_alive()

    def _wait_for_attempts(self, timeout_s: float) -> bool:
        deadline = time.monotonic() + timeout_s
        with self._attempts_changed:
            while self._attempts:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._attempts_changed.wait(remaining)
            return True

    def _stop_attempt(
        self,
        thread: threading.Thread,
        state: _RequestState,
        failure: _TerminalFailure,
    ) -> None:
        state.cancel.set()
        if not self._join_attempt(thread):
            raise _TerminalFailure(
                "provider_cleanup_incomplete",
                "Host model provider did not stop after cancellation",
            )
        raise failure

    def _provider_events(
        self,
        request: ModelProxyRequest,
        state: _RequestState,
    ) -> Iterator[ProviderEvent]:
        deadline = time.monotonic() + request.timeout_s
        made_progress = False
        current_thread: threading.Thread | None = None
        try:
            for attempt in range(1, self._max_attempts + 1):
                attempt_queue: queue.Queue[ProviderEvent | _AttemptFailure | object] = queue.Queue(
                    maxsize=_PROVIDER_QUEUE_MAX_EVENTS
                )
                thread = self._start_attempt(request, state, attempt_queue)
                current_thread = thread
                if thread is None:
                    raise _TerminalFailure(
                        "request_cancelled",
                        "Model proxy request was cancelled",
                    )
                retry = False
                while True:
                    if state.cancel.is_set():
                        self._stop_attempt(
                            thread,
                            state,
                            _TerminalFailure(
                                "request_cancelled",
                                "Model proxy request was cancelled",
                            ),
                        )
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        self._stop_attempt(
                            thread,
                            state,
                            _TerminalFailure(
                                "request_timeout",
                                "Model proxy request exceeded its Episode timeout",
                            ),
                        )
                    try:
                        item = attempt_queue.get(timeout=min(_POLL_S, remaining))
                    except queue.Empty:
                        continue
                    # Cancellation can make a cooperative provider finish between
                    # the pre-wait check and this dequeue.  It still wins over the
                    # resulting end-of-stream marker; otherwise a cancelled request
                    # could be reported as an ordinary completion.
                    if state.cancel.is_set():
                        self._stop_attempt(
                            thread,
                            state,
                            _TerminalFailure(
                                "request_cancelled",
                                "Model proxy request was cancelled",
                            ),
                        )
                    if item is _ATTEMPT_DONE:
                        if not self._join_attempt(thread):
                            raise _TerminalFailure(
                                "provider_cleanup_incomplete",
                                "Host model provider did not stop after completion",
                            )
                        yield ProviderComplete()
                        return
                    if isinstance(item, _AttemptFailure):
                        if not self._join_attempt(thread):
                            raise _TerminalFailure(
                                "provider_cleanup_incomplete",
                                "Host model provider did not stop after failure",
                            )
                        failure = _provider_failure(item.error)
                        can_retry = (
                            failure.retryable and not made_progress and attempt < self._max_attempts
                        )
                        if not can_retry:
                            raise _TerminalFailure(
                                failure.code,
                                failure.safe_message,
                                # A terminal result has exhausted the server policy;
                                # the sandbox cannot override it with its own retry.
                                retryable=False,
                            )
                        retry = True
                        break
                    if isinstance(item, ProviderChunk):
                        made_progress = True
                        yield item
                        continue
                    if isinstance(item, ProviderComplete):
                        if not self._join_attempt(thread):
                            raise _TerminalFailure(
                                "provider_cleanup_incomplete",
                                "Host model provider did not stop after completion",
                            )
                        yield item
                        return
                    self._stop_attempt(
                        thread,
                        state,
                        _TerminalFailure(
                            "provider_protocol_error",
                            "Host model provider returned an unsupported event",
                        ),
                    )
                if retry:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        state.cancel.set()
                        raise _TerminalFailure(
                            "request_timeout",
                            "Model proxy request exceeded its Episode timeout",
                        )
                    delay = min(self._retry_backoff_s, remaining)
                    if delay > 0 and state.cancel.wait(delay):
                        raise _TerminalFailure(
                            "request_cancelled",
                            "Model proxy request was cancelled",
                        )
        finally:
            # A consumer can abandon a streaming iterator after any chunk.  Its
            # provider worker remains credential-bearing until it exits, so
            # generator close/delivery failure must use the same bounded cleanup
            # rule as an explicit timeout or cancellation.
            if current_thread is not None and current_thread.is_alive():
                state.cancel.set()
                if not self._join_attempt(current_thread):
                    self._record_error(request.request_id, "provider_cleanup_incomplete")

    def _wire_events(
        self,
        request: ModelProxyRequest,
        state: _RequestState,
    ) -> Iterator[dict[str, Any]]:
        sequence = 0
        buffered: list[ModelContentBlock] = []
        try:
            for event in self._provider_events(request, state):
                if isinstance(event, ProviderChunk):
                    if request.stream:
                        yield _chunk_record(request.request_id, sequence, event.content)
                        sequence += 1
                    else:
                        buffered.extend(event.content)
                    continue
                if buffered:
                    yield _chunk_record(request.request_id, sequence, buffered)
                    sequence += 1
                yield _complete_record(request.request_id, sequence, event)
                return
            raise _TerminalFailure(
                "provider_protocol_error",
                "Host model provider ended without a terminal event",
            )
        except _TerminalFailure as exc:
            self._record_error(request.request_id, exc.code)
            yield _error_record(
                request.request_id,
                sequence,
                exc.code,
                exc.safe_message,
                retryable=exc.retryable,
            )
        except Exception:  # provider/handler text never crosses this boundary
            self._record_error(request.request_id, "provider_handler_failed")
            yield _error_record(
                request.request_id,
                sequence,
                "provider_handler_failed",
                "Host model provider failed without a safe error classification",
            )
        finally:
            self._finish(request.request_id, state)


class _ModelProxyConnection:
    """Connection-local cancellation ownership over the shared Episode proxy."""

    def __init__(self, proxy: HostModelProxy) -> None:
        self._proxy = proxy
        self._requests: set[str] = set()

    def handle_message(
        self, message: Mapping[str, Any]
    ) -> Mapping[str, Any] | Iterable[Mapping[str, Any]] | None:
        raw_request_id = _safe_request_id(message.get("request_id"))
        if message.get("kind") == "cancel":
            return self._handle_cancel(message, raw_request_id)
        try:
            request = self._proxy._parse_request(message)
            state = self._proxy._reserve(request.request_id)
        except _TerminalFailure as exc:
            self._proxy._record_error(raw_request_id, exc.code)
            return _error_record(raw_request_id, 0, exc.code, exc.safe_message)
        self._requests.add(request.request_id)

        def responses() -> Iterator[Mapping[str, Any]]:
            try:
                yield from self._proxy._wire_events(request, state)
            finally:
                self._requests.discard(request.request_id)

        return responses()

    def _handle_cancel(
        self,
        message: Mapping[str, Any],
        request_id: str,
    ) -> Mapping[str, Any]:
        expected = {"version", "kind", "episode_id", "identity", "request_id"}
        if set(message) != expected or message.get("version") != PROTOCOL_VERSION:
            return _error_record(
                request_id,
                0,
                "invalid_request",
                "Model proxy cancellation fields do not match the protocol",
            )
        episode_id = message.get("episode_id")
        if not isinstance(episode_id, str) or not secrets.compare_digest(
            episode_id, self._proxy._episode_id
        ):
            return _error_record(
                request_id,
                0,
                "episode_mismatch",
                "Model proxy cancellation belongs to another Episode",
            )
        try:
            identity = ModelProxyIdentity.from_record(message.get("identity"))
            request_id = _wire_request_id(message.get("request_id"))
        except (ModelProxyProtocolError, _TerminalFailure):
            return _error_record(
                request_id,
                0,
                "invalid_request",
                "Model proxy cancellation is malformed",
            )
        if identity != self._proxy.identity:
            return _error_record(
                request_id,
                0,
                "identity_mismatch",
                "Model proxy cancellation identity does not match the Episode",
            )
        result = self._proxy._cancel(request_id)
        messages = {
            "cancel_requested": "Model proxy cancellation request was accepted",
            "request_already_terminal": "Model proxy request is already terminal",
            "unknown_request": "Model proxy request_id is unknown in this Episode",
        }
        return _error_record(request_id, 0, result, messages[result])

    def delivery_failed(
        self,
        request: Mapping[str, Any],
        _response: Mapping[str, Any],
        _error: BaseException,
    ) -> None:
        request_id = request.get("request_id")
        if isinstance(request_id, str):
            self._proxy._cancel(request_id)
            self._proxy._record_error(request_id, "delivery_failed")

    def close(self) -> None:
        request_ids = tuple(self._requests)
        for request_id in request_ids:
            self._proxy._cancel(request_id)
            self._proxy._record_error(request_id, "client_disconnected")


class SandboxModelProxyClient:
    """Shared Codex/Pi client for one fixed Episode model identity."""

    def __init__(
        self,
        descriptor_path: Path | str,
        *,
        episode_id: str,
        identity: ModelProxyIdentity,
        request_timeout_s: float,
        socket_path: Path | str | None = None,
    ) -> None:
        _require_id(episode_id, "episode_id")
        if not isinstance(identity, ModelProxyIdentity):
            raise TypeError("identity must be a ModelProxyIdentity")
        self._descriptor_path = Path(descriptor_path)
        self._socket_path = Path(socket_path) if socket_path is not None else None
        self._episode_id = episode_id
        self._identity = identity
        self._request_timeout_s = _timeout_seconds(request_timeout_s)
        self._timeout_ms = _timeout_milliseconds(self._request_timeout_s)
        self._state_lock = threading.Lock()
        self._active: dict[str, AuthenticatedTaskSocketClient | None] = {}
        self._closed = False

    @property
    def identity(self) -> ModelProxyIdentity:
        return self._identity

    def stream(
        self,
        *,
        request_id: str,
        messages: Sequence[ModelMessage | Mapping[str, Any]],
        cancel: threading.Event | None = None,
        streaming: bool = True,
    ) -> Iterator[ModelProxyEvent]:
        """Yield validated monotonic events through one terminal event."""

        _require_id(request_id, "request_id")
        normalized_messages = _messages(messages)
        if cancel is not None and not isinstance(cancel, threading.Event):
            raise TypeError("cancel must be a threading.Event")
        if cancel is not None and cancel.is_set():
            raise ModelProxyCancelledError("model proxy request was cancelled before start")
        if not isinstance(streaming, bool):
            raise TypeError("streaming must be a bool")
        request = ModelProxyRequest(
            episode_id=self._episode_id,
            request_id=request_id,
            identity=self._identity,
            messages=normalized_messages,
            stream=streaming,
            timeout_s=self._request_timeout_s,
        )
        transport = self._open_request(request_id)
        done = threading.Event()
        terminal = False
        watcher: threading.Thread | None = None
        try:
            transport.send_message(_request_record(request, self._timeout_ms))
            if cancel is not None:
                watcher = threading.Thread(
                    target=self._watch_cancellation,
                    args=(request_id, cancel, done),
                    name="alphaapollo-model-proxy-cancel",
                    daemon=True,
                )
                watcher.start()
            expected_sequence = 0
            total_blocks = 0
            total_size = 0
            while True:
                raw = transport.receive_message()
                event = _event_from_record(
                    raw,
                    expected_request_id=request_id,
                    expected_sequence=expected_sequence,
                )
                if isinstance(event, ModelProxyChunkEvent):
                    total_blocks += len(event.content)
                    total_size += _content_size(event.content)
                    if (
                        total_blocks > MAX_MODEL_CONTENT_BLOCKS
                        or total_size > MAX_MODEL_PROJECTED_CONTENT_CHARS
                    ):
                        raise ModelProxyProtocolError(
                            "model proxy stream exceeds the aggregate content limit"
                        )
                expected_sequence += 1
                if isinstance(event, (ModelProxyCompleteEvent, ModelProxyErrorEvent)):
                    terminal = True
                yield event
                if terminal:
                    return
        finally:
            done.set()
            if not terminal:
                self._send_cancel(request_id, retry=False)
            transport.close()
            with self._state_lock:
                if self._active.get(request_id) is transport:
                    self._active.pop(request_id, None)
            if watcher is not None and watcher is not threading.current_thread():
                watcher.join(timeout=0.1)

    def complete(
        self,
        *,
        request_id: str,
        messages: Sequence[ModelMessage | Mapping[str, Any]],
        cancel: threading.Event | None = None,
    ) -> ModelProxyResult:
        """Collect one non-streaming request and raise its safe terminal error."""

        content: list[ModelContentBlock] = []
        for event in self.stream(
            request_id=request_id,
            messages=messages,
            cancel=cancel,
            streaming=False,
        ):
            if isinstance(event, ModelProxyChunkEvent):
                content.extend(event.content)
            elif isinstance(event, ModelProxyErrorEvent):
                raise ModelProxyRemoteError(
                    request_id=event.request_id,
                    code=event.code,
                    message=event.message,
                    retryable=event.retryable,
                )
            else:
                return ModelProxyResult(
                    request_id=request_id,
                    content=tuple(content),
                    finish_reason=event.finish_reason,
                    usage=event.usage,
                )
        raise ModelProxyProtocolError("model proxy stream ended without a terminal event")

    def cancel(self, request_id: str) -> bool:
        """Request cancellation over a second authenticated connection."""

        _require_id(request_id, "request_id")
        return self._send_cancel(request_id, retry=True)

    def close(self) -> None:
        """Idempotently cancel and close every locally active request."""

        with self._state_lock:
            if self._closed:
                return
            self._closed = True
            active = tuple(self._active.items())
        for request_id, transport in active:
            if transport is None:
                continue
            self._send_cancel(request_id, retry=False, allow_closed=True)
        for _request_id, transport in active:
            if transport is not None:
                transport.close()

    def __enter__(self) -> SandboxModelProxyClient:
        return self

    def __exit__(self, _exc_type: object, _exc: object, _traceback: object) -> bool:
        self.close()
        return False

    def _open_transport(self) -> AuthenticatedTaskSocketClient:
        return AuthenticatedTaskSocketClient(
            self._descriptor_path,
            expected_episode_id=self._episode_id,
            socket_path=self._socket_path,
            max_message_bytes=_MAX_FRAME_BYTES,
        )

    def _open_request(self, request_id: str) -> AuthenticatedTaskSocketClient:
        with self._state_lock:
            if self._closed:
                raise RuntimeError("model proxy client is closed")
            if request_id in self._active:
                raise ValueError("request_id is already active in this model proxy client")
            # Reserve before authentication so concurrent calls cannot race one id.
            self._active[request_id] = None
        try:
            transport = self._open_transport()
        except BaseException:
            with self._state_lock:
                self._active.pop(request_id, None)
            raise
        with self._state_lock:
            if self._closed:
                self._active.pop(request_id, None)
                transport.close()
                raise RuntimeError("model proxy client is closed")
            self._active[request_id] = transport
        return transport

    def _watch_cancellation(
        self,
        request_id: str,
        cancel: threading.Event,
        done: threading.Event,
    ) -> None:
        while not done.wait(_POLL_S):
            if cancel.is_set():
                self._send_cancel(request_id, retry=True)
                return

    def _send_cancel(
        self,
        request_id: str,
        *,
        retry: bool,
        allow_closed: bool = False,
    ) -> bool:
        deadline = time.monotonic() + (_CANCEL_RETRY_S if retry else 0.0)
        while True:
            with self._state_lock:
                if self._closed and not allow_closed:
                    return False
            try:
                with self._open_transport() as transport:
                    response = transport.request(
                        {
                            "version": PROTOCOL_VERSION,
                            "kind": "cancel",
                            "episode_id": self._episode_id,
                            "identity": self._identity.as_record(),
                            "request_id": request_id,
                        }
                    )
                event = _event_from_record(
                    response,
                    expected_request_id=request_id,
                    expected_sequence=0,
                )
            except (EOFError, OSError, RuntimeError, ValueError):
                return False
            if not isinstance(event, ModelProxyErrorEvent):
                raise ModelProxyProtocolError("model proxy cancellation returned a non-error event")
            if event.code == "cancel_requested":
                return True
            if event.code == "request_already_terminal" or time.monotonic() >= deadline:
                return False
            time.sleep(_POLL_S)


def _run_provider_attempt(
    handler: ModelProviderHandler | Callable[..., Iterable[ProviderEvent]],
    request: ModelProxyRequest,
    cancel: threading.Event,
    output: queue.Queue[ProviderEvent | _AttemptFailure | object],
) -> None:
    """Run an untrusted provider adapter without letting it own the timeout thread."""

    try:
        method = getattr(handler, "generate", None)
        events = method(request, cancel) if callable(method) else handler(request, cancel)  # type: ignore[operator]
        if isinstance(events, (str, bytes, Mapping)) or not isinstance(events, Iterable):
            raise TypeError("model provider handler must return an iterable of provider events")
        completion: ProviderComplete | None = None
        total_blocks = 0
        total_size = 0
        for event in events:
            if completion is not None:
                raise TypeError("model provider emitted events after completion")
            if isinstance(event, ProviderComplete):
                completion = event
                continue
            if not isinstance(event, ProviderChunk):
                raise TypeError("model provider emitted an unsupported event")
            # Apply the complete response bound before the event can occupy the
            # queue. A fast producer therefore cannot use queued chunks to move
            # the effective limit from the host/provider side to the consumer.
            total_blocks += len(event.content)
            total_size += _content_size(event.content)
            if (
                total_blocks > MAX_MODEL_CONTENT_BLOCKS
                or total_size > MAX_MODEL_PROJECTED_CONTENT_CHARS
            ):
                raise _ProviderOutputTooLargeError
            if not _put_provider_event(output, event, cancel):
                return
        if completion is not None and not _put_provider_event(output, completion, cancel):
            return
        _put_provider_event(output, _ATTEMPT_DONE, cancel)
    except BaseException as exc:  # noqa: BLE001 - mapped without retaining its text
        _put_provider_event(output, _AttemptFailure(exc), cancel)


def _put_provider_event(
    output: queue.Queue[ProviderEvent | _AttemptFailure | object],
    event: ProviderEvent | _AttemptFailure | object,
    cancel: threading.Event,
) -> bool:
    """Put into the bounded attempt queue without outliving cancellation."""

    while not cancel.is_set():
        try:
            output.put(event, timeout=_POLL_S)
        except queue.Full:
            continue
        return True
    return False


def _provider_failure(error: BaseException) -> _TerminalFailure:
    if isinstance(error, _ProviderOutputTooLargeError):
        return _TerminalFailure(
            "response_too_large",
            "Model provider response exceeds the Episode content limit",
        )
    if isinstance(error, ModelProviderError):
        code, message, retryable = _PROVIDER_ERRORS[error.kind]
        return _TerminalFailure(code, message, retryable=retryable)
    return _TerminalFailure(
        "provider_handler_failed",
        "Host model provider failed without a safe error classification",
    )


def _close_provider_bounded(provider: object, timeout_s: float) -> str | None:
    """Close an idle provider once, without retaining its exception text."""

    close = getattr(provider, "close", None)
    if not callable(close):
        return None
    failed = threading.Event()

    def run_close() -> None:
        try:
            close()
        except BaseException:  # noqa: BLE001 - caller records only a safe code
            failed.set()

    thread = threading.Thread(
        target=run_close,
        name="alphaapollo-model-provider-close",
        daemon=True,
    )
    thread.start()
    thread.join(timeout=timeout_s)
    if thread.is_alive():
        return "provider_close_incomplete"
    return "provider_close_failed" if failed.is_set() else None


def _request_record(request: ModelProxyRequest, timeout_ms: int) -> dict[str, Any]:
    return {
        "version": PROTOCOL_VERSION,
        "kind": "generate",
        "episode_id": request.episode_id,
        "identity": request.identity.as_record(),
        "request_id": request.request_id,
        "stream": request.stream,
        "timeout_ms": timeout_ms,
        "messages": [message.as_record() for message in request.messages],
    }


def _chunk_record(
    request_id: str,
    sequence: int,
    content: Sequence[ModelContentBlock],
) -> dict[str, Any]:
    return {
        "version": PROTOCOL_VERSION,
        "type": "chunk",
        "request_id": request_id,
        "sequence": sequence,
        "content": [block.as_record() for block in content],
    }


def _complete_record(
    request_id: str,
    sequence: int,
    completion: ProviderComplete,
) -> dict[str, Any]:
    return {
        "version": PROTOCOL_VERSION,
        "type": "complete",
        "request_id": request_id,
        "sequence": sequence,
        "finish_reason": completion.finish_reason,
        "usage": completion.usage.as_record(),
    }


def _error_record(
    request_id: str,
    sequence: int,
    code: str,
    message: str,
    *,
    retryable: bool = False,
) -> dict[str, Any]:
    return {
        "version": PROTOCOL_VERSION,
        "type": "error",
        "request_id": request_id,
        "sequence": sequence,
        "error": {"code": code, "message": message, "retryable": retryable},
    }


def _event_from_record(
    value: Any,
    *,
    expected_request_id: str,
    expected_sequence: int,
) -> ModelProxyEvent:
    if not isinstance(value, Mapping):
        raise ModelProxyProtocolError("model proxy event must be an object")
    event_type = value.get("type")
    common = {"version", "type", "request_id", "sequence"}
    expected_fields = {
        "chunk": common | {"content"},
        "complete": common | {"finish_reason", "usage"},
        "error": common | {"error"},
    }.get(event_type)
    if expected_fields is None or set(value) != expected_fields:
        raise ModelProxyProtocolError("model proxy event fields do not match the protocol")
    if value.get("version") != PROTOCOL_VERSION:
        raise ModelProxyProtocolError("model proxy event protocol version is unsupported")
    if value.get("request_id") != expected_request_id:
        raise ModelProxyProtocolError("model proxy event request_id does not match the request")
    sequence = value.get("sequence")
    if sequence != expected_sequence:
        raise ModelProxyProtocolError("model proxy event sequence is not monotonic")
    if event_type == "chunk":
        try:
            content = _content_blocks(value.get("content"))
        except (TypeError, ValueError, ModelProxyProtocolError) as exc:
            raise ModelProxyProtocolError("model proxy chunk content is invalid") from exc
        return ModelProxyChunkEvent(expected_request_id, expected_sequence, content)
    if event_type == "complete":
        finish_reason = value.get("finish_reason")
        try:
            _validate_finish_reason(finish_reason)
        except (TypeError, ValueError) as exc:
            raise ModelProxyProtocolError("model proxy finish_reason is invalid") from exc
        return ModelProxyCompleteEvent(
            expected_request_id,
            expected_sequence,
            finish_reason,
            ModelTokenUsage.from_record(value.get("usage")),
        )
    error = value.get("error")
    if not isinstance(error, Mapping) or set(error) != {"code", "message", "retryable"}:
        raise ModelProxyProtocolError("model proxy error fields do not match the protocol")
    code = error.get("code")
    message = error.get("message")
    retryable = error.get("retryable")
    if not isinstance(code, str) or not code or len(code.encode("utf-8")) > 128:
        raise ModelProxyProtocolError("model proxy error code is invalid")
    if not isinstance(message, str) or len(message.encode("utf-8")) > 1024:
        raise ModelProxyProtocolError("model proxy error message is invalid")
    if not isinstance(retryable, bool):
        raise ModelProxyProtocolError("model proxy error retryable flag is invalid")
    return ModelProxyErrorEvent(
        expected_request_id,
        expected_sequence,
        code,
        message,
        retryable,
    )


def _messages(value: Any) -> tuple[ModelMessage, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError("model messages must be a sequence")
    if not value:
        raise ValueError("model messages must not be empty")
    if len(value) > _MAX_MESSAGES:
        raise ValueError("model messages exceed the count limit")
    normalized: list[ModelMessage] = []
    total_blocks = 0
    total_size = 0
    for raw in value:
        if isinstance(raw, ModelMessage):
            message = raw
        elif isinstance(raw, Mapping):
            if set(raw) != {"role", "content"}:
                raise ModelProxyProtocolError("model message fields do not match the protocol")
            message = ModelMessage(role=raw.get("role"), content=raw.get("content"))  # type: ignore[arg-type]
        else:
            raise TypeError("model messages must contain ModelMessage records")
        total_blocks += len(message.content)
        total_size += _content_size(message.content)
        if total_blocks > MAX_MODEL_CONTENT_BLOCKS:
            raise ValueError("model messages exceed the content-block limit")
        if total_size > MAX_MODEL_PROJECTED_CONTENT_CHARS:
            raise ValueError("model messages exceed the aggregate content limit")
        normalized.append(message)
    return tuple(normalized)


def _messages_from_wire(value: Any) -> tuple[ModelMessage, ...]:
    return _messages(value)


def _content_blocks(value: Any) -> tuple[ModelContentBlock, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError("model content blocks must be a sequence")
    if not value:
        raise ValueError("model content blocks must not be empty")
    if len(value) > MAX_MODEL_CONTENT_BLOCKS:
        raise ValueError("model content blocks exceed the count limit")
    blocks: list[ModelContentBlock] = []
    size = 0
    for raw in value:
        block = _content_block(raw)
        size += _block_size(block)
        if size > MAX_MODEL_PROJECTED_CONTENT_CHARS:
            raise ValueError("model content blocks exceed the aggregate size limit")
        blocks.append(block)
    return tuple(blocks)


def _content_block(value: Any) -> ModelContentBlock:
    if isinstance(value, (ModelTextContent, ModelImageContent)):
        return value
    if not isinstance(value, Mapping):
        raise TypeError("model content block must be a text/image record")
    block_type = value.get("type")
    if block_type == "text" and set(value) == {"type", "text"}:
        return ModelTextContent(text=value.get("text"))  # type: ignore[arg-type]
    if block_type == "image" and set(value) == {"type", "data", "mime_type"}:
        return ModelImageContent(
            data=value.get("data"),  # type: ignore[arg-type]
            mime_type=value.get("mime_type"),  # type: ignore[arg-type]
        )
    raise ModelProxyProtocolError(
        "model content must be a closed text or inline-base64 image record"
    )


def _content_size(content: Sequence[ModelContentBlock]) -> int:
    """Bound UTF-8 text bytes and base64 ASCII with one conservative ceiling."""

    return sum(_block_size(block) for block in content)


def _block_size(block: ModelContentBlock) -> int:
    if isinstance(block, ModelTextContent):
        return len(block.text.encode("utf-8"))
    return len(block.data)


def _wire_request_id(value: Any) -> str:
    try:
        return _require_id(value, "request_id")
    except (TypeError, ValueError) as exc:
        raise _TerminalFailure(
            "invalid_request",
            "Model proxy request_id is invalid",
        ) from exc


def _safe_request_id(value: Any) -> str:
    try:
        return _require_id(value, "request_id")
    except (TypeError, ValueError):
        return "invalid-request"


def _require_id(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    if len(value.encode("utf-8")) > _MAX_ID_BYTES:
        raise ValueError(f"{name} is too long")
    if any(ord(character) < 32 for character in value):
        raise ValueError(f"{name} must not contain control characters")
    if name == "request_id" and _REQUEST_ID_PATTERN.fullmatch(value) is None:
        raise ValueError("request_id must be an opaque public identifier, not a URL or path")
    return value


def _require_public_identity(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"model proxy {name} must be a non-empty string")
    if len(value.encode("utf-8")) > _MAX_IDENTITY_BYTES:
        raise ValueError(f"model proxy {name} is too long")
    if any(ord(character) < 32 for character in value):
        raise ValueError(f"model proxy {name} must not contain control characters")
    if "://" in value or value.startswith(("/", "\\")):
        raise ValueError(f"model proxy {name} must be a public identity, not a URL or path")
    return value


def _timeout_seconds(value: Any) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
        or value > _MAX_TIMEOUT_S
    ):
        raise ValueError("request_timeout_s must be a finite positive number up to one hour")
    milliseconds = _timeout_milliseconds(float(value))
    if milliseconds < 1:
        raise ValueError("request_timeout_s must be at least one millisecond")
    # Milliseconds are the language-neutral wire unit.  Quantize the host and
    # sandbox view at construction so equal wire identities always mean equal
    # enforced deadlines.
    return milliseconds / 1000


def _timeout_milliseconds(value: float) -> int:
    return int(round(value * 1000))


def _non_negative_seconds(value: Any, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
        or value > _MAX_TIMEOUT_S
    ):
        raise ValueError(f"{name} must be a finite non-negative number up to one hour")
    return float(value)


def _positive_seconds(value: Any, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
        or value > _MAX_TIMEOUT_S
    ):
        raise ValueError(f"{name} must be a finite positive number up to one hour")
    return float(value)


def _validate_finish_reason(value: Any) -> None:
    if value is None:
        return
    if not isinstance(value, str) or len(value.encode("utf-8")) > _MAX_FINISH_REASON_BYTES:
        raise ValueError("finish_reason must be a short string or None")
    if any(ord(character) < 32 for character in value):
        raise ValueError("finish_reason must not contain control characters")
