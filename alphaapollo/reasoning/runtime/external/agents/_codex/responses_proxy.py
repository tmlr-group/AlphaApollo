# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Lossless, host-owned Responses transport for isolated Codex sessions.

Codex runs in a network namespace with no provider credential.  A reviewed
sandbox-local relay accepts only ``POST /v1/responses`` on loopback, then sends
the original request body over this authenticated per-Episode task socket.  The
host validates a JSON copy but forwards the original bytes once, without retry.

This is deliberately separate from ``bridge.model_proxy``.  That shared proxy
owns a bounded text/image protocol; it cannot represent the complete Responses
request or preserve SSE events.  This module owns the narrower transparent
Codex transport and fails closed when the reviewed request shape changes.
"""

from __future__ import annotations

import base64
import binascii
import contextlib
import hmac
import http.client
import json
import math
import queue
import re
import threading
import time
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, Protocol
from urllib.parse import SplitResult, urlsplit

from alphaapollo.reasoning.runtime.external.bridge.task_socket import (
    AuthenticatedTaskSocketServer,
)

__all__ = [
    "RESPONSES_PROXY_DESCRIPTOR_NAME",
    "RESPONSES_PROXY_SOCKET_NAME",
    "RESPONSES_PROXY_PROTOCOL_VERSION",
    "CodexResponsesTool",
    "FixedHttpResponsesTransport",
    "HostResponsesProxy",
    "ResponsesProxyError",
    "ResponsesProxyFatalError",
    "ResponsesProxyLimits",
    "ResponsesProxyProtocolError",
    "ResponsesUpstreamRequest",
    "ResponsesUpstreamResponse",
    "ResponsesUpstreamTransport",
]

RESPONSES_PROXY_DESCRIPTOR_NAME = ".alphaapollo-codex-responses.json"
RESPONSES_PROXY_SOCKET_NAME = ".alphaapollo-codex-responses.sock"
RESPONSES_PROXY_PROTOCOL_VERSION = 1

_REQUEST_KIND = "codex_responses_request"
_CANCEL_KIND = "codex_responses_cancel"
_CANCELLED_KIND = "codex_responses_cancelled"
_START_KIND = "codex_responses_start"
_BODY_KIND = "codex_responses_body"
_END_KIND = "codex_responses_end"
_ERROR_KIND = "codex_responses_error"
_REQUEST_ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,255}")
_HEADER_NAME_PATTERN = re.compile(r"[!#$%&'*+.^_`|~0-9A-Za-z-]+")
_FORWARDED_REQUEST_HEADERS = frozenset(
    {
        "accept",
        "content-type",
        "originator",
        "session-id",
        "thread-id",
        "user-agent",
        "x-client-request-id",
        "x-codex-beta-features",
        "x-codex-turn-metadata",
        "x-codex-window-id",
    }
)
_FORBIDDEN_BODY_FIELDS = frozenset(
    {
        "apiKey",
        "api_key",
        "background",
        "baseUrl",
        "base_url",
        "conversation",
        "deployment",
        "endpoint",
        "endpoint_url",
        "modelProvider",
        "model_provider",
        "organization",
        "previous_response_id",
        "project",
        "prompt",
        "provider",
    }
)
_REVIEWED_BODY_FIELDS = frozenset(
    {
        "client_metadata",
        "include",
        "input",
        "instructions",
        "model",
        "parallel_tool_calls",
        "prompt_cache_key",
        "reasoning",
        "store",
        "stream",
        "text",
        "tool_choice",
        "tools",
    }
)
_ADDITIONAL_TOOLS_TYPE = "additional_tools"
_ENVIRONMENT_NAMESPACE = "mcp__alphaapollo"
_ENVIRONMENT_NAMESPACE_DESCRIPTION = "Tools in the mcp__alphaapollo namespace."
_FORBIDDEN_TOOL_DISCOVERY_ITEM_TYPES = frozenset(
    {
        "tool_search_call",
        "tool_search_output",
    }
)
_HOP_BY_HOP_HEADERS = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailer",
        "transfer-encoding",
        "upgrade",
    }
)
_QUEUE_POLL_S = 0.02
_DEFAULT_PROVIDER_QUEUE_EVENTS = 2
_EXPECTED_ENVIRONMENT_TOOL_COUNT = 9
_REVIEWED_REASONING_EFFORT = "low"


class ResponsesProxyError(RuntimeError):
    """Base class for the Codex Responses proxy boundary."""


class ResponsesProxyProtocolError(ResponsesProxyError, ValueError):
    """The sandbox peer or upstream adapter violated the closed protocol."""


class ResponsesProxyFatalError(ResponsesProxyError):
    """An Episode-scoped proxy failed and the run must not publish a result."""


@dataclass(frozen=True, slots=True)
class CodexResponsesTool:
    """One exact app-server dynamic tool as encoded in a Responses request."""

    name: str
    description: str
    input_schema: Mapping[str, Any]

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Codex Responses tool name must be non-empty")
        if not isinstance(self.description, str):
            raise TypeError("Codex Responses tool description must be a string")
        schema = _json_mapping_copy(self.input_schema, where=f"tool {self.name!r} schema")
        object.__setattr__(self, "input_schema", MappingProxyType(schema))

    @classmethod
    def from_dynamic_tool(cls, value: Mapping[str, Any]) -> CodexResponsesTool:
        """Read the exact function-only ``thread/start.dynamicTools`` shape."""

        if not isinstance(value, Mapping):
            raise TypeError("Codex dynamic tool must be a mapping")
        allowed = {"type", "name", "description", "inputSchema", "deferLoading"}
        if unknown := set(value) - allowed:
            raise ValueError(f"Codex dynamic tool has unknown fields: {sorted(unknown)}")
        if value.get("type") != "function":
            raise ValueError("Codex dynamic tools must all have type 'function'")
        if value.get("deferLoading") not in (None, False):
            raise ValueError("Codex evaluation tools cannot be deferred")
        required = {"type", "name", "description", "inputSchema"}
        if not required.issubset(value):
            raise ValueError("Codex dynamic tool is missing a required field")
        return cls(
            name=value["name"],
            description=value["description"],
            input_schema=value["inputSchema"],
        )

    def as_request_record(self) -> dict[str, Any]:
        """Return one non-deferred Responses function definition."""

        return {
            "type": "function",
            "name": self.name,
            "description": self.description,
            "strict": False,
            "parameters": _json_mapping_copy(
                self.input_schema,
                where=f"tool {self.name!r} schema",
            ),
        }


@dataclass(frozen=True, slots=True)
class ResponsesProxyLimits:
    """All memory, concurrency, request, and cleanup bounds for one Episode."""

    max_request_body_bytes: int = 8 * 1024 * 1024
    max_response_chunk_bytes: int = 48 * 1024
    max_response_header_bytes: int = 64 * 1024
    max_response_headers: int = 128
    max_requests: int = 256
    max_connections: int = 4
    max_concurrent_requests: int = 1
    max_aggregate_request_bytes: int = 64 * 1024 * 1024
    max_aggregate_response_bytes: int = 512 * 1024 * 1024
    request_timeout_s: float = 600.0
    cleanup_timeout_s: float = 2.0
    provider_queue_events: int = _DEFAULT_PROVIDER_QUEUE_EVENTS

    def __post_init__(self) -> None:
        for name in (
            "max_request_body_bytes",
            "max_response_chunk_bytes",
            "max_response_header_bytes",
            "max_response_headers",
            "max_requests",
            "max_connections",
            "max_concurrent_requests",
            "max_aggregate_request_bytes",
            "max_aggregate_response_bytes",
            "provider_queue_events",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("request_timeout_s", "cleanup_timeout_s"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
                or value <= 0
            ):
                raise ValueError(f"{name} must be a positive finite number")
        if self.max_aggregate_request_bytes < self.max_request_body_bytes:
            raise ValueError("aggregate request bytes cannot be smaller than one request")
        if self.max_aggregate_response_bytes < self.max_response_chunk_bytes:
            raise ValueError("aggregate response bytes cannot be smaller than one chunk")
        if self.max_connections < 2 * self.max_concurrent_requests:
            raise ValueError(
                "max_connections must reserve one cancellation connection "
                "per concurrent Responses request"
            )

    @property
    def max_frame_bytes(self) -> int:
        body_frame = _base64_size(self.max_request_body_bytes) + 64 * 1024
        response_frame = _base64_size(self.max_response_chunk_bytes) + 64 * 1024
        return max(body_frame, response_frame, self.max_response_header_bytes + 64 * 1024)


@dataclass(frozen=True, slots=True)
class ResponsesUpstreamRequest:
    """Validated request metadata plus the unmodified body sent exactly once."""

    request_id: str
    body: bytes
    headers: tuple[tuple[str, str], ...]
    timeout_s: float


@dataclass(slots=True)
class ResponsesUpstreamResponse:
    """Streaming upstream result; ``close`` must be idempotent and prompt."""

    status: int
    reason: str
    headers: Sequence[tuple[str, str]]
    body: Iterable[bytes]
    close_callback: Any = field(default=lambda: None, repr=False)
    _closed: bool = field(default=False, init=False, repr=False)
    _close_lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    def close(self) -> None:
        with self._close_lock:
            if self._closed:
                return
            self._closed = True
        self.close_callback()


class ResponsesUpstreamTransport(Protocol):
    """Host-only fixed-route transport; implementations must never retry."""

    def send(
        self,
        request: ResponsesUpstreamRequest,
        cancel: threading.Event,
    ) -> ResponsesUpstreamResponse:
        """Begin one request against the construction-time upstream route."""

    def close(self) -> None:
        """Cancel active I/O and release credentials and connections."""


class FixedHttpResponsesTransport:
    """One fixed HTTP(S) Responses route with host-only authorization.

    The endpoint and credential exist only on the host object.  Neither is
    serialized into the task-socket descriptor or any application frame.
    ``send`` performs exactly one HTTP request; retry policy is intentionally
    absent from the type.
    """

    def __init__(
        self,
        *,
        endpoint: str,
        authorization: str,
        fixed_headers: Mapping[str, str] | None = None,
        allow_insecure_loopback: bool = False,
    ) -> None:
        self._endpoint = _parse_fixed_endpoint(
            endpoint,
            allow_insecure_loopback=allow_insecure_loopback,
        )
        if not isinstance(authorization, str) or not authorization.strip():
            raise ValueError("upstream authorization must be non-empty")
        if "\r" in authorization or "\n" in authorization:
            raise ValueError("upstream authorization contains a line break")
        self._authorization = authorization
        normalized_headers = _normalize_fixed_headers(fixed_headers or {})
        self._fixed_headers = MappingProxyType(normalized_headers)
        self._lock = threading.Lock()
        self._connections: set[http.client.HTTPConnection] = set()
        self._closed = False

    def send(
        self,
        request: ResponsesUpstreamRequest,
        cancel: threading.Event,
    ) -> ResponsesUpstreamResponse:
        if cancel.is_set():
            raise ResponsesProxyError("upstream request was cancelled before dispatch")
        endpoint = self._endpoint
        connection_type: type[http.client.HTTPConnection]
        connection_type = (
            http.client.HTTPSConnection
            if endpoint.scheme == "https"
            else http.client.HTTPConnection
        )
        connection = connection_type(
            endpoint.hostname,
            endpoint.port,
            timeout=request.timeout_s,
        )
        with self._lock:
            if self._closed:
                raise ResponsesProxyError("upstream transport is closed")
            self._connections.add(connection)
        try:
            outgoing = {name: value for name, value in request.headers}
            outgoing.update(self._fixed_headers)
            outgoing["authorization"] = self._authorization
            outgoing["content-length"] = str(len(request.body))
            connection.request(
                "POST",
                endpoint.path,
                body=request.body,
                headers=outgoing,
            )
            response = connection.getresponse()
            headers = tuple((name, value) for name, value in response.getheaders())
        except BaseException:
            self._discard_connection(connection)
            connection.close()
            raise

        def chunks() -> Iterator[bytes]:
            deadline = time.monotonic() + request.timeout_s
            while not cancel.is_set():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("upstream Responses stream exceeded its deadline")
                if connection.sock is not None:
                    connection.sock.settimeout(max(0.001, remaining))
                chunk = response.read(48 * 1024)
                if not chunk:
                    return
                yield chunk
            raise ResponsesProxyError("upstream Responses stream was cancelled")

        def close_response() -> None:
            self._discard_connection(connection)
            with contextlib.suppress(OSError):
                connection.close()

        return ResponsesUpstreamResponse(
            status=response.status,
            reason=response.reason or "",
            headers=headers,
            body=chunks(),
            close_callback=close_response,
        )

    def close(self) -> None:
        with self._lock:
            self._closed = True
            connections = tuple(self._connections)
            self._connections.clear()
        for connection in connections:
            with contextlib.suppress(OSError):
                connection.close()

    def _discard_connection(self, connection: http.client.HTTPConnection) -> None:
        with self._lock:
            self._connections.discard(connection)


class HostResponsesProxy:
    """Own one authenticated, bounded, transparent Responses route per Episode."""

    def __init__(
        self,
        *,
        episode_id: str,
        descriptor_path: Path | str,
        model: str,
        tools: Sequence[CodexResponsesTool | Mapping[str, Any]],
        transport: ResponsesUpstreamTransport,
        socket_path: Path | str | None = None,
        public_socket_path: Path | str | None = None,
        limits: ResponsesProxyLimits | None = None,
    ) -> None:
        if not isinstance(episode_id, str) or not episode_id.strip():
            raise ValueError("Responses proxy episode_id must be non-empty")
        if not isinstance(model, str) or not model.strip():
            raise ValueError("Responses proxy model must be non-empty")
        if not callable(getattr(transport, "send", None)) or not callable(
            getattr(transport, "close", None)
        ):
            raise TypeError("Responses proxy transport must implement send and close")
        normalized_tools = _normalize_tools(tools)
        if len(normalized_tools) != _EXPECTED_ENVIRONMENT_TOOL_COUNT:
            raise ValueError("Responses proxy requires exactly nine reviewed Environment tools")
        self._episode_id = episode_id
        self._model = model
        self._tools = normalized_tools
        self._tool_records = tuple(tool.as_request_record() for tool in normalized_tools)
        self._transport = transport
        self._limits = limits or ResponsesProxyLimits()
        self._lock = threading.Lock()
        self._close_lock = threading.Lock()
        self._active: dict[str, threading.Event] = {}
        self._seen_request_ids: set[str] = set()
        self._request_count = 0
        self._aggregate_request_bytes = 0
        self._aggregate_response_bytes = 0
        self._fatal_error: BaseException | None = None
        self._closing = threading.Event()
        self._closed = False
        self._semaphore = threading.BoundedSemaphore(self._limits.max_concurrent_requests)
        descriptor = Path(descriptor_path).absolute()
        host_socket = (
            Path(socket_path).absolute()
            if socket_path is not None
            else descriptor.with_name(RESPONSES_PROXY_SOCKET_NAME)
        )
        try:
            self._server = AuthenticatedTaskSocketServer(
                episode_id=episode_id,
                descriptor_path=descriptor,
                socket_path=host_socket,
                public_socket_path=public_socket_path,
                handler_factory=lambda: _ResponsesProxyHandler(self),
                max_message_bytes=self._limits.max_frame_bytes,
                idle_timeout_s=(self._limits.request_timeout_s + self._limits.cleanup_timeout_s),
                close_timeout_s=self._limits.cleanup_timeout_s,
                max_connections=self._limits.max_connections,
            )
        except BaseException:
            try:
                self._transport.close()
            except BaseException as cleanup_error:
                raise ResponsesProxyFatalError(
                    "Responses proxy startup cleanup failed"
                ) from cleanup_error
            raise

    @property
    def descriptor_path(self) -> Path:
        return self._server.descriptor_path

    @property
    def socket_path(self) -> Path:
        return self._server.socket_path

    @property
    def max_frame_bytes(self) -> int:
        return self._limits.max_frame_bytes

    @property
    def fatal_error(self) -> BaseException | None:
        with self._lock:
            return self._fatal_error

    @property
    def errors(self) -> tuple[BaseException, ...]:
        with self._lock:
            own = () if self._fatal_error is None else (self._fatal_error,)
        return (*own, *self._server.errors)

    def raise_if_failed(self) -> None:
        errors = self.errors
        if errors:
            raise ResponsesProxyFatalError("Codex Responses proxy failed") from errors[0]

    def close(self) -> None:
        """Idempotently revoke the Episode and fail if cleanup is incomplete."""

        with self._close_lock:
            if self._closed:
                return
            self._closed = True
            self._closing.set()
            with self._lock:
                active = tuple(self._active.values())
            for cancel in active:
                cancel.set()
            cleanup_errors: list[BaseException] = []
            try:
                self._transport.close()
            except BaseException as exc:  # noqa: BLE001 - cleanup must be reported
                cleanup_errors.append(exc)
            try:
                self._server.close()
            except BaseException as exc:  # noqa: BLE001 - cleanup must be reported
                cleanup_errors.append(exc)
            with self._lock:
                if self._active:
                    cleanup_errors.append(
                        RuntimeError("Responses proxy retained active upstream requests")
                    )
                if cleanup_errors and self._fatal_error is None:
                    self._fatal_error = cleanup_errors[0]
        if cleanup_errors:
            raise ResponsesProxyFatalError(
                "Codex Responses proxy cleanup failed"
            ) from cleanup_errors[0]

    def __enter__(self) -> HostResponsesProxy:
        return self

    def __exit__(self, _exc_type: object, _exc: object, _traceback: object) -> bool:
        self.close()
        return False

    def _handle(self, message: Mapping[str, Any]) -> Iterable[Mapping[str, Any]]:
        kind = message.get("kind")
        if kind == _CANCEL_KIND:
            return (self._cancel(message),)
        if kind != _REQUEST_KIND:
            return self._protocol_failure(message, "unsupported application message kind")
        return self._responses(message)

    def _cancel(self, message: Mapping[str, Any]) -> Mapping[str, Any]:
        required = {"version", "kind", "episode_id", "request_id"}
        if set(message) != required:
            return next(iter(self._protocol_failure(message, "invalid cancellation fields")))
        try:
            self._validate_envelope_identity(message)
            request_id = _request_id(message.get("request_id"))
        except ResponsesProxyProtocolError as exc:
            return next(iter(self._protocol_failure(message, str(exc))))
        with self._lock:
            cancel = self._active.get(request_id)
        if cancel is not None:
            cancel.set()
        return {
            "version": RESPONSES_PROXY_PROTOCOL_VERSION,
            "kind": _CANCELLED_KIND,
            "episode_id": self._episode_id,
            "request_id": request_id,
            "status": "cancelled" if cancel is not None else "not_active",
        }

    def _responses(self, message: Mapping[str, Any]) -> Iterator[Mapping[str, Any]]:
        request_id = _safe_request_id(message.get("request_id"))
        try:
            request = self._validate_request(message)
            cancel = self._reserve_request(request)
        except ResponsesProxyProtocolError as exc:
            yield from self._protocol_failure(message, str(exc), request_id=request_id)
            return
        acquired = self._semaphore.acquire(blocking=False)
        if not acquired:
            self._release_request(request.request_id)
            yield from self._protocol_failure(
                message,
                "concurrent Responses requests exceed the Episode limit",
                request_id=request.request_id,
            )
            return
        try:
            yield from self._stream_upstream(request, cancel)
        finally:
            self._release_request(request.request_id)
            self._semaphore.release()

    def _validate_request(self, message: Mapping[str, Any]) -> ResponsesUpstreamRequest:
        required = {
            "version",
            "kind",
            "episode_id",
            "request_id",
            "method",
            "path",
            "headers",
            "body_base64",
        }
        if set(message) != required:
            raise ResponsesProxyProtocolError("Responses request fields do not match protocol")
        self._validate_envelope_identity(message)
        request_id = _request_id(message.get("request_id"))
        if message.get("method") != "POST" or message.get("path") != "/v1/responses":
            raise ResponsesProxyProtocolError("only POST /v1/responses is permitted")
        headers = _forward_headers(message.get("headers"))
        body = _decode_body(message.get("body_base64"), self._limits.max_request_body_bytes)
        self._validate_body(body)
        return ResponsesUpstreamRequest(
            request_id=request_id,
            body=body,
            headers=headers,
            timeout_s=self._limits.request_timeout_s,
        )

    def _validate_envelope_identity(self, message: Mapping[str, Any]) -> None:
        if message.get("version") != RESPONSES_PROXY_PROTOCOL_VERSION:
            raise ResponsesProxyProtocolError("unsupported Responses proxy protocol version")
        episode_id = message.get("episode_id")
        if not isinstance(episode_id, str) or not hmac.compare_digest(
            episode_id,
            self._episode_id,
        ):
            raise ResponsesProxyProtocolError("Responses request belongs to another Episode")

    def _validate_body(self, body: bytes) -> None:
        try:
            record = json.loads(
                body,
                parse_constant=_reject_json_constant,
                object_pairs_hook=_reject_duplicate_object_keys,
            )
        except (RecursionError, UnicodeDecodeError, ValueError) as exc:
            raise ResponsesProxyProtocolError("Responses body is not valid strict JSON") from exc
        if not isinstance(record, dict):
            raise ResponsesProxyProtocolError("Responses body must be a JSON object")
        if forbidden := set(record) & _FORBIDDEN_BODY_FIELDS:
            raise ResponsesProxyProtocolError(
                f"Responses body contains forbidden route/state fields: {sorted(forbidden)}"
            )
        if unreviewed := set(record) - _REVIEWED_BODY_FIELDS:
            raise ResponsesProxyProtocolError(
                f"Responses body contains unreviewed top-level fields: {sorted(unreviewed)}"
            )
        if record.get("model") != self._model:
            raise ResponsesProxyProtocolError("Responses body changed the fixed model")
        if record.get("stream") is not True:
            raise ResponsesProxyProtocolError("Codex Responses requests must stream")
        if record.get("store") is not False:
            raise ResponsesProxyProtocolError(
                "Codex Responses requests must disable provider storage"
            )
        if record.get("tool_choice") != "auto":
            raise ResponsesProxyProtocolError(
                "Codex Responses requests must use the reviewed automatic tool choice"
            )
        if not isinstance(record.get("parallel_tool_calls"), bool):
            raise ResponsesProxyProtocolError(
                "Codex Responses parallel_tool_calls must be a boolean"
            )
        reasoning = record.get("reasoning")
        if (
            not isinstance(reasoning, Mapping)
            or reasoning.get("effort") != _REVIEWED_REASONING_EFFORT
        ):
            raise ResponsesProxyProtocolError(
                "Codex Responses reasoning effort must match the reviewed low profile"
            )
        self._validate_environment_tools(record)

    def _validate_environment_tools(self, record: Mapping[str, Any]) -> None:
        input_items = record.get("input")
        if not isinstance(input_items, list) or not all(
            isinstance(item, Mapping) for item in input_items
        ):
            raise ResponsesProxyProtocolError("Codex Responses input must be an item array")

        additional_tools: list[Mapping[str, Any]] = []
        for item in input_items:
            item_type = item.get("type")
            if isinstance(item_type, str) and item_type in _FORBIDDEN_TOOL_DISCOVERY_ITEM_TYPES:
                raise ResponsesProxyProtocolError(
                    "reviewed Codex requests cannot expose client tool discovery"
                )
            if item_type == _ADDITIONAL_TOOLS_TYPE:
                additional_tools.append(item)
                continue
            if "tools" in item:
                raise ResponsesProxyProtocolError(
                    "Responses input contains an unreviewed tool definition block"
                )

        if "tools" in record:
            if additional_tools:
                raise ResponsesProxyProtocolError(
                    "Responses request exposes tools through more than one catalog"
                )
            _require_exact_environment_tools(
                record["tools"],
                self._tool_records,
                where="top-level Responses tools",
            )
            return

        if len(additional_tools) != 1:
            raise ResponsesProxyProtocolError(
                "Responses request must expose exactly one reviewed Environment namespace"
            )
        _require_environment_namespace(additional_tools[0], self._tool_records)

    def _reserve_request(self, request: ResponsesUpstreamRequest) -> threading.Event:
        with self._lock:
            if self._closing.is_set():
                raise ResponsesProxyProtocolError("Responses proxy is closing")
            if self._fatal_error is not None:
                raise ResponsesProxyProtocolError("Responses proxy is already failed")
            if request.request_id in self._seen_request_ids:
                raise ResponsesProxyProtocolError("Responses request_id was reused")
            if self._request_count >= self._limits.max_requests:
                raise ResponsesProxyProtocolError("Responses request count exceeds Episode limit")
            aggregate = self._aggregate_request_bytes + len(request.body)
            if aggregate > self._limits.max_aggregate_request_bytes:
                raise ResponsesProxyProtocolError("Responses request bytes exceed Episode limit")
            cancel = threading.Event()
            self._seen_request_ids.add(request.request_id)
            self._request_count += 1
            self._aggregate_request_bytes = aggregate
            self._active[request.request_id] = cancel
            return cancel

    def _release_request(self, request_id: str) -> None:
        with self._lock:
            self._active.pop(request_id, None)

    def _stream_upstream(
        self,
        request: ResponsesUpstreamRequest,
        cancel: threading.Event,
    ) -> Iterator[Mapping[str, Any]]:
        events: queue.Queue[tuple[str, Any]] = queue.Queue(
            maxsize=self._limits.provider_queue_events
        )
        worker_done = threading.Event()

        def emit(kind: str, value: Any) -> bool:
            while not cancel.is_set() and not self._closing.is_set():
                try:
                    events.put((kind, value), timeout=_QUEUE_POLL_S)
                    return True
                except queue.Full:
                    continue
            return False

        def run_transport() -> None:
            response: ResponsesUpstreamResponse | None = None
            complete = False
            failure: BaseException | None = None
            try:
                response = self._transport.send(request, cancel)
                _validate_upstream_response(response, self._limits)
                if not emit("start", response):
                    return
                for raw_chunk in response.body:
                    if cancel.is_set() or self._closing.is_set():
                        return
                    if not isinstance(raw_chunk, bytes):
                        raise ResponsesProxyProtocolError("upstream response chunks must be bytes")
                    for chunk in _split_bytes(
                        raw_chunk,
                        self._limits.max_response_chunk_bytes,
                    ):
                        if not emit("body", chunk):
                            return
                complete = True
            except BaseException as exc:  # noqa: BLE001 - delivered to owner thread
                failure = exc
            finally:
                if response is not None:
                    try:
                        response.close()
                    except BaseException as exc:  # noqa: BLE001 - cleanup is fatal
                        failure = exc
                if failure is not None:
                    emit("error", failure)
                elif complete:
                    emit("end", None)
                worker_done.set()

        worker = threading.Thread(
            target=run_transport,
            name="alphaapollo-codex-responses-upstream",
            daemon=True,
        )
        worker.start()
        sequence = 0
        started = False
        successful_end = False
        deadline = time.monotonic() + request.timeout_s
        failure: BaseException | None = None
        try:
            while True:
                if cancel.is_set() or self._closing.is_set():
                    failure = ResponsesProxyError("Codex Responses request was cancelled")
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    failure = TimeoutError("Codex Responses request exceeded its deadline")
                    break
                try:
                    kind, value = events.get(timeout=min(_QUEUE_POLL_S, remaining))
                except queue.Empty:
                    if worker_done.is_set() and events.empty():
                        failure = ResponsesProxyProtocolError(
                            "upstream response ended without a terminal event"
                        )
                        break
                    continue
                if kind == "start":
                    response = value
                    assert isinstance(response, ResponsesUpstreamResponse)
                    started = True
                    yield {
                        "version": RESPONSES_PROXY_PROTOCOL_VERSION,
                        "kind": _START_KIND,
                        "episode_id": self._episode_id,
                        "request_id": request.request_id,
                        "status": response.status,
                        "reason": response.reason,
                        "headers": [
                            [name, header_value] for name, header_value in response.headers
                        ],
                    }
                    continue
                if kind == "body":
                    chunk = value
                    assert isinstance(chunk, bytes)
                    self._reserve_response_bytes(len(chunk))
                    yield {
                        "version": RESPONSES_PROXY_PROTOCOL_VERSION,
                        "kind": _BODY_KIND,
                        "episode_id": self._episode_id,
                        "request_id": request.request_id,
                        "sequence": sequence,
                        "data_base64": base64.b64encode(chunk).decode("ascii"),
                    }
                    sequence += 1
                    continue
                if kind == "end":
                    successful_end = True
                    yield {
                        "version": RESPONSES_PROXY_PROTOCOL_VERSION,
                        "kind": _END_KIND,
                        "episode_id": self._episode_id,
                        "request_id": request.request_id,
                        "sequence": sequence,
                    }
                    return
                if kind == "error":
                    failure = value
                    break
                failure = ResponsesProxyProtocolError("unknown upstream worker event")
                break
        except GeneratorExit:
            cancel.set()
            raise
        except BaseException as exc:  # noqa: BLE001 - converted to a terminal frame
            failure = exc
        finally:
            cancel.set()
            if not successful_end:
                with contextlib.suppress(BaseException):
                    self._transport.close()
            if not worker_done.wait(self._limits.cleanup_timeout_s):
                worker.join(timeout=self._limits.cleanup_timeout_s)
                if worker.is_alive():
                    cleanup_error = RuntimeError(
                        "upstream Responses worker did not stop after cancellation"
                    )
                    self._record_fatal(cleanup_error)
                    if failure is None:
                        failure = cleanup_error
            else:
                worker.join(timeout=0)
        if failure is not None:
            self._record_fatal(failure)
            yield {
                "version": RESPONSES_PROXY_PROTOCOL_VERSION,
                "kind": _ERROR_KIND,
                "episode_id": self._episode_id,
                "request_id": request.request_id,
                "status": 502 if started else 503,
                "code": "upstream_failed",
                "message": "host Responses transport failed",
                "after_start": started,
            }

    def _reserve_response_bytes(self, count: int) -> None:
        with self._lock:
            aggregate = self._aggregate_response_bytes + count
            if aggregate > self._limits.max_aggregate_response_bytes:
                raise ResponsesProxyProtocolError("Responses response bytes exceed Episode limit")
            self._aggregate_response_bytes = aggregate

    def _protocol_failure(
        self,
        message: Mapping[str, Any],
        detail: str,
        *,
        request_id: str | None = None,
    ) -> Iterator[Mapping[str, Any]]:
        error = ResponsesProxyProtocolError(detail)
        self._record_fatal(error)
        yield {
            "version": RESPONSES_PROXY_PROTOCOL_VERSION,
            "kind": _ERROR_KIND,
            "episode_id": self._episode_id,
            "request_id": request_id or _safe_request_id(message.get("request_id")),
            "status": 403,
            "code": "request_rejected",
            "message": "Responses request rejected by host policy",
            "after_start": False,
        }

    def _record_fatal(self, exc: BaseException) -> None:
        with self._lock:
            if self._fatal_error is None:
                self._fatal_error = exc


class _ResponsesProxyHandler:
    def __init__(self, owner: HostResponsesProxy) -> None:
        self._owner = owner
        self._request_ids: set[str] = set()

    def handle_message(self, message: Mapping[str, Any]) -> Iterable[Mapping[str, Any]]:
        request_id = message.get("request_id")
        if isinstance(request_id, str):
            self._request_ids.add(request_id)
        return self._owner._handle(message)

    def delivery_failed(
        self,
        request: Mapping[str, Any],
        _response: Mapping[str, Any],
        _exc: BaseException,
    ) -> None:
        request_id = request.get("request_id")
        if isinstance(request_id, str):
            with self._owner._lock:
                cancel = self._owner._active.get(request_id)
            if cancel is not None:
                cancel.set()

    def close(self) -> None:
        for request_id in self._request_ids:
            with self._owner._lock:
                cancel = self._owner._active.get(request_id)
            if cancel is not None:
                cancel.set()


def _require_environment_namespace(
    item: Mapping[str, Any],
    expected_tools: Sequence[Mapping[str, Any]],
) -> None:
    required_item_fields = {"id", "role", "tools", "type"}
    if set(item) != required_item_fields:
        raise ResponsesProxyProtocolError(
            "Environment additional_tools item fields do not match the reviewed shape"
        )
    item_id = item.get("id")
    if not isinstance(item_id, str) or not item_id.strip():
        raise ResponsesProxyProtocolError("Environment additional_tools id is invalid")
    if item.get("role") != "developer":
        raise ResponsesProxyProtocolError(
            "Environment additional_tools item must have developer role"
        )
    namespaces = item.get("tools")
    if not isinstance(namespaces, list) or len(namespaces) != 1:
        raise ResponsesProxyProtocolError(
            "Environment additional_tools must contain only the AlphaApollo namespace"
        )
    namespace = namespaces[0]
    if not isinstance(namespace, Mapping):
        raise ResponsesProxyProtocolError("Environment namespace must be an object")
    if set(namespace) != {"description", "name", "tools", "type"}:
        raise ResponsesProxyProtocolError(
            "Environment namespace fields do not match the reviewed shape"
        )
    if (
        namespace.get("type") != "namespace"
        or namespace.get("name") != _ENVIRONMENT_NAMESPACE
        or namespace.get("description") != _ENVIRONMENT_NAMESPACE_DESCRIPTION
    ):
        raise ResponsesProxyProtocolError("Environment namespace identity is invalid")
    _require_exact_environment_tools(
        namespace.get("tools"),
        expected_tools,
        where="AlphaApollo Environment namespace tools",
    )


def _require_exact_environment_tools(
    value: Any,
    expected_tools: Sequence[Mapping[str, Any]],
    *,
    where: str,
) -> None:
    if not isinstance(value, list) or len(value) != len(expected_tools):
        raise ResponsesProxyProtocolError(
            f"{where} do not exactly match the reviewed evaluation catalog"
        )
    expected_by_name = {tool["name"]: tool for tool in expected_tools}
    actual_by_name: dict[str, Mapping[str, Any]] = {}
    for tool in value:
        if not isinstance(tool, Mapping):
            raise ResponsesProxyProtocolError(f"{where} contain a non-object tool")
        name = tool.get("name")
        if not isinstance(name, str) or name in actual_by_name:
            raise ResponsesProxyProtocolError(f"{where} contain a duplicate or invalid name")
        actual_by_name[name] = tool
    if actual_by_name.keys() != expected_by_name.keys():
        raise ResponsesProxyProtocolError(
            f"{where} names do not exactly match the reviewed evaluation catalog"
        )
    for name, expected in expected_by_name.items():
        if not _json_exact_equal(dict(actual_by_name[name]), dict(expected)):
            raise ResponsesProxyProtocolError(
                f"{where} definition for {name!r} changed from the reviewed catalog"
            )


def _normalize_tools(
    values: Sequence[CodexResponsesTool | Mapping[str, Any]],
) -> tuple[CodexResponsesTool, ...]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise TypeError("Responses proxy tools must be a sequence")
    tools = tuple(
        value
        if isinstance(value, CodexResponsesTool)
        else CodexResponsesTool.from_dynamic_tool(value)
        for value in values
    )
    names = [tool.name for tool in tools]
    if len(set(names)) != len(names):
        raise ValueError("Responses proxy tools contain duplicate names")
    return tools


def _forward_headers(value: Any) -> tuple[tuple[str, str], ...]:
    if not isinstance(value, list):
        raise ResponsesProxyProtocolError("Responses request headers must be an array")
    headers: list[tuple[str, str]] = []
    seen: set[str] = set()
    total = 0
    for item in value:
        if (
            not isinstance(item, list)
            or len(item) != 2
            or not all(isinstance(part, str) for part in item)
        ):
            raise ResponsesProxyProtocolError("Responses request header is invalid")
        name, header_value = item
        normalized = name.lower()
        if name != normalized or _HEADER_NAME_PATTERN.fullmatch(name) is None:
            raise ResponsesProxyProtocolError("Responses request header name is not normalized")
        if normalized not in _FORWARDED_REQUEST_HEADERS:
            raise ResponsesProxyProtocolError(
                f"Responses request header {normalized!r} is not permitted"
            )
        if normalized in seen:
            raise ResponsesProxyProtocolError("Responses request headers contain a duplicate")
        _require_header_value(header_value)
        total += len(name.encode("ascii")) + len(header_value.encode("utf-8")) + 4
        if total > 64 * 1024:
            raise ResponsesProxyProtocolError("Responses request headers exceed their byte limit")
        seen.add(normalized)
        headers.append((normalized, header_value))
    values = dict(headers)
    if values.get("content-type", "").split(";", 1)[0].strip().lower() != "application/json":
        raise ResponsesProxyProtocolError("Responses content-type must be application/json")
    if "text/event-stream" not in values.get("accept", "").lower():
        raise ResponsesProxyProtocolError("Responses accept header must request event-stream")
    return tuple(headers)


def _decode_body(value: Any, limit: int) -> bytes:
    if not isinstance(value, str) or not value:
        raise ResponsesProxyProtocolError("Responses request body must be non-empty base64")
    if len(value) > _base64_size(limit):
        raise ResponsesProxyProtocolError("Responses request body exceeds its byte limit")
    try:
        body = base64.b64decode(value, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ResponsesProxyProtocolError("Responses request body is not valid base64") from exc
    if not body or len(body) > limit:
        raise ResponsesProxyProtocolError("Responses request body exceeds its byte limit")
    return body


def _validate_upstream_response(
    response: ResponsesUpstreamResponse,
    limits: ResponsesProxyLimits,
) -> None:
    if not isinstance(response, ResponsesUpstreamResponse):
        raise ResponsesProxyProtocolError(
            "upstream transport must return ResponsesUpstreamResponse"
        )
    if (
        isinstance(response.status, bool)
        or not isinstance(response.status, int)
        or not 200 <= response.status <= 599
    ):
        raise ResponsesProxyProtocolError("upstream response status is invalid")
    if not isinstance(response.reason, str):
        raise ResponsesProxyProtocolError("upstream response reason must be a string")
    _require_header_value(response.reason)
    if not response.reason.isascii():
        raise ResponsesProxyProtocolError("upstream response reason must be ASCII")
    if isinstance(response.headers, (str, bytes)) or not isinstance(
        response.headers,
        Sequence,
    ):
        raise ResponsesProxyProtocolError("upstream response headers must be a sequence")
    if len(response.headers) > limits.max_response_headers:
        raise ResponsesProxyProtocolError("upstream response has too many headers")
    normalized: list[tuple[str, str]] = []
    total = 0
    for item in response.headers:
        if not isinstance(item, tuple) or len(item) != 2:
            raise ResponsesProxyProtocolError("upstream response header is invalid")
        name, value = item
        if not isinstance(name, str) or not isinstance(value, str):
            raise ResponsesProxyProtocolError("upstream response header must contain strings")
        if _HEADER_NAME_PATTERN.fullmatch(name) is None:
            raise ResponsesProxyProtocolError("upstream response header name is invalid")
        _require_header_value(value)
        try:
            encoded_value = value.encode("latin-1")
        except UnicodeEncodeError as exc:
            raise ResponsesProxyProtocolError("upstream response header must be Latin-1") from exc
        total += len(name.encode("ascii")) + len(encoded_value) + 4
        if total > limits.max_response_header_bytes:
            raise ResponsesProxyProtocolError("upstream response headers exceed their byte limit")
        normalized.append((name, value))
    response.headers = tuple(normalized)
    if isinstance(response.body, (bytes, str)) or not isinstance(response.body, Iterable):
        raise ResponsesProxyProtocolError("upstream response body must be a byte iterable")


def _normalize_fixed_headers(values: Mapping[str, str]) -> dict[str, str]:
    if not isinstance(values, Mapping):
        raise TypeError("fixed upstream headers must be a mapping")
    normalized: dict[str, str] = {}
    forbidden = _HOP_BY_HOP_HEADERS | {
        "authorization",
        "content-length",
        "host",
        "proxy-authorization",
    }
    for raw_name, value in values.items():
        if not isinstance(raw_name, str) or not isinstance(value, str):
            raise TypeError("fixed upstream headers must contain strings")
        name = raw_name.lower()
        if _HEADER_NAME_PATTERN.fullmatch(name) is None:
            raise ValueError("fixed upstream header name is invalid")
        if name in forbidden:
            raise ValueError(f"fixed upstream header {name!r} is owned by the transport")
        _require_header_value(value)
        if name in normalized:
            raise ValueError("fixed upstream headers contain a duplicate")
        normalized[name] = value
    return normalized


def _parse_fixed_endpoint(value: str, *, allow_insecure_loopback: bool) -> SplitResult:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("upstream Responses endpoint must be non-empty")
    parsed = urlsplit(value)
    if (
        parsed.query
        or parsed.fragment
        or parsed.username is not None
        or parsed.password is not None
    ):
        raise ValueError("upstream Responses endpoint cannot contain query, fragment, or userinfo")
    if parsed.path != "/v1/responses":
        raise ValueError("upstream Responses endpoint path must be exactly /v1/responses")
    try:
        _ = parsed.port
    except ValueError as exc:
        raise ValueError("upstream Responses endpoint port is invalid") from exc
    if parsed.scheme == "https" and parsed.hostname:
        return parsed
    if (
        allow_insecure_loopback
        and parsed.scheme == "http"
        and parsed.hostname in {"127.0.0.1", "::1", "localhost"}
    ):
        return parsed
    raise ValueError("upstream Responses endpoint must use HTTPS")


def _json_mapping_copy(value: Any, *, where: str) -> dict[str, Any]:
    copied = _json_value_copy(value, where=where)
    if not isinstance(copied, dict):
        raise TypeError(f"{where} must be a mapping")
    return copied


def _json_value_copy(value: Any, *, where: str) -> Any:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{where} contains a non-finite number")
        return value
    if isinstance(value, Mapping):
        copied: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(f"{where} contains a non-string key")
            copied[key] = _json_value_copy(item, where=f"{where}.{key}")
        return copied
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return [
            _json_value_copy(item, where=f"{where}[{index}]") for index, item in enumerate(value)
        ]
    raise TypeError(f"{where} contains non-JSON value {type(value).__name__}")


def _json_exact_equal(left: Any, right: Any) -> bool:
    """Compare JSON values without Python's bool/int/float equivalence."""

    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(
            _json_exact_equal(left[key], right[key]) for key in left
        )
    if isinstance(left, list):
        return len(left) == len(right) and all(
            _json_exact_equal(left_item, right_item)
            for left_item, right_item in zip(left, right, strict=True)
        )
    return bool(left == right)


def _request_id(value: Any) -> str:
    if not isinstance(value, str) or _REQUEST_ID_PATTERN.fullmatch(value) is None:
        raise ResponsesProxyProtocolError("Responses request_id is invalid")
    return value


def _safe_request_id(value: Any) -> str:
    return value if isinstance(value, str) and _REQUEST_ID_PATTERN.fullmatch(value) else "invalid"


def _require_header_value(value: str) -> None:
    if "\r" in value or "\n" in value or "\0" in value:
        raise ResponsesProxyProtocolError("HTTP header value contains a forbidden character")
    if any(ord(character) < 32 and character != "\t" for character in value):
        raise ResponsesProxyProtocolError("HTTP header value contains a control character")


def _split_bytes(value: bytes, size: int) -> Iterator[bytes]:
    for start in range(0, len(value), size):
        yield value[start : start + size]


def _base64_size(decoded_size: int) -> int:
    return 4 * ((decoded_size + 2) // 3)


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON number {value!r} is not permitted")


def _reject_duplicate_object_keys(values: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in values:
        if key in result:
            raise ValueError(f"duplicate JSON object key {key!r}")
        result[key] = value
    return result
