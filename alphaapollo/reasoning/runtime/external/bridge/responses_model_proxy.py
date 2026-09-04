# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Lossless Responses v2 model authority for isolated external agents.

The external agent runs in a network namespace with no provider credential.  A reviewed
sandbox-local relay accepts only ``POST /v1/responses`` on loopback, then sends
the original request body over this authenticated per-Episode task socket.  The
host validates a JSON copy but forwards the original bytes once, without retry.

``bridge.model_proxy`` is the sole public model-proxy authority.  It re-exports
this separately scoped v2 protocol beside the unchanged bounded-content v1
protocol.  The two versions intentionally use different descriptors, scopes,
frames, and request types, so neither endpoint accepts the other's messages.
This implementation fails closed when the reviewed request shape changes.
"""

from __future__ import annotations

import base64
import binascii
import contextlib
import hmac
import http.client
import ipaddress
import json
import math
import re
import socket
import ssl
import sys
import threading
import time
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from queue import Empty as QueueEmpty
from queue import Full as QueueFull
from queue import Queue
from types import MappingProxyType
from typing import Any, Protocol
from urllib.parse import SplitResult, urlsplit

from alphaapollo.reasoning.runtime.external.bridge.mcp_config import BRIDGE_INSTRUCTIONS
from alphaapollo.reasoning.runtime.external.bridge.task_socket import (
    AuthenticatedTaskSocketServer,
)
from alphaapollo.reasoning.runtime.external.cli import host_cli_runner

__all__ = [
    "RESPONSES_MODEL_PROXY_DESCRIPTOR_NAME",
    "RESPONSES_MODEL_PROXY_SOCKET_NAME",
    "RESPONSES_MODEL_PROXY_PROTOCOL_SCOPE",
    "RESPONSES_MODEL_PROXY_PROTOCOL_VERSION",
    "RESPONSES_MODEL_REQUEST_KIND",
    "RESPONSES_MODEL_CANCEL_KIND",
    "RESPONSES_MODEL_CANCELLED_KIND",
    "RESPONSES_MODEL_START_KIND",
    "RESPONSES_MODEL_BODY_KIND",
    "RESPONSES_MODEL_END_KIND",
    "RESPONSES_MODEL_ERROR_KIND",
    "ResponsesFunctionTool",
    "FixedHttpResponsesTransport",
    "HostResponsesModelProxy",
    "ResponsesModelProxyError",
    "ResponsesModelProxyFatalError",
    "ResponsesModelProxyLimits",
    "ResponsesModelProxyProtocolError",
    "ResponsesUpstreamRequest",
    "ResponsesUpstreamResponse",
    "ResponsesUpstreamTransport",
]

RESPONSES_MODEL_PROXY_DESCRIPTOR_NAME = ".alphaapollo-model-responses.json"
RESPONSES_MODEL_PROXY_SOCKET_NAME = ".alphaapollo-model-responses.sock"
RESPONSES_MODEL_PROXY_PROTOCOL_SCOPE = "lossless-responses-http-sse"
RESPONSES_MODEL_PROXY_PROTOCOL_VERSION = 2

RESPONSES_MODEL_REQUEST_KIND = "responses_request"
RESPONSES_MODEL_CANCEL_KIND = "responses_cancel"
RESPONSES_MODEL_CANCELLED_KIND = "responses_cancelled"
RESPONSES_MODEL_START_KIND = "responses_start"
RESPONSES_MODEL_BODY_KIND = "responses_body"
RESPONSES_MODEL_END_KIND = "responses_end"
RESPONSES_MODEL_ERROR_KIND = "responses_error"

_REQUEST_KIND = RESPONSES_MODEL_REQUEST_KIND
_CANCEL_KIND = RESPONSES_MODEL_CANCEL_KIND
_CANCELLED_KIND = RESPONSES_MODEL_CANCELLED_KIND
_START_KIND = RESPONSES_MODEL_START_KIND
_BODY_KIND = RESPONSES_MODEL_BODY_KIND
_END_KIND = RESPONSES_MODEL_END_KIND
_ERROR_KIND = RESPONSES_MODEL_ERROR_KIND
# One absolute deadline covers endpoint resolution, TCP connect, and TLS setup.
_HTTP_CONNECT_TIMEOUT_S = 5.0
_HTTP_REVOKE_TIMEOUT_S = 2.0
_TCP_FALLBACK_SLICE_S = 0.25
_TLS_HANDSHAKE_POLL_S = 0.05
_DNS_RESOLVER_MAX_OUTPUT_BYTES = 64 * 1024
_DNS_RESOLVER_PROGRAM = """
import json
import socket
import sys

records = []
seen = set()
for family, socktype, proto, _canonname, sockaddr in socket.getaddrinfo(
    sys.argv[1], int(sys.argv[2]), type=socket.SOCK_STREAM
):
    if family not in (socket.AF_INET, socket.AF_INET6):
        continue
    record = [family, socktype, proto, list(sockaddr)]
    key = json.dumps(record, separators=(",", ":"))
    if key in seen:
        continue
    seen.add(key)
    records.append(record)
    if len(records) == 32:
        break
sys.stdout.write(json.dumps(records, separators=(",", ":")))
"""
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
        "x-codex-turn-state",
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
_ENVIRONMENT_NAMESPACE_DESCRIPTION = BRIDGE_INSTRUCTIONS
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


class ResponsesModelProxyError(RuntimeError):
    """Base class for the lossless Responses model-proxy boundary."""


class ResponsesModelProxyProtocolError(ResponsesModelProxyError, ValueError):
    """The sandbox peer or upstream adapter violated the closed protocol."""


class ResponsesModelProxyFatalError(ResponsesModelProxyError):
    """An Episode-scoped proxy failed and the run must not publish a result."""


@dataclass(frozen=True, slots=True)
class ResponsesFunctionTool:
    """One exact app-server dynamic tool as encoded in a Responses request."""

    name: str
    description: str
    input_schema: Mapping[str, Any]

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Responses function tool name must be non-empty")
        if not isinstance(self.description, str):
            raise TypeError("Responses function tool description must be a string")
        schema = _json_mapping_copy(self.input_schema, where=f"tool {self.name!r} schema")
        object.__setattr__(self, "input_schema", MappingProxyType(schema))

    @classmethod
    def from_function_tool(cls, value: Mapping[str, Any]) -> ResponsesFunctionTool:
        """Read the exact function-only ``thread/start.dynamicTools`` shape."""

        if not isinstance(value, Mapping):
            raise TypeError("Responses function tool must be a mapping")
        allowed = {"type", "name", "description", "inputSchema", "deferLoading"}
        if unknown := set(value) - allowed:
            raise ValueError(f"Responses function tool has unknown fields: {sorted(unknown)}")
        if value.get("type") != "function":
            raise ValueError("Responses function tools must have type 'function'")
        if value.get("deferLoading") not in (None, False):
            raise ValueError("reviewed Responses function tools cannot be deferred")
        required = {"type", "name", "description", "inputSchema"}
        if not required.issubset(value):
            raise ValueError("Responses function tool is missing a required field")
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
class ResponsesModelProxyLimits:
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


class _HttpConnectionOwner:
    """Idempotently revoke one HTTP request, including a blocked body read."""

    def __init__(self, connection: http.client.HTTPConnection) -> None:
        self.connection = connection
        self._socket: socket.socket | None = None
        self._active_io = 0
        self._revoked = False
        self._closed = False
        self._closing = False
        self._close_error: BaseException | None = None
        self._lock = threading.RLock()
        self._condition = threading.Condition(self._lock)
        self._done = threading.Event()

    @property
    def raw_socket(self) -> socket.socket | None:
        with self._lock:
            return self._socket

    @property
    def revoked(self) -> bool:
        with self._lock:
            return self._revoked

    def capture_socket(self) -> None:
        """Retain the socket before ``getresponse`` can detach it."""

        raw_socket = getattr(self.connection, "sock", None)
        if raw_socket is None:
            return
        self.capture_raw_socket(raw_socket)

    def capture_raw_socket(self, raw_socket: socket.socket) -> None:
        """Retain a newly connected socket before TLS or request I/O."""

        with self._lock:
            if not self._revoked:
                self._socket = raw_socket
                return
        _close_raw_socket(raw_socket)
        raise ResponsesModelProxyError("upstream HTTP connection was revoked")

    def discard_raw_socket(self, raw_socket: socket.socket) -> None:
        """Close one failed connection candidate through the lifecycle owner."""

        with self._lock:
            if self._socket is raw_socket:
                self._socket = None
        _close_raw_socket(raw_socket)

    @contextlib.contextmanager
    def io(self) -> Iterator[None]:
        """Mark an operation so close never races ``HTTPResponse`` internals."""

        with self._condition:
            if self._revoked:
                raise ResponsesModelProxyError("upstream HTTP connection was revoked")
            self._active_io += 1
        try:
            yield
        finally:
            with self._condition:
                self._active_io -= 1
                self._condition.notify_all()

    def watch_cancel(self, cancel: threading.Event) -> None:
        """Revoke the request promptly when its Episode cancellation fires."""

        def wait_for_cancel() -> None:
            while not self._done.wait(0.02):
                if cancel.is_set():
                    self.revoke()
                    return

        threading.Thread(
            target=wait_for_cancel,
            name="alphaapollo-responses-http-cancel",
            daemon=True,
        ).start()

    def revoke(self) -> None:
        with self._lock:
            if self._revoked:
                return
            self._revoked = True
            raw_socket = self._socket or getattr(self.connection, "sock", None)
            self._done.set()
        if raw_socket is not None:
            with contextlib.suppress(OSError):
                raw_socket.shutdown(socket.SHUT_RDWR)

    def close(self) -> None:
        self.revoke()
        deadline = time.monotonic() + _HTTP_REVOKE_TIMEOUT_S
        with self._condition:
            while self._closing and not self._closed:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise ResponsesModelProxyError(
                        "upstream HTTP connection cleanup did not complete"
                    )
                self._condition.wait(remaining)
            if self._closed:
                if self._close_error is not None:
                    raise self._close_error
                return
            self._closing = True
            while self._active_io:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    self._closing = False
                    self._condition.notify_all()
                    raise ResponsesModelProxyError(
                        "upstream HTTP I/O did not stop after revocation"
                    )
                self._condition.wait(remaining)
            raw_socket = self._socket or getattr(self.connection, "sock", None)
        close_error: BaseException | None = None
        try:
            self.connection.close()
        except OSError:
            pass
        except BaseException as exc:  # noqa: BLE001 - retain for every concurrent closer
            close_error = exc
        if raw_socket is not None:
            with contextlib.suppress(OSError):
                raw_socket.close()
        with self._condition:
            self._socket = None
            self._close_error = close_error
            self._closed = True
            self._closing = False
            self._condition.notify_all()
        if close_error is not None:
            raise close_error


def _close_raw_socket(raw_socket: socket.socket) -> None:
    with contextlib.suppress(OSError):
        raw_socket.shutdown(socket.SHUT_RDWR)
    with contextlib.suppress(OSError):
        raw_socket.close()


def _install_bounded_connector(
    connection: http.client.HTTPConnection,
    owner: _HttpConnectionOwner,
    *,
    cancel: threading.Event,
    deadline: float,
) -> None:
    """Give HTTPConnection a bounded, cancellable DNS and TCP connector."""

    def create_connection(
        address: tuple[str, int],
        _timeout: object = None,
        source_address: tuple[str, int] | None = None,
    ) -> socket.socket:
        addresses = _resolve_endpoint_addresses(
            address[0],
            address[1],
            cancel=cancel,
            deadline=deadline,
        )
        last_error: OSError | None = None
        for index, (family, socktype, proto, sockaddr) in enumerate(addresses):
            if cancel.is_set() or owner.revoked:
                raise ResponsesModelProxyError("upstream HTTP connection was revoked")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("upstream HTTP connection exceeded its deadline")
            # A blackholed first DNS answer must not consume the entire shared
            # connect deadline and starve a healthy fallback address. The last
            # candidate receives every remaining millisecond.
            candidates_left = len(addresses) - index
            candidate_timeout = (
                remaining
                if candidates_left == 1
                else min(remaining / candidates_left, _TCP_FALLBACK_SLICE_S)
            )
            raw_socket: socket.socket | None = None
            captured = False
            try:
                raw_socket = socket.socket(family, socktype, proto)
                raw_socket.settimeout(candidate_timeout)
                if source_address is not None:
                    raw_socket.bind(source_address)
                owner.capture_raw_socket(raw_socket)
                captured = True
                raw_socket.connect(sockaddr)
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("upstream HTTP connection exceeded its deadline")
                raw_socket.settimeout(remaining)
                return raw_socket
            except OSError as exc:
                last_error = exc
                if captured and raw_socket is not None:
                    owner.discard_raw_socket(raw_socket)
                elif raw_socket is not None:
                    _close_raw_socket(raw_socket)
        if last_error is not None:
            raise last_error
        raise ResponsesModelProxyError("upstream endpoint resolved no usable address")

    connection._create_connection = create_connection  # type: ignore[attr-defined]  # noqa: SLF001


def _connect_http_connection(
    connection: http.client.HTTPConnection,
    owner: _HttpConnectionOwner,
    *,
    cancel: threading.Event,
    deadline: float,
) -> None:
    """Connect once, exposing the live TLS socket to its owner before handshake."""

    context = getattr(connection, "_context", None)
    if not isinstance(context, ssl.SSLContext):
        connection.connect()
        owner.capture_socket()
        return

    raw_socket = connection._create_connection(  # type: ignore[attr-defined]  # noqa: SLF001
        (connection.host, connection.port),
        connection.timeout,
        connection.source_address,
    )
    connection.sock = raw_socket
    tunnel_host = getattr(connection, "_tunnel_host", None)
    if tunnel_host:
        connection._tunnel()  # noqa: SLF001 - mirror HTTPSConnection.connect
    server_hostname = tunnel_host or connection.host
    tls_socket = context.wrap_socket(
        connection.sock,
        server_hostname=server_hostname,
        do_handshake_on_connect=False,
    )
    connection.sock = tls_socket
    owner.capture_socket()
    while True:
        if cancel.is_set() or owner.revoked:
            raise ResponsesModelProxyError("upstream TLS handshake was cancelled")
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("upstream TLS handshake exceeded its deadline")
        tls_socket.settimeout(min(_TLS_HANDSHAKE_POLL_S, remaining))
        try:
            tls_socket.do_handshake()
            return
        except (TimeoutError, ssl.SSLWantReadError, ssl.SSLWantWriteError):
            continue


def _resolve_endpoint_addresses(
    host: str,
    port: int,
    *,
    cancel: threading.Event,
    deadline: float,
) -> tuple[tuple[int, int, int, tuple[Any, ...]], ...]:
    """Resolve a fixed endpoint without leaving an unkillable resolver thread."""

    numeric = _numeric_endpoint_address(host, port)
    if numeric is not None:
        return (numeric,)
    if cancel.is_set():
        raise ResponsesModelProxyError("upstream endpoint resolution was cancelled")
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("upstream endpoint resolution exceeded its deadline")
    run = host_cli_runner(
        [
            sys.executable,
            "-I",
            "-S",
            "-c",
            _DNS_RESOLVER_PROGRAM,
            host,
            str(port),
        ],
        prompt="",
        workspace=Path(sys.executable).resolve().parent,
        timeout_s=remaining,
        env={"LANG": "C", "LC_ALL": "C"},
        cancel=cancel,
        max_output_bytes=_DNS_RESOLVER_MAX_OUTPUT_BYTES,
    )
    if run.cleanup_incomplete:
        raise ResponsesModelProxyFatalError("upstream endpoint resolver cleanup did not complete")
    if run.cancelled or cancel.is_set():
        raise ResponsesModelProxyError("upstream endpoint resolution was cancelled")
    if run.timed_out:
        raise TimeoutError("upstream endpoint resolution exceeded its deadline")
    if run.output_limited:
        raise ResponsesModelProxyError("upstream endpoint resolution result is too large")
    if run.returncode != 0:
        raise ResponsesModelProxyError("upstream endpoint resolution failed")
    return _decode_resolved_addresses(run.stdout.encode("utf-8"), port=port)


def _numeric_endpoint_address(
    host: str,
    port: int,
) -> tuple[int, int, int, tuple[Any, ...]] | None:
    if "%" in host:
        return None
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return None
    if address.version == 4:
        return (socket.AF_INET, socket.SOCK_STREAM, 0, (str(address), port))
    return (socket.AF_INET6, socket.SOCK_STREAM, 0, (str(address), port, 0, 0))


def _decode_resolved_addresses(
    payload: bytes,
    *,
    port: int,
) -> tuple[tuple[int, int, int, tuple[Any, ...]], ...]:
    try:
        records = json.loads(payload)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ResponsesModelProxyError("upstream endpoint resolver returned invalid data") from exc
    if not isinstance(records, list) or not 1 <= len(records) <= 32:
        raise ResponsesModelProxyError("upstream endpoint resolver returned invalid data")
    addresses: list[tuple[int, int, int, tuple[Any, ...]]] = []
    for record in records:
        if not isinstance(record, list) or len(record) != 4:
            raise ResponsesModelProxyError("upstream endpoint resolver returned invalid data")
        family, socktype, proto, raw_sockaddr = record
        if (
            isinstance(family, bool)
            or not isinstance(family, int)
            or family not in {socket.AF_INET, socket.AF_INET6}
            or isinstance(socktype, bool)
            or not isinstance(socktype, int)
            or socktype != socket.SOCK_STREAM
            or isinstance(proto, bool)
            or not isinstance(proto, int)
            or proto < 0
            or not isinstance(raw_sockaddr, list)
        ):
            raise ResponsesModelProxyError("upstream endpoint resolver returned invalid data")
        expected_parts = 2 if family == socket.AF_INET else 4
        if len(raw_sockaddr) != expected_parts:
            raise ResponsesModelProxyError("upstream endpoint resolver returned invalid data")
        address_text, resolved_port, *suffix = raw_sockaddr
        if (
            not isinstance(address_text, str)
            or isinstance(resolved_port, bool)
            or not isinstance(resolved_port, int)
            or resolved_port != port
            or any(
                isinstance(value, bool) or not isinstance(value, int) or value < 0
                for value in suffix
            )
        ):
            raise ResponsesModelProxyError("upstream endpoint resolver returned invalid data")
        try:
            parsed_address = ipaddress.ip_address(address_text.split("%", 1)[0])
        except ValueError as exc:
            raise ResponsesModelProxyError(
                "upstream endpoint resolver returned invalid data"
            ) from exc
        expected_version = 4 if family == socket.AF_INET else 6
        if parsed_address.version != expected_version:
            raise ResponsesModelProxyError("upstream endpoint resolver returned invalid data")
        addresses.append((family, socktype, proto, tuple(raw_sockaddr)))
    return tuple(addresses)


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
        self._close_lock = threading.Lock()
        self._connections: set[_HttpConnectionOwner] = set()
        self._closed = False

    def send(
        self,
        request: ResponsesUpstreamRequest,
        cancel: threading.Event,
    ) -> ResponsesUpstreamResponse:
        if cancel.is_set():
            raise ResponsesModelProxyError("upstream request was cancelled before dispatch")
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
        owner = _HttpConnectionOwner(connection)
        with self._lock:
            if self._closed:
                owner.close()
                raise ResponsesModelProxyError("upstream transport is closed")
            self._connections.add(owner)
        owner.watch_cancel(cancel)
        try:
            with owner.io():
                connect_deadline = time.monotonic() + min(
                    float(request.timeout_s),
                    _HTTP_CONNECT_TIMEOUT_S,
                )
                _install_bounded_connector(
                    connection,
                    owner,
                    cancel=cancel,
                    deadline=connect_deadline,
                )
                _connect_http_connection(
                    connection,
                    owner,
                    cancel=cancel,
                    deadline=connect_deadline,
                )
                connected_socket = owner.raw_socket
                if connected_socket is not None:
                    connected_socket.settimeout(request.timeout_s)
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
            try:
                owner.close()
            finally:
                self._discard_connection(owner)
            raise

        def chunks() -> Iterator[bytes]:
            deadline = time.monotonic() + request.timeout_s
            while not cancel.is_set():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("upstream Responses stream exceeded its deadline")
                try:
                    with owner.io():
                        raw_socket = owner.raw_socket
                        if raw_socket is not None:
                            raw_socket.settimeout(max(0.001, remaining))
                        chunk = response.read1(48 * 1024)
                except (OSError, http.client.IncompleteRead) as exc:
                    if cancel.is_set():
                        raise ResponsesModelProxyError(
                            "upstream Responses stream was cancelled"
                        ) from exc
                    if owner.revoked:
                        raise ResponsesModelProxyError(
                            "upstream Responses stream was revoked"
                        ) from exc
                    raise
                if not chunk:
                    return
                yield chunk
            raise ResponsesModelProxyError("upstream Responses stream was cancelled")

        def close_response() -> None:
            try:
                owner.close()
            finally:
                self._discard_connection(owner)

        return ResponsesUpstreamResponse(
            status=response.status,
            reason=response.reason or "",
            headers=headers,
            body=chunks(),
            close_callback=close_response,
        )

    def close(self) -> None:
        with self._close_lock:
            with self._lock:
                self._closed = True
                connections = tuple(self._connections)
                self._connections.clear()
            for owner in connections:
                owner.close()

    def _discard_connection(self, owner: _HttpConnectionOwner) -> None:
        with self._lock:
            self._connections.discard(owner)


class HostResponsesModelProxy:
    """Own one authenticated, bounded, transparent Responses route per Episode."""

    def __init__(
        self,
        *,
        episode_id: str,
        descriptor_path: Path | str,
        model: str,
        tools: Sequence[ResponsesFunctionTool | Mapping[str, Any]],
        transport: ResponsesUpstreamTransport,
        socket_path: Path | str | None = None,
        public_socket_path: Path | str | None = None,
        limits: ResponsesModelProxyLimits | None = None,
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
        self._limits = limits or ResponsesModelProxyLimits()
        self._lock = threading.Lock()
        self._close_lock = threading.Lock()
        self._transport_close_lock = threading.Lock()
        self._transport_closed = False
        self._transport_close_error: BaseException | None = None
        self._active: dict[str, threading.Event] = {}
        self._pending_cancellations: set[str] = set()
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
            else descriptor.with_name(RESPONSES_MODEL_PROXY_SOCKET_NAME)
        )
        try:
            self._server = AuthenticatedTaskSocketServer(
                episode_id=episode_id,
                descriptor_path=descriptor,
                socket_path=host_socket,
                public_socket_path=public_socket_path,
                handler_factory=lambda: _ResponsesModelProxyHandler(self),
                max_message_bytes=self._limits.max_frame_bytes,
                idle_timeout_s=(self._limits.request_timeout_s + self._limits.cleanup_timeout_s),
                close_timeout_s=self._limits.cleanup_timeout_s,
                max_connections=self._limits.max_connections,
            )
        except BaseException:
            try:
                self._close_transport_once()
            except BaseException as cleanup_error:
                raise ResponsesModelProxyFatalError(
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

    @property
    def validated_request_count(self) -> int:
        """Return how many live requests passed the closed Responses policy."""

        with self._lock:
            return self._request_count

    def raise_if_failed(self) -> None:
        errors = self.errors
        if errors:
            cause = errors[0]
            if isinstance(cause, ResponsesModelProxyProtocolError):
                raise ResponsesModelProxyFatalError(
                    f"Responses model request violated host policy: {cause}"
                ) from cause
            raise ResponsesModelProxyFatalError("Responses model proxy failed") from cause

    def close(self) -> None:
        """Idempotently revoke the Episode and fail if cleanup is incomplete."""

        with self._close_lock:
            if self._closed:
                return
            self._closed = True
            with self._lock:
                fatal_before_close = self._fatal_error
                self._closing.set()
                self._pending_cancellations.clear()
                active = tuple(self._active.values())
            for cancel in active:
                cancel.set()
            cleanup_errors: list[BaseException] = []
            try:
                self._close_transport_once()
            except BaseException as exc:  # noqa: BLE001 - cleanup must be reported
                cleanup_errors.append(exc)
            try:
                self._server.close()
            except BaseException as exc:  # noqa: BLE001 - cleanup must be reported
                cleanup_errors.append(exc)
            with self._lock:
                fatal_during_close = self._fatal_error if fatal_before_close is None else None
                if self._active:
                    cleanup_errors.append(
                        RuntimeError("Responses proxy retained active upstream requests")
                    )
                if fatal_during_close is not None:
                    cleanup_errors.append(fatal_during_close)
                if cleanup_errors and self._fatal_error is None:
                    self._fatal_error = cleanup_errors[0]
        if cleanup_errors:
            raise ResponsesModelProxyFatalError(
                "Responses model proxy cleanup failed"
            ) from cleanup_errors[0]

    def _close_transport_once(self) -> None:
        """Close the host-only transport at most once across every exit path."""

        with self._transport_close_lock:
            if self._transport_closed:
                if self._transport_close_error is not None:
                    raise self._transport_close_error
                return
            self._transport_closed = True
            try:
                self._transport.close()
            except BaseException as exc:  # noqa: BLE001 - retained for all cleanup paths
                self._transport_close_error = exc
                raise

    def __enter__(self) -> HostResponsesModelProxy:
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
        required = {"version", "scope", "kind", "episode_id", "request_id"}
        if set(message) != required:
            return next(iter(self._protocol_failure(message, "invalid cancellation fields")))
        try:
            self._validate_envelope_identity(message)
            request_id = _request_id(message.get("request_id"))
        except ResponsesModelProxyProtocolError as exc:
            return next(iter(self._protocol_failure(message, str(exc))))
        overflow_detail: str | None = None
        with self._lock:
            cancel = self._active.get(request_id)
            if cancel is not None:
                cancel.set()
                status = "cancelled"
            elif self._closing.is_set() or request_id in self._seen_request_ids:
                # A completed request cannot become active again because IDs
                # are single-use, so retaining its cancellation cannot help.
                status = "not_active"
            elif request_id in self._pending_cancellations:
                status = "cancelled"
            elif len(self._pending_cancellations) >= self._limits.max_requests:
                # Fail closed rather than acknowledge a cancellation that was
                # not retained and then allow its data request upstream.
                overflow_detail = "pending Responses cancellations exceed Episode limit"
                if self._fatal_error is None:
                    self._fatal_error = ResponsesModelProxyProtocolError(overflow_detail)
                status = "not_active"
            else:
                self._pending_cancellations.add(request_id)
                status = "cancelled"
        if overflow_detail is not None:
            return next(
                iter(
                    self._protocol_failure(
                        message,
                        overflow_detail,
                        request_id=request_id,
                    )
                )
            )
        return {
            "version": RESPONSES_MODEL_PROXY_PROTOCOL_VERSION,
            "scope": RESPONSES_MODEL_PROXY_PROTOCOL_SCOPE,
            "kind": _CANCELLED_KIND,
            "episode_id": self._episode_id,
            "request_id": request_id,
            "status": status,
        }

    def _responses(self, message: Mapping[str, Any]) -> Iterator[Mapping[str, Any]]:
        request_id = _safe_request_id(message.get("request_id"))
        try:
            request = self._validate_request(message)
            cancel, pre_cancelled = self._reserve_request(request)
        except ResponsesModelProxyProtocolError as exc:
            yield from self._protocol_failure(message, str(exc), request_id=request_id)
            return
        if pre_cancelled:
            try:
                yield self._cancelled_request_frame(request.request_id, after_start=False)
            finally:
                self._release_request(request.request_id)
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
            "scope",
            "kind",
            "episode_id",
            "request_id",
            "method",
            "path",
            "headers",
            "body_base64",
        }
        if set(message) != required:
            raise ResponsesModelProxyProtocolError("Responses request fields do not match protocol")
        self._validate_envelope_identity(message)
        request_id = _request_id(message.get("request_id"))
        if message.get("method") != "POST" or message.get("path") != "/v1/responses":
            raise ResponsesModelProxyProtocolError("only POST /v1/responses is permitted")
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
        if message.get("version") != RESPONSES_MODEL_PROXY_PROTOCOL_VERSION:
            raise ResponsesModelProxyProtocolError("unsupported Responses proxy protocol version")
        if message.get("scope") != RESPONSES_MODEL_PROXY_PROTOCOL_SCOPE:
            raise ResponsesModelProxyProtocolError("unsupported Responses model-proxy scope")
        episode_id = message.get("episode_id")
        if not isinstance(episode_id, str) or not hmac.compare_digest(
            episode_id,
            self._episode_id,
        ):
            raise ResponsesModelProxyProtocolError("Responses request belongs to another Episode")

    def _validate_body(self, body: bytes) -> None:
        try:
            record = json.loads(
                body,
                parse_constant=_reject_json_constant,
                object_pairs_hook=_reject_duplicate_object_keys,
            )
        except (RecursionError, UnicodeDecodeError, ValueError) as exc:
            raise ResponsesModelProxyProtocolError(
                "Responses body is not valid strict JSON"
            ) from exc
        if not isinstance(record, dict):
            raise ResponsesModelProxyProtocolError("Responses body must be a JSON object")
        if forbidden := set(record) & _FORBIDDEN_BODY_FIELDS:
            raise ResponsesModelProxyProtocolError(
                f"Responses body contains forbidden route/state fields: {sorted(forbidden)}"
            )
        if unreviewed := set(record) - _REVIEWED_BODY_FIELDS:
            raise ResponsesModelProxyProtocolError(
                f"Responses body contains unreviewed top-level fields: {sorted(unreviewed)}"
            )
        if record.get("model") != self._model:
            raise ResponsesModelProxyProtocolError("Responses body changed the fixed model")
        if record.get("stream") is not True:
            raise ResponsesModelProxyProtocolError("Responses model requests must stream")
        if record.get("store") is not False:
            raise ResponsesModelProxyProtocolError(
                "Responses model requests must disable provider storage"
            )
        if record.get("tool_choice") != "auto":
            raise ResponsesModelProxyProtocolError(
                "Responses model requests must use the reviewed automatic tool choice"
            )
        if not isinstance(record.get("parallel_tool_calls"), bool):
            raise ResponsesModelProxyProtocolError(
                "Responses model parallel_tool_calls must be a boolean"
            )
        reasoning = record.get("reasoning")
        if (
            not isinstance(reasoning, Mapping)
            or reasoning.get("effort") != _REVIEWED_REASONING_EFFORT
        ):
            raise ResponsesModelProxyProtocolError(
                "Responses model reasoning effort must match the reviewed low profile"
            )
        self._validate_environment_tools(record)

    def _validate_environment_tools(self, record: Mapping[str, Any]) -> None:
        input_items = record.get("input")
        if not isinstance(input_items, list) or not all(
            isinstance(item, Mapping) for item in input_items
        ):
            raise ResponsesModelProxyProtocolError("Responses model input must be an item array")

        additional_tools: list[Mapping[str, Any]] = []
        for item in input_items:
            item_type = item.get("type")
            if isinstance(item_type, str) and item_type in _FORBIDDEN_TOOL_DISCOVERY_ITEM_TYPES:
                raise ResponsesModelProxyProtocolError(
                    "reviewed Responses requests cannot expose client tool discovery"
                )
            if item_type == _ADDITIONAL_TOOLS_TYPE:
                additional_tools.append(item)
                continue
            if "tools" in item:
                raise ResponsesModelProxyProtocolError(
                    "Responses input contains an unreviewed tool definition block"
                )

        if "tools" in record:
            if additional_tools:
                raise ResponsesModelProxyProtocolError(
                    "Responses request exposes tools through more than one catalog"
                )
            _require_exact_environment_tools(
                record["tools"],
                self._tool_records,
                where="top-level Responses tools",
            )
            return

        if len(additional_tools) != 1:
            raise ResponsesModelProxyProtocolError(
                "Responses request must expose exactly one reviewed Environment namespace"
            )
        _require_environment_namespace(additional_tools[0], self._tool_records)

    def _reserve_request(
        self,
        request: ResponsesUpstreamRequest,
    ) -> tuple[threading.Event, bool]:
        with self._lock:
            if self._closing.is_set():
                raise ResponsesModelProxyProtocolError("Responses proxy is closing")
            if self._fatal_error is not None:
                raise ResponsesModelProxyProtocolError("Responses proxy is already failed")
            if request.request_id in self._seen_request_ids:
                raise ResponsesModelProxyProtocolError("Responses request_id was reused")
            if self._request_count >= self._limits.max_requests:
                raise ResponsesModelProxyProtocolError(
                    "Responses request count exceeds Episode limit"
                )
            aggregate = self._aggregate_request_bytes + len(request.body)
            if aggregate > self._limits.max_aggregate_request_bytes:
                raise ResponsesModelProxyProtocolError(
                    "Responses request bytes exceed Episode limit"
                )
            pre_cancelled = request.request_id in self._pending_cancellations
            if pre_cancelled:
                self._pending_cancellations.remove(request.request_id)
            cancel = threading.Event()
            if pre_cancelled:
                cancel.set()
            self._seen_request_ids.add(request.request_id)
            self._request_count += 1
            self._aggregate_request_bytes = aggregate
            self._active[request.request_id] = cancel
            return cancel, pre_cancelled

    def _release_request(self, request_id: str) -> None:
        with self._lock:
            self._active.pop(request_id, None)

    def _stream_upstream(
        self,
        request: ResponsesUpstreamRequest,
        cancel: threading.Event,
    ) -> Iterator[Mapping[str, Any]]:
        events: Queue[tuple[str, Any]] = Queue(maxsize=self._limits.provider_queue_events)
        worker_done = threading.Event()
        worker_cleanup_errors: list[BaseException] = []

        def emit(kind: str, value: Any) -> bool:
            while not cancel.is_set() and not self._closing.is_set():
                try:
                    events.put((kind, value), timeout=_QUEUE_POLL_S)
                    return True
                except QueueFull:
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
                        raise ResponsesModelProxyProtocolError(
                            "upstream response chunks must be bytes"
                        )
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
                        worker_cleanup_errors.append(exc)
                if failure is not None:
                    emit("error", failure)
                elif complete:
                    emit("end", None)
                worker_done.set()

        worker = threading.Thread(
            target=run_transport,
            name="alphaapollo-responses-model-upstream",
            daemon=True,
        )
        worker.start()
        sequence = 0
        started = False
        successful_end = False
        cancelled_request = False
        owner_closing = False
        deadline = time.monotonic() + request.timeout_s
        failure: BaseException | None = None
        try:
            while True:
                if self._closing.is_set():
                    owner_closing = True
                    break
                if cancel.is_set():
                    cancelled_request = True
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    if self._closing.is_set():
                        owner_closing = True
                    elif cancel.is_set():
                        cancelled_request = True
                    else:
                        failure = TimeoutError("Responses model request exceeded its deadline")
                    break
                try:
                    kind, value = events.get(timeout=min(_QUEUE_POLL_S, remaining))
                except QueueEmpty:
                    # Cancellation can make a cooperative worker finish after
                    # the pre-wait check without publishing a terminal event.
                    # It wins over the otherwise-invalid empty completion.
                    if self._closing.is_set():
                        owner_closing = True
                        break
                    if cancel.is_set():
                        cancelled_request = True
                        break
                    if worker_done.is_set() and events.empty():
                        failure = ResponsesModelProxyProtocolError(
                            "upstream response ended without a terminal event"
                        )
                        break
                    continue
                # Match the shared model proxy: a cancellation observed after
                # the wait owns the request over a queued provider event.
                if self._closing.is_set():
                    owner_closing = True
                    break
                if cancel.is_set():
                    cancelled_request = True
                    break
                if kind == "start":
                    response = value
                    assert isinstance(response, ResponsesUpstreamResponse)
                    started = True
                    yield {
                        "version": RESPONSES_MODEL_PROXY_PROTOCOL_VERSION,
                        "scope": RESPONSES_MODEL_PROXY_PROTOCOL_SCOPE,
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
                        "version": RESPONSES_MODEL_PROXY_PROTOCOL_VERSION,
                        "scope": RESPONSES_MODEL_PROXY_PROTOCOL_SCOPE,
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
                        "version": RESPONSES_MODEL_PROXY_PROTOCOL_VERSION,
                        "scope": RESPONSES_MODEL_PROXY_PROTOCOL_SCOPE,
                        "kind": _END_KIND,
                        "episode_id": self._episode_id,
                        "request_id": request.request_id,
                        "sequence": sequence,
                    }
                    return
                if kind == "error":
                    failure = value
                    break
                failure = ResponsesModelProxyProtocolError("unknown upstream worker event")
                break
        except GeneratorExit:
            cancel.set()
            raise
        except BaseException as exc:  # noqa: BLE001 - converted to a terminal frame
            failure = exc
        finally:
            cancel.set()
            if not successful_end and not cancelled_request:
                try:
                    self._close_transport_once()
                except BaseException as exc:  # noqa: BLE001 - cleanup is fatal
                    self._record_fatal(exc)
                    if failure is None:
                        failure = exc
            if not worker_done.wait(self._limits.cleanup_timeout_s):
                if cancelled_request:
                    cleanup_error = RuntimeError(
                        "upstream Responses worker did not stop after per-request cancellation"
                    )
                    self._record_fatal(cleanup_error)
                    if failure is None:
                        failure = cleanup_error
                    cancelled_request = False
                    try:
                        self._close_transport_once()
                    except BaseException as exc:  # noqa: BLE001 - cleanup is fatal
                        self._record_fatal(exc)
                        if failure is None:
                            failure = exc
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
        if worker_cleanup_errors:
            cleanup_error = worker_cleanup_errors[0]
            self._record_fatal(cleanup_error)
            if failure is None:
                failure = cleanup_error
            cancelled_request = False
            try:
                self._close_transport_once()
            except BaseException as exc:  # noqa: BLE001 - cleanup is fatal
                self._record_fatal(exc)
                if failure is None:
                    failure = exc
        # A provider failure selected before concurrent Episode teardown must
        # remain observable even though teardown removes the data peer.
        if failure is not None:
            self._record_fatal(failure)
        # Episode teardown owns transport/server failures once closing begins;
        # response-cleanup failures remain recorded above, and no data peer is
        # guaranteed to remain available for another terminal frame.
        if owner_closing or self._closing.is_set():
            return
        if cancelled_request:
            yield self._cancelled_request_frame(request.request_id, after_start=started)
            return
        if failure is not None:
            yield {
                "version": RESPONSES_MODEL_PROXY_PROTOCOL_VERSION,
                "scope": RESPONSES_MODEL_PROXY_PROTOCOL_SCOPE,
                "kind": _ERROR_KIND,
                "episode_id": self._episode_id,
                "request_id": request.request_id,
                "status": 502 if started else 503,
                "code": "upstream_failed",
                "message": "host Responses transport failed",
                "after_start": started,
            }

    def _cancelled_request_frame(
        self,
        request_id: str,
        *,
        after_start: bool,
    ) -> Mapping[str, Any]:
        return {
            "version": RESPONSES_MODEL_PROXY_PROTOCOL_VERSION,
            "scope": RESPONSES_MODEL_PROXY_PROTOCOL_SCOPE,
            "kind": _ERROR_KIND,
            "episode_id": self._episode_id,
            "request_id": request_id,
            "status": 499,
            "code": "request_cancelled",
            "message": "Responses model request was cancelled",
            "after_start": after_start,
        }

    def _reserve_response_bytes(self, count: int) -> None:
        with self._lock:
            aggregate = self._aggregate_response_bytes + count
            if aggregate > self._limits.max_aggregate_response_bytes:
                raise ResponsesModelProxyProtocolError(
                    "Responses response bytes exceed Episode limit"
                )
            self._aggregate_response_bytes = aggregate

    def _protocol_failure(
        self,
        message: Mapping[str, Any],
        detail: str,
        *,
        request_id: str | None = None,
    ) -> Iterator[Mapping[str, Any]]:
        error = ResponsesModelProxyProtocolError(detail)
        self._record_fatal(error)
        yield {
            "version": RESPONSES_MODEL_PROXY_PROTOCOL_VERSION,
            "scope": RESPONSES_MODEL_PROXY_PROTOCOL_SCOPE,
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


class _ResponsesModelProxyHandler:
    def __init__(self, owner: HostResponsesModelProxy) -> None:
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
        raise ResponsesModelProxyProtocolError(
            "Environment additional_tools item fields do not match the reviewed shape"
        )
    item_id = item.get("id")
    if not isinstance(item_id, str) or not item_id.strip():
        raise ResponsesModelProxyProtocolError("Environment additional_tools id is invalid")
    if item.get("role") != "developer":
        raise ResponsesModelProxyProtocolError(
            "Environment additional_tools item must have developer role"
        )
    namespaces = item.get("tools")
    if not isinstance(namespaces, list) or len(namespaces) != 1:
        raise ResponsesModelProxyProtocolError(
            "Environment additional_tools must contain only the AlphaApollo namespace"
        )
    namespace = namespaces[0]
    if not isinstance(namespace, Mapping):
        raise ResponsesModelProxyProtocolError("Environment namespace must be an object")
    if set(namespace) != {"description", "name", "tools", "type"}:
        raise ResponsesModelProxyProtocolError(
            "Environment namespace fields do not match the reviewed shape"
        )
    if namespace.get("type") != "namespace":
        raise ResponsesModelProxyProtocolError("Environment namespace type is invalid")
    if namespace.get("name") != _ENVIRONMENT_NAMESPACE:
        raise ResponsesModelProxyProtocolError("Environment namespace name is invalid")
    if namespace.get("description") != _ENVIRONMENT_NAMESPACE_DESCRIPTION:
        raise ResponsesModelProxyProtocolError("Environment namespace description is invalid")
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
        raise ResponsesModelProxyProtocolError(
            f"{where} do not exactly match the reviewed evaluation catalog"
        )
    expected_by_name = {tool["name"]: tool for tool in expected_tools}
    actual_by_name: dict[str, Mapping[str, Any]] = {}
    for tool in value:
        if not isinstance(tool, Mapping):
            raise ResponsesModelProxyProtocolError(f"{where} contain a non-object tool")
        name = tool.get("name")
        if not isinstance(name, str) or name in actual_by_name:
            raise ResponsesModelProxyProtocolError(f"{where} contain a duplicate or invalid name")
        actual_by_name[name] = tool
    if actual_by_name.keys() != expected_by_name.keys():
        raise ResponsesModelProxyProtocolError(
            f"{where} names do not exactly match the reviewed evaluation catalog"
        )
    for name, expected in expected_by_name.items():
        if not _json_exact_equal(dict(actual_by_name[name]), dict(expected)):
            raise ResponsesModelProxyProtocolError(
                f"{where} definition for {name!r} changed from the reviewed catalog"
            )


def _normalize_tools(
    values: Sequence[ResponsesFunctionTool | Mapping[str, Any]],
) -> tuple[ResponsesFunctionTool, ...]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise TypeError("Responses proxy tools must be a sequence")
    tools = tuple(
        value
        if isinstance(value, ResponsesFunctionTool)
        else ResponsesFunctionTool.from_function_tool(value)
        for value in values
    )
    names = [tool.name for tool in tools]
    if len(set(names)) != len(names):
        raise ValueError("Responses proxy tools contain duplicate names")
    return tools


def _forward_headers(value: Any) -> tuple[tuple[str, str], ...]:
    if not isinstance(value, list):
        raise ResponsesModelProxyProtocolError("Responses request headers must be an array")
    headers: list[tuple[str, str]] = []
    seen: set[str] = set()
    total = 0
    for item in value:
        if (
            not isinstance(item, list)
            or len(item) != 2
            or not all(isinstance(part, str) for part in item)
        ):
            raise ResponsesModelProxyProtocolError("Responses request header is invalid")
        name, header_value = item
        normalized = name.lower()
        if name != normalized or _HEADER_NAME_PATTERN.fullmatch(name) is None:
            raise ResponsesModelProxyProtocolError(
                "Responses request header name is not normalized"
            )
        if normalized not in _FORWARDED_REQUEST_HEADERS:
            raise ResponsesModelProxyProtocolError(
                f"Responses request header {normalized!r} is not permitted"
            )
        if normalized in seen:
            raise ResponsesModelProxyProtocolError("Responses request headers contain a duplicate")
        _require_header_value(header_value)
        total += len(name.encode("ascii")) + len(header_value.encode("utf-8")) + 4
        if total > 64 * 1024:
            raise ResponsesModelProxyProtocolError(
                "Responses request headers exceed their byte limit"
            )
        seen.add(normalized)
        headers.append((normalized, header_value))
    values = dict(headers)
    if values.get("content-type", "").split(";", 1)[0].strip().lower() != "application/json":
        raise ResponsesModelProxyProtocolError("Responses content-type must be application/json")
    if "text/event-stream" not in values.get("accept", "").lower():
        raise ResponsesModelProxyProtocolError("Responses accept header must request event-stream")
    return tuple(headers)


def _decode_body(value: Any, limit: int) -> bytes:
    if not isinstance(value, str) or not value:
        raise ResponsesModelProxyProtocolError("Responses request body must be non-empty base64")
    if len(value) > _base64_size(limit):
        raise ResponsesModelProxyProtocolError("Responses request body exceeds its byte limit")
    try:
        body = base64.b64decode(value, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ResponsesModelProxyProtocolError(
            "Responses request body is not valid base64"
        ) from exc
    if not body or len(body) > limit:
        raise ResponsesModelProxyProtocolError("Responses request body exceeds its byte limit")
    return body


def _validate_upstream_response(
    response: ResponsesUpstreamResponse,
    limits: ResponsesModelProxyLimits,
) -> None:
    if not isinstance(response, ResponsesUpstreamResponse):
        raise ResponsesModelProxyProtocolError(
            "upstream transport must return ResponsesUpstreamResponse"
        )
    if (
        isinstance(response.status, bool)
        or not isinstance(response.status, int)
        or not 200 <= response.status <= 599
    ):
        raise ResponsesModelProxyProtocolError("upstream response status is invalid")
    if not isinstance(response.reason, str):
        raise ResponsesModelProxyProtocolError("upstream response reason must be a string")
    _require_header_value(response.reason)
    if not response.reason.isascii():
        raise ResponsesModelProxyProtocolError("upstream response reason must be ASCII")
    if isinstance(response.headers, (str, bytes)) or not isinstance(
        response.headers,
        Sequence,
    ):
        raise ResponsesModelProxyProtocolError("upstream response headers must be a sequence")
    if len(response.headers) > limits.max_response_headers:
        raise ResponsesModelProxyProtocolError("upstream response has too many headers")
    normalized: list[tuple[str, str]] = []
    total = 0
    for item in response.headers:
        if not isinstance(item, tuple) or len(item) != 2:
            raise ResponsesModelProxyProtocolError("upstream response header is invalid")
        name, value = item
        if not isinstance(name, str) or not isinstance(value, str):
            raise ResponsesModelProxyProtocolError("upstream response header must contain strings")
        if _HEADER_NAME_PATTERN.fullmatch(name) is None:
            raise ResponsesModelProxyProtocolError("upstream response header name is invalid")
        _require_header_value(value)
        try:
            encoded_value = value.encode("latin-1")
        except UnicodeEncodeError as exc:
            raise ResponsesModelProxyProtocolError(
                "upstream response header must be Latin-1"
            ) from exc
        total += len(name.encode("ascii")) + len(encoded_value) + 4
        if total > limits.max_response_header_bytes:
            raise ResponsesModelProxyProtocolError(
                "upstream response headers exceed their byte limit"
            )
        normalized.append((name, value))
    response.headers = tuple(normalized)
    if isinstance(response.body, (bytes, str)) or not isinstance(response.body, Iterable):
        raise ResponsesModelProxyProtocolError("upstream response body must be a byte iterable")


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
        raise ResponsesModelProxyProtocolError("Responses request_id is invalid")
    return value


def _safe_request_id(value: Any) -> str:
    return value if isinstance(value, str) and _REQUEST_ID_PATTERN.fullmatch(value) else "invalid"


def _require_header_value(value: str) -> None:
    if "\r" in value or "\n" in value or "\0" in value:
        raise ResponsesModelProxyProtocolError("HTTP header value contains a forbidden character")
    if any(ord(character) < 32 and character != "\t" for character in value):
        raise ResponsesModelProxyProtocolError("HTTP header value contains a control character")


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
