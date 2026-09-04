# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Reference implementation of the reviewed sandbox-local Responses relay.

The production relay is a release-manifest artifact mounted by verified file
descriptor.  This small implementation is the executable protocol contract and
conformance oracle: one loopback HTTP/1.1 request becomes one authenticated UDS
request, with no DNS, arbitrary destination, provider credential, retry, or
response buffering.
"""

from __future__ import annotations

import base64
import binascii
import contextlib
import json
import secrets
import select
import socket
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from alphaapollo.reasoning.runtime.external.bridge.model_proxy import (
    RESPONSES_MODEL_BODY_KIND,
    RESPONSES_MODEL_CANCEL_KIND,
    RESPONSES_MODEL_CANCELLED_KIND,
    RESPONSES_MODEL_END_KIND,
    RESPONSES_MODEL_ERROR_KIND,
    RESPONSES_MODEL_PROXY_PROTOCOL_SCOPE,
    RESPONSES_MODEL_PROXY_PROTOCOL_VERSION,
    RESPONSES_MODEL_REQUEST_KIND,
    RESPONSES_MODEL_START_KIND,
    ResponsesModelProxyLimits,
)
from alphaapollo.reasoning.runtime.external.bridge.responses_model_proxy import (
    _FORWARDED_REQUEST_HEADERS,
    _HEADER_NAME_PATTERN,
    _HOP_BY_HOP_HEADERS,
)
from alphaapollo.reasoning.runtime.external.bridge.task_socket import (
    AuthenticatedTaskSocketClient,
)

__all__ = [
    "StrictResponsesRelay",
    "ResponsesRelayProtocolError",
]

_BODY_KIND = RESPONSES_MODEL_BODY_KIND
_CANCEL_KIND = RESPONSES_MODEL_CANCEL_KIND
_CANCELLED_KIND = RESPONSES_MODEL_CANCELLED_KIND
_END_KIND = RESPONSES_MODEL_END_KIND
_ERROR_KIND = RESPONSES_MODEL_ERROR_KIND
_REQUEST_KIND = RESPONSES_MODEL_REQUEST_KIND
_START_KIND = RESPONSES_MODEL_START_KIND

_MAX_HTTP_HEADER_BYTES = 64 * 1024
_MAX_HTTP_HEADERS = 64
_READ_CHUNK_BYTES = 64 * 1024
_LOCAL_ONLY_HEADERS = frozenset(
    {
        "authorization",
        "chatgpt-account-id",
        "connection",
        "content-length",
        "host",
        "x-openai-internal-codex-responses-lite",
    }
)
_FORBIDDEN_HTTP_HEADERS = frozenset(
    {
        "expect",
        "openai-organization",
        "openai-project",
        "proxy-authorization",
        "transfer-encoding",
        "upgrade",
        "x-api-key",
        "x-codex-routing-hint",
        "x-goog-api-key",
    }
)


class ResponsesRelayProtocolError(ValueError):
    """The sandbox HTTP client or host UDS peer violated the relay contract."""

    def __init__(self, message: str, *, status: int = 400) -> None:
        self.status = status
        super().__init__(message)


@dataclass(frozen=True, slots=True)
class _HttpRequest:
    headers: tuple[tuple[str, str], ...]
    body: bytes


class StrictResponsesRelay:
    """Relay one strict loopback HTTP connection to the Episode's UDS.

    The caller owns the loopback listener and calls :meth:`handle_connection`
    once for each accepted socket.  Keeping listener policy outside this class
    lets the reviewed native artifact use its platform-specific supervisor
    while sharing the exact parser and wire invariants pinned by these tests.
    """

    def __init__(
        self,
        *,
        descriptor_path: Path | str,
        episode_id: str,
        socket_path: Path | str | None = None,
        limits: ResponsesModelProxyLimits | None = None,
    ) -> None:
        if not isinstance(episode_id, str) or not episode_id.strip():
            raise ValueError("Responses relay episode_id must be non-empty")
        self._descriptor_path = Path(descriptor_path)
        self._episode_id = episode_id
        self._socket_path = Path(socket_path) if socket_path is not None else None
        self._limits = limits or ResponsesModelProxyLimits()

    def handle_connection(self, connection: socket.socket) -> None:
        """Serve exactly one request, always close, and never retry."""

        request_id = f"responses-{secrets.token_hex(12)}"
        try:
            request = _read_http_request(
                connection,
                max_body_bytes=self._limits.max_request_body_bytes,
                timeout_s=self._limits.request_timeout_s,
            )
        except ResponsesRelayProtocolError as exc:
            _send_json_error(connection, status=exc.status, message="request rejected")
            return
        stop_watcher = threading.Event()
        cancelled = threading.Event()
        watcher: threading.Thread | None = None
        watcher_errors: list[BaseException] = []
        cancel_lock = threading.Lock()
        dispatched = False
        data_client: AuthenticatedTaskSocketClient | None = None

        def cancel_request() -> None:
            with cancel_lock:
                if cancelled.is_set() or not dispatched:
                    return
                cancelled.set()
                try:
                    self._send_cancel(request_id)
                except BaseException as exc:  # noqa: BLE001 - surfaced after watcher join
                    watcher_errors.append(exc)
                    if data_client is not None:
                        data_client.close()

        try:
            with AuthenticatedTaskSocketClient(
                self._descriptor_path,
                expected_episode_id=self._episode_id,
                socket_path=self._socket_path,
                max_message_bytes=self._limits.max_frame_bytes,
            ) as client:
                data_client = client
                client.send_message(
                    {
                        "version": RESPONSES_MODEL_PROXY_PROTOCOL_VERSION,
                        "scope": RESPONSES_MODEL_PROXY_PROTOCOL_SCOPE,
                        "kind": _REQUEST_KIND,
                        "episode_id": self._episode_id,
                        "request_id": request_id,
                        "method": "POST",
                        "path": "/v1/responses",
                        "headers": [list(item) for item in request.headers],
                        "body_base64": base64.b64encode(request.body).decode("ascii"),
                    }
                )
                dispatched = True
                watcher = threading.Thread(
                    target=self._watch_disconnect,
                    args=(
                        connection,
                        stop_watcher,
                        cancel_request,
                    ),
                    name="alphaapollo-codex-responses-disconnect",
                    daemon=True,
                )
                watcher.start()
                self._copy_response(
                    connection,
                    client,
                    request_id=request_id,
                    cancelled=cancelled,
                    cancel_request=cancel_request,
                )
        except (OSError, EOFError, ResponsesRelayProtocolError):
            stop_watcher.set()
            cancel_request()
            with contextlib.suppress(OSError):
                connection.shutdown(socket.SHUT_RDWR)
        finally:
            stop_watcher.set()
            if watcher is not None:
                watcher.join(timeout=self._limits.cleanup_timeout_s)
                if watcher.is_alive():
                    raise RuntimeError("Responses relay disconnect watcher did not stop")
                if watcher_errors:
                    raise RuntimeError(
                        "Responses relay could not deliver cancellation"
                    ) from watcher_errors[0]

    def _copy_response(
        self,
        connection: socket.socket,
        client: AuthenticatedTaskSocketClient,
        *,
        request_id: str,
        cancelled: threading.Event,
        cancel_request: Callable[[], None],
    ) -> None:
        first = client.receive_message()
        _validate_common_frame(first, episode_id=self._episode_id, request_id=request_id)
        if first.get("kind") == _ERROR_KIND:
            _validate_error_frame(first, after_start=False)
            if not cancelled.is_set():
                _send_json_error(
                    connection,
                    status=first["status"],
                    message=first["message"],
                )
            return
        if first.get("kind") != _START_KIND:
            raise ResponsesRelayProtocolError("host did not begin a Responses result")
        status, reason, headers = _response_start(first)
        head = bytearray(f"HTTP/1.1 {status} {reason}\r\n".encode("ascii"))
        connection_headers = {
            token.strip().lower()
            for name, value in headers
            if name.lower() == "connection"
            for token in value.split(",")
            if token.strip()
        }
        if any(_HEADER_NAME_PATTERN.fullmatch(name) is None for name in connection_headers):
            raise ResponsesRelayProtocolError("host Connection header is invalid")
        stripped_headers = _HOP_BY_HOP_HEADERS | connection_headers
        for name, value in headers:
            normalized = name.lower()
            if normalized in stripped_headers:
                continue
            head.extend(name.encode("ascii"))
            head.extend(b": ")
            head.extend(value.encode("latin-1"))
            head.extend(b"\r\n")
        head.extend(b"Connection: close\r\n")
        head.extend(b"\r\n")
        if not cancelled.is_set():
            try:
                connection.sendall(head)
            except OSError:
                cancel_request()
        expected_sequence = 0
        while True:
            frame = client.receive_message()
            _validate_common_frame(frame, episode_id=self._episode_id, request_id=request_id)
            kind = frame.get("kind")
            if kind == _BODY_KIND:
                if set(frame) != {
                    "version",
                    "scope",
                    "kind",
                    "episode_id",
                    "request_id",
                    "sequence",
                    "data_base64",
                }:
                    raise ResponsesRelayProtocolError("host body frame fields are invalid")
                if frame.get("sequence") != expected_sequence:
                    raise ResponsesRelayProtocolError("host body frame sequence is invalid")
                chunk = _decode_response_chunk(
                    frame.get("data_base64"),
                    self._limits.max_response_chunk_bytes,
                )
                if not cancelled.is_set():
                    try:
                        connection.sendall(chunk)
                    except OSError:
                        cancel_request()
                expected_sequence += 1
                continue
            if kind == _END_KIND:
                if (
                    set(frame)
                    != {
                        "version",
                        "scope",
                        "kind",
                        "episode_id",
                        "request_id",
                        "sequence",
                    }
                    or frame.get("sequence") != expected_sequence
                ):
                    raise ResponsesRelayProtocolError("host end frame is invalid")
                return
            if kind == _ERROR_KIND:
                _validate_error_frame(frame, after_start=True)
                if cancelled.is_set():
                    return
                raise ResponsesRelayProtocolError("host stream failed after response start")
            raise ResponsesRelayProtocolError("host sent an unknown Responses frame")

    def _watch_disconnect(
        self,
        connection: socket.socket,
        stop: threading.Event,
        cancel_request: Callable[[], None],
    ) -> None:
        while not stop.wait(0.02):
            try:
                readable, _, exceptional = select.select([connection], [], [connection], 0)
            except (OSError, ValueError):
                readable = [connection]
                exceptional = []
            if not readable and not exceptional:
                continue
            disconnected = bool(exceptional)
            if not disconnected:
                try:
                    trailing = connection.recv(1, socket.MSG_PEEK)
                except (BlockingIOError, InterruptedError):
                    continue
                except OSError:
                    disconnected = True
                else:
                    # The protocol is one request per connection. Any trailing
                    # byte is pipelining and therefore a cancellation too.
                    disconnected = trailing == b"" or bool(trailing)
            if disconnected:
                cancel_request()
                return

    def _send_cancel(self, request_id: str) -> None:
        with AuthenticatedTaskSocketClient(
            self._descriptor_path,
            expected_episode_id=self._episode_id,
            socket_path=self._socket_path,
            max_message_bytes=self._limits.max_frame_bytes,
        ) as client:
            reply = client.request(
                {
                    "version": RESPONSES_MODEL_PROXY_PROTOCOL_VERSION,
                    "scope": RESPONSES_MODEL_PROXY_PROTOCOL_SCOPE,
                    "kind": _CANCEL_KIND,
                    "episode_id": self._episode_id,
                    "request_id": request_id,
                }
            )
        _validate_common_frame(
            reply,
            episode_id=self._episode_id,
            request_id=request_id,
        )
        if reply.get("kind") != _CANCELLED_KIND:
            raise ResponsesRelayProtocolError("host did not acknowledge cancellation")
        if set(reply) != {
            "version",
            "scope",
            "kind",
            "episode_id",
            "request_id",
            "status",
        } or reply.get("status") not in {"cancelled", "not_active"}:
            raise ResponsesRelayProtocolError("host cancellation acknowledgement is invalid")


def _read_http_request(
    connection: socket.socket,
    *,
    max_body_bytes: int,
    timeout_s: float,
) -> _HttpRequest:
    deadline = time.monotonic() + timeout_s
    pending = bytearray()
    marker = b"\r\n\r\n"
    while marker not in pending:
        remaining = _MAX_HTTP_HEADER_BYTES + len(marker) - len(pending)
        if remaining <= 0:
            raise ResponsesRelayProtocolError("HTTP headers exceed their byte limit", status=431)
        chunk = _recv_before_deadline(
            connection,
            min(_READ_CHUNK_BYTES, remaining),
            deadline=deadline,
        )
        if not chunk:
            raise ResponsesRelayProtocolError("HTTP peer closed before its request")
        pending.extend(chunk)
    raw_head, _, initial_body = bytes(pending).partition(marker)
    lines = raw_head.split(b"\r\n")
    if not lines:
        raise ResponsesRelayProtocolError("HTTP request line is missing")
    try:
        request_line = lines[0].decode("ascii")
    except UnicodeDecodeError as exc:
        raise ResponsesRelayProtocolError("HTTP request line must be ASCII") from exc
    if request_line != "POST /v1/responses HTTP/1.1":
        status = 405 if request_line.startswith(("GET ", "PUT ", "PATCH ", "DELETE ")) else 404
        raise ResponsesRelayProtocolError("only POST /v1/responses is permitted", status=status)
    if len(lines) - 1 > _MAX_HTTP_HEADERS:
        raise ResponsesRelayProtocolError("HTTP request has too many headers", status=431)
    headers: list[tuple[str, str]] = []
    values: dict[str, str] = {}
    for raw_line in lines[1:]:
        if not raw_line or raw_line[:1] in b" \t" or b":" not in raw_line:
            raise ResponsesRelayProtocolError("HTTP header line is invalid")
        raw_name, raw_value = raw_line.split(b":", 1)
        try:
            name = raw_name.decode("ascii").lower()
            value = raw_value.decode("latin-1").strip(" \t")
        except UnicodeDecodeError as exc:
            raise ResponsesRelayProtocolError("HTTP header name is not ASCII") from exc
        if _HEADER_NAME_PATTERN.fullmatch(name) is None:
            raise ResponsesRelayProtocolError("HTTP header name is invalid")
        if name in values:
            raise ResponsesRelayProtocolError("duplicate HTTP headers are not permitted")
        if "\r" in value or "\n" in value or "\0" in value:
            raise ResponsesRelayProtocolError("HTTP header value is invalid")
        if name in _FORBIDDEN_HTTP_HEADERS:
            raise ResponsesRelayProtocolError(f"HTTP header {name!r} is forbidden")
        if name not in _FORWARDED_REQUEST_HEADERS and name not in _LOCAL_ONLY_HEADERS:
            raise ResponsesRelayProtocolError(f"HTTP header {name!r} is not reviewed")
        if name == "connection" and value.lower() not in {"close", "keep-alive"}:
            raise ResponsesRelayProtocolError("HTTP connection header is invalid")
        values[name] = value
        if name in _FORWARDED_REQUEST_HEADERS:
            headers.append((name, value))
    if not values.get("host"):
        raise ResponsesRelayProtocolError("HTTP Host header is required")
    length_text = values.get("content-length")
    if length_text is None or not length_text.isascii() or not length_text.isdecimal():
        raise ResponsesRelayProtocolError("HTTP Content-Length is required")
    content_length = int(length_text)
    if content_length <= 0 or content_length > max_body_bytes:
        raise ResponsesRelayProtocolError("HTTP request body exceeds its byte limit", status=413)
    if len(initial_body) > content_length:
        raise ResponsesRelayProtocolError("HTTP pipelining is not permitted")
    body = bytearray(initial_body)
    while len(body) < content_length:
        chunk = _recv_before_deadline(
            connection,
            min(_READ_CHUNK_BYTES, content_length - len(body)),
            deadline=deadline,
        )
        if not chunk:
            raise ResponsesRelayProtocolError("HTTP request body was truncated")
        body.extend(chunk)
    forwarded = dict(headers)
    if forwarded.get("content-type", "").split(";", 1)[0].strip().lower() != "application/json":
        raise ResponsesRelayProtocolError("HTTP Content-Type must be application/json")
    if "text/event-stream" not in forwarded.get("accept", "").lower():
        raise ResponsesRelayProtocolError("HTTP Accept must request event-stream")
    connection.settimeout(timeout_s)
    return _HttpRequest(headers=tuple(headers), body=bytes(body))


def _recv_before_deadline(
    connection: socket.socket,
    size: int,
    *,
    deadline: float,
) -> bytes:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise ResponsesRelayProtocolError("HTTP request exceeded its deadline", status=408)
    connection.settimeout(remaining)
    try:
        return connection.recv(size)
    except TimeoutError as exc:
        raise ResponsesRelayProtocolError(
            "HTTP request exceeded its deadline",
            status=408,
        ) from exc


def _validate_common_frame(
    frame: Mapping[str, Any],
    *,
    episode_id: str,
    request_id: str,
) -> None:
    if not isinstance(frame, Mapping):
        raise ResponsesRelayProtocolError("host Responses frame must be an object")
    if (
        frame.get("version") != RESPONSES_MODEL_PROXY_PROTOCOL_VERSION
        or frame.get("scope") != RESPONSES_MODEL_PROXY_PROTOCOL_SCOPE
        or frame.get("episode_id") != episode_id
        or frame.get("request_id") != request_id
    ):
        raise ResponsesRelayProtocolError("host Responses frame identity is invalid")


def _response_start(frame: Mapping[str, Any]) -> tuple[int, str, tuple[tuple[str, str], ...]]:
    if set(frame) != {
        "version",
        "scope",
        "kind",
        "episode_id",
        "request_id",
        "status",
        "reason",
        "headers",
    }:
        raise ResponsesRelayProtocolError("host response-start fields are invalid")
    status = frame.get("status")
    reason = frame.get("reason")
    raw_headers = frame.get("headers")
    if isinstance(status, bool) or not isinstance(status, int) or not 200 <= status <= 599:
        raise ResponsesRelayProtocolError("host response status is invalid")
    if not isinstance(reason, str) or not reason.isascii() or "\r" in reason or "\n" in reason:
        raise ResponsesRelayProtocolError("host response reason is invalid")
    if not isinstance(raw_headers, list) or len(raw_headers) > _MAX_HTTP_HEADERS * 2:
        raise ResponsesRelayProtocolError("host response headers are invalid")
    headers: list[tuple[str, str]] = []
    total = 0
    content_lengths = 0
    for item in raw_headers:
        if (
            not isinstance(item, list)
            or len(item) != 2
            or not all(isinstance(part, str) for part in item)
        ):
            raise ResponsesRelayProtocolError("host response header is invalid")
        name, value = item
        if _HEADER_NAME_PATTERN.fullmatch(name) is None or not name.isascii():
            raise ResponsesRelayProtocolError("host response header name is invalid")
        try:
            encoded_value = value.encode("latin-1")
        except UnicodeEncodeError as exc:
            raise ResponsesRelayProtocolError("host response header is not Latin-1") from exc
        if "\r" in value or "\n" in value or "\0" in value:
            raise ResponsesRelayProtocolError("host response header value is invalid")
        total += len(name) + len(encoded_value) + 4
        if total > _MAX_HTTP_HEADER_BYTES:
            raise ResponsesRelayProtocolError("host response headers exceed their byte limit")
        if name.lower() == "content-length":
            content_lengths += 1
            if content_lengths > 1 or not value.isascii() or not value.isdecimal():
                raise ResponsesRelayProtocolError("host Content-Length is invalid")
        headers.append((name, value))
    return status, reason, tuple(headers)


def _validate_error_frame(frame: Mapping[str, Any], *, after_start: bool) -> None:
    if set(frame) != {
        "version",
        "scope",
        "kind",
        "episode_id",
        "request_id",
        "status",
        "code",
        "message",
        "after_start",
    }:
        raise ResponsesRelayProtocolError("host error-frame fields are invalid")
    if frame.get("after_start") is not after_start:
        raise ResponsesRelayProtocolError("host error-frame phase is invalid")
    if (
        isinstance(frame.get("status"), bool)
        or not isinstance(frame.get("status"), int)
        or not 400 <= frame["status"] <= 599
    ):
        raise ResponsesRelayProtocolError("host error status is invalid")
    if not isinstance(frame.get("message"), str) or not isinstance(frame.get("code"), str):
        raise ResponsesRelayProtocolError("host error text is invalid")


def _decode_response_chunk(value: Any, limit: int) -> bytes:
    if not isinstance(value, str):
        raise ResponsesRelayProtocolError("host response chunk is not base64 text")
    try:
        decoded = base64.b64decode(value, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ResponsesRelayProtocolError("host response chunk is not valid base64") from exc
    if len(decoded) > limit:
        raise ResponsesRelayProtocolError("host response chunk exceeds its byte limit")
    return decoded


def _send_json_error(connection: socket.socket, *, status: int, message: str) -> None:
    safe_status = status if 400 <= status <= 599 else 502
    reason = {
        400: "Bad Request",
        403: "Forbidden",
        404: "Not Found",
        405: "Method Not Allowed",
        408: "Request Timeout",
        413: "Content Too Large",
        431: "Request Header Fields Too Large",
        502: "Bad Gateway",
        503: "Service Unavailable",
    }.get(safe_status, "Request Failed")
    body = json.dumps(
        {"error": {"message": message, "type": "alphaapollo_proxy_error"}},
        separators=(",", ":"),
    ).encode("utf-8")
    response = (
        f"HTTP/1.1 {safe_status} {reason}\r\n"
        "Content-Type: application/json\r\n"
        f"Content-Length: {len(body)}\r\n"
        "Cache-Control: no-store\r\n"
        "Connection: close\r\n\r\n"
    ).encode("ascii") + body
    with contextlib.suppress(OSError):
        connection.sendall(response)
