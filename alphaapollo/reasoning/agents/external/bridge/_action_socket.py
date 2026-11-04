# Copyright 2026 TMLR Group
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Authenticated serial action transport shared by Runtime-owned endpoints.

The descriptor and wire format are the existing Environment socket protocol.
Concrete owners supply dispatch semantics; this module never evaluates a task.
"""

from __future__ import annotations

import json
import os
import secrets
import socket
import threading
from collections.abc import Mapping
from pathlib import Path
from typing import Any

_MAX_MESSAGE_BYTES = 8 * 1024 * 1024
_CLOSE_TIMEOUT_S = 2.0


class ActionSocket:
    def __init__(self, path: Path, *, daemon: bool = True) -> None:
        self._path = path
        self._token = secrets.token_urlsafe(32)
        self._errors: list[BaseException] = []
        self._state_lock = threading.Lock()
        self._close_lock = threading.Lock()
        self._closed = threading.Event()
        self._server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.unlink(missing_ok=True)
        try:
            self._server.bind(("127.0.0.1", 0))
            self._server.listen()
            self._server.settimeout(0.1)
            host, port = self._server.getsockname()
            descriptor = json.dumps({"host": host, "port": port, "token": self._token})
            descriptor_fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(descriptor_fd, "w", encoding="utf-8") as endpoint_file:
                endpoint_file.write(descriptor)
            self._thread = threading.Thread(
                target=self._serve, name="alphaapollo-action-socket", daemon=daemon
            )
            self._thread.start()
        except BaseException:
            self._server.close()
            path.unlink(missing_ok=True)
            raise

    @property
    def errors(self) -> tuple[BaseException, ...]:
        with self._state_lock:
            return tuple(self._errors)

    @property
    def is_alive(self) -> bool:
        return self._thread.is_alive()

    def close(self) -> None:
        with self._close_lock:
            self._closed.set()
            self._server.close()
            self._thread.join(timeout=_CLOSE_TIMEOUT_S)
            self._path.unlink(missing_ok=True)
            if self._thread.is_alive():
                raise RuntimeError("Runtime bridge did not finish its in-flight step before close")

    def _serve(self) -> None:
        while not self._closed.is_set():
            try:
                connection, _ = self._server.accept()
            except TimeoutError:
                continue
            except OSError:
                return
            with connection:
                connection.settimeout(1.0)
                self._serve_one(connection)

    def _serve_one(self, connection: socket.socket) -> None:
        try:
            request = _receive_json(connection)
        except BaseException:  # noqa: BLE001 - untrusted peers do not poison the owned run
            self._send_response(
                connection,
                _error_response(
                    "invalid_environment_bridge_request", "Environment bridge request is malformed"
                ),
            )
            return
        token = request.get("token")
        if not isinstance(token, str) or not secrets.compare_digest(token, self._token):
            self._send_response(
                connection,
                _error_response(
                    "invalid_environment_bridge_token", "Environment bridge authentication failed"
                ),
            )
            return
        # A peer may have connected while the prior action was still executing.
        if self._closed.is_set():
            self._send_response(
                connection, _error_response("bridge_closed", "Runtime bridge is closed")
            )
            return
        try:
            action = request.get("action")
            if not isinstance(action, Mapping):
                raise TypeError("Environment bridge action must be a JSON object")
            response = self._dispatch(action)
        except BaseException as exc:  # noqa: BLE001 - surfaced by the owning Runtime
            with self._state_lock:
                self._errors.append(exc)
            response = _error_response(
                "environment_bridge_failed", "Runtime-owned bridge failed to dispatch the tool call"
            )
        self._send_response(connection, response)

    def _dispatch(self, action: Mapping[str, Any]) -> dict[str, Any]:
        raise NotImplementedError

    def _send_response(self, connection: socket.socket, response: Mapping[str, Any]) -> None:
        try:
            _send_json(connection, response)
        except OSError:
            return
        except BaseException as exc:  # noqa: BLE001 - the owner must see truncation
            with self._state_lock:
                self._errors.append(exc)


def _error_response(code: str, message: str, **details: Any) -> dict[str, Any]:
    return {"error": {"code": code, "message": message, **details}}


def _send_json(connection: socket.socket, value: Any) -> None:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8") + b"\n"
    if len(payload) > _MAX_MESSAGE_BYTES:
        raise ValueError("Environment bridge message exceeds the size limit")
    connection.sendall(payload)


def _receive_json(connection: socket.socket) -> dict[str, Any]:
    payload = bytearray()
    while b"\n" not in payload:
        chunk = connection.recv(min(65536, _MAX_MESSAGE_BYTES + 1 - len(payload)))
        if not chunk:
            break
        payload.extend(chunk)
        if len(payload) > _MAX_MESSAGE_BYTES:
            raise ValueError("Environment bridge message exceeds the size limit")
    line, separator, trailing = bytes(payload).partition(b"\n")
    if not separator or trailing:
        raise ValueError("Environment bridge requires exactly one JSON line")
    value = json.loads(line)
    if not isinstance(value, dict):
        raise TypeError("Environment bridge message must be a JSON object")
    return value
