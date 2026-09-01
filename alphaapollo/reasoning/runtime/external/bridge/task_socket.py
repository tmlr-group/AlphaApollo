# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Authenticated, per-Episode Unix sockets for external-agent capabilities.

This module owns the transport security boundary and no application protocol.
One server creates a mode-0600 descriptor and Unix socket, authenticates the
client's Episode id and bearer token before handing it any messages, and then
carries bounded JSON objects. MCP and the model proxy build their independent
message semantics on top of this surface.

The authentication exchange is deliberately outside the application stream.
After it succeeds, every frame belongs to the selected application protocol;
in particular, an MCP task socket carries ordinary JSON-RPC messages without
an AlphaApollo envelope.
"""

from __future__ import annotations

import json
import math
import os
import secrets
import socket
import stat
import tempfile
import threading
import time
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

__all__ = [
    "TASK_SOCKET_DESCRIPTOR_NAME",
    "TASK_SOCKET_NAME",
    "MAX_TASK_SOCKET_MESSAGE_BYTES",
    "AuthenticatedTaskSocketClient",
    "AuthenticatedTaskSocketServer",
    "TaskSocketDescriptor",
    "TaskSocketFrameTooLarge",
    "TaskSocketMessageHandler",
    "TaskSocketProtocolError",
]

TASK_SOCKET_DESCRIPTOR_NAME = ".alphaapollo-task.json"
TASK_SOCKET_NAME = ".alphaapollo-task.sock"

_DESCRIPTOR_VERSION = 1
_MAX_DESCRIPTOR_BYTES = 64 * 1024
MAX_TASK_SOCKET_MESSAGE_BYTES = 8 * 1024 * 1024
_DEFAULT_AUTH_TIMEOUT_S = 1.0
_DEFAULT_IDLE_TIMEOUT_S = 600.0
_DEFAULT_CLOSE_TIMEOUT_S = 2.0
_DEFAULT_MAX_CONNECTIONS = 8
_SOCKET_PATH_SOFT_LIMIT = 96
_AUTH_KIND = "alphaapollo-task-socket-auth"
_AUTH_RESULT_KIND = "alphaapollo-task-socket-auth-result"


class TaskSocketProtocolError(ValueError):
    """A peer violated the authenticated task-socket transport contract."""


class TaskSocketFrameTooLarge(TaskSocketProtocolError):
    """One JSON-line frame exceeded the configured byte limit."""


class TaskSocketMessageHandler(Protocol):
    """One connection-local application protocol handler.

    Only :meth:`handle_message` is required. The server calls the optional
    ``response_sent``, ``delivery_failed``, and ``close`` methods when present;
    those hooks let a stateful owner seal an action whose reply could not be
    delivered without teaching this transport what an action means.
    """

    def handle_message(
        self, message: Mapping[str, Any]
    ) -> Mapping[str, Any] | Iterable[Mapping[str, Any]] | None:
        """Return zero, one, or a stream of application responses."""


@dataclass(frozen=True, slots=True)
class TaskSocketDescriptor:
    """The public connection material for one Episode capability socket."""

    episode_id: str
    owner_uid: int
    socket_path: str
    token: str = field(repr=False)
    version: int = _DESCRIPTOR_VERSION

    def __post_init__(self) -> None:
        _require_episode_id(self.episode_id)
        if isinstance(self.owner_uid, bool) or not isinstance(self.owner_uid, int):
            raise TypeError("task socket owner_uid must be an int")
        if self.owner_uid < 0:
            raise ValueError("task socket owner_uid must be non-negative")
        if not isinstance(self.socket_path, str) or not self.socket_path.strip():
            raise ValueError("task socket socket_path must be a non-empty string")
        if not Path(self.socket_path).is_absolute():
            raise ValueError("task socket socket_path must be absolute")
        if not isinstance(self.token, str) or len(self.token) < 32:
            raise ValueError("task socket token is invalid")
        if (
            isinstance(self.version, bool)
            or not isinstance(self.version, int)
            or self.version != _DESCRIPTOR_VERSION
        ):
            raise ValueError(
                f"unsupported task socket descriptor version {self.version!r}; "
                f"expected {_DESCRIPTOR_VERSION}"
            )

    def as_record(self) -> dict[str, Any]:
        """Return the closed, language-neutral descriptor record."""

        return {
            "version": self.version,
            "episode_id": self.episode_id,
            "owner_uid": self.owner_uid,
            "socket_path": self.socket_path,
            "token": self.token,
        }

    @classmethod
    def read(
        cls,
        path: Path | str,
        *,
        expected_episode_id: str | None = None,
        validate_socket: bool = True,
    ) -> TaskSocketDescriptor:
        """Read and verify a descriptor without following a descriptor symlink."""

        descriptor_path = Path(path)
        path_stat = _secure_file_stat(descriptor_path, kind="descriptor")
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        descriptor_fd = os.open(descriptor_path, flags)
        try:
            opened_stat = os.fstat(descriptor_fd)
            if (opened_stat.st_dev, opened_stat.st_ino) != (
                path_stat.st_dev,
                path_stat.st_ino,
            ):
                raise TaskSocketProtocolError(
                    "task socket descriptor changed while it was being opened"
                )
            raw = _read_bounded_file(descriptor_fd, _MAX_DESCRIPTOR_BYTES)
        finally:
            os.close(descriptor_fd)
        try:
            record = json.loads(
                raw,
                parse_constant=_reject_json_constant,
                object_pairs_hook=_reject_duplicate_object_keys,
            )
        except (RecursionError, UnicodeDecodeError, ValueError) as exc:
            raise TaskSocketProtocolError("task socket descriptor is not valid JSON") from exc
        if not isinstance(record, dict):
            raise TaskSocketProtocolError("task socket descriptor must be a JSON object")
        required = {"version", "episode_id", "owner_uid", "socket_path", "token"}
        if set(record) != required:
            raise TaskSocketProtocolError(
                "task socket descriptor fields do not match the versioned contract"
            )
        try:
            descriptor = cls(
                version=record["version"],
                episode_id=record["episode_id"],
                owner_uid=record["owner_uid"],
                socket_path=record["socket_path"],
                token=record["token"],
            )
        except (RecursionError, TypeError, ValueError) as exc:
            raise TaskSocketProtocolError(f"task socket descriptor is invalid: {exc}") from exc
        if path_stat.st_uid != descriptor.owner_uid:
            raise TaskSocketProtocolError("task socket descriptor owner does not match its record")
        current_uid = _effective_uid()
        if current_uid is not None and descriptor.owner_uid != current_uid:
            raise TaskSocketProtocolError("task socket descriptor belongs to another user")
        if expected_episode_id is not None:
            _require_episode_id(expected_episode_id)
            if not _constant_time_text_equal(descriptor.episode_id, expected_episode_id):
                raise TaskSocketProtocolError("task socket descriptor belongs to another Episode")
        if validate_socket:
            _secure_socket_stat(Path(descriptor.socket_path), descriptor.owner_uid)
        return descriptor


class _JSONLineConnection:
    """Bounded JSON-object framing over one connected byte socket."""

    def __init__(self, connection: socket.socket, *, max_message_bytes: int) -> None:
        self._connection = connection
        self._max_message_bytes = max_message_bytes
        self._pending = bytearray()
        self._send_lock = threading.Lock()

    def send_message(self, message: Mapping[str, Any]) -> None:
        if not isinstance(message, Mapping):
            raise TypeError("task socket messages must be mappings")
        payload = bytearray()
        encoder = json.JSONEncoder(
            allow_nan=False,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        try:
            for chunk in encoder.iterencode(dict(message)):
                encoded = chunk.encode("utf-8")
                if len(payload) + len(encoded) + 1 > self._max_message_bytes:
                    raise TaskSocketFrameTooLarge(
                        "task socket message exceeds the configured byte limit"
                    )
                payload.extend(encoded)
        except (TypeError, ValueError) as exc:
            if isinstance(exc, TaskSocketFrameTooLarge):
                raise
            raise TaskSocketProtocolError("task socket message is not JSON serializable") from exc
        payload.append(ord("\n"))
        with self._send_lock:
            self._connection.sendall(payload)

    def receive_message(self) -> dict[str, Any]:
        while b"\n" not in self._pending:
            remaining = self._max_message_bytes + 1 - len(self._pending)
            if remaining <= 0:
                raise TaskSocketFrameTooLarge(
                    "task socket message exceeds the configured byte limit"
                )
            chunk = self._connection.recv(min(65536, remaining))
            if not chunk:
                if self._pending:
                    raise TaskSocketProtocolError("task socket peer truncated a JSON frame")
                raise EOFError("task socket peer closed the connection")
            self._pending.extend(chunk)
        line, _, remainder = self._pending.partition(b"\n")
        self._pending = bytearray(remainder)
        if len(line) + 1 > self._max_message_bytes:
            raise TaskSocketFrameTooLarge("task socket message exceeds the configured byte limit")
        if not line:
            raise TaskSocketProtocolError("task socket message must not be empty")
        try:
            value = json.loads(
                line,
                parse_constant=_reject_json_constant,
                object_pairs_hook=_reject_duplicate_object_keys,
            )
        except (RecursionError, UnicodeDecodeError, ValueError) as exc:
            raise TaskSocketProtocolError("task socket message is not valid JSON") from exc
        if not isinstance(value, dict):
            raise TaskSocketProtocolError("task socket message must be a JSON object")
        return value


class AuthenticatedTaskSocketServer:
    """Own one authenticated Unix-socket listener and its descriptor."""

    def __init__(
        self,
        *,
        episode_id: str,
        descriptor_path: Path | str,
        handler_factory: Callable[[], TaskSocketMessageHandler | Callable[..., Any]],
        socket_path: Path | str | None = None,
        public_socket_path: Path | str | None = None,
        max_message_bytes: int = MAX_TASK_SOCKET_MESSAGE_BYTES,
        auth_timeout_s: float = _DEFAULT_AUTH_TIMEOUT_S,
        idle_timeout_s: float = _DEFAULT_IDLE_TIMEOUT_S,
        close_timeout_s: float = _DEFAULT_CLOSE_TIMEOUT_S,
        max_connections: int = _DEFAULT_MAX_CONNECTIONS,
    ) -> None:
        _require_episode_id(episode_id)
        if not callable(handler_factory):
            raise TypeError("task socket handler_factory must be callable")
        self._max_message_bytes = _positive_int(max_message_bytes, "max_message_bytes")
        self._auth_timeout_s = _positive_number(auth_timeout_s, "auth_timeout_s")
        self._idle_timeout_s = _positive_number(idle_timeout_s, "idle_timeout_s")
        self._close_timeout_s = _positive_number(close_timeout_s, "close_timeout_s")
        self._max_connections = _positive_int(max_connections, "max_connections")
        self._episode_id = episode_id
        self._descriptor_path = Path(descriptor_path).absolute()
        self._socket_path = (
            Path(socket_path).absolute()
            if socket_path is not None
            else self._descriptor_path.with_name(TASK_SOCKET_NAME)
        )
        advertised_path = (
            Path(public_socket_path) if public_socket_path is not None else self._socket_path
        )
        if not advertised_path.is_absolute():
            raise ValueError("task socket public_socket_path must be absolute")
        self._handler_factory = handler_factory
        self._token = secrets.token_urlsafe(32)
        self._owner_uid = _effective_uid()
        if self._owner_uid is None:
            raise RuntimeError("authenticated task sockets require an effective user id")
        self._errors: list[BaseException] = []
        self._errors_lock = threading.Lock()
        self._rejected_authentications = 0
        self._connections_lock = threading.Lock()
        self._active_connections: set[socket.socket] = set()
        self._connection_threads: set[threading.Thread] = set()
        self._close_lock = threading.Lock()
        self._closed = threading.Event()
        self._listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._short_alias_root: Path | None = None
        self._short_alias_link: Path | None = None
        self._descriptor_path.parent.mkdir(parents=True, exist_ok=True)
        self._socket_path.parent.mkdir(parents=True, exist_ok=True)
        _require_absent(self._descriptor_path, "task socket descriptor")
        _require_absent(self._socket_path, "task socket path")
        created_socket = False
        created_descriptor = False
        try:
            bind_path = self._bind_path(self._socket_path)
            self._listener.bind(str(bind_path))
            created_socket = True
            os.chmod(self._socket_path, 0o600)
            _secure_socket_stat(self._socket_path, self._owner_uid)
            self._listener.listen(self._max_connections)
            self._listener.settimeout(0.05)
            if public_socket_path is None and bind_path != self._socket_path:
                advertised_path = bind_path
            self._descriptor = TaskSocketDescriptor(
                episode_id=episode_id,
                owner_uid=self._owner_uid,
                socket_path=str(advertised_path),
                token=self._token,
            )
            _write_descriptor(self._descriptor_path, self._descriptor)
            created_descriptor = True
            self._thread = threading.Thread(
                target=self._serve,
                name="alphaapollo-task-socket",
                daemon=True,
            )
            self._thread.start()
        except BaseException:
            self._listener.close()
            if created_descriptor:
                self._descriptor_path.unlink(missing_ok=True)
            if created_socket:
                self._socket_path.unlink(missing_ok=True)
            self._cleanup_short_alias()
            raise

    @property
    def descriptor(self) -> TaskSocketDescriptor:
        return self._descriptor

    @property
    def descriptor_path(self) -> Path:
        return self._descriptor_path

    @property
    def socket_path(self) -> Path:
        """Return the host socket inode path, suitable for a sandbox bind mount."""

        return self._socket_path

    @property
    def errors(self) -> tuple[BaseException, ...]:
        with self._errors_lock:
            return tuple(self._errors)

    @property
    def rejected_authentications(self) -> int:
        with self._errors_lock:
            return self._rejected_authentications

    @property
    def is_alive(self) -> bool:
        with self._connections_lock:
            return self._thread.is_alive() or any(
                thread.is_alive() for thread in self._connection_threads
            )

    def close(self) -> None:
        """Idempotently revoke the descriptor, close peers, and stop serving."""

        with self._close_lock:
            self._closed.set()
            self._listener.close()
            self._descriptor_path.unlink(missing_ok=True)
            self._socket_path.unlink(missing_ok=True)
            deadline = time.monotonic() + self._close_timeout_s
            if threading.current_thread() is not self._thread:
                self._thread.join(timeout=max(0.0, deadline - time.monotonic()))
            # Joining the listener first closes the accept/add race: from this
            # snapshot onward no new authenticated connection can appear after
            # revocation and escape shutdown.
            with self._connections_lock:
                active_connections = tuple(self._active_connections)
            for active in active_connections:
                try:
                    active.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                try:
                    active.close()
                except OSError:
                    pass
            with self._connections_lock:
                connection_threads = tuple(self._connection_threads)
            for thread in connection_threads:
                if threading.current_thread() is not thread:
                    thread.join(timeout=max(0.0, deadline - time.monotonic()))
            self._cleanup_short_alias()
            with self._connections_lock:
                still_running = self._thread.is_alive() or any(
                    thread.is_alive() for thread in self._connection_threads
                )
            if still_running and threading.current_thread() not in connection_threads:
                raise RuntimeError("task socket did not stop before its close deadline")

    def __enter__(self) -> AuthenticatedTaskSocketServer:
        return self

    def __exit__(self, _exc_type: object, _exc: object, _traceback: object) -> bool:
        self.close()
        return False

    def _serve(self) -> None:
        while not self._closed.is_set():
            try:
                connection, _ = self._listener.accept()
            except TimeoutError:
                continue
            except OSError:
                return
            with self._connections_lock:
                at_capacity = len(self._active_connections) >= self._max_connections
            if at_capacity:
                connection.close()
                continue
            thread = threading.Thread(
                target=self._serve_connection_thread,
                args=(connection,),
                name="alphaapollo-task-socket-connection",
                daemon=True,
            )
            with self._connections_lock:
                self._active_connections.add(connection)
                self._connection_threads.add(thread)
            try:
                thread.start()
            except BaseException as exc:  # noqa: BLE001 - a dead worker is fatal
                with self._connections_lock:
                    self._active_connections.discard(connection)
                    self._connection_threads.discard(thread)
                connection.close()
                self._fail(exc)
                return

    def _serve_connection_thread(self, connection: socket.socket) -> None:
        try:
            with connection:
                self._serve_connection(connection)
        finally:
            current = threading.current_thread()
            with self._connections_lock:
                self._active_connections.discard(connection)
                self._connection_threads.discard(current)

    def _serve_connection(self, connection: socket.socket) -> None:
        connection.settimeout(self._auth_timeout_s)
        framed = _JSONLineConnection(
            connection,
            max_message_bytes=self._max_message_bytes,
        )
        try:
            authentication = framed.receive_message()
        except (EOFError, OSError, TaskSocketProtocolError, TimeoutError):
            self._reject_authentication(framed)
            return
        if not self._authentication_matches(authentication):
            self._reject_authentication(framed)
            return
        try:
            framed.send_message(
                {
                    "kind": _AUTH_RESULT_KIND,
                    "version": _DESCRIPTOR_VERSION,
                    "episode_id": self._episode_id,
                    "status": "ok",
                }
            )
        except (OSError, TaskSocketProtocolError):
            return
        # An authenticated but idle peer must not retain one of the bounded
        # per-Episode worker slots forever. Long provider/tool calls run inside
        # the handler; this deadline applies only while waiting for its next
        # application frame (including a required delivery acknowledgement).
        connection.settimeout(self._idle_timeout_s)
        try:
            handler = self._handler_factory()
        except BaseException as exc:  # noqa: BLE001 - application setup failed closed
            self._fail(exc)
            return
        try:
            while not self._closed.is_set():
                try:
                    request = framed.receive_message()
                except EOFError:
                    return
                except (OSError, TaskSocketProtocolError) as exc:
                    if not self._closed.is_set():
                        self._fail(exc)
                    return
                try:
                    returned = _handle_application_message(handler, request)
                    for response in _application_responses(returned):
                        try:
                            framed.send_message(response)
                        except (OSError, TaskSocketProtocolError) as exc:
                            _call_optional(handler, "delivery_failed", request, response, exc)
                            if not self._closed.is_set():
                                self._fail(exc)
                            return
                        _call_optional(handler, "response_sent", request, response)
                except BaseException as exc:  # noqa: BLE001 - protocol owner sees the cause
                    if not self._closed.is_set():
                        self._fail(exc)
                    return
        finally:
            try:
                _call_optional(handler, "close")
            except BaseException as exc:  # noqa: BLE001 - retained for the Runtime owner
                self._fail(exc)

    def _authentication_matches(self, message: Mapping[str, Any]) -> bool:
        if set(message) != {"kind", "version", "owner_uid", "episode_id", "token"}:
            return False
        kind = message.get("kind")
        version = message.get("version")
        owner_uid = message.get("owner_uid")
        episode_id = message.get("episode_id")
        token = message.get("token")
        return (
            kind == _AUTH_KIND
            and version == _DESCRIPTOR_VERSION
            and owner_uid == self._owner_uid
            and isinstance(episode_id, str)
            and isinstance(token, str)
            and _constant_time_text_equal(episode_id, self._episode_id)
            and _constant_time_text_equal(token, self._token)
        )

    def _reject_authentication(self, framed: _JSONLineConnection) -> None:
        with self._errors_lock:
            self._rejected_authentications += 1
        try:
            framed.send_message(
                {
                    "kind": _AUTH_RESULT_KIND,
                    "version": _DESCRIPTOR_VERSION,
                    "status": "rejected",
                    "error": "task socket authentication failed",
                }
            )
        except (OSError, TaskSocketProtocolError):
            pass

    def _fail(self, exc: BaseException) -> None:
        with self._errors_lock:
            self._errors.append(exc)
        self._closed.set()
        try:
            self._listener.close()
        except OSError:
            pass
        with self._connections_lock:
            active_connections = tuple(self._active_connections)
        for connection in active_connections:
            try:
                connection.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    def _bind_path(self, socket_path: Path) -> Path:
        if len(os.fsencode(socket_path)) < _SOCKET_PATH_SOFT_LIMIT:
            return socket_path
        alias_root = Path(tempfile.mkdtemp(prefix="alphaapollo-task-", dir="/tmp"))
        alias_link = alias_root / "episode"
        try:
            alias_link.symlink_to(socket_path.parent, target_is_directory=True)
        except BaseException:
            alias_root.rmdir()
            raise
        self._short_alias_root = alias_root
        self._short_alias_link = alias_link
        return alias_link / socket_path.name

    def _cleanup_short_alias(self) -> None:
        if self._short_alias_link is not None:
            self._short_alias_link.unlink(missing_ok=True)
            self._short_alias_link = None
        if self._short_alias_root is not None:
            try:
                self._short_alias_root.rmdir()
            except OSError:
                pass
            self._short_alias_root = None


class AuthenticatedTaskSocketClient:
    """Authenticate once, then exchange application JSON objects unchanged."""

    def __init__(
        self,
        descriptor_path: Path | str,
        *,
        expected_episode_id: str,
        socket_path: Path | str | None = None,
        max_message_bytes: int = MAX_TASK_SOCKET_MESSAGE_BYTES,
        auth_timeout_s: float = _DEFAULT_AUTH_TIMEOUT_S,
    ) -> None:
        _require_episode_id(expected_episode_id)
        self._close_lock = threading.Lock()
        self._closed = False
        self._descriptor = TaskSocketDescriptor.read(
            descriptor_path,
            expected_episode_id=expected_episode_id,
            validate_socket=socket_path is None,
        )
        connect_path = (
            Path(socket_path) if socket_path is not None else Path(self._descriptor.socket_path)
        )
        if not connect_path.is_absolute():
            raise ValueError("task socket client socket_path must be absolute")
        _secure_socket_stat(connect_path, self._descriptor.owner_uid)
        self._connection = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._connection.settimeout(_positive_number(auth_timeout_s, "auth_timeout_s"))
        self._framed = _JSONLineConnection(
            self._connection,
            max_message_bytes=_positive_int(max_message_bytes, "max_message_bytes"),
        )
        try:
            self._connection.connect(str(connect_path))
            self._framed.send_message(
                {
                    "kind": _AUTH_KIND,
                    "version": _DESCRIPTOR_VERSION,
                    "episode_id": expected_episode_id,
                    "owner_uid": self._descriptor.owner_uid,
                    "token": self._descriptor.token,
                }
            )
            reply = self._framed.receive_message()
            if (
                reply.get("kind") != _AUTH_RESULT_KIND
                or reply.get("version") != _DESCRIPTOR_VERSION
                or reply.get("status") != "ok"
                or reply.get("episode_id") != expected_episode_id
            ):
                raise TaskSocketProtocolError("task socket authentication failed")
            self._connection.settimeout(None)
        except BaseException:
            self._connection.close()
            self._closed = True
            raise

    @property
    def descriptor(self) -> TaskSocketDescriptor:
        return self._descriptor

    def send_message(self, message: Mapping[str, Any]) -> None:
        if self._closed:
            raise RuntimeError("task socket client is closed")
        self._framed.send_message(message)

    def receive_message(self) -> dict[str, Any]:
        if self._closed:
            raise RuntimeError("task socket client is closed")
        return self._framed.receive_message()

    def request(self, message: Mapping[str, Any]) -> dict[str, Any]:
        """Send one request and receive its next application response."""

        self.send_message(message)
        return self.receive_message()

    def close(self) -> None:
        with self._close_lock:
            if self._closed:
                return
            self._closed = True
            try:
                self._connection.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            self._connection.close()

    def __enter__(self) -> AuthenticatedTaskSocketClient:
        return self

    def __exit__(self, _exc_type: object, _exc: object, _traceback: object) -> bool:
        self.close()
        return False


def _handle_application_message(
    handler: TaskSocketMessageHandler | Callable[..., Any],
    message: Mapping[str, Any],
) -> Mapping[str, Any] | Iterable[Mapping[str, Any]] | None:
    method = getattr(handler, "handle_message", None)
    if callable(method):
        return method(message)
    if callable(handler):
        return handler(message)
    raise TypeError("task socket handler_factory returned no message handler")


def _application_responses(
    value: Mapping[str, Any] | Iterable[Mapping[str, Any]] | None,
) -> Iterator[Mapping[str, Any]]:
    if value is None:
        return
    if isinstance(value, Mapping):
        yield value
        return
    if isinstance(value, (str, bytes)) or not isinstance(value, Iterable):
        raise TypeError(
            "task socket application handlers must return a mapping, an iterable "
            "of mappings, or None"
        )
    for response in value:
        if not isinstance(response, Mapping):
            raise TypeError("task socket application response streams must contain mappings")
        yield response


def _call_optional(handler: object, name: str, *args: Any) -> Any:
    method = getattr(handler, name, None)
    return method(*args) if callable(method) else None


def _write_descriptor(path: Path, descriptor: TaskSocketDescriptor) -> None:
    encoded = json.dumps(
        descriptor.as_record(),
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    if len(encoded) > _MAX_DESCRIPTOR_BYTES:
        raise ValueError("task socket descriptor exceeds its byte limit")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    descriptor_fd = os.open(path, flags, 0o600)
    try:
        os.fchmod(descriptor_fd, 0o600)
        with os.fdopen(descriptor_fd, "wb", closefd=False) as descriptor_file:
            descriptor_file.write(encoded)
            descriptor_file.flush()
            os.fsync(descriptor_fd)
    finally:
        os.close(descriptor_fd)
    _secure_file_stat(path, kind="descriptor")


def _secure_file_stat(path: Path, *, kind: str) -> os.stat_result:
    try:
        value = path.lstat()
    except OSError as exc:
        raise TaskSocketProtocolError(f"task socket {kind} is unavailable") from exc
    if not stat.S_ISREG(value.st_mode):
        raise TaskSocketProtocolError(f"task socket {kind} must be a regular file")
    if stat.S_IMODE(value.st_mode) != 0o600:
        raise TaskSocketProtocolError(f"task socket {kind} must have mode 0600")
    current_uid = _effective_uid()
    if current_uid is not None and value.st_uid != current_uid:
        raise TaskSocketProtocolError(f"task socket {kind} belongs to another user")
    return value


def _secure_socket_stat(path: Path, owner_uid: int) -> os.stat_result:
    try:
        value = path.lstat()
    except OSError as exc:
        raise TaskSocketProtocolError("task socket Unix socket is unavailable") from exc
    if not stat.S_ISSOCK(value.st_mode):
        raise TaskSocketProtocolError("task socket path is not a Unix socket")
    if stat.S_IMODE(value.st_mode) != 0o600:
        raise TaskSocketProtocolError("task socket Unix socket must have mode 0600")
    if value.st_uid != owner_uid:
        raise TaskSocketProtocolError("task socket Unix socket has the wrong owner")
    current_uid = _effective_uid()
    if current_uid is not None and owner_uid != current_uid:
        raise TaskSocketProtocolError("task socket Unix socket belongs to another user")
    return value


def _read_bounded_file(file_descriptor: int, limit: int) -> bytes:
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = os.read(file_descriptor, min(65536, limit + 1 - total))
        if not chunk:
            return b"".join(chunks)
        total += len(chunk)
        if total > limit:
            raise TaskSocketProtocolError("task socket descriptor exceeds its byte limit")
        chunks.append(chunk)


def _require_absent(path: Path, label: str) -> None:
    try:
        path.lstat()
    except FileNotFoundError:
        return
    except OSError as exc:
        raise RuntimeError(f"cannot inspect {label}") from exc
    raise FileExistsError(f"{label} already exists: {path}")


def _effective_uid() -> int | None:
    getter = getattr(os, "geteuid", None)
    return int(getter()) if getter is not None else None


def _positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"task socket {name} must be a positive int")
    return value


def _positive_number(value: object, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or value <= 0
    ):
        raise ValueError(f"task socket {name} must be positive")
    return float(value)


def _require_episode_id(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("task socket episode_id must be a non-empty string")
    try:
        encoded = value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError("task socket episode_id must be valid Unicode") from exc
    if len(encoded) > 512:
        raise ValueError("task socket episode_id is too long")
    return value


def _reject_json_constant(value: str) -> Any:
    raise ValueError(f"non-standard JSON constant {value!r}")


def _reject_duplicate_object_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Build a JSON object only when every key has one unambiguous value."""

    record: dict[str, Any] = {}
    for key, value in pairs:
        if key in record:
            raise ValueError(f"duplicate JSON object key {key!r}")
        record[key] = value
    return record


def _constant_time_text_equal(left: str, right: str) -> bool:
    """Compare arbitrary Unicode credentials without ``compare_digest`` type errors."""

    try:
        left_bytes = left.encode("utf-8")
        right_bytes = right.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return secrets.compare_digest(left_bytes, right_bytes)
