# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Forward external-agent tool calls to a Runtime-owned Environment.

The external CLI launches its MCP server in a child process.  The Environment
must stay in the Runtime process so that its lifecycle, limits, and exact
transitions remain authoritative. A mode-0600 endpoint file gives a host child
a random bearer token and loopback port; on native Podman, the same descriptor
also names a mode-0600 Unix socket inside the task workspace. This module adds
no tool semantics of its own.
"""

from __future__ import annotations

import json
import os
import secrets
import socket
import sys
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future
from pathlib import Path
from typing import Any

from alphaapollo.common.environment.base import EnvironmentTransition
from alphaapollo.common.generation.base import GenerationResponse, ToolCall
from alphaapollo.reasoning.runtime.external.bridge.container import (
    CONTAINER_ENVIRONMENT,
    CONTAINER_ENVIRONMENT_SOCKET,
)
from alphaapollo.reasoning.runtime.external.bridge.content import (
    mcp_content_block,
    mcp_content_blocks,
)
from alphaapollo.reasoning.runtime.external.bridge.task_socket import (
    TASK_SOCKET_DESCRIPTOR_NAME,
    AuthenticatedTaskSocketServer,
    TaskSocketFrameTooLarge,
)

__all__ = [
    "ENVIRONMENT_SOCKET_NAME",
    "ENVIRONMENT_UNIX_SOCKET_NAME",
    "TASK_SOCKET_DESCRIPTOR_NAME",
    "EnvironmentSocketToolBridge",
    "RuntimeEnvironmentTaskSocket",
    "RuntimeEnvironmentSocket",
    "normalize_environment_transition",
]

ENVIRONMENT_SOCKET_NAME = ".alphaapollo-environment.json"
ENVIRONMENT_UNIX_SOCKET_NAME = ".alphaapollo-environment.sock"
_MAX_MESSAGE_BYTES = 8 * 1024 * 1024
_CLOSE_TIMEOUT_S = 2.0
_TERMINATED_GUIDANCE = (
    "The episode has ended and this environment will not accept further tool calls. "
    "Retrying will fail identically. Stop calling tools now and end your turn with "
    "a brief final message."
)


class _MessageTooLargeError(ValueError):
    """One framed bridge message exceeded the bounded wire contract."""


class _EnvironmentDispatchState:
    """Own Environment steps, transitions, terminal state, and callbacks once."""

    def __init__(
        self,
        environment: Any,
        *,
        on_terminal: Callable[[str], None] | None,
    ) -> None:
        self._environment = environment
        self._on_terminal = on_terminal
        self._transitions: list[EnvironmentTransition] = []
        self._errors: list[BaseException] = []
        self._state_lock = threading.Lock()
        self._terminal_reason: str | None = None
        self._pending_terminal_notification: str | None = None
        self._rejected_post_termination_calls = 0

    @property
    def transitions(self) -> tuple[EnvironmentTransition, ...]:
        with self._state_lock:
            return tuple(self._transitions)

    @property
    def errors(self) -> tuple[BaseException, ...]:
        with self._state_lock:
            return tuple(self._errors)

    @property
    def rejected_post_termination_calls(self) -> int:
        with self._state_lock:
            return self._rejected_post_termination_calls

    def dispatch(self, action: Any) -> tuple[dict[str, Any], bool]:
        """Step once and return the existing protocol-neutral result record."""

        action_attempted = False
        try:
            if not isinstance(action, Mapping):
                raise TypeError("Environment bridge action must be a JSON object")
            with self._state_lock:
                terminal_reason = self._terminal_reason
                if terminal_reason is not None:
                    self._rejected_post_termination_calls += 1
            if terminal_reason is not None:
                return (
                    _error_response(
                        "environment_terminated",
                        _TERMINATED_GUIDANCE,
                        retryable=False,
                        termination_reason=terminal_reason,
                    ),
                    False,
                )
            # A backend may move the robot before step() or its projection
            # raises. From this point onward, any failure makes the physical
            # state uncertain and must close the action boundary.
            action_attempted = True
            transition = normalize_environment_transition(self._environment.step(action))
            with self._state_lock:
                self._transitions.append(transition)
                if transition.done:
                    self._latch_terminal_locked(transition.termination_reason or "completed")
            payload = _tool_payload(transition)
            response = {
                "payload": payload,
                "content_blocks": _tool_content_blocks(
                    self._environment,
                    action,
                    transition,
                    payload,
                ),
            }
        except BaseException as exc:  # noqa: BLE001 - surfaced by the owning Runtime
            if action_attempted:
                self.record_action_failure(exc, reason="environment_bridge_failed")
            else:
                with self._state_lock:
                    self._errors.append(exc)
            response = _error_response(
                "environment_bridge_failed",
                "Runtime-owned Environment failed to step the tool call",
            )
        return response, action_attempted

    def record_action_failure(self, exc: BaseException, *, reason: str) -> None:
        """Fail closed once a tool call may have changed Environment state."""

        with self._state_lock:
            self._errors.append(exc)
            self._latch_terminal_locked(reason)

    def record_error(self, exc: BaseException) -> None:
        with self._state_lock:
            self._errors.append(exc)

    def _latch_terminal_locked(self, reason: str) -> None:
        if self._terminal_reason is not None:
            return
        self._terminal_reason = reason
        if self._on_terminal is not None:
            self._pending_terminal_notification = reason

    def notify_terminal(self) -> None:
        """Deliver one terminal notification outside the Environment state lock."""

        with self._state_lock:
            reason = self._pending_terminal_notification
            self._pending_terminal_notification = None
        if reason is None:
            return
        assert self._on_terminal is not None
        try:
            self._on_terminal(reason)
        except BaseException as exc:  # noqa: BLE001 - surfaced by the owning Runtime
            with self._state_lock:
                self._errors.append(exc)


class RuntimeEnvironmentSocket:
    """Serve one initialized Environment and retain its real transitions."""

    def __init__(
        self,
        environment: Any,
        path: Path,
        *,
        on_terminal: Callable[[str], None] | None = None,
    ) -> None:
        if not callable(getattr(environment, "step", None)):
            raise TypeError("Environment must expose step()")
        if on_terminal is not None and not callable(on_terminal):
            raise TypeError("on_terminal must be callable when provided")
        self._path = path
        self._dispatch_state = _EnvironmentDispatchState(
            environment,
            on_terminal=on_terminal,
        )
        self._token = secrets.token_urlsafe(32)
        self._close_lock = threading.Lock()
        self._closed = threading.Event()
        self._stopped_lock = threading.Lock()
        self._stopped = False
        self._after_stopped: tuple[Callable[[], Any], Future[Any]] | None = None
        self._after_stopped_registered = False
        self._server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._unix_server: socket.socket | None = None
        self._unix_path = path.with_name(ENVIRONMENT_UNIX_SOCKET_NAME)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.unlink(missing_ok=True)
        self._unix_path.unlink(missing_ok=True)
        try:
            self._server.bind(("127.0.0.1", 0))
        except BaseException:
            self._server.close()
            raise
        self._server.listen()
        self._server.settimeout(0.05)
        host, port = self._server.getsockname()
        try:
            unix_path = self._start_unix_server()
            endpoint = {"host": host, "port": port, "token": self._token}
            if unix_path is not None:
                endpoint["container_unix_path"] = CONTAINER_ENVIRONMENT_SOCKET
            descriptor = json.dumps(endpoint)
            file_descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(file_descriptor, "w", encoding="utf-8") as endpoint_file:
                endpoint_file.write(descriptor)
            self._thread = threading.Thread(
                target=self._serve,
                name="alphaapollo-environment-socket",
                daemon=True,
            )
            self._thread.start()
        except BaseException:
            self._server.close()
            if self._unix_server is not None:
                self._unix_server.close()
            path.unlink(missing_ok=True)
            self._unix_path.unlink(missing_ok=True)
            raise

    @property
    def transitions(self) -> tuple[EnvironmentTransition, ...]:
        return self._dispatch_state.transitions

    @property
    def errors(self) -> tuple[BaseException, ...]:
        return self._dispatch_state.errors

    @property
    def rejected_post_termination_calls(self) -> int:
        return self._dispatch_state.rejected_post_termination_calls

    @property
    def is_alive(self) -> bool:
        return self._thread.is_alive()

    def close(self) -> None:
        with self._close_lock:
            self._closed.set()
            self._server.close()
            if self._unix_server is not None:
                self._unix_server.close()
            self._thread.join(timeout=_CLOSE_TIMEOUT_S)
            self._path.unlink(missing_ok=True)
            self._unix_path.unlink(missing_ok=True)
            if self._thread.is_alive():
                raise RuntimeError(
                    "Environment bridge did not finish its in-flight step before close"
                )

    def run_after_stopped(self, callback: Callable[[], Any]) -> Future[Any]:
        """Run one cleanup callback after the socket serves its final call.

        Registering after the worker has stopped runs the callback immediately.
        Otherwise the socket worker becomes responsible for it, so a close
        timeout cannot orphan a resource still serving an in-flight request.
        """

        if not callable(callback):
            raise TypeError("callback must be callable")
        outcome: Future[Any] = Future()
        with self._stopped_lock:
            if self._after_stopped_registered:
                raise RuntimeError("an after-stopped callback is already registered")
            self._after_stopped_registered = True
            run_now = self._stopped
            if not run_now:
                self._after_stopped = (callback, outcome)
        if run_now:
            self._run_after_stopped(callback, outcome)
        return outcome

    def _serve(self) -> None:
        servers = tuple(
            server for server in (self._server, self._unix_server) if server is not None
        )
        try:
            while not self._closed.is_set():
                for server in servers:
                    try:
                        connection, _ = server.accept()
                    except TimeoutError:
                        continue
                    except OSError:
                        # A listening socket cannot recover from an unexpected
                        # accept failure. Avoid spinning forever if it is closed
                        # or otherwise becomes unusable.
                        return
                    with connection:
                        # A peer that has not authenticated must not be able to hold the
                        # single Environment server past its close deadline.
                        connection.settimeout(1.0)
                        self._serve_one(connection)
        finally:
            # Both exits -- close() and an unrecoverable accept failure -- must
            # still hand a registered after-stopped cleanup to its owner.
            with self._stopped_lock:
                self._stopped = True
                after_stopped = self._after_stopped
                self._after_stopped = None
            if after_stopped is not None:
                self._run_after_stopped(*after_stopped)

    @staticmethod
    def _run_after_stopped(callback: Callable[[], Any], outcome: Future[Any]) -> None:
        try:
            result = callback()
        except BaseException as exc:  # noqa: BLE001 - retained by the cleanup Future
            outcome.set_exception(exc)
        else:
            outcome.set_result(result)

    def _start_unix_server(self) -> Path | None:
        """Add the native-Linux container transport without weakening host TCP."""

        if not hasattr(socket, "AF_UNIX"):
            return None
        server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        directory_fd: int | None = None
        try:
            bind_path = str(self._unix_path)
            # Linux limits the AF_UNIX address itself to roughly 108 bytes.
            # Resolve the workspace once through a short procfs dirfd path so
            # long runtime-generated task names still create the socket inode
            # inside the mounted workspace.
            if sys.platform.startswith("linux") and Path("/proc/self/fd").is_dir():
                directory_fd = os.open(
                    self._unix_path.parent,
                    os.O_RDONLY | getattr(os, "O_DIRECTORY", 0),
                )
                bind_path = f"/proc/self/fd/{directory_fd}/{self._unix_path.name}"
            server.bind(bind_path)
            os.chmod(self._unix_path, 0o600)
            server.listen()
            server.settimeout(0.05)
        except OSError:
            # Host execution remains valid if this optional transport is not
            # available; Podman selection will fail explicitly when the
            # descriptor has no container socket path.
            server.close()
            self._unix_path.unlink(missing_ok=True)
            return None
        finally:
            if directory_fd is not None:
                os.close(directory_fd)
        self._unix_server = server
        return self._unix_path

    def _serve_one(self, connection: socket.socket) -> None:
        try:
            request = _receive_json(connection)
        except BaseException:  # noqa: BLE001 - an untrusted peer is not the owned session
            self._send_response(
                connection,
                _error_response(
                    "invalid_environment_bridge_request",
                    "Environment bridge request is malformed",
                ),
            )
            return
        token = request.get("token")
        if not isinstance(token, str) or not secrets.compare_digest(token, self._token):
            self._send_response(
                connection,
                _error_response(
                    "invalid_environment_bridge_token",
                    "Environment bridge authentication failed",
                ),
            )
            return
        response, action_attempted = self._dispatch_state.dispatch(request.get("action"))
        self._send_response(connection, response, after_action=action_attempted)
        # A zero grace period must still let the agent receive the transition
        # that ended its episode. Notify only after the response is on the wire,
        # and never while the state lock is held.
        self._dispatch_state.notify_terminal()

    def _send_response(
        self,
        connection: socket.socket,
        response: Mapping[str, Any],
        *,
        after_action: bool = False,
    ) -> None:
        try:
            _send_json(connection, response)
        except _MessageTooLargeError as exc:
            # Do not partially write an oversized frame. The Environment step
            # remains recorded, so retrying could repeat a physical action from
            # an unknown state. Seal the action boundary and make the owning
            # Runtime fail after giving the child one small, explicit result.
            failure = RuntimeError(
                "Environment bridge response exceeded the size limit after an action"
            )
            failure.__cause__ = exc
            self._record_action_failure(
                failure,
                reason="environment_bridge_response_too_large",
            )
            try:
                _send_json(
                    connection,
                    _error_response(
                        "environment_bridge_response_too_large",
                        "Environment bridge response exceeds the size limit",
                        max_message_bytes=_MAX_MESSAGE_BYTES,
                    ),
                )
            except BaseException:  # noqa: BLE001 - the fatal action state is already recorded
                return
        except OSError as exc:
            if after_action:
                self._record_action_failure(exc, reason="environment_bridge_delivery_failed")
            return
        except BaseException as exc:  # noqa: BLE001 - the owning Runtime must see truncation
            if after_action:
                self._record_action_failure(exc, reason="environment_bridge_delivery_failed")
            else:
                self._dispatch_state.record_error(exc)

    def _record_action_failure(self, exc: BaseException, *, reason: str) -> None:
        """Fail closed once a tool call may have changed Environment state."""

        self._dispatch_state.record_action_failure(exc, reason=reason)

    def _notify_terminal(self) -> None:
        """Deliver one terminal notification outside the socket state lock."""

        self._dispatch_state.notify_terminal()


class RuntimeEnvironmentTaskSocket:
    """Serve one Runtime-owned Environment as standard MCP over authenticated UDS.

    This is the canonical Bubblewrap-facing path. The Environment dispatch
    state above remains authoritative for calls, transitions, terminal latch,
    and callbacks; :class:`MCPTaskSocketEndpoint` contributes only MCP
    handshake/discovery/dispatch, and :class:`AuthenticatedTaskSocketServer`
    contributes only transport and authentication.
    """

    def __init__(
        self,
        environment: Any,
        descriptor_path: Path | str,
        *,
        episode_id: str,
        tool_ids: Sequence[str],
        socket_path: Path | str | None = None,
        public_socket_path: Path | str | None = None,
        on_terminal: Callable[[str], None] | None = None,
    ) -> None:
        if not callable(getattr(environment, "step", None)):
            raise TypeError("Environment must expose step()")
        if on_terminal is not None and not callable(on_terminal):
            raise TypeError("on_terminal must be callable when provided")
        from alphaapollo.common.execution.tools.base import ExecutionContext
        from alphaapollo.reasoning.runtime.external.bridge.mcp_server import (
            MCPTaskSocketEndpoint,
        )

        self._dispatch_state = _EnvironmentDispatchState(
            environment,
            on_terminal=on_terminal,
        )
        self._bridge = _EnvironmentTaskToolBridge(self._dispatch_state)
        self._endpoint = MCPTaskSocketEndpoint(
            self._bridge,
            ExecutionContext(session_id=episode_id),
            tool_ids=tool_ids,
            environment_owned=True,
        )
        self._server = AuthenticatedTaskSocketServer(
            episode_id=episode_id,
            descriptor_path=descriptor_path,
            socket_path=socket_path,
            public_socket_path=public_socket_path,
            handler_factory=self._endpoint.open_connection,
        )
        self._after_stopped_lock = threading.Lock()
        self._after_stopped_registered = False

    @property
    def descriptor_path(self) -> Path:
        return self._server.descriptor_path

    @property
    def socket_path(self) -> Path:
        return self._server.socket_path

    @property
    def descriptor(self) -> Any:
        return self._server.descriptor

    @property
    def schema_sha256(self) -> str:
        return self._endpoint.schema_sha256

    @property
    def tools(self) -> tuple[dict[str, Any], ...]:
        return self._endpoint.tools

    @property
    def transitions(self) -> tuple[EnvironmentTransition, ...]:
        return self._dispatch_state.transitions

    @property
    def errors(self) -> tuple[BaseException, ...]:
        owned = list(self._dispatch_state.errors)
        for error in self._server.errors:
            if not any(error is existing for existing in owned):
                owned.append(error)
        return tuple(owned)

    @property
    def rejected_post_termination_calls(self) -> int:
        return self._dispatch_state.rejected_post_termination_calls

    @property
    def rejected_authentications(self) -> int:
        return self._server.rejected_authentications

    @property
    def is_alive(self) -> bool:
        return self._server.is_alive

    def close(self) -> None:
        self._server.close()

    def run_after_stopped(self, callback: Callable[[], Any]) -> Future[Any]:
        """Run one Environment cleanup after every task-socket handler retires."""

        if not callable(callback):
            raise TypeError("callback must be callable")
        outcome: Future[Any] = Future()
        with self._after_stopped_lock:
            if self._after_stopped_registered:
                raise RuntimeError("an after-stopped callback is already registered")
            self._after_stopped_registered = True
        if not self.is_alive:
            RuntimeEnvironmentSocket._run_after_stopped(callback, outcome)
            return outcome

        def wait_and_run() -> None:
            while self.is_alive:
                time.sleep(0.01)
            RuntimeEnvironmentSocket._run_after_stopped(callback, outcome)

        threading.Thread(
            target=wait_and_run,
            name="alphaapollo-task-socket-cleanup",
            daemon=True,
        ).start()
        return outcome

    def __enter__(self) -> RuntimeEnvironmentTaskSocket:
        return self

    def __exit__(self, _exc_type: object, _exc: object, _traceback: object) -> bool:
        self.close()
        return False


class _EnvironmentTaskToolBridge:
    """Adapt Environment-owned results to the existing protocol-neutral bridge API."""

    def __init__(self, state: _EnvironmentDispatchState) -> None:
        self._state = state

    def dispatch(self, action: Any, _context: Any) -> _RemoteToolResult:
        response, attempted = self._state.dispatch(action)
        return _remote_tool_result(response, action_attempted=attempted)

    def task_response_sent(self, *, action_attempted: bool) -> None:
        if action_attempted:
            self._state.notify_terminal()

    def task_delivery_failed(
        self,
        exc: BaseException,
        *,
        action_attempted: bool,
    ) -> None:
        if not action_attempted:
            return
        reason = (
            "task_socket_response_too_large"
            if isinstance(exc, TaskSocketFrameTooLarge)
            else "task_socket_delivery_failed"
        )
        self._state.record_action_failure(exc, reason=reason)
        self._state.notify_terminal()

    def close(self) -> None:
        return None


class EnvironmentSocketToolBridge:
    """Child-process ToolBridge that carries an action over the task socket."""

    def __init__(self, path: Path | str) -> None:
        self._path = Path(path)

    def dispatch(self, action: Any, _context: Any) -> _RemoteToolResult:
        endpoint = json.loads(self._path.read_text(encoding="utf-8"))
        if not isinstance(endpoint, Mapping):
            raise TypeError("Environment bridge endpoint must be a JSON object")
        token = endpoint.get("token")
        if not isinstance(token, str) or not token:
            raise ValueError("Environment bridge endpoint has no token")
        containerized = os.environ.get(CONTAINER_ENVIRONMENT) == "podman"
        if containerized:
            unix_path = endpoint.get("container_unix_path")
            if not isinstance(unix_path, str) or unix_path != CONTAINER_ENVIRONMENT_SOCKET:
                raise ValueError("container Environment bridge endpoint is invalid")
            connection = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            address: Any = unix_path
        else:
            host = endpoint.get("host")
            port = endpoint.get("port")
            if host != "127.0.0.1" or isinstance(port, bool) or not isinstance(port, int):
                raise ValueError("Environment bridge endpoint is invalid")
            connection = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            address = (host, port)
        with connection:
            connection.connect(address)
            _send_json(connection, {"token": token, "action": action})
            response = _receive_json(connection)
        return _remote_tool_result(response)

    def close(self) -> None:
        return None


class _RemoteToolResult:
    def __init__(
        self,
        payload: dict[str, Any],
        content_blocks: Sequence[Mapping[str, Any]] | None = None,
        *,
        action_attempted: bool = False,
    ) -> None:
        self._payload = payload
        self._action_attempted = action_attempted
        self._content_blocks = tuple(
            dict(block)
            for block in (
                content_blocks if content_blocks is not None else (_text_content_block(payload),)
            )
        )

    def observation_payload(self) -> dict[str, Any]:
        return dict(self._payload)

    @property
    def action_attempted(self) -> bool:
        return self._action_attempted

    def content_blocks(self) -> tuple[dict[str, Any], ...]:
        """Return MCP-shaped text/image blocks without importing optional MCP."""

        return tuple(dict(block) for block in self._content_blocks)


def _remote_tool_result(
    response: Mapping[str, Any],
    *,
    action_attempted: bool = False,
) -> _RemoteToolResult:
    error = response.get("error")
    if isinstance(error, Mapping):
        return _RemoteToolResult(
            {
                "ok": False,
                "status": error.get("status", "failed"),
                "error": dict(error),
            },
            action_attempted=action_attempted,
        )
    payload = response.get("payload")
    if not isinstance(payload, Mapping):
        raise RuntimeError("Environment bridge returned no observation payload")
    content_blocks = response.get("content_blocks")
    if content_blocks is None:
        return _RemoteToolResult(
            dict(payload),
            action_attempted=action_attempted,
        )
    return _RemoteToolResult(
        dict(payload),
        mcp_content_blocks(content_blocks),
        action_attempted=action_attempted,
    )


def _error_response(code: str, message: str, **details: Any) -> dict[str, Any]:
    return {"error": {"code": code, "message": message, **details}}


def _tool_payload(transition: EnvironmentTransition) -> dict[str, Any]:
    observation = transition.observation
    if isinstance(observation, str):
        prefix = "<tool_response>\n"
        suffix = "\n</tool_response>"
        if observation.startswith(prefix) and observation.endswith(suffix):
            decoded = json.loads(observation[len(prefix) : -len(suffix)])
            if isinstance(decoded, dict):
                return decoded
    observation_record = transition.metadata.get("observation")
    error_code = (
        observation_record.get("error_code") if isinstance(observation_record, Mapping) else None
    )
    payload: dict[str, Any] = {
        "ok": transition.response_format_valid
        and transition.env_action_valid
        and error_code is None,
        "content": str(observation),
    }
    if error_code is not None:
        payload["error"] = {"code": error_code}
    return payload


def _tool_content_blocks(
    environment: Any,
    action: Mapping[str, Any],
    transition: EnvironmentTransition,
    payload: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Project one canonical Environment continuation into MCP-shaped blocks.

    The Environment remains the sole owner of which media belongs to a tool
    result. This transport only converts its already-loaded, model-visible
    continuation blocks. Terminal transitions deliberately carry no media: the
    owning Runtime will not ask the model for another action after termination.
    """

    blocks = [_text_content_block(payload)]
    if transition.done:
        return blocks
    continuation = getattr(environment, "continuation_messages", None)
    if not callable(continuation):
        return blocks
    messages = continuation(_generation_response(action), transition)
    if isinstance(messages, (str, bytes)) or not isinstance(messages, Sequence):
        raise TypeError("Environment continuation_messages must return a sequence")
    for message in messages:
        if not isinstance(message, Mapping):
            raise TypeError("Environment continuation messages must be mappings")
        if message.get("role") == "assistant":
            continue
        content = message.get("content")
        # The scalar observation is already represented by the first text block,
        # preserving the existing text == structuredContent contract. List-valued
        # content carries additional model-visible blocks such as scene images.
        if isinstance(content, (str, bytes)) or not isinstance(content, Sequence):
            continue
        for block in content:
            blocks.append(mcp_content_block(block))
    return blocks


def _generation_response(action: Mapping[str, Any]) -> GenerationResponse:
    """Rebuild the structural generation response required by Environment projection."""

    raw_call_id = action.get("id")
    function = action.get("function")
    calls: tuple[ToolCall, ...] = ()
    if (
        isinstance(raw_call_id, str)
        and raw_call_id.strip()
        and isinstance(function, Mapping)
        and isinstance(function.get("name"), str)
        and str(function["name"]).strip()
    ):
        arguments = function.get("arguments", {})
        raw_arguments = (
            arguments
            if isinstance(arguments, str)
            else json.dumps(arguments, sort_keys=True, separators=(",", ":"))
        )
        calls = (
            ToolCall(
                id=raw_call_id,
                name=str(function["name"]),
                arguments=raw_arguments,
            ),
        )
    request_id = (
        raw_call_id if isinstance(raw_call_id, str) and raw_call_id.strip() else "tool-call"
    )
    return GenerationResponse(request_id=request_id, content="", tool_calls=calls)


def _text_content_block(payload: Mapping[str, Any]) -> dict[str, Any]:
    return {"type": "text", "text": json.dumps(dict(payload), sort_keys=True)}


def normalize_environment_transition(value: Any) -> EnvironmentTransition:
    """Copy a structural Environment result into the public canonical record."""

    if isinstance(value, EnvironmentTransition):
        return value
    if isinstance(value, Mapping):
        observation = value.get("observations")
        metadata = value.get("metadata") or {}
        if not isinstance(metadata, Mapping):
            raise TypeError("Environment transition metadata must be a mapping")
        done = value.get("done")
        reason = metadata.get("termination_reason") if done else None
        return EnvironmentTransition(
            observation=observation,
            reward=value.get("reward"),
            done=done,
            success=metadata.get("success"),
            response_format_valid=metadata.get("response_format_valid", True),
            env_action_valid=metadata.get("env_action_valid", True),
            termination_reason=reason or ("completed" if done else None),
            metadata=dict(metadata),
        )
    required = (
        "observation",
        "reward",
        "done",
        "success",
        "response_format_valid",
        "env_action_valid",
        "termination_reason",
        "metadata",
    )
    if any(not hasattr(value, name) for name in required):
        raise TypeError("Environment step must return a typed transition record")
    return EnvironmentTransition(
        observation=value.observation,
        reward=value.reward,
        done=value.done,
        success=value.success,
        response_format_valid=value.response_format_valid,
        env_action_valid=value.env_action_valid,
        termination_reason=value.termination_reason,
        metadata=dict(value.metadata),
    )


def _send_json(connection: socket.socket, value: Any) -> None:
    payload = bytearray()
    encoder = json.JSONEncoder(sort_keys=True, separators=(",", ":"))
    for chunk in encoder.iterencode(value):
        encoded = chunk.encode("utf-8")
        if len(payload) + len(encoded) + 1 > _MAX_MESSAGE_BYTES:
            raise _MessageTooLargeError("Environment bridge message exceeds the size limit")
        payload.extend(encoded)
    payload.append(ord("\n"))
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
