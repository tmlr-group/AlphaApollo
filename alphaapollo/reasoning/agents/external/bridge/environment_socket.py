# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Forward external-agent tool calls to a Runtime-owned Environment.

The external CLI launches its MCP server in a child process.  The Environment
must stay in the Runtime process so that its lifecycle, limits, and exact
transitions remain authoritative.  A mode-0600 endpoint file gives that child a
random bearer token and loopback port for this task.  This module adds no tool
semantics of its own.
"""

from __future__ import annotations

import json
import math
import os
import secrets
import socket
import threading
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future
from pathlib import Path
from typing import Any

from alphacore.execution.tools.mcp_content import mcp_content_block, mcp_content_blocks
from alphacore.generation.base import GenerationResponse, ToolCall

from alphaapollo.tool_execution.environments.base import EnvironmentTransition

__all__ = [
    "ENVIRONMENT_SOCKET_NAME",
    "EnvironmentSocketToolBridge",
    "RuntimeEnvironmentSocket",
    "normalize_environment_transition",
]

ENVIRONMENT_SOCKET_NAME = ".alphaapollo-environment.json"
_MAX_MESSAGE_BYTES = 8 * 1024 * 1024
_CLOSE_TIMEOUT_S = 2.0
_TERMINATED_GUIDANCE = (
    "The episode has ended and this environment will not accept further tool calls. "
    "Retrying will fail identically. Stop calling tools now and end your turn with "
    "a brief final message."
)


class _MessageTooLargeError(ValueError):
    """One framed bridge message exceeded the bounded wire contract."""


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
        project_reason = getattr(environment, "project_termination_reason", None)
        if project_reason is not None and not callable(project_reason):
            raise TypeError("Environment project_termination_reason must be callable")
        self._environment = environment
        self._project_termination_reason = project_reason
        self._path = path
        self._on_terminal = on_terminal
        self._token = secrets.token_urlsafe(32)
        self._transitions: list[EnvironmentTransition] = []
        self._errors: list[BaseException] = []
        self._state_lock = threading.Lock()
        self._close_lock = threading.Lock()
        self._closed = threading.Event()
        self._stopped_lock = threading.Lock()
        self._stopped = False
        self._after_stopped: tuple[Callable[[], Any], Future[Any]] | None = None
        self._after_stopped_registered = False
        self._terminal_reason: str | None = None
        self._pending_terminal_notification: str | None = None
        self._rejected_post_termination_calls = 0
        self._server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.unlink(missing_ok=True)
        try:
            self._server.bind(("127.0.0.1", 0))
        except BaseException:
            self._server.close()
            raise
        self._server.listen()
        self._server.settimeout(0.1)
        host, port = self._server.getsockname()
        try:
            endpoint: dict[str, Any] = {"host": host, "port": port, "token": self._token}
            if getattr(environment, "records_compaction_summary", False) is True:
                # Tells the Pi extension to send compaction summaries; others never do.
                endpoint["compaction_summary"] = True
            guide = getattr(environment, "compaction_guide", None)
            if isinstance(guide, str) and guide.strip():
                # The Pi extension adds this focus to its compaction requests.
                endpoint["compaction_guide"] = guide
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
            path.unlink(missing_ok=True)
            raise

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
        try:
            while not self._closed.is_set():
                try:
                    connection, _ = self._server.accept()
                except TimeoutError:
                    continue
                except OSError:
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
        # An accepted peer may still be reading its request when close begins.
        # Only calls already admitted to the Environment may finish during shutdown.
        if self._closed.is_set():
            self._send_response(
                connection, _error_response("bridge_closed", "Runtime bridge is closed")
            )
            return
        action_attempted = False
        try:
            if request.get("method") == "list_tools":
                describe = getattr(self._environment, "tool_specs", None)
                specs = describe() if callable(describe) else None
                tools = (
                    None
                    if specs is None
                    else [spec.to_openai_tool() for spec in specs if spec.model_visible]
                )
                payload: dict[str, Any] = {"tools": tools}
                if callable(getattr(self._environment, "reject_tool_call", None)):
                    payload["supports_tool_rejections"] = True
                self._send_response(connection, payload)
                return
            if request.get("method") == "record_compaction_summary":
                # Not a tool call: the agent's own context summary, written to
                # its episode workspace when the Environment keeps one.
                record = getattr(self._environment, "record_compaction_summary", None)
                summary = request.get("summary")
                recorded = callable(record) and isinstance(summary, str) and record(summary) is True
                self._send_response(connection, {"recorded": recorded})
                return
            action = request.get("action")
            if not isinstance(action, Mapping):
                raise TypeError("Environment bridge action must be a JSON object")
            with self._state_lock:
                terminal_reason = self._terminal_reason
                if terminal_reason is not None:
                    self._rejected_post_termination_calls += 1
            if terminal_reason is not None:
                public_reason = terminal_reason
                if self._project_termination_reason is not None:
                    public_reason = self._project_termination_reason(terminal_reason)
                    if not isinstance(public_reason, str) or not public_reason.strip():
                        raise TypeError(
                            "Environment public termination reason must be nonempty text"
                        )
                self._send_response(
                    connection,
                    _error_response(
                        "environment_terminated",
                        _TERMINATED_GUIDANCE,
                        retryable=False,
                        termination_reason=public_reason,
                    ),
                )
                return
            # A backend may move the robot before step() or its projection
            # raises. From this point onward, any failure makes the physical
            # state uncertain and must close the action boundary.
            if request.get("method") == "reject_tool_call":
                execute = getattr(self._environment, "reject_tool_call", None)
                if not callable(execute):
                    raise TypeError("Environment does not support external tool refusals")
            else:
                execute = self._environment.step
            action_attempted = True
            transition = normalize_environment_transition(execute(action))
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
                self._record_action_failure(exc, reason="environment_bridge_failed")
            else:
                with self._state_lock:
                    self._errors.append(exc)
            response = _error_response(
                "environment_bridge_failed",
                "Runtime-owned Environment failed to step the tool call",
            )
        self._send_response(connection, response, after_action=action_attempted)
        # A zero grace period must still let the agent receive the transition
        # that ended its episode. Notify only after the response is on the wire,
        # and never while the state lock is held.
        self._notify_terminal()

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
                with self._state_lock:
                    self._errors.append(exc)

    def _record_action_failure(self, exc: BaseException, *, reason: str) -> None:
        """Fail closed once a tool call may have changed Environment state."""

        with self._state_lock:
            self._errors.append(exc)
            self._latch_terminal_locked(reason)

    def _latch_terminal_locked(self, reason: str) -> None:
        """Record the first terminal reason while ``_state_lock`` is held."""

        if self._terminal_reason is not None:
            return
        self._terminal_reason = reason
        if self._on_terminal is not None:
            self._pending_terminal_notification = reason

    def _notify_terminal(self) -> None:
        """Deliver one terminal notification outside the socket state lock."""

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


class EnvironmentSocketToolBridge:
    """Child-process ToolBridge that carries an action over the task socket."""

    supports_tool_rejections = False

    def __init__(
        self,
        path: Path | str,
        *,
        timeout_s: float | None = None,
        record_events: Path | str | None = None,
    ) -> None:
        if timeout_s is not None and (
            isinstance(timeout_s, bool)
            or not isinstance(timeout_s, (int, float))
            or not math.isfinite(timeout_s)
            or timeout_s <= 0
        ):
            raise ValueError("Environment socket timeout_s must be finite and positive")
        self._path = Path(path)
        self._timeout_s = timeout_s
        self._connection_lock = threading.Lock()
        self._connections: set[socket.socket] = set()
        self._closed = False
        # An agent the Runtime does not launch cannot report its own tool events.
        # Each call that stepped the Environment is appended here in step order.
        self._record_events = None if record_events is None else Path(record_events)
        self._record_lock = threading.Lock()

    def _request(self, request: Mapping[str, Any]) -> dict[str, Any]:
        endpoint = json.loads(self._path.read_text(encoding="utf-8"))
        if not isinstance(endpoint, Mapping):
            raise TypeError("Environment bridge endpoint must be a JSON object")
        host = endpoint.get("host")
        port = endpoint.get("port")
        token = endpoint.get("token")
        if host != "127.0.0.1" or isinstance(port, bool) or not isinstance(port, int):
            raise ValueError("Environment bridge endpoint is invalid")
        if not isinstance(token, str) or not token:
            raise ValueError("Environment bridge endpoint has no token")
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as connection:
            with self._connection_lock:
                if self._closed:
                    raise RuntimeError("Environment socket proxy is closed")
                self._connections.add(connection)
            try:
                if self._timeout_s is not None:
                    connection.settimeout(self._timeout_s)
                with self._connection_lock:
                    if self._closed:
                        raise RuntimeError("Environment socket proxy is closed")
                connection.connect((host, port))
                with self._connection_lock:
                    if self._closed:
                        raise RuntimeError("Environment socket proxy is closed")
                _send_json(connection, {**request, "token": token})
                response = _receive_json(connection)
            finally:
                with self._connection_lock:
                    self._connections.discard(connection)
        return response

    def tool_specs(self) -> tuple[Any, ...] | None:
        from alphaapollo.tool_execution.tools.base import ToolSpec

        response = self._request({"method": "list_tools"})
        if "error" in response:
            raise RuntimeError("Environment tool catalog request failed")
        tools = response.get("tools")
        self.supports_tool_rejections = response.get("supports_tool_rejections") is True
        if tools is None:
            return None  # Legacy Environments use the canonical static catalog.
        return tuple(
            ToolSpec(
                tool_id=tool["function"]["name"],
                description=tool["function"]["description"],
                parameters=tool["function"]["parameters"],
            )
            for tool in tools
        )

    def dispatch(self, action: Any, _context: Any) -> _RemoteToolResult:
        return self._tool_result(self._recorded(action, self._request({"action": action})))

    def reject_tool_call(self, action: Any) -> _RemoteToolResult:
        return self._tool_result(
            self._recorded(action, self._request({"method": "reject_tool_call", "action": action}))
        )

    def _recorded(self, action: Any, response: dict[str, Any]) -> dict[str, Any]:
        # Error responses never append an Environment transition, so only a
        # payload response corresponds to one recorded step.
        if self._record_events is None or "error" in response:
            return response
        function = action.get("function", {}) if isinstance(action, Mapping) else {}
        arguments = function.get("arguments", {})
        if isinstance(arguments, str):
            arguments = json.loads(arguments) if arguments.strip() else {}
        line = json.dumps(
            {
                "id": action.get("id"),
                "name": function.get("name"),
                "arguments": arguments,
                "payload": response.get("payload"),
            },
            allow_nan=False,
        )
        with self._record_lock, self._record_events.open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")
        return response

    @staticmethod
    def _tool_result(response: Mapping[str, Any]) -> _RemoteToolResult:
        error = response.get("error")
        if isinstance(error, Mapping):
            return _RemoteToolResult(
                {
                    "ok": False,
                    "status": error.get("status", "failed"),
                    "error": dict(error),
                }
            )
        payload = response.get("payload")
        if not isinstance(payload, Mapping):
            raise RuntimeError("Environment bridge returned no observation payload")
        content_blocks = response.get("content_blocks")
        if content_blocks is None:
            return _RemoteToolResult(dict(payload))
        return _RemoteToolResult(dict(payload), mcp_content_blocks(content_blocks))

    def close(self) -> None:
        # A caller's deadline may expire while physics is still in flight.
        # Release the waiting client without retrying or cancelling the owned
        # Environment action; RuntimeEnvironmentSocket owns its completion.
        with self._connection_lock:
            self._closed = True
            connections = tuple(self._connections)
        for connection in connections:
            try:
                connection.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            # The request context owns close(). Closing the descriptor here can
            # strand another thread inside a timed recv even after shutdown on
            # macOS. Keep it valid until that thread observes EOF and unwinds.


class _RemoteToolResult:
    def __init__(
        self,
        payload: dict[str, Any],
        content_blocks: Sequence[Mapping[str, Any]] | None = None,
    ) -> None:
        self._payload = payload
        self._content_blocks = tuple(
            dict(block)
            for block in (
                content_blocks if content_blocks is not None else (_text_content_block(payload),)
            )
        )

    def observation_payload(self) -> dict[str, Any]:
        return dict(self._payload)

    def content_blocks(self) -> tuple[dict[str, Any], ...]:
        """Return MCP-shaped text/image blocks without importing optional MCP."""

        return tuple(dict(block) for block in self._content_blocks)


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
            previous_observation=metadata.get("previous_observation"),
            raw_observation=metadata.get("raw_observation"),
            executed_action=value.get("executed_action", metadata.get("executed_action")),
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
        previous_observation=getattr(value, "previous_observation", None),
        raw_observation=getattr(value, "raw_observation", None),
        executed_action=getattr(value, "executed_action", None),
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
