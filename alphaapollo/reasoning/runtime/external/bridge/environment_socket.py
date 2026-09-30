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
import socket
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from alphaapollo.common.environment.base import EnvironmentTransition
from alphaapollo.reasoning.runtime.external.bridge._action_socket import (
    ActionSocket,
    _error_response,
    _receive_json,
    _send_json,
)

__all__ = [
    "ENVIRONMENT_SOCKET_NAME",
    "EnvironmentSocketToolBridge",
    "RuntimeEnvironmentSocket",
    "normalize_environment_transition",
]

ENVIRONMENT_SOCKET_NAME = ".alphaapollo-environment.json"


class RuntimeEnvironmentSocket(ActionSocket):
    """Serve one initialized Environment and retain its real transitions."""

    def __init__(self, environment: Any, path: Path) -> None:
        if not callable(getattr(environment, "step", None)):
            raise TypeError("Environment must expose step()")
        self._environment = environment
        self._transitions: list[EnvironmentTransition] = []
        self._terminal_reason: str | None = None
        self._rejected_post_termination_calls = 0
        super().__init__(path)

    @property
    def transitions(self) -> tuple[EnvironmentTransition, ...]:
        with self._state_lock:
            return tuple(self._transitions)

    @property
    def rejected_post_termination_calls(self) -> int:
        with self._state_lock:
            return self._rejected_post_termination_calls

    def _dispatch(self, action: Mapping[str, Any]) -> dict[str, Any]:
        with self._state_lock:
            terminal_reason = self._terminal_reason
            if terminal_reason is not None:
                self._rejected_post_termination_calls += 1
        if terminal_reason is not None:
            return _error_response(
                "environment_terminated",
                "Runtime-owned Environment has already terminated",
                termination_reason=terminal_reason,
            )
        transition = normalize_environment_transition(self._environment.step(action))
        with self._state_lock:
            self._transitions.append(transition)
            if transition.done:
                self._terminal_reason = transition.termination_reason
        return {"payload": _tool_payload(transition)}


class EnvironmentSocketToolBridge:
    """Child-process ToolBridge that carries an action over the task socket."""

    def __init__(self, path: Path | str) -> None:
        self._path = Path(path)

    def dispatch(self, action: Any, _context: Any) -> _RemoteToolResult:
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
            connection.connect((host, port))
            _send_json(connection, {"token": token, "action": action})
            response = _receive_json(connection)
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
        return _RemoteToolResult(dict(payload))

    def close(self) -> None:
        return None


class _RemoteToolResult:
    def __init__(self, payload: dict[str, Any]) -> None:
        self._payload = payload

    def observation_payload(self) -> dict[str, Any]:
        return dict(self._payload)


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
            executed_action=value.get("executed_action"),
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
        executed_action=getattr(value, "executed_action", None),
    )
