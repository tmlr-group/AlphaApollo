"""Parent-owned tool resources survive abrupt termination of their MCP client."""

from __future__ import annotations

import json
import socket
import threading
from pathlib import Path
from typing import Any

import pytest

from alphaapollo.common.execution import ExecutionContext
from alphaapollo.common.execution.sandbox.base import CancellationToken
from alphaapollo.reasoning.runtime.external.bridge.environment_socket import (
    EnvironmentSocketToolBridge,
)

ACTION = {"id": "call-1", "function": {"name": "bash", "arguments": {"command": "true"}}}
PAYLOAD = {"ok": True, "call_id": "call-1", "tool_id": "bash", "stdout": "204\n"}


class _Result:
    def observation_payload(self) -> dict[str, Any]:
        return dict(PAYLOAD)


class _Bridge:
    def __init__(self) -> None:
        self.actions: list[Any] = []
        self.closed = threading.Event()
        self.close_attempts = 0
        self.fail_close = False
        self.started = threading.Event()
        self.release = threading.Event()
        self.release.set()

    def dispatch(self, action: Any, context: ExecutionContext) -> _Result:
        assert not self.closed.is_set()
        assert context.session_id == "parent-tools"
        self.actions.append(action)
        self.started.set()
        assert self.release.wait(10)
        return _Result()

    def close(self) -> None:
        self.close_attempts += 1
        if self.fail_close:
            raise RuntimeError("sandbox release failed")
        self.closed.set()


def _owner(bridge: _Bridge, path: Path, **kwargs: Any) -> Any:
    from alphaapollo.reasoning.runtime.external.bridge.tool_socket import RuntimeToolSocket

    return RuntimeToolSocket(bridge, path, ExecutionContext(session_id="parent-tools"), **kwargs)


def test_tool_socket_preserves_payload_and_releases_only_its_bridge(tmp_path: Path) -> None:
    bridge, unrelated = _Bridge(), _Bridge()
    path = tmp_path / "endpoint.json"
    owner = _owner(bridge, path)
    try:
        assert path.stat().st_mode & 0o777 == 0o600
        payload = EnvironmentSocketToolBridge(path).dispatch(ACTION, None).observation_payload()
        assert payload == PAYLOAD
        assert bridge.actions == [ACTION]
        assert not hasattr(owner, "transitions")
    finally:
        owner.close()
    owner.close()
    assert bridge.closed.is_set()
    assert bridge.close_attempts == 1
    assert not unrelated.closed.is_set()
    assert not path.exists()
    assert not owner.is_alive


def test_tool_close_failure_is_visible_and_retryable(tmp_path: Path) -> None:
    bridge = _Bridge()
    bridge.fail_close = True
    owner = _owner(bridge, tmp_path / "endpoint.json")
    with pytest.raises(RuntimeError, match="sandbox release failed"):
        owner.close()
    assert not bridge.closed.is_set()
    bridge.fail_close = False
    owner.close()
    assert bridge.closed.is_set()
    assert bridge.close_attempts == 2


def test_close_cancels_and_defers_release_until_dispatch_stops(tmp_path: Path) -> None:
    bridge = _Bridge()
    bridge.release.clear()
    token = CancellationToken()
    path = tmp_path / "endpoint.json"
    owner = _owner(bridge, path, cancellation=token)
    replies: list[dict[str, Any]] = []

    def call() -> None:
        replies.append(
            EnvironmentSocketToolBridge(path).dispatch(ACTION, None).observation_payload()
        )

    caller = threading.Thread(target=call)
    caller.start()
    try:
        assert bridge.started.wait(2)
        with pytest.raises(RuntimeError, match="in-flight"):
            owner.close()
        assert token.cancelled
        assert not bridge.closed.is_set()
        assert not path.exists()
        bridge.release.set()
        assert bridge.closed.wait(3), "the stopped worker must release without a second close"
    finally:
        bridge.release.set()
        caller.join(3)
        owner.close()
    assert not caller.is_alive()
    assert replies == [PAYLOAD]


def test_close_rejects_a_request_waiting_behind_the_current_dispatch(tmp_path: Path) -> None:
    bridge = _Bridge()
    bridge.release.clear()
    path = tmp_path / "endpoint.json"
    owner = _owner(bridge, path)
    endpoint = json.loads(path.read_text())
    sockets = []
    try:
        for _ in range(2):
            client = socket.create_connection((endpoint["host"], endpoint["port"]), timeout=3)
            sockets.append(client)
            client.sendall(
                (json.dumps({"token": endpoint["token"], "action": ACTION}) + "\n").encode()
            )
            assert bridge.started.wait(2)
        with pytest.raises(RuntimeError, match="in-flight"):
            owner.close()
        bridge.release.set()
        assert bridge.closed.wait(3)
        assert bridge.actions == [ACTION]
    finally:
        bridge.release.set()
        for client in sockets:
            client.close()
        owner.close()


def test_rejected_peer_does_not_invoke_or_poison_tools(tmp_path: Path) -> None:
    bridge = _Bridge()
    path = tmp_path / "endpoint.json"
    owner = _owner(bridge, path)
    endpoint = json.loads(path.read_text())
    try:
        with socket.create_connection((endpoint["host"], endpoint["port"]), timeout=3) as peer:
            peer.sendall((json.dumps({"token": "wrong", "action": ACTION}) + "\n").encode())
            assert "error" in json.loads(peer.recv(4096))
        assert bridge.actions == []
        assert owner.errors == ()
        assert (
            EnvironmentSocketToolBridge(path).dispatch(ACTION, None).observation_payload()
            == PAYLOAD
        )
    finally:
        owner.close()
