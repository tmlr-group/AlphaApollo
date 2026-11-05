"""Cancellation interrupts I/O without stealing the request's socket ownership."""

from __future__ import annotations

import json
import threading

import pytest

from alphaapollo.reasoning.agents.external.bridge import environment_socket as module


def endpoint(tmp_path):
    path = tmp_path / module.ENVIRONMENT_SOCKET_NAME
    path.write_text(json.dumps({"host": "127.0.0.1", "port": 12345, "token": "fixture"}))
    return path


class Socket:
    def __init__(self):
        self.connected = False
        self.sent = []
        self.shutdown_threads = []
        self.close_threads = []

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def settimeout(self, timeout):
        self.timeout = timeout

    def connect(self, address):
        self.connected = True

    def sendall(self, payload):
        self.sent.append(json.loads(payload))

    def shutdown(self, how):
        assert how == module.socket.SHUT_RDWR
        self.shutdown_threads.append(threading.get_ident())
        if not self.connected:
            raise OSError("socket is not connected")

    def close(self):
        self.close_threads.append(threading.get_ident())


def test_cancellation_leaves_descriptor_close_to_the_waiting_request(tmp_path, monkeypatch):
    entered = threading.Event()
    release = threading.Event()
    errors = []

    class WaitingSocket(Socket):
        def recv(self, size):
            entered.set()
            assert release.wait(2), "test must release the constructed receive"
            assert self.shutdown_threads
            assert not self.close_threads, "the request must still own a valid descriptor"
            return b""

    connection = WaitingSocket()
    monkeypatch.setattr(module.socket, "socket", lambda *_: connection)
    bridge = module.EnvironmentSocketToolBridge(endpoint(tmp_path), timeout_s=5)

    def dispatch():
        try:
            bridge.dispatch({"command": "once"}, None)
        except ValueError as exc:
            errors.append(str(exc))

    waiter = threading.Thread(target=dispatch)
    waiter.start()
    try:
        assert entered.wait(1)
        bridge.close()
        assert connection.shutdown_threads == [threading.get_ident()]
        assert connection.close_threads == []
    finally:
        release.set()
        waiter.join(timeout=1)
    assert not waiter.is_alive()
    assert connection.close_threads == [waiter.ident]
    assert errors == ["Environment bridge requires exactly one JSON line"]
    assert [request["action"] for request in connection.sent] == [{"command": "once"}]
    assert bridge._connections == set()
    with pytest.raises(RuntimeError, match="closed"):
        bridge.dispatch({"command": "must-not-execute"}, None)
    assert len(connection.sent) == 1


@pytest.mark.parametrize("phase", ["before_connect", "during_connect"])
def test_cancellation_before_connection_finishes_never_sends_an_action(
    tmp_path, monkeypatch, phase
):
    class ConnectingSocket(Socket):
        def settimeout(self, timeout):
            super().settimeout(timeout)
            if phase == "before_connect":
                bridge.close()

        def connect(self, address):
            super().connect(address)
            bridge.close()

    connection = ConnectingSocket()
    monkeypatch.setattr(module.socket, "socket", lambda *_: connection)
    bridge = module.EnvironmentSocketToolBridge(endpoint(tmp_path), timeout_s=5)
    with pytest.raises(RuntimeError, match="closed"):
        bridge.dispatch({"command": "must-not-execute"}, None)
    assert connection.connected is (phase == "during_connect")
    assert connection.sent == []
    assert connection.shutdown_threads == [threading.get_ident()]
    assert connection.close_threads == [threading.get_ident()]
    assert bridge._connections == set()
