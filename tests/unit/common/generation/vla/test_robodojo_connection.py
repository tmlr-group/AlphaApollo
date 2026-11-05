"""Constructed transport tests; no simulator or optional OpenPI install needed."""

import json
import sys
from types import ModuleType, SimpleNamespace

import pytest

from alphaapollo.domains.robotics.policy.adapters import robodojo_openpi as boundary


@pytest.fixture
def transport(monkeypatch):
    clock = SimpleNamespace(now=0.0)

    def advance(seconds):
        clock.now += seconds

    monkeypatch.setattr(
        boundary, "time", SimpleNamespace(monotonic=lambda: clock.now, sleep=advance)
    )
    state = SimpleNamespace(clock=clock, advance=advance, attempts=[], connections=[])

    class Connection:
        def __init__(self, **kwargs):
            self.ping_timeout = kwargs["ping_timeout"]
            self.close_timeout = 10
            self.close_calls = 0
            self.recv_timeouts = []

        def recv(self, *, timeout):
            self.recv_timeouts.append(timeout)
            return state.receive(timeout)

        def close(self):
            self.close_calls += 1

    def connect(uri, **kwargs):
        state.attempts.append((uri, kwargs))
        state.on_connect(kwargs["open_timeout"])
        connection = Connection(**kwargs)
        state.connections.append(connection)
        return connection

    class NativeClient:
        def __init__(self, host, port):
            self._uri = f"ws://{host}:{port}"
            self._ws, self._server_metadata = self._wait_for_server()

        def get_server_metadata(self):
            return self._server_metadata

    modules = {
        name: ModuleType(name)
        for name in (
            "openpi_client",
            "openpi_client.msgpack_numpy",
            "openpi_client.websocket_client_policy",
            "websockets",
            "websockets.sync",
            "websockets.sync.client",
        )
    }
    modules["openpi_client.msgpack_numpy"].unpackb = json.loads
    modules["openpi_client.websocket_client_policy"].WebsocketClientPolicy = NativeClient
    modules["websockets.sync.client"].connect = connect
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    state.on_connect = lambda timeout: None
    state.receive = lambda timeout: '{"inferences": 0}'
    return state


def connect(timeout=1.0):
    return boundary.connect_robodojo_policy(host="127.0.0.1", port=8000, startup_timeout_s=timeout)


def test_disables_heartbeat_without_changing_native_metadata(transport):
    client = connect()
    assert client.get_server_metadata() == {"inferences": 0}
    assert client._ws.ping_timeout is None
    assert client._ws.close_calls == 0
    assert client._ws.recv_timeouts == [1.0]


def test_refused_connections_stop_at_one_startup_deadline(transport):
    def refused(timeout):
        raise ConnectionRefusedError

    transport.on_connect = refused
    with pytest.raises(TimeoutError, match="RoboDojo policy startup exceeded"):
        connect(0.25)
    assert transport.clock.now == pytest.approx(0.25)
    assert len(transport.attempts) == 3
    assert not transport.connections


def test_retries_and_handshake_share_the_remaining_budget(transport):
    def first_refused(timeout):
        if len(transport.attempts) == 1:
            raise ConnectionRefusedError
        transport.advance(0.2)

    transport.on_connect = first_refused
    client = connect()
    assert transport.attempts[1][1]["open_timeout"] == pytest.approx(0.9)
    assert client._ws.recv_timeouts == [pytest.approx(0.7)]


def test_missing_metadata_times_out_and_closes_without_close_handshake_wait(transport):
    def stalled(timeout):
        transport.advance(timeout)
        raise TimeoutError("metadata did not arrive")

    transport.receive = stalled
    with pytest.raises(TimeoutError, match="RoboDojo policy startup exceeded"):
        connect(0.25)
    connection = transport.connections[0]
    assert connection.close_calls == 1
    assert connection.close_timeout == 0
    assert transport.clock.now == pytest.approx(0.25)


def test_websocket_handshake_timeout_is_not_retried(transport):
    def stalled(timeout):
        transport.advance(timeout)
        raise TimeoutError("HTTP upgrade stalled")

    transport.on_connect = stalled
    with pytest.raises(TimeoutError, match="RoboDojo policy startup exceeded"):
        connect(0.25)
    assert len(transport.attempts) == 1
    assert not transport.connections


@pytest.mark.parametrize("failure", ["malformed", "late", "interrupted"])
def test_failed_metadata_never_leaves_a_socket_open(transport, failure):
    def receive(timeout):
        if failure == "malformed":
            return "not msgpack metadata"
        if failure == "interrupted":
            raise KeyboardInterrupt
        transport.advance(timeout + 0.1)
        return "{}"

    transport.receive = receive
    expected = {"malformed": ValueError, "late": TimeoutError, "interrupted": KeyboardInterrupt}
    with pytest.raises(expected[failure]):
        connect()
    assert transport.connections[0].close_calls == 1
    assert len(transport.attempts) == 1


@pytest.mark.parametrize("timeout", [0, -1, True, "30", float("inf"), float("nan")])
def test_invalid_timeout_fails_before_optional_imports_or_connection(timeout):
    with pytest.raises(ValueError, match="startup_timeout_s"):
        connect(timeout)
