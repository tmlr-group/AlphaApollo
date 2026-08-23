"""CPU tests for ``OpenPIClientPolicy`` (#294 policy-layer slice).

No ``openpi_client`` install is required: the websocket client module is
stubbed via ``sys.modules`` (the pattern established by the robocasa snapshot
tests). The constructor's reachability pre-check runs against real local
sockets so the code path under test is the production one. The fake server's
metadata defaults to the official ``pi05_libero`` behavior at the pinned
revision: an empty mapping.
"""

from __future__ import annotations

import socket
import sys
import threading
import time
import types
from typing import Any

import numpy as np
import pytest


class _FakeConnection:
    def __init__(self) -> None:
        self.closed = False

    def close(self) -> None:
        self.closed = True


class _FakeWebsocketClientPolicy:
    """Records calls; can stall in construct/infer and fake server metadata."""

    constructed: list[dict[str, Any]] = []
    instances: list[_FakeWebsocketClientPolicy] = []
    infer_inputs: list[dict[str, Any]] = []
    infer_calls: list[None] = []
    server_metadata: dict[str, Any] = {}
    construct_stall_s: float | None = None
    stall_s: float | None = None

    def __init__(self, *, host: str, port: int, api_key: str | None = None) -> None:
        if type(self).construct_stall_s is not None:
            time.sleep(type(self).construct_stall_s)
        self._uri = f"ws://{host}:{port}"
        self._ws = _FakeConnection()
        type(self).constructed.append({"host": host, "port": port, "api_key": api_key})
        type(self).instances.append(self)

    def get_server_metadata(self) -> dict[str, Any]:
        return dict(type(self).server_metadata)

    def infer(self, obs: dict) -> dict:
        type(self).infer_inputs.append(obs)
        type(self).infer_calls.append(None)
        if type(self).stall_s is not None:
            time.sleep(type(self).stall_s)
        return {"actions": [[0.0] * 7 for _ in range(10)]}


@pytest.fixture()
def fake_client(monkeypatch: pytest.MonkeyPatch) -> type[_FakeWebsocketClientPolicy]:
    module = types.ModuleType("openpi_client.websocket_client_policy")
    module.WebsocketClientPolicy = _FakeWebsocketClientPolicy  # type: ignore[attr-defined]
    package = types.ModuleType("openpi_client")
    monkeypatch.setitem(sys.modules, "openpi_client", package)
    monkeypatch.setitem(sys.modules, "openpi_client.websocket_client_policy", module)
    _FakeWebsocketClientPolicy.constructed.clear()
    _FakeWebsocketClientPolicy.instances.clear()
    _FakeWebsocketClientPolicy.infer_inputs.clear()
    _FakeWebsocketClientPolicy.infer_calls.clear()
    _FakeWebsocketClientPolicy.server_metadata = {}
    _FakeWebsocketClientPolicy.construct_stall_s = None
    _FakeWebsocketClientPolicy.stall_s = None
    return _FakeWebsocketClientPolicy


@pytest.fixture()
def reachable_port() -> int:
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    yield listener.getsockname()[1]
    listener.close()


def _policy(port: int, **overrides: Any):
    from examples.robotics.policies.openpi import OpenPIClientPolicy

    kwargs: dict[str, Any] = {
        "host": "127.0.0.1",
        "port": port,
        "startup_timeout_s": 2.0,
        "infer_timeout_s": 5.0,
    }
    kwargs.update(overrides)
    return OpenPIClientPolicy(**kwargs)


def test_infer_delegates_exactly_once(fake_client, reachable_port) -> None:
    policy = _policy(reachable_port)
    out = policy.infer({"observation/state": [0.0] * 8})
    assert len(out["actions"]) == 10
    assert len(fake_client.infer_calls) == 1  # a failure would surface, never re-call


def test_infer_forwards_the_request_without_rewriting(fake_client, reachable_port) -> None:
    # Case 1's contract: every key, value, shape, and dtype reaches the client
    # unchanged; this class never branches on benchmark-specific content.
    request = {
        "observation/image": np.zeros((224, 224, 3), dtype=np.uint8),
        "observation/wrist_image": np.zeros((224, 224, 3), dtype=np.uint8),
        "observation/state": np.zeros(8, dtype=np.float32),
        "prompt": "put the bowl on the plate",
    }
    _policy(reachable_port).infer(request)
    forwarded = fake_client.infer_inputs[0]
    assert forwarded.keys() == request.keys()
    for key, value in request.items():
        np.testing.assert_array_equal(forwarded[key], value)


def test_provenance_records_expected_identity_and_official_empty_metadata(
    fake_client, reachable_port
) -> None:
    # The pinned pi05_libero server defines no policy_metadata, so an empty
    # server mapping is the real-world case provenance must represent.
    expected = {"config": "pi05_libero", "checkpoint": "gs://openpi-assets/checkpoints/pi05_libero"}
    provenance = _policy(reachable_port, expected=expected).provenance
    assert provenance["expected"] == expected
    assert provenance["server_reported"] == {}
    assert provenance["endpoint"] == f"ws://127.0.0.1:{reachable_port}"


def test_construction_refuses_a_conflicting_server_identity(fake_client, reachable_port) -> None:
    fake_client.server_metadata = {"config": "pi05_base"}
    with pytest.raises(ValueError, match="pi05_base") as excinfo:
        _policy(reachable_port, expected={"config": "pi05_libero"})
    assert "pi05_libero" in str(excinfo.value)  # both sides of the conflict are named
    assert fake_client.instances[-1]._ws.closed  # the refused construction cleans up


def test_infer_deadline_closes_the_policy(fake_client, reachable_port) -> None:
    fake_client.stall_s = 5.0
    policy = _policy(reachable_port, infer_timeout_s=0.2)
    with pytest.raises(TimeoutError):
        policy.infer({})
    with pytest.raises(RuntimeError):  # unusable after the abandoned call
        policy.infer({})


def test_close_is_idempotent_and_blocks_later_inference(fake_client, reachable_port) -> None:
    policy = _policy(reachable_port)
    connection = policy._client._ws
    policy.close()
    policy.close()
    assert connection.closed
    with pytest.raises(RuntimeError):
        policy.infer({})


def test_startup_deadline_when_no_server_listens(fake_client) -> None:
    # Bound but never listening: connects to this port are refused for the
    # whole test, with no window for another process to grab the port.
    blocker = socket.socket()
    blocker.bind(("127.0.0.1", 0))
    port = blocker.getsockname()[1]
    try:
        with pytest.raises(TimeoutError):
            _policy(port, startup_timeout_s=0.5)
    finally:
        blocker.close()


def test_startup_polls_and_connects_when_server_appears_midway(fake_client) -> None:
    # The budget must not be slept away after a refusal: a server that starts
    # listening inside the startup window is connected to, not timed out.
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    port = listener.getsockname()[1]
    late_listen = threading.Timer(0.25, listener.listen, args=(1,))
    late_listen.start()
    try:
        policy = _policy(port, startup_timeout_s=2.0)
        assert policy.provenance["endpoint"] == f"ws://127.0.0.1:{port}"
    finally:
        late_listen.cancel()
        listener.close()


def test_nonpositive_deadlines_are_refused(fake_client, reachable_port) -> None:
    with pytest.raises(ValueError):
        _policy(reachable_port, startup_timeout_s=0)
    with pytest.raises(ValueError):
        _policy(reachable_port, infer_timeout_s=0)


def test_tcp_attempt_timeout_is_capped_to_the_remaining_budget(fake_client, monkeypatch) -> None:
    # A stalled connect must end at its own timeout, and that timeout must be
    # the budget still on the clock — not the fixed 5s slice the review found.
    attempt_timeouts: list[float] = []

    def stalling_create_connection(address, timeout=None):
        attempt_timeouts.append(timeout)
        time.sleep(timeout)
        raise ConnectionRefusedError

    monkeypatch.setattr(socket, "create_connection", stalling_create_connection)
    start = time.monotonic()
    with pytest.raises(TimeoutError):
        _policy(8000, startup_timeout_s=0.5)
    elapsed = time.monotonic() - start
    assert attempt_timeouts[0] == pytest.approx(0.5, abs=0.05)
    assert len(attempt_timeouts) == 1  # the exhausted budget starts no new attempt
    assert elapsed < 0.9  # the old uncapped attempt alone could burn 5s


def test_handshake_stall_times_out_within_the_startup_budget(fake_client, reachable_port) -> None:
    fake_client.construct_stall_s = 3.0
    start = time.monotonic()
    with pytest.raises(TimeoutError, match="handshake"):
        _policy(reachable_port, startup_timeout_s=0.4)
    elapsed = time.monotonic() - start
    assert elapsed < 0.9  # the removed 1.0s floor would push this to >= 1.0s


def test_abandoned_handshake_closes_the_late_client(fake_client, reachable_port) -> None:
    # The handshake deadline fires at 0.2s while the constructor finishes at
    # 0.4s; the late client must close itself instead of leaking a socket.
    fake_client.construct_stall_s = 0.4
    with pytest.raises(TimeoutError):
        _policy(reachable_port, startup_timeout_s=0.2)
    deadline = time.monotonic() + 1.5  # well past the abandoned constructor
    while time.monotonic() < deadline:
        if fake_client.instances and fake_client.instances[-1]._ws.closed:
            break
        time.sleep(0.05)
    assert fake_client.instances, "the late constructor never completed"
    assert fake_client.instances[-1]._ws.closed
