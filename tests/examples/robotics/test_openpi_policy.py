"""CPU tests for ``OpenPIClientPolicy`` (#294 policy-layer slice).

No ``openpi_client`` install is required: the websocket client module is
stubbed via ``sys.modules`` (the pattern established by the robocasa snapshot
tests). The constructor's reachability pre-check runs against a real local
listening socket so the code path under test is the production one.
"""

from __future__ import annotations

import socket
import sys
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
    """Records calls; optionally stalls in construct or infer for deadline tests."""

    constructed: list[dict[str, Any]] = []
    infer_inputs: list[dict[str, Any]] = []
    infer_calls: list[None] = []
    construct_stall_s: float | None = None
    stall_s: float | None = None

    def __init__(self, *, host: str, port: int, api_key: str | None = None) -> None:
        if type(self).construct_stall_s is not None:
            time.sleep(type(self).construct_stall_s)
        self._uri = f"ws://{host}:{port}"
        self._ws = _FakeConnection()
        type(self).constructed.append({"host": host, "port": port, "api_key": api_key})

    def get_server_metadata(self) -> dict[str, Any]:
        return {"config": "pi05_libero", "checkpoint": "gs://openpi-assets/checkpoints/pi05_libero"}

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
    _FakeWebsocketClientPolicy.infer_inputs.clear()
    _FakeWebsocketClientPolicy.infer_calls.clear()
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


def test_provenance_records_server_metadata(fake_client, reachable_port) -> None:
    provenance = _policy(reachable_port).provenance
    assert provenance["server_metadata"]["config"] == "pi05_libero"
    assert provenance["endpoint"] == f"ws://127.0.0.1:{reachable_port}"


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
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    port = listener.getsockname()[1]
    listener.close()  # nothing listens here anymore
    with pytest.raises(TimeoutError):
        _policy(port, startup_timeout_s=0.5)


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
