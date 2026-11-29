"""CPU tests for the Common ``OpenPIClientPolicy`` (#294 policy-layer slice).

No ``openpi_client`` install is required: the transport is stubbed.
The constructor's reachability pre-check runs against real local
sockets so the code path under test is the production one. The fake server's
metadata matches the versioned envelope emitted by the #321 launcher.
"""

from __future__ import annotations

import socket
import threading
import time
from collections.abc import Iterator, Mapping
from typing import Any

import numpy as np
import pytest

from alphaapollo.domains.robotics.policy import OpenPIClientPolicy
from alphaapollo.domains.robotics.policy import openpi as boundary

OPENPI_SOURCE_REVISION = "15a9616a00943ada6c20a0f158e3adb39df2ccac"
EXPECTED_IDENTITY = {
    "openpi_source_revision": OPENPI_SOURCE_REVISION,
    "policy_config": "pi05_libero",
    "checkpoint_identity": "openpi-assets/pi05_libero",
}


def _server_metadata(**overrides: Any) -> dict[str, Any]:
    provenance = {
        "schema_version": 1,
        **EXPECTED_IDENTITY,
        "checkpoint_identity_verified": False,
        "inference_framework": "jax",
        "jax_version": "0.5.3",
        "jax_backend": "gpu",
        "jax_devices": [{"id": 0, "platform": "gpu", "kind": "NVIDIA H100"}],
        "gpu_required": True,
    }
    provenance.update(overrides)
    return {"alphaapollo": provenance}


class _FakeConnection:
    def __init__(self) -> None:
        self.closed = False
        self.close_calls = 0

    def close(self) -> None:
        self.close_calls += 1
        self.closed = True


class _ExplodingMetadata(Mapping[str, Any]):
    def __getitem__(self, key: str) -> Any:
        raise RuntimeError("metadata conversion failed")

    def __iter__(self) -> Iterator[str]:
        raise RuntimeError("metadata conversion failed")

    def __len__(self) -> int:
        return 1


class _FakeWebsocketClientPolicy:
    """Records calls; can stall in construct/infer and fake server metadata."""

    constructed: list[dict[str, Any]] = []
    instances: list[_FakeWebsocketClientPolicy] = []
    infer_inputs: list[dict[str, Any]] = []
    infer_calls: list[None] = []
    server_metadata: Any = _server_metadata()
    metadata_error: BaseException | None = None
    construct_stall_s: float | None = None
    stall_s: float | None = None

    def __init__(
        self, *, host: str, port: int, api_key: str | None = None, startup_timeout_s: float
    ) -> None:
        if type(self).construct_stall_s is not None:
            time.sleep(type(self).construct_stall_s)
        self.endpoint = f"ws://{host}:{port}"
        self._ws = _FakeConnection()
        type(self).constructed.append({"host": host, "port": port, "api_key": api_key})
        type(self).instances.append(self)

    def get_server_metadata(self) -> Any:
        if type(self).metadata_error is not None:
            raise type(self).metadata_error
        return type(self).server_metadata

    def close(self) -> None:
        self._ws.close()

    def infer(self, obs: dict) -> dict:
        type(self).infer_inputs.append(obs)
        type(self).infer_calls.append(None)
        if type(self).stall_s is not None:
            time.sleep(type(self).stall_s)
        return {"actions": [[0.0] * 7 for _ in range(10)]}


@pytest.fixture()
def fake_client(monkeypatch: pytest.MonkeyPatch) -> type[_FakeWebsocketClientPolicy]:
    monkeypatch.setattr(boundary, "OpenPIConnection", _FakeWebsocketClientPolicy)
    _FakeWebsocketClientPolicy.constructed.clear()
    _FakeWebsocketClientPolicy.instances.clear()
    _FakeWebsocketClientPolicy.infer_inputs.clear()
    _FakeWebsocketClientPolicy.infer_calls.clear()
    _FakeWebsocketClientPolicy.server_metadata = _server_metadata()
    _FakeWebsocketClientPolicy.metadata_error = None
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
    kwargs: dict[str, Any] = {
        "host": "127.0.0.1",
        "port": port,
        "expected": dict(EXPECTED_IDENTITY),
        "startup_timeout_s": 2.0,
        "infer_timeout_s": 5.0,
    }
    kwargs.update(overrides)
    return OpenPIClientPolicy(**kwargs)


def test_infer_forwards_the_request_exactly_once_without_rewriting(
    fake_client, reachable_port
) -> None:
    # Case 1's contract: every key, value, shape, and dtype reaches the client
    # unchanged; this class never branches on benchmark-specific content.
    request = {
        "observation/image": np.zeros((224, 224, 3), dtype=np.uint8),
        "observation/wrist_image": np.zeros((224, 224, 3), dtype=np.uint8),
        "observation/state": np.zeros(8, dtype=np.float32),
        "prompt": "put the bowl on the plate",
    }
    out = _policy(reachable_port).infer(request)
    assert len(out["actions"]) == 10
    assert len(fake_client.infer_calls) == 1
    forwarded = fake_client.infer_inputs[0]
    assert forwarded.keys() == request.keys()
    for key, value in request.items():
        np.testing.assert_array_equal(forwarded[key], value)


def test_provenance_preserves_the_full_321_metadata_and_experiment_fields(
    fake_client, reachable_port
) -> None:
    fake_client.server_metadata = _server_metadata(future_server_field="additive")
    fake_client.server_metadata["upstream_policy_field"] = "preserved"
    expected = {
        **EXPECTED_IDENTITY,
        # The server cannot prove local dataset/normalization fingerprints;
        # they remain useful experiment provenance and must not block #304.
        "model_type": "pi05",
        "checkpoint_sha256": "b" * 64,
        "normalization_identity": "openpi-assets/pi05_libero/norm_stats",
        "normalization_sha256": "a" * 64,
    }
    provenance = _policy(reachable_port, expected=expected).provenance
    assert provenance["expected"] == expected
    assert provenance["server_reported"] == fake_client.server_metadata
    assert provenance["endpoint"] == f"ws://127.0.0.1:{reachable_port}"


@pytest.mark.parametrize(
    ("key", "reported"),
    [
        ("openpi_source_revision", "0" * 40),
        ("policy_config", "pi05_base"),
        ("checkpoint_identity", "openpi-assets/another-checkpoint"),
    ],
)
def test_construction_refuses_each_conflicting_server_identity(
    fake_client, reachable_port, key, reported
) -> None:
    fake_client.server_metadata = _server_metadata(**{key: reported})
    with pytest.raises(ValueError, match=key) as excinfo:
        _policy(reachable_port)
    assert repr(EXPECTED_IDENTITY[key]) in str(excinfo.value)
    assert fake_client.instances[-1]._ws.close_calls == 1
    assert fake_client.infer_calls == []


@pytest.mark.parametrize("key", sorted(EXPECTED_IDENTITY))
def test_construction_refuses_a_missing_server_identity(fake_client, reachable_port, key) -> None:
    fake_client.server_metadata = _server_metadata()
    del fake_client.server_metadata["alphaapollo"][key]
    with pytest.raises(ValueError, match=key):
        _policy(reachable_port)
    assert fake_client.instances[-1]._ws.close_calls == 1
    assert fake_client.infer_calls == []


@pytest.mark.parametrize(
    ("field", "reported"),
    [
        ("schema_version", True),
        ("schema_version", 2),
        ("checkpoint_identity_verified", True),
        ("inference_framework", "pytorch"),
        ("gpu_required", 1),
        ("jax_backend", "cpu"),
        ("jax_version", "  "),
        ("jax_devices", []),
        ("jax_devices", [{"id": 0, "platform": "cpu", "kind": "CPU"}]),
        ("jax_devices", [{"id": 0, "platform": "gpu"}]),
    ],
)
def test_construction_refuses_invalid_321_runtime_provenance(
    fake_client, reachable_port, field, reported
) -> None:
    fake_client.server_metadata = _server_metadata(**{field: reported})
    with pytest.raises(ValueError, match=field):
        _policy(reachable_port)
    assert fake_client.instances[-1]._ws.close_calls == 1
    assert fake_client.infer_calls == []


@pytest.mark.parametrize(
    "metadata",
    [None, [], {}, {"alphaapollo": None}, _ExplodingMetadata()],
    ids=["none", "list", "missing-envelope", "non-mapping-envelope", "conversion-error"],
)
def test_metadata_shape_or_conversion_failure_closes_the_socket(
    fake_client, reachable_port, metadata
) -> None:
    fake_client.server_metadata = metadata
    with pytest.raises((ValueError, RuntimeError)):
        _policy(reachable_port)
    assert fake_client.instances[-1]._ws.close_calls == 1
    assert fake_client.infer_calls == []


def test_metadata_acquisition_failure_closes_the_socket(fake_client, reachable_port) -> None:
    fake_client.metadata_error = RuntimeError("metadata read failed")
    with pytest.raises(RuntimeError, match="metadata read failed"):
        _policy(reachable_port)
    assert fake_client.instances[-1]._ws.close_calls == 1
    assert fake_client.infer_calls == []


def test_accepted_source_revisions_widen_the_identity_gate(fake_client, reachable_port) -> None:
    """A non-default fork pin is refused by the LIBERO-only default and
    accepted when the call site names it — the semantics the benchmark-keyed
    compositions rely on.
    """

    fork_revision = "5" * 40
    expected = dict(EXPECTED_IDENTITY, openpi_source_revision=fork_revision)
    with pytest.raises(ValueError, match="accepted OpenPI revisions"):
        _policy(reachable_port, expected=expected)
    assert fake_client.constructed == []

    fake_client.server_metadata = _server_metadata(openpi_source_revision=fork_revision)
    policy = _policy(reachable_port, expected=expected, accepted_source_revisions=(fork_revision,))
    assert policy.provenance["expected"]["openpi_source_revision"] == fork_revision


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
    assert connection.close_calls == 1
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


def test_startup_probe_aborts_port_polling_when_managed_process_exits(fake_client) -> None:
    blocker = socket.socket()
    blocker.bind(("127.0.0.1", 0))
    port = blocker.getsockname()[1]
    probes = 0

    def process_probe() -> None:
        nonlocal probes
        probes += 1
        if probes >= 2:
            raise RuntimeError("managed OpenPI process exited before readiness (exit code 17)")

    start = time.monotonic()
    try:
        with pytest.raises(RuntimeError, match="exit code 17"):
            _policy(port, startup_timeout_s=5.0, startup_probe=process_probe)
    finally:
        blocker.close()

    assert probes == 2
    assert time.monotonic() - start < 0.6
    assert fake_client.constructed == []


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


@pytest.mark.parametrize("field", ["startup_timeout_s", "infer_timeout_s"])
@pytest.mark.parametrize(
    "value",
    [0, -1, float("nan"), float("inf"), -float("inf"), 10**1000, True, "1", None],
    ids=[
        "zero",
        "negative",
        "nan",
        "positive-inf",
        "negative-inf",
        "overflowing-int",
        "bool",
        "str",
        "none",
    ],
)
def test_invalid_deadlines_are_refused_before_network_side_effects(
    fake_client, monkeypatch, field: str, value: Any
) -> None:
    def unexpected_connection(*args, **kwargs):
        raise AssertionError("timeout validation reached the network")

    monkeypatch.setattr(socket, "create_connection", unexpected_connection)

    with pytest.raises(ValueError, match=rf"{field} must be a finite positive number"):
        _policy(8000, **{field: value})
    assert fake_client.constructed == []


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


@pytest.mark.parametrize("infer_timeout", [1.0, 0.05])
def test_native_frames_survive_cold_inference_but_respect_deadline(monkeypatch, infer_timeout):
    """Block a real server event loop beyond its client's normal heartbeat limit."""
    pytest.importorskip("openpi_client.msgpack_numpy")
    pytest.importorskip("websockets", minversion="15")
    from openpi_client import msgpack_numpy
    from websockets.exceptions import ConnectionClosed
    from websockets.sync import client

    from tests.integration.workflows.test_robodojo_policy_connection import server

    original_connect = client.connect
    calls = []

    def short_heartbeat(uri, *, ping_interval=0.01, **kwargs):
        calls.append(ping_interval)
        return original_connect(uri, ping_interval=ping_interval, ping_timeout=0.01, **kwargs)

    monkeypatch.setattr(client, "connect", short_heartbeat)
    request = {"state": np.arange(7, dtype=np.float32), "prompt": "select book"}
    actions = np.zeros((50, 7), dtype=np.float32)
    received = []

    async def handler(connection):
        codec = msgpack_numpy.Packer()
        await connection.send(codec.pack(_server_metadata()))
        received.append(msgpack_numpy.unpackb(await connection.recv()))
        time.sleep(0.2)
        try:
            await connection.send(codec.pack({"actions": actions}))
        except ConnectionClosed:
            pass

    with server(handler, ping_interval=None) as port:
        policy = _policy(port, startup_timeout_s=2, infer_timeout_s=infer_timeout)
        try:
            if infer_timeout < 0.2:
                with pytest.raises(TimeoutError, match="OpenPI inference"):
                    policy.infer(request)
                with pytest.raises(RuntimeError, match="closed"):
                    policy.infer(request)
            else:
                response = policy.infer(request)
                np.testing.assert_array_equal(response["actions"], actions)
                assert response["actions"].dtype == actions.dtype
        finally:
            policy.close()
    assert calls == [None]
    assert len(received) == 1
    np.testing.assert_array_equal(received[0]["state"], request["state"])
    assert received[0]["prompt"] == request["prompt"]


def test_startup_probe_aborts_a_stalled_handshake_and_closes_late_client(
    fake_client, reachable_port
) -> None:
    fake_client.construct_stall_s = 0.4
    probes = 0

    def process_probe() -> None:
        nonlocal probes
        probes += 1
        if probes >= 2:
            raise RuntimeError("managed OpenPI process exited before readiness (exit code 23)")

    start = time.monotonic()
    with pytest.raises(RuntimeError, match="exit code 23"):
        _policy(reachable_port, startup_timeout_s=5.0, startup_probe=process_probe)
    assert time.monotonic() - start < 0.6

    deadline = time.monotonic() + 1.5
    while time.monotonic() < deadline:
        if fake_client.instances and fake_client.instances[-1]._ws.closed:
            break
        time.sleep(0.05)
    assert fake_client.instances
    assert fake_client.instances[-1]._ws.closed
