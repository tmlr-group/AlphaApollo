"""CPU contracts for the OpenPI smoke command."""

from __future__ import annotations

import threading
import time

import numpy as np
import pytest

from examples.robotics.services import smoke_openpi_server as smoke


def _gpu_provenance() -> dict:
    return {
        "schema_version": 1,
        "openpi_source_revision": smoke.OPENPI_SOURCE_REVISION,
        "policy_config": "pi05_libero",
        "checkpoint_identity": "openpi-assets/pi05_libero",
        "checkpoint_identity_verified": False,
        "inference_framework": "jax",
        "jax_version": "0.5.3",
        "jax_backend": "gpu",
        "jax_devices": [{"id": 0, "platform": "gpu", "kind": "NVIDIA H100"}],
        "gpu_required": True,
    }


def _valid_result() -> dict:
    return {
        "actions": np.zeros((10, 7), dtype=np.float32),
        "policy_timing": {"infer_ms": 12.5},
        "server_timing": {"infer_ms": 13.0},
    }


def test_health_probe_requires_the_real_upstream_response(monkeypatch) -> None:
    calls: list[tuple[str, str]] = []

    class FakeResponse:
        status = 200

        def read(self) -> bytes:
            return b"OK\n"

    class FakeConnection:
        def __init__(self, host: str, port: int, timeout: float) -> None:
            calls.append((host, f"{port}:{timeout}"))

        def request(self, method: str, path: str) -> None:
            calls.append((method, path))

        def getresponse(self) -> FakeResponse:
            return FakeResponse()

        def close(self) -> None:
            calls.append(("close", ""))

    monkeypatch.setattr(smoke.http.client, "HTTPConnection", FakeConnection)

    smoke.wait_for_health("127.0.0.1", 8000, 1.0)

    assert ("GET", "/healthz") in calls
    assert calls[-1] == ("close", "")


def test_health_probe_retries_a_transient_http_protocol_error(monkeypatch) -> None:
    attempts = 0

    class FakeResponse:
        status = 200

        def read(self) -> bytes:
            return b"OK\n"

    class FakeConnection:
        def __init__(self, host: str, port: int, timeout: float) -> None:
            del host, port, timeout

        def request(self, method: str, path: str) -> None:
            del method, path

        def getresponse(self) -> FakeResponse:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise smoke.http.client.RemoteDisconnected("server restarted")
            return FakeResponse()

        def close(self) -> None:
            pass

    monkeypatch.setattr(smoke.http.client, "HTTPConnection", FakeConnection)
    monkeypatch.setattr(smoke.time, "sleep", lambda delay: None)

    smoke.wait_for_health("127.0.0.1", 8000, 1.0)

    assert attempts == 2


def test_smoke_validates_provenance_and_runs_exactly_one_inference(monkeypatch) -> None:
    inference_inputs: list[dict] = []
    health_calls: list[tuple[str, int, float]] = []

    class FakeSocket:
        closed = False

        def close(self) -> None:
            self.closed = True

    class FakeClient:
        def __init__(self) -> None:
            self._ws = FakeSocket()

        def get_server_metadata(self) -> dict:
            return {smoke.PROVENANCE_KEY: _gpu_provenance()}

        def infer(self, inputs: dict) -> dict:
            inference_inputs.append(inputs)
            return _valid_result()

    client = FakeClient()
    monkeypatch.setattr(
        smoke,
        "wait_for_health",
        lambda host, port, timeout: health_calls.append((host, port, timeout)),
    )
    monkeypatch.setattr(smoke, "_connect", lambda host, port: client)

    summary = smoke.run_smoke(
        host="127.0.0.1",
        port=8000,
        expected_source_revision=smoke.OPENPI_SOURCE_REVISION,
        expected_checkpoint_identity="openpi-assets/pi05_libero",
        ready_timeout_s=30.0,
        connect_timeout_s=5.0,
        infer_timeout_s=10.0,
    )

    assert health_calls == [("127.0.0.1", 8000, 30.0)]
    assert len(inference_inputs) == 1
    observation = inference_inputs[0]
    assert observation["observation/image"].shape == (224, 224, 3)
    assert observation["observation/image"].dtype == np.uint8
    assert observation["observation/wrist_image"].shape == (224, 224, 3)
    assert observation["observation/state"].shape == (8,)
    assert observation["observation/state"].dtype == np.float32
    assert observation["prompt"]
    assert client._ws.closed
    assert summary["actions_shape"] == [10, 7]
    assert summary["provenance"]["jax_backend"] == "gpu"


def test_late_handshake_is_closed_after_timeout() -> None:
    release = threading.Event()
    closed = threading.Event()

    def connect():
        release.wait(timeout=1.0)
        return object()

    with pytest.raises(TimeoutError, match="handshake"):
        smoke._call_with_timeout(
            connect,
            0.05,
            "handshake",
            late_cleanup=lambda client: closed.set(),
        )
    release.set()
    deadline = time.monotonic() + 1.0
    while not closed.is_set() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert closed.is_set()


def test_smoke_rejects_mismatched_server_identity() -> None:
    provenance = _gpu_provenance()
    provenance["openpi_source_revision"] = "0" * 40

    with pytest.raises(ValueError, match="provenance mismatch"):
        smoke.validate_provenance(
            {smoke.PROVENANCE_KEY: provenance},
            expected_source_revision=smoke.OPENPI_SOURCE_REVISION,
            expected_checkpoint_identity="openpi-assets/pi05_libero",
        )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("schema_version", True),
        ("checkpoint_identity_verified", 0),
        ("gpu_required", 1),
    ],
)
def test_smoke_rejects_equal_but_different_provenance_types(field: str, value: object) -> None:
    provenance = _gpu_provenance()
    provenance[field] = value

    with pytest.raises(ValueError, match=field):
        smoke.validate_provenance(
            {smoke.PROVENANCE_KEY: provenance},
            expected_source_revision=smoke.OPENPI_SOURCE_REVISION,
            expected_checkpoint_identity="openpi-assets/pi05_libero",
        )


@pytest.mark.parametrize(
    "actions, message",
    [
        (np.zeros((9, 7), dtype=np.float32), "shape"),
        (np.full((10, 7), np.nan, dtype=np.float32), "NaN"),
        (np.zeros((10, 7), dtype=np.int64), "dtype"),
    ],
)
def test_smoke_rejects_invalid_actions(actions: np.ndarray, message: str) -> None:
    result = _valid_result()
    result["actions"] = actions

    with pytest.raises(ValueError, match=message):
        smoke.validate_result(result)
