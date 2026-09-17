"""CPU contracts for the opt-in OpenPI GPU server and smoke entry points."""

from __future__ import annotations

import sys
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from examples.robotics.services import openpi_policy_server as server_entrypoint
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


def test_server_wraps_upstream_policy_with_gpu_provenance(monkeypatch) -> None:
    policy = SimpleNamespace(metadata={"upstream": "retained"})
    captured: dict = {}

    class FakeServer:
        def __init__(self, **kwargs) -> None:
            captured.update(kwargs)

        def serve_forever(self) -> None:
            captured["served"] = True

    monkeypatch.setattr(
        server_entrypoint,
        "_jax_provenance",
        lambda: ("0.5.3", "gpu", [{"id": 0, "platform": "gpu", "kind": "H100"}]),
    )
    monkeypatch.setattr(
        server_entrypoint,
        "_verify_openpi_source",
        lambda: server_entrypoint.OPENPI_SOURCE_REVISION,
    )
    monkeypatch.setattr(server_entrypoint, "_load_policy", lambda checkpoint: policy)
    monkeypatch.setattr(server_entrypoint, "_server_class", lambda: FakeServer)

    server_entrypoint.serve(
        checkpoint="gs://openpi-assets/checkpoints/pi05_libero",
        checkpoint_identity="openpi-assets/pi05_libero",
        port=8123,
    )

    assert captured["policy"] is policy
    assert captured["host"] == "127.0.0.1"
    assert captured["port"] == 8123
    assert captured["served"] is True
    assert captured["metadata"]["upstream"] == "retained"
    provenance = captured["metadata"][server_entrypoint.PROVENANCE_KEY]
    assert provenance["openpi_source_revision"] == smoke.OPENPI_SOURCE_REVISION
    assert provenance["checkpoint_identity"] == "openpi-assets/pi05_libero"
    assert provenance["checkpoint_identity_verified"] is False
    assert provenance["inference_framework"] == "jax"
    assert "checkpoint_locator" not in provenance
    assert provenance["jax_backend"] == "gpu"
    assert provenance["gpu_required"] is True


def test_server_forwards_an_explicit_non_loopback_bind_host(monkeypatch) -> None:
    captured: dict = {}

    class FakeServer:
        def __init__(self, **kwargs) -> None:
            captured.update(kwargs)

        def serve_forever(self) -> None:
            pass

    monkeypatch.setattr(
        server_entrypoint,
        "_verify_openpi_source",
        lambda: server_entrypoint.OPENPI_SOURCE_REVISION,
    )
    monkeypatch.setattr(
        server_entrypoint,
        "_jax_provenance",
        lambda: ("0.5.3", "gpu", [{"id": 0, "platform": "gpu", "kind": "H100"}]),
    )
    monkeypatch.setattr(
        server_entrypoint, "_load_policy", lambda checkpoint: SimpleNamespace(metadata={})
    )
    monkeypatch.setattr(server_entrypoint, "_server_class", lambda: FakeServer)

    server_entrypoint.serve(
        checkpoint="gs://openpi-assets/checkpoints/pi05_libero",
        checkpoint_identity="openpi-assets/pi05_libero",
        host="0.0.0.0",
        port=8123,
    )

    assert captured["host"] == "0.0.0.0"


@pytest.mark.parametrize(
    ("revision", "changes", "message"),
    [
        ("0" * 40, "", "expected"),
        (server_entrypoint.OPENPI_SOURCE_REVISION, " M src/openpi/__init__.py\n", "local source"),
    ],
)
def test_server_refuses_an_unverified_openpi_checkout(
    monkeypatch, revision: str, changes: str, message: str
) -> None:
    monkeypatch.setattr(server_entrypoint, "_openpi_checkout_state", lambda: (revision, changes))

    with pytest.raises(RuntimeError, match=message):
        server_entrypoint._verify_openpi_checkout()


@pytest.mark.parametrize("host", ["", " bad-host", "bad host", "bad-host\n"])
def test_server_refuses_invalid_bind_hosts(host: str) -> None:
    with pytest.raises(ValueError, match="host"):
        server_entrypoint._validate_host(host)


def test_server_refuses_a_cpu_only_jax_runtime(monkeypatch) -> None:
    fake_jax = SimpleNamespace(
        __version__="0.5.3",
        devices=lambda: [SimpleNamespace(id=0, platform="cpu", device_kind="CPU")],
        default_backend=lambda: "cpu",
    )
    monkeypatch.setitem(sys.modules, "jax", fake_jax)

    with pytest.raises(RuntimeError, match="requires a JAX GPU"):
        server_entrypoint._jax_provenance()


def test_server_rejects_a_converted_pytorch_checkpoint(tmp_path, monkeypatch) -> None:
    (tmp_path / "model.safetensors").touch()
    monkeypatch.setattr(server_entrypoint, "_download_checkpoint", lambda checkpoint: tmp_path)

    with pytest.raises(RuntimeError, match="JAX checkpoints only"):
        server_entrypoint._resolve_jax_checkpoint("safe-local-checkpoint")


@pytest.mark.parametrize(
    "checkpoint",
    [
        "https://user:secret@example.com/checkpoint",
        "https://example.com/checkpoint?token=secret",
        "https://example.com/checkpoint#fragment",
    ],
)
def test_server_rejects_credential_bearing_checkpoint_uris(checkpoint: str) -> None:
    with pytest.raises(ValueError, match="must not embed credentials"):
        server_entrypoint.serve(
            checkpoint=checkpoint,
            checkpoint_identity="safe-checkpoint-id",
            port=8000,
        )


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


def test_shared_server_uses_one_policy_and_batch_adapter(monkeypatch):
    policy = SimpleNamespace(metadata={"upstream": "retained"})
    captured = {}
    adapter = object()

    def batch(value):
        assert value is policy
        captured["loads"] = captured.get("loads", 0) + 1
        return adapter

    class Server:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        def serve_forever(self):
            captured["served"] = True

    monkeypatch.setattr(
        server_entrypoint, "_verify_openpi_source", lambda: server_entrypoint.OPENPI_SOURCE_REVISION
    )
    monkeypatch.setattr(
        server_entrypoint,
        "_jax_provenance",
        lambda: ("0.5.3", "gpu", [{"id": 0, "platform": "gpu", "kind": "A100"}]),
    )
    monkeypatch.setattr(server_entrypoint, "_load_policy", lambda checkpoint: policy)
    monkeypatch.setattr(
        server_entrypoint,
        "_local",
        lambda name: {
            "openpi_batch": SimpleNamespace(Batch=batch),
            "openpi_serving": SimpleNamespace(Server=Server),
        }[name],
    )
    monkeypatch.setattr(
        server_entrypoint,
        "_server_class",
        lambda: pytest.fail("shared mode must not use the serial upstream handler"),
    )
    server_entrypoint.serve(
        checkpoint="/data/checkpoint",
        checkpoint_identity="pi05-libero",
        port=8123,
        batch_size=2,
        max_wait_ms=10,
        queue_size=8,
    )
    assert captured["loads"] == 1
    assert captured["policy"] is adapter
    assert captured["max_batch_size"] == 2
    assert captured["max_wait_ms"] == 10
    assert captured["queue_size"] == 8
    assert captured["served"] is True
    assert captured["metadata"]["alphaapollo"]["checkpoint_identity"] == "pi05-libero"


@pytest.mark.parametrize(
    "options",
    [
        {"batch_size": 0},
        {"batch_size": True},
        {"batch_size": 65},
        {"batch_size": 2, "queue_size": 1},
        {"batch_size": 2, "max_wait_ms": float("nan")},
        {"batch_size": 2, "max_wait_ms": -1},
        {"batch_size": 2, "max_wait_ms": True},
        {"max_wait_ms": 10},
    ],
)
def test_shared_server_rejects_invalid_limits_before_loading(monkeypatch, options):
    monkeypatch.setattr(
        server_entrypoint,
        "_load_policy",
        lambda checkpoint: pytest.fail("invalid options must not load the model"),
    )
    with pytest.raises(ValueError):
        server_entrypoint.serve(
            checkpoint="/data/checkpoint", checkpoint_identity="pi05-libero", port=8123, **options
        )


def test_shared_cli_parses_batch_controls():
    args = server_entrypoint._parse_args(
        [
            "--checkpoint",
            "/data/checkpoint",
            "--checkpoint-identity",
            "pi05-libero",
            "--batch-size",
            "2",
            "--max-wait-ms",
            "10",
            "--queue-size",
            "8",
        ]
    )
    assert (args.batch_size, args.max_wait_ms, args.queue_size) == (2, 10.0, 8)
