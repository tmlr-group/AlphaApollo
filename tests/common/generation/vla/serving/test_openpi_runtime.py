"""CPU contracts for the optional LIBERO OpenPI GPU server."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

from alphaapollo.common.generation.vla.serving.openpi import (
    openpi_policy_server as server_entrypoint,
)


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

    assert captured["policy"]._policy is policy
    assert captured["host"] == "127.0.0.1"
    assert captured["port"] == 8123
    assert captured["served"] is True
    assert captured["metadata"]["upstream"] == "retained"
    provenance = captured["metadata"][server_entrypoint.PROVENANCE_KEY]
    assert provenance["openpi_source_revision"] == server_entrypoint.OPENPI_SOURCE_REVISION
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


def test_successful_inference_receipts_are_unique_and_keep_upstream_actions():
    calls = []
    resets = []
    policy = SimpleNamespace(
        metadata={},
        infer=lambda observation: calls.append(observation) or {"actions": [[1.0]]},
        reset=lambda: resets.append(True),
    )
    recorded = server_entrypoint._RecordedPolicy(policy)
    first, second = recorded.infer({"state": [0]}), recorded.infer({"state": [1]})
    assert first["actions"] == second["actions"] == [[1.0]]
    assert first["alphaapollo_inference"]["id"] != second["alphaapollo_inference"]["id"]
    assert first["alphaapollo_inference"]["boundary"] == "server_policy_infer"
    assert first["alphaapollo_inference"]["reported_wall_seconds"] >= 0
    recorded.reset()
    assert resets == [True] and len(calls) == 2
