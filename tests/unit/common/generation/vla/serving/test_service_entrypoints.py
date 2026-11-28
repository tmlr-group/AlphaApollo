"""Native model entry points use the common service without a legacy queue."""

import importlib.util
import json
from types import SimpleNamespace

import pytest


@pytest.fixture
def shared_service(monkeypatch):
    pytest.importorskip("vla_eval")
    from alphaapollo.domains.robotics.policy.serving import batch_server, harness

    calls = []

    class Service:
        def __init__(self, policy, **options):
            self.policy, self.options = policy, options
            self.metadata = {**options["metadata"], "service_id": "instance"}
            calls.append(self)

        def serve_forever(self):
            self.served = True

    monkeypatch.setattr(harness, "SharedPolicyService", Service)
    monkeypatch.setattr(
        batch_server,
        "BatchPolicyServer",
        lambda *a, **kw: pytest.fail("native entry must not construct the legacy transport"),
    )
    return calls


@pytest.mark.skipif(
    importlib.util.find_spec("alphaapollo.domains.robotics.policy.serving.openpi") is None,
    reason="the OpenPI LIBERO/RoboCasa entry is not part of every distribution",
)
@pytest.mark.parametrize("batch", [1, 4])
@pytest.mark.parametrize("benchmark", ["libero", "robocasa"])
def test_openpi_native_entry_uses_shared_service(monkeypatch, shared_service, batch, benchmark):
    from alphaapollo.domains.robotics.policy.serving.openpi import openpi_policy_server as entry

    policy = SimpleNamespace(metadata={}, _rng=None, _sample_kwargs={})
    monkeypatch.setattr(entry, "_load_policy", lambda *a: policy)
    monkeypatch.setattr(entry, "_verify_openpi_source", lambda root, revision: revision)
    monkeypatch.setattr(entry, "_jax_provenance", lambda: ("0.5.3", "gpu", []))
    entry.serve(
        checkpoint="gs://openpi-assets/checkpoints/pi05_libero",
        checkpoint_identity="selected-policy",
        benchmark=benchmark,
        port=8123,
        harness_port=8124,
        max_batch=batch,
    )
    (service,) = shared_service
    assert service.served
    assert service.options["harness_port"] == 8124
    assert service.options["max_batch"] == batch
    assert service.policy.initial_rng is policy._rng
    assert service.policy.rng_mode == "connection"
    assert service.metadata["sampler_bucket_policy"] == "power_of_two"
    assert service.metadata["sampler_buckets"] == service.policy.buckets


@pytest.mark.parametrize("batch", [1, 4])
def test_robodojo_native_entry_records_common_service_identity(
    monkeypatch, shared_service, tmp_path, batch
):
    from alphaapollo.domains.robotics.policy.serving import robodojo_server as entry

    policy = SimpleNamespace(_rng=None, _sample_kwargs={})
    monkeypatch.setattr(entry, "checkpoint_identity", lambda p: {"checkpoint_sha256": "a" * 64})
    monkeypatch.setattr(
        entry.harness, "resolve", lambda *a: lambda **kw: SimpleNamespace(_policy=policy)
    )
    identity = tmp_path / "identity.json"
    entry.serve(
        checkpoint="selected-policy",
        identity_output=identity,
        server_id="owner",
        port=18830,
        harness_port=18831,
        max_batch=batch,
    )
    (service,) = shared_service
    assert service.served
    assert service.policy.initial_rng is policy._rng
    assert service.metadata["server_id"] == "owner"
    assert service.metadata["sampler_bucket_policy"] == "power_of_two"
    assert json.loads(identity.read_text())["service_id"] == "instance"
