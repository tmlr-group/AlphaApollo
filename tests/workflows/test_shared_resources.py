"""Shared OpenPI is explicit, adapter-scoped, and uses the real client handshake."""

import pytest

from alphaapollo.common.generation.vla import (
    LIBERO_OPENPI_ADAPTER_IDENTITY,
    ROBOCASA_OPENPI_ADAPTER_IDENTITY,
)
from alphaapollo.common.generation.vla.adapters.robomme import ROBOMME_MME_ADAPTER_IDENTITY
from alphaapollo.workflows import resources
from alphaapollo.workflows._resources import runtime as runtime_resources
from alphaapollo.workflows._robotics import backends as robot_backends
from alphaapollo.workflows._robotics import deployment
from alphaapollo.workflows.config import ResourceConfig, parse_run_config
from tests.common.generation.vla.test_shared_openpi import service as _service
from tests.workflows.test_robotics_resources import _agent_raw_config, _raw_config

service = _service


@pytest.mark.parametrize("value", [None, 1, "true", [], {}])
def test_shared_option_requires_actual_bool(tmp_path, value):
    raw = _raw_config(tmp_path)
    raw["deployment"]["options"]["shared"] = value
    with pytest.raises(ValueError, match="shared must be a bool"):
        resources.validate_composition_config(parse_run_config(raw))


@pytest.mark.parametrize(
    "adapter", [ROBOCASA_OPENPI_ADAPTER_IDENTITY, ROBOMME_MME_ADAPTER_IDENTITY]
)
def test_shared_rejects_unsupported_adapters_before_connecting(tmp_path, adapter):
    raw = _raw_config(tmp_path)["deployment"]
    raw["options"]["shared"] = True
    with pytest.raises(ValueError, match="only the pinned pi05_libero"):
        deployment._openpi_deployment_spec(ResourceConfig(**raw), adapter_identity=adapter)


def test_shared_defaults_false_for_legacy_resources(tmp_path):
    raw = _raw_config(tmp_path)["deployment"]
    spec = deployment._openpi_deployment_spec(
        ResourceConfig(**raw), adapter_identity=LIBERO_OPENPI_ADAPTER_IDENTITY
    )
    assert spec.shared is False


@pytest.mark.parametrize("driver", ["direct", "agent"])
def test_probe_checks_actual_capabilities_without_constructing_simulator_or_agent(
    tmp_path, monkeypatch, service, driver
):
    raw = (
        _raw_config(tmp_path)
        if driver == "direct"
        else _agent_raw_config(tmp_path, ["vla_act", "finish"])
    )
    raw["deployment"]["options"].update(host="127.0.0.1", port=service.port, shared=True)
    service.metadata["alphaapollo"]["checkpoint_identity"] = "public-checkpoint-id"

    def forbidden(*args, **kwargs):
        pytest.fail("preflight allocated simulator/Agent resources")

    monkeypatch.setattr(runtime_resources, "_build_runtime", forbidden)
    monkeypatch.setattr(robot_backends, "_libero_robot_backend", forbidden)
    identity = resources.probe(parse_run_config(raw))
    assert identity["shared"] is True
    assert identity["observed"]["serving"]["sessions"] == "connection"
    assert "session" not in identity["observed"]
    assert service.connections == 1 and not service.calls


def test_resource_composition_rechecks_shared_server_and_keeps_session_out_of_identity(
    tmp_path, service
):
    raw = _raw_config(tmp_path)
    raw["deployment"]["options"].update(host="127.0.0.1", port=service.port, shared=True)
    service.metadata["alphaapollo"]["checkpoint_identity"] = "public-checkpoint-id"
    config = parse_run_config(raw)
    with resources.compose_robotics_evaluation_resources(config) as first:
        with resources.compose_robotics_evaluation_resources(config) as second:
            assert first.deployment_identity == second.deployment_identity
            assert first.deployment_identity["shared"] is True
            assert first._backend is None and second._backend is None
    service.metadata["alphaapollo"].pop("serving")
    with pytest.raises(ValueError, match="shared OpenPI"):
        resources.compose_robotics_evaluation_resources(config)
    assert service.connections == 3 and not service.calls


def test_shared_rejects_managed_before_loading_model(tmp_path, monkeypatch):
    raw = _raw_config(tmp_path)
    raw["deployment"]["options"].update(shared=True, lifecycle="managed")

    def forbidden(*args, **kwargs):
        pytest.fail("invalid shared configuration started a model")

    monkeypatch.setattr(deployment, "_start_managed_openpi", forbidden)
    with pytest.raises(ValueError, match="external, persistent"):
        resources.compose_robotics_evaluation_resources(parse_run_config(raw))
