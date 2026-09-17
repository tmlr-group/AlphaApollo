"""Remote harness semantics are checked before acquiring model resources."""

from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest

from alphaapollo.common.execution.robotics import backends
from alphaapollo.common.generation.vla import LIBERO_OPENPI_ADAPTER_IDENTITY
from alphaapollo.workflows import resources
from alphaapollo.workflows._resources import runtime as runtime_resources
from alphaapollo.workflows._robotics import backends as robot_backends
from alphaapollo.workflows._robotics import deployment
from alphaapollo.workflows.config import ConfigError, parse_run_config
from tests.workflows.test_robotics_resources import (
    _PERCEPTION_RESOURCE,
    _agent_raw_config,
    _install_healthy_policy,
    _raw_config,
)
from tests.workflows.test_robotics_workflow_config import _workflow_raw_config


@pytest.fixture
def remote(monkeypatch):
    state = SimpleNamespace(
        capabilities={
            "version": 2,
            "backend": "harness",
            "benchmark": "libero",
            "geometry": False,
            "artifacts": True,
            "exclusive": True,
            "settling": "controller",
            "history": "delta",
            "step_unit": "native_simulator_step",
            "source_revision": None,
            "seed_scope": "episode",
            "gripper_rule": "sign",
        },
        backends=[],
        transports=[],
    )

    class Transport:
        def __init__(self, endpoint, *, default_timeout_s):
            self.close_calls = 0
            state.transports.append(self)

        def close(self):
            self.close_calls += 1

    class Backend:
        def __init__(self, transport, **kwargs):
            self.transport = transport
            self.close_calls = 0
            self.probe_calls = 0
            state.backends.append(self)

        def probe(self):
            self.probe_calls += 1
            return copy.deepcopy(state.capabilities)

        def close(self):
            self.close_calls += 1
            self.transport.close()

    monkeypatch.setattr(backends, "HttpRobotRpcTransport", Transport)
    monkeypatch.setattr(backends, "RemoteBackend", Backend)
    return state


def configuration(tmp_path, *, driver="direct", adapter=None):
    raw = (
        _raw_config(tmp_path)
        if driver == "direct"
        else _agent_raw_config(tmp_path, ["view_env_state", "vla_act", "finish"])
    )
    if driver == "agent":
        raw["runtimes"]["robot_agent"]["options"]["backend"] = {"type": "fake", "options": {}}
    options = {"endpoint": "http://127.0.0.1:9999", "version": 2}
    if adapter is not None:
        options["adapter"] = adapter
    raw["environment"]["options"]["backend"] = {"type": "remote", "options": options}
    raw["evaluation_profile"].update(
        profile_id="harness_pi05_libero_v1",
        simulator_seed_scope="episode",
        task_order_index=0,
    )
    return raw


def forbid(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("incompatible remote harness configuration acquired a model resource")

    for owner, name in (
        (deployment, "connect"),
        (deployment, "_start_managed_openpi"),
        (runtime_resources, "_build_runtime"),
    ):
        monkeypatch.setattr(owner, name, unexpected)


@pytest.mark.parametrize("adapter", [None, "harness"])
@pytest.mark.parametrize("scope", ["episode", "task_environment"])
def test_conditions(tmp_path, monkeypatch, remote, adapter, scope):
    raw = configuration(tmp_path, adapter=adapter)
    raw["evaluation_profile"].update(simulator_seed_scope=scope, task_order_index=1)
    remote.capabilities.update(seed_scope=scope, gripper_rule="sign")
    policies = _install_healthy_policy(monkeypatch)
    with resources.compose_robotics_evaluation_resources(parse_run_config(raw)) as value:
        assert value.backend_identity["capabilities"]["seed_scope"] == scope
    assert policies[0].close_calls == 1
    assert remote.backends[0].close_calls == 1


@pytest.mark.parametrize("adapter", [None, "harness"])
def test_scope(tmp_path, monkeypatch, remote, adapter):
    raw = configuration(tmp_path, adapter=adapter)
    raw["execution"]["scope"] = "formal"
    forbid(monkeypatch)
    with pytest.raises(ConfigError, match="diagnostic scope"):
        resources.compose_robotics_evaluation_resources(parse_run_config(raw))
    assert remote.backends == []


@pytest.mark.parametrize("tool", ["segment", "detect_objects"])
def test_geometry(tmp_path, monkeypatch, remote, tool):
    raw = configuration(tmp_path, driver="agent")
    raw["runtimes"]["robot_agent"]["options"]["tools"] = ["vla_act", tool, "finish"]
    raw["driver"]["options"]["perception"] = copy.deepcopy(_PERCEPTION_RESOURCE)
    remote.capabilities["geometry"] = False
    forbid(monkeypatch)
    with pytest.raises(ConfigError, match="geometry"):
        resources.compose_robotics_evaluation_resources(parse_run_config(raw))
    assert len(remote.backends) == 1
    assert remote.backends[0].close_calls == 1


@pytest.mark.parametrize("driver", ["direct", "agent"])
@pytest.mark.parametrize("adapter", [None, "harness"])
def test_composition(tmp_path, monkeypatch, remote, driver, adapter):
    raw = configuration(tmp_path, driver=driver, adapter=adapter)
    policies = _install_healthy_policy(monkeypatch)
    with resources.compose_robotics_evaluation_resources(parse_run_config(raw)) as value:
        assert value.adapter_identity == LIBERO_OPENPI_ADAPTER_IDENTITY.to_dict()
        assert value.method["driver"] == driver
        assert value.backend_identity["type"] == "remote"
        assert value.backend_identity["capabilities"] == remote.capabilities
        assert len(remote.backends) == 1 and remote.backends[0].close_calls == 1
        if driver == "agent":
            assert set(value.method["tools"]) == {"view_env_state", "vla_act", "finish"}
        active = value.activate_backend()
        assert active is value.activate_backend()
        assert active.close_calls == 0
    assert len(policies) == 1 and policies[0].close_calls == 1
    assert len(remote.backends) == 2
    assert all(backend.close_calls == 1 for backend in remote.backends)


@pytest.mark.parametrize("adapter", [None, "native"])
def test_native(tmp_path, monkeypatch, remote, adapter):
    raw = configuration(tmp_path, adapter=adapter)
    remote.capabilities["backend"] = "libero"
    forbid(monkeypatch)
    with pytest.raises(ConfigError, match="native|harness"):
        resources.compose_robotics_evaluation_resources(parse_run_config(raw))
    assert len(remote.backends) == (1 if adapter is None else 0)
    assert all(item.close_calls == 1 for item in remote.backends)
    assert all(item.close_calls == 1 for item in remote.transports)


@pytest.mark.parametrize(
    ("adapter", "observed", "benchmark"),
    [
        ("harness", "libero", "libero"),
        ("harness", "harness", "robocasa"),
        ("harness", None, "libero"),
    ],
)
def test_selection(tmp_path, monkeypatch, remote, adapter, observed, benchmark):
    raw = configuration(tmp_path, adapter=adapter)
    remote.capabilities.update(backend=observed, benchmark=benchmark)
    forbid(monkeypatch)
    with pytest.raises(ConfigError, match="remote adapter|worker benchmark"):
        resources.compose_robotics_evaluation_resources(parse_run_config(raw))
    assert len(remote.backends) == 1
    assert remote.backends[0].close_calls == 1
    assert remote.transports[0].close_calls == 1


def test_factory(remote):
    value = {
        "type": "remote",
        "options": {"endpoint": "http://127.0.0.1:9999", "version": 2, "adapter": "harness"},
    }
    remote.capabilities["backend"] = "libero"
    # Generic non-evaluation composition must enforce the explicit selection too.
    with pytest.raises(ConfigError, match="remote adapter|worker benchmark"):
        robot_backends._remote_robot_backend(value, artifact_store=object())
    assert remote.backends[0].close_calls == 1


@pytest.mark.parametrize("version", [1, None])
def test_protocol(tmp_path, monkeypatch, remote, version):
    raw = configuration(tmp_path, adapter="harness")
    options = raw["environment"]["options"]["backend"]["options"]
    if version is None:
        options.pop("version")
    else:
        options["version"] = version
    forbid(monkeypatch)
    with pytest.raises(ConfigError, match="protocol version=2"):
        resources.compose_robotics_evaluation_resources(parse_run_config(raw))
    assert remote.backends == []


@pytest.mark.parametrize("tool", ["segment", "detect_objects"])
def test_geometry_available(tmp_path, monkeypatch, remote, tool):
    raw = configuration(tmp_path, driver="agent", adapter="harness")
    raw["runtimes"]["robot_agent"]["options"]["tools"] = ["vla_act", tool, "finish"]
    if tool in {"segment", "detect_objects"}:
        raw["driver"]["options"]["perception"] = {
            "type": "fake",
            "options": {"provider": "fixture", "model": "fixture", "items": []},
        }
    remote.capabilities["geometry"] = True
    policies = _install_healthy_policy(monkeypatch)
    with resources.compose_robotics_evaluation_resources(parse_run_config(raw)) as value:
        assert value.backend_identity["capabilities"]["geometry"] is True
        assert tool in value.method["tools"]
    assert policies[0].close_calls == 1
    assert remote.backends[0].close_calls == 1


@pytest.mark.parametrize("adapter", [None, "harness"])
def test_seed_scope_mismatch_rejected_before_model(tmp_path, monkeypatch, remote, adapter):
    raw = configuration(tmp_path, adapter=adapter)
    remote.capabilities["seed_scope"] = "task_environment"
    forbid(monkeypatch)
    with pytest.raises(ConfigError, match="seed"):
        resources.compose_robotics_evaluation_resources(parse_run_config(raw))
    assert len(remote.backends) == 1
    assert remote.backends[0].close_calls == 1


@pytest.mark.parametrize(
    "changes,message",
    [
        ({"benchmark": None}, "benchmark"),
        ({"seed_scope": None}, "seed"),
        ({"gripper_rule": None}, "gripper"),
        ({"gripper_rule": "invalid"}, "gripper"),
    ],
)
def test_missing_worker_protocol_rejected_before_model(
    tmp_path, monkeypatch, remote, changes, message
):
    raw = configuration(tmp_path)
    remote.capabilities.update(changes)
    forbid(monkeypatch)
    with pytest.raises(ConfigError, match=message):
        resources.compose_robotics_evaluation_resources(parse_run_config(raw))
    assert len(remote.backends) == 1
    assert remote.backends[0].close_calls == 1


@pytest.mark.parametrize("adapter", [None, "harness"])
@pytest.mark.parametrize(
    "changes",
    [
        {"seed_scope": "task_environment"},
        {"gripper_rule": "continuous"},
        {"geometry": True},
    ],
)
def test_activation_rejects_changed_worker_and_closes_connection(
    tmp_path, monkeypatch, remote, adapter, changes
):
    raw = configuration(tmp_path, adapter=adapter)
    policies = _install_healthy_policy(monkeypatch)
    with resources.compose_robotics_evaluation_resources(parse_run_config(raw)) as value:
        original = copy.deepcopy(value.backend_identity["capabilities"])
        remote.capabilities.update(changes)
        with pytest.raises(ConfigError, match="remote worker capabilities changed after preflight"):
            value.activate_backend()
        assert value.backend_identity["capabilities"] == original
        assert len(remote.backends) == 2
        assert all(item.close_calls == 1 for item in remote.backends)
        assert all(item.close_calls == 1 for item in remote.transports)
    assert all(item.close_calls == 1 for item in remote.backends)
    assert policies[0].close_calls == 1


@pytest.mark.parametrize("adapter", [None, "harness"])
def test_activation_rechecks_unchanged_worker_once(tmp_path, monkeypatch, remote, adapter):
    raw = configuration(tmp_path, adapter=adapter)
    policies = _install_healthy_policy(monkeypatch)
    with resources.compose_robotics_evaluation_resources(parse_run_config(raw)) as value:
        backend = value.activate_backend()
        count = backend.probe_calls
        assert count >= 1
        assert backend.close_calls == 0
        assert value.activate_backend() is backend
        assert backend.probe_calls == count
        assert len(remote.backends) == 2
        assert value.backend_identity["capabilities"] == remote.capabilities
    assert all(item.close_calls == 1 for item in remote.backends)
    assert policies[0].close_calls == 1


@pytest.mark.parametrize("available", [False, True])
@pytest.mark.parametrize("kind", ["harness", "remote"])
def test_workflow_role_geometry_is_checked_before_model(
    tmp_path, monkeypatch, remote, kind, available
):
    raw = _workflow_raw_config(tmp_path)
    raw["evaluation_profile"]["simulator_seed_scope"] = "episode"
    raw["workflow"]["roles"][1]["tools"].append("segment")
    raw["driver"]["options"]["perception"] = {
        "type": "fake",
        "options": {"provider": "fixture", "model": "fixture", "items": []},
    }
    raw["environment"]["options"]["backend"] = (
        {"type": "harness", "options": {"enable_depth": available}}
        if kind == "harness"
        else {
            "type": "remote",
            "options": {"endpoint": "http://127.0.0.1:9999", "version": 2},
        }
    )
    remote.capabilities["geometry"] = available
    config = parse_run_config(raw)
    if available:
        policies = _install_healthy_policy(monkeypatch)
        with resources.compose_robotics_evaluation_resources(config) as value:
            assert value._backend is None
        assert policies[0].close_calls == 1
    else:
        forbid(monkeypatch)
        with pytest.raises(ConfigError, match="geometry"):
            resources.compose_robotics_evaluation_resources(config)
    assert all(item.close_calls == 1 for item in remote.backends)


def test_harness_keeps_workflow_ensemble_replica_identity(tmp_path, monkeypatch):
    raw = _workflow_raw_config(tmp_path)
    raw["environment"]["options"]["backend"] = {"type": "harness", "options": {}}
    raw["workflow"]["ensemble"] = {"replicas": 2, "strategy": "first"}
    config = parse_run_config(raw)
    policies = _install_healthy_policy(monkeypatch)
    with pytest.raises(ConfigError, match="one Robotics ensemble replica"):
        resources.compose_robotics_evaluation_resources(config)
    with resources.compose_robotics_evaluation_resources(config, workflow_replica_index=1) as value:
        assert value._backend is None
        assert value.backend_identity["type"] == "harness"
        assert value.method["ensemble_replica_index"] == 1
    assert policies[0].close_calls == 1
