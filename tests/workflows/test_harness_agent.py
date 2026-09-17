"""Harness capabilities through existing classic AlphaApollo and Pi Agent paths.

Model clients and simulator construction are spies. These tests exercise actual
configuration/composition without introducing Workflow support or using services.
"""

from __future__ import annotations

import copy

import pytest

import alphaapollo.workflows._resources.runtime as runtime_resources
import alphaapollo.workflows._robotics.deployment as robot_deployment
from alphaapollo.workflows import resources as resources_module
from alphaapollo.workflows.config import ConfigError, parse_run_config
from tests.workflows.test_robotics_resources import (
    _PERCEPTION_RESOURCE,
    _agent_raw_config,
    _configured_default_pi_raw_config,
    _install_healthy_policy,
)


def harness(tmp_path, runtime):
    raw = (
        _configured_default_pi_raw_config(tmp_path)
        if runtime == "pi"
        else _agent_raw_config(tmp_path, ["view_env_state", "vla_act", "finish"])
    )
    raw["environment"]["options"]["backend"] = {"type": "harness", "options": {}}
    raw["evaluation_profile"]["simulator_seed_scope"] = "episode"
    return raw


@pytest.mark.parametrize("runtime", ["alphaapollo", "pi"])
def test_harness_accepts_classic_agent_tools(tmp_path, runtime):
    config = parse_run_config(harness(tmp_path, runtime))
    resources_module.validate_composition_config(config)
    assert config.driver.options["runtime"] == "robot_agent"


@pytest.mark.parametrize("runtime", ["alphaapollo", "pi"])
@pytest.mark.parametrize("tool", ["view_camera_meta", "back_project", "segment", "detect_objects"])
def test_harness_rejects_unavailable_geometry_before_acquisition(
    tmp_path, monkeypatch, runtime, tool
):
    raw = harness(tmp_path, runtime)
    raw["runtimes"]["robot_agent"]["options"]["tools"] = ["vla_act", tool, "finish"]
    calls = []
    monkeypatch.setattr(
        robot_deployment, "_start_managed_openpi", lambda *a, **k: calls.append("vla")
    )
    monkeypatch.setattr(runtime_resources, "_build_runtime", lambda *a, **k: calls.append("agent"))
    with pytest.raises(ConfigError, match="geometry"):
        resources_module.compose_robotics_evaluation_resources(parse_run_config(raw))
    assert calls == []


@pytest.mark.parametrize("runtime", ["alphaapollo", "pi"])
def test_harness_preserves_single_runtime_configuration(tmp_path, runtime):
    raw = harness(tmp_path, runtime)
    raw["runtimes"]["unused"] = copy.deepcopy(raw["runtimes"]["robot_agent"])
    raw["runtimes"]["unused"]["options"]["tools"] = ["back_project"]
    with pytest.raises(ConfigError, match="runtimes to contain exactly"):
        parse_run_config(raw)


def test_harness_rejects_formal_scope(tmp_path):
    raw = harness(tmp_path, "alphaapollo")
    raw["execution"]["scope"] = "formal"
    with pytest.raises(ConfigError, match="diagnostic scope"):
        resources_module.validate_composition_config(parse_run_config(raw))


def test_harness_preserves_task_environment_seed_scope(tmp_path):
    raw = harness(tmp_path, "alphaapollo")
    raw["evaluation_profile"]["simulator_seed_scope"] = "task_environment"
    resources_module.validate_composition_config(parse_run_config(raw))


@pytest.mark.parametrize("runtime", ["alphaapollo", "pi"])
def test_harness_agent_composition_keeps_tools_and_explicit_provenance(
    tmp_path, monkeypatch, runtime
):
    import alphaapollo.common.execution.robotics.backends.libero as backend_module
    import alphaapollo.reasoning.runtime.external.agents.pi as pi_module
    from alphaapollo.common.execution.robotics.backends.harness import REVISION

    raw = harness(tmp_path, runtime)
    if runtime == "alphaapollo":
        raw["runtimes"]["robot_agent"]["options"]["backend"] = {"type": "fake", "options": {}}
    _install_healthy_policy(monkeypatch)
    monkeypatch.setattr(pi_module, "probe_pi_cli_version", lambda: "pi 0.80.10")
    monkeypatch.setattr(
        pi_module,
        "probe_pi_configured_default",
        lambda: pi_module.PiConfiguredDefaultIdentity(
            provider="deepseek",
            model="fixture-model",
            thinking="high",
        ),
    )
    constructed = []

    class Backend:
        def __init__(self, *, artifact_store, **options):
            self.options = options
            self.store = artifact_store
            self.close_calls = 0
            constructed.append(self)

        def close(self):
            self.close_calls += 1

    monkeypatch.setattr(backend_module, "LiberoBackend", Backend)
    with resources_module.compose_robotics_evaluation_resources(parse_run_config(raw)) as resources:
        assert constructed == []
        assert set(resources.method["tools"]) == set(
            raw["runtimes"]["robot_agent"]["options"]["tools"]
        )
        assert resources.backend_identity["type"] == "harness"
        assert resources.backend_identity["harness_revision"] == REVISION
        assert resources.backend_identity["diagnostic_only"] is True
        assert resources.backend_identity["geometry"] is False
        assert resources.backend_identity["simulator_revision_verified"] is False
        assert resources.backend_identity["settling_owner"] == "controller"
        assert resources.backend_identity["simulator_seed_scope"] == "episode"
        backend = resources.activate_backend()
        assert resources.activate_backend() is backend
        assert constructed == [backend]
        assert backend.options == {
            "camera_height": 256,
            "camera_width": 256,
            "environment_version": None,
            "asset_root": None,
            "record_dir": None,
            "record_fps": 20,
            "enable_depth": False,
            "seed_scope": "episode",
            "gripper_rule": "sign",
        }
    assert backend.close_calls == 1


@pytest.mark.parametrize("tool", ["segment", "detect_objects"])
def test_harness_accepts_geometry_with_depth(tmp_path, tool):
    raw = harness(tmp_path, "alphaapollo")
    raw["environment"]["options"]["backend"]["options"]["enable_depth"] = True
    raw["runtimes"]["robot_agent"]["options"]["tools"] = ["vla_act", tool, "finish"]
    if tool in {"segment", "detect_objects"}:
        raw["driver"]["options"]["perception"] = copy.deepcopy(_PERCEPTION_RESOURCE)
    resources_module.validate_composition_config(parse_run_config(raw))


@pytest.mark.parametrize("tool", ["view_camera_meta", "back_project"])
def test_harness_depth_does_not_expand_evaluation_tool_api(tmp_path, tool):
    raw = harness(tmp_path, "alphaapollo")
    raw["environment"]["options"]["backend"]["options"]["enable_depth"] = True
    raw["runtimes"]["robot_agent"]["options"]["tools"] = ["vla_act", tool, "finish"]
    with pytest.raises(ConfigError, match="cannot grant"):
        resources_module.validate_composition_config(parse_run_config(raw))


@pytest.mark.parametrize("tool", ["segment", "detect_objects"])
def test_harness_depth_preserves_configured_default_pi_tool_contract(tmp_path, tool):
    raw = harness(tmp_path, "pi")
    raw["environment"]["options"]["backend"]["options"]["enable_depth"] = True
    raw["runtimes"]["robot_agent"]["options"]["tools"] = ["vla_act", tool, "finish"]
    raw["driver"]["options"]["perception"] = copy.deepcopy(_PERCEPTION_RESOURCE)
    with pytest.raises(ConfigError, match="configured-default Pi robotics requires exactly"):
        resources_module.validate_composition_config(parse_run_config(raw))
