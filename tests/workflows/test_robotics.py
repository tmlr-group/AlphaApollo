"""Dedicated Robotics configuration/entry retirement and retained method capabilities."""

from __future__ import annotations

import importlib.util
from dataclasses import fields

import pytest

from alphaapollo.workflows import robotics
from alphaapollo.workflows._robotics import resources
from alphaapollo.workflows._robotics.config import RoboticsRunConfig, parse_robotics_run_config
from alphaapollo.workflows.config import ConfigError, RunConfig, parse_run_config
from tests.workflows.test_main import _run_mapping
from tests.workflows.test_robotics_resources import _agent_raw_config
from tests.workflows.test_robotics_workflow_config import _workflow_raw_config


def test_old_task_owned_robotics_entry_is_rejected(tmp_path):
    raw = _run_mapping(tmp_path)
    raw["environment"] = {"type": "robotics", "options": {}}
    with pytest.raises(ConfigError, match="Robotics moved"):
        parse_run_config(raw)
    assert importlib.util.find_spec("alphaapollo.workflows._robotics.environment") is None


def test_old_evaluation_mode_has_no_execution_dispatch(tmp_path):
    from alphaapollo.workflows import run

    raw = _run_mapping(tmp_path)
    raw["execution"] = {"mode": "robotics_evaluation"}
    with pytest.raises(ConfigError, match="Robotics execution moved"):
        parse_run_config(raw)
    assert not hasattr(run, "run_robotics_evaluation")
    assert not hasattr(run, "build_robotics_episode_plan")


def test_configuration_contracts_are_independent(tmp_path):
    assert not issubclass(RoboticsRunConfig, RunConfig)
    assert {"evaluation_profile", "deployment", "driver", "policy"}.isdisjoint(
        field.name for field in fields(RunConfig)
    )
    raw = _agent_raw_config(tmp_path, ["view_env_state"])
    config = parse_robotics_run_config(raw)
    assert isinstance(config, robotics.RoboticsRunConfig)
    with pytest.raises(TypeError, match="RunConfig"):
        from alphaapollo.workflows.run import run

        run(config)


@pytest.mark.parametrize("workflow", [False, True])
def test_provider_free_methods_need_no_policy(tmp_path, workflow):
    raw = (
        _workflow_raw_config(tmp_path)
        if workflow
        else _agent_raw_config(tmp_path, ["view_env_state"])
    )
    raw["deployment"] = None
    if workflow:
        for role in raw["workflow"]["roles"]:
            role["tools"] = ["view_env_state"]
        raw["driver"]["options"] = {"max_turns": 12}
    resources.validate_composition_config(parse_robotics_run_config(raw))


def test_workflow_vla_grant_requires_policy_before_acquisition(tmp_path):
    raw = _workflow_raw_config(tmp_path)
    raw["deployment"] = None
    with pytest.raises(ConfigError, match="vla_act requires"):
        resources.validate_composition_config(parse_robotics_run_config(raw))


@pytest.mark.parametrize("formal", [False, True])
def test_remote_backend_is_a_diagnostic_capability(tmp_path, formal):
    raw = _agent_raw_config(tmp_path, ["view_env_state"])
    raw["deployment"] = None
    raw["environment"]["options"]["backend"] = {
        "type": "remote",
        "options": {"endpoint": "http://fixture.invalid/rpc"},
    }
    raw["execution"]["scope"] = "formal" if formal else "diagnostic"
    if formal:
        with pytest.raises(ConfigError, match="diagnostic"):
            resources.validate_composition_config(parse_robotics_run_config(raw))
    else:
        resources.validate_composition_config(parse_robotics_run_config(raw))
