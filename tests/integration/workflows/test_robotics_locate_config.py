"""Actual production configuration validation, before acquiring any provider."""

import copy
from dataclasses import asdict

import pytest

from alphaapollo.workflows.config import ConfigError
from alphaapollo.workflows.setup.robotics.config import parse_robotics_run_config
from alphaapollo.workflows.setup.robotics.methods import (
    _agent_method_identity,
    _validate_agent_method_options,
)
from alphaapollo.workflows.setup.robotics.robodojo import validate_config
from tests.integration.workflows.test_robodojo_evaluation import prepared as prepared
from tests.integration.workflows.test_robotics_resources import _agent_raw_config


def raw(tmp_path):
    config = _agent_raw_config(tmp_path, ["locate", "act"])
    config["environment"]["options"]["backend"]["options"]["enable_depth"] = True
    config["driver"]["options"]["locate_policy"] = {
        "frame": "world",
        "depth_uncertainty_m": 0.002,
        "max_reference_uncertainty_m": 0.05,
        "motion_model": "step_locked",
        "methods": ["point"],
    }
    return config


def test_production_parse_validate_specs_and_method_identity(tmp_path):
    config = parse_robotics_run_config(raw(tmp_path))
    spec = _validate_agent_method_options(config)
    identity = _agent_method_identity(
        config, spec=spec, pi_configured_default=False, pi_runner_version=None
    )
    assert identity["locate_policy"] == asdict(spec.capabilities.locate_policy)
    assert spec.capabilities.locate_policy.methods == ("point",)
    assert set(identity["tools"]) == {"locate", "act"}


@pytest.mark.parametrize(
    "mutation",
    [
        "missing_policy",
        "ungranted_policy",
        "missing_depth",
        "live_without_age",
        "segment_without_provider",
        "unknown_policy_field",
    ],
)
def test_invalid_declarations_fail_before_provider_creation(tmp_path, mutation):
    config = raw(tmp_path)
    if mutation == "missing_policy":
        del config["driver"]["options"]["locate_policy"]
    elif mutation == "ungranted_policy":
        config["runtimes"]["robot_agent"]["options"]["tools"] = ["act"]
    elif mutation == "missing_depth":
        config["environment"]["options"]["backend"]["options"]["enable_depth"] = False
    elif mutation == "live_without_age":
        config["driver"]["options"]["locate_policy"]["motion_model"] = "live"
    elif mutation == "segment_without_provider":
        config["driver"]["options"]["locate_policy"]["methods"] = ["segment"]
    else:
        config["driver"]["options"]["locate_policy"]["agent_ttl_override"] = 900
    with pytest.raises(ConfigError):
        _validate_agent_method_options(parse_robotics_run_config(config))


def test_two_view_uses_calibration_without_metric_depth(tmp_path):
    config = raw(tmp_path)
    config["environment"]["options"]["backend"]["options"]["enable_depth"] = False
    config["driver"]["options"]["locate_policy"]["methods"] = ["two_view"]
    spec = _validate_agent_method_options(parse_robotics_run_config(config))
    assert not spec.capabilities.locate_policy.requires_metric_depth


@pytest.mark.parametrize("calibration", [False, True])
def test_managed_robodojo_two_view_requires_only_calibrated_rgb(prepared, tmp_path, calibration):
    config = copy.deepcopy(prepared.raw)
    agent = raw(tmp_path)
    config["driver"], config["runtimes"] = agent["driver"], agent["runtimes"]
    config["driver"]["options"]["locate_policy"]["methods"] = ["two_view"]
    config["execution"]["resume"] = False
    config["environment"]["options"]["backend"]["options"].update(
        enable_calibration=calibration, enable_depth=False
    )
    parsed = parse_robotics_run_config(config)
    if not calibration:
        with pytest.raises(ConfigError, match="requires camera calibration"):
            validate_config(parsed)
        return
    worker, _, spec = validate_config(parsed)
    assert worker["enable_calibration"] and not worker["enable_depth"]
    assert spec.capabilities.locate_policy.methods == ("two_view",)
