"""Explicit motion-policy CLI/config contract; all default paths stay disabled."""

import copy

import pytest

from alphaapollo.workflows.config import ConfigError
from alphaapollo.workflows.setup.robotics.config import parse_robotics_run_config
from alphaapollo.workflows.setup.robotics.methods import (
    _agent_method_identity,
    _validate_agent_method_options,
)
from tests.integration.workflows.test_robotics_resources import _agent_raw_config


@pytest.mark.parametrize("value", [1, "true", None, [], {}])
def test_motion_policies_requires_boolean_before_acquiring_resources(tmp_path, value):
    raw = _agent_raw_config(tmp_path, ["act", "finish"])
    raw["driver"]["options"]["act_motion_policies"] = value
    with pytest.raises(ConfigError, match="act_motion_policies must be a boolean"):
        _validate_agent_method_options(parse_robotics_run_config(raw))


def test_motion_policies_does_not_implicitly_grant_act(tmp_path):
    raw = _agent_raw_config(tmp_path, ["finish"])
    raw["driver"]["options"]["act_motion_policies"] = True
    with pytest.raises(ConfigError, match="requires an explicit act grant"):
        _validate_agent_method_options(parse_robotics_run_config(raw))


def test_absent_false_preserve_identity_and_true_records_explicit_mode(tmp_path):
    raw = _agent_raw_config(tmp_path, ["act", "finish"])
    identities = []
    for value in (None, False, True):
        candidate = copy.deepcopy(raw)
        if value is not None:
            candidate["driver"]["options"]["act_motion_policies"] = value
        config = parse_robotics_run_config(candidate)
        spec = _validate_agent_method_options(config)
        assert spec.act_motion_policies is (value is True)
        identities.append(
            dict(
                _agent_method_identity(
                    config, spec=spec, pi_configured_default=False, pi_runner_version=None
                )
            )
        )
    assert identities[0] == identities[1]
    assert "act_motion_policies" not in identities[0]
    enabled = identities[2].pop("act_motion_policies")
    assert enabled is True and identities[2] == identities[0]


def test_false_keeps_original_tools_and_does_not_enable_other_modes(tmp_path):
    raw = _agent_raw_config(tmp_path, ["vla_act", "finish"])
    raw["driver"]["options"]["act_motion_policies"] = False
    spec = _validate_agent_method_options(parse_robotics_run_config(raw))
    assert not spec.act_motion_policies
    assert spec.capabilities.tool_ids == ("vla_act", "finish")
    assert not spec.vla_review and not spec.require_original_vla_instruction
