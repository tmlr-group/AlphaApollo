"""Evaluation memory policy validation stays ahead of resource acquisition."""

import pytest

from alphaapollo.workflows.config import ConfigError, ExecutionConfig, parse_run_config
from tests.workflows.test_robotics_evaluation import _raw_config


@pytest.mark.parametrize("policy", ["frozen", "adaptive"])
def test_unimplemented_protocol_rejected_before_resources(tmp_path, policy):
    raw = _raw_config(tmp_path)
    raw["execution"]["memory_policy"] = policy
    with pytest.raises(ConfigError, match="not implemented"):
        parse_run_config(raw)


def test_off_forbids_even_working_memory(tmp_path):
    raw = _raw_config(tmp_path)
    raw["execution"]["memory_policy"] = "off"
    raw["memory"] = {"adapter": "robotics", "mode": "working"}
    with pytest.raises(ConfigError, match="including working memory"):
        parse_run_config(raw)


def test_explicit_off_without_memory_is_accepted(tmp_path):
    raw = _raw_config(tmp_path)
    raw["execution"]["memory_policy"] = "off"
    config = parse_run_config(raw)
    assert config.memory is None
    assert config.execution.memory_policy == "off"


def test_evaluation_policy_does_not_redefine_ordinary_workflow_memory():
    with pytest.raises(ConfigError, match="only available for robotics_evaluation"):
        ExecutionConfig(memory_policy="off")
