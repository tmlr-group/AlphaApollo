"""Opt-in Agent+VLA recipes preserve old defaults and plan the intended coverage."""

import json
from pathlib import Path

import pytest

from alphaapollo.data_preprocess.robotics.prepare_robocasa import (
    ENVIRONMENT_VERSION,
    ROBOCASA_REVISION,
    SNAPSHOT_PATH,
    prepare,
)
from alphaapollo.workflows._robotics.config import parse_robotics_run_config
from alphaapollo.workflows._robotics.methods import _agent_limits
from alphaapollo.workflows._robotics.resources import validate_composition_config
from alphaapollo.workflows.config import compose_config_mapping
from alphaapollo.workflows.data import load_prepared_inputs
from alphaapollo.workflows.robotics import build_robotics_episode_plan
from tests.examples.robotics.test_robotics_evaluation_runs import (
    robotics_run_environment as robotics_run_environment,
)

RUNS = Path("examples/robotics/configs/runs")


@pytest.mark.parametrize(
    "base,horizon", [("spatial", 1220), ("object", 1280), ("goal", 1300), ("10", 1520)]
)
@pytest.mark.parametrize("variant", ["task", "swap"])
def test_liberopro_recipe(base, horizon, variant, robotics_run_environment, monkeypatch, tmp_path):
    monkeypatch.setenv("ALPHAAPOLLO_LIBEROPRO_DATASET", str(tmp_path / "dataset"))
    monkeypatch.setenv("ALPHAAPOLLO_LIBEROPRO_ASSETS", str(tmp_path / "assets"))
    config = parse_robotics_run_config(
        compose_config_mapping(RUNS / f"liberopro_agent_vla_{base}_{variant}.yaml")
    )
    validate_composition_config(config)
    profile = config.evaluation_profile
    assert profile.benchmark == "liberopro"
    assert profile.rollouts_per_task == 20
    assert profile.suites[0].name == f"libero_{base}_{variant}"
    assert profile.suites[0].policy_horizon == horizon
    assert profile.suites[0].task_count == 10
    assert profile.prediction_horizon == 10 and profile.replan_steps == 5
    assert config.driver.options["max_vla_actions"] == 100
    assert config.deployment.options["lifecycle"] == "external"
    assert "checkpoint" not in config.deployment.options
    options = config.runtimes["robot_agent"].options
    assert options["tools"] == ("vla_act",)
    assert options["max_turns"] == 6 * horizon
    assert options["sampling"]["max_tokens"] == 8192
    assert "No finish tool is offered" in config.driver.options["system_prompt"]
    assert not config.driver.options.get("vla_review", False)


def test_robocasa_full_target50_plan(robotics_run_environment, monkeypatch, tmp_path):
    dataset = prepare(
        environment_version=ENVIRONMENT_VERSION,
        suite="all",
        source_revision=ROBOCASA_REVISION,
        scene_split="target",
        extra_episode_steps=1000,
        output_root=tmp_path / "prepared",
        splits=("test",),
    )
    monkeypatch.setenv("ALPHAAPOLLO_ROBOCASA_DATASET", str(dataset.root))
    monkeypatch.setenv("ALPHAAPOLLO_ROBOCASA_CKPT_IDENTITY", "test-human300")
    config = parse_robotics_run_config(compose_config_mapping(RUNS / "robocasa365_agent_vla.yaml"))
    validate_composition_config(config)
    plan = build_robotics_episode_plan(
        config, load_prepared_inputs(config), driver_identity="test-agent-vla"
    )
    catalog = {
        row["task_name"]: row["horizon"]
        for row in map(json.loads, SNAPSHOT_PATH.read_text().splitlines())
    }
    assert len(plan) == 1000
    for episode in plan:
        metadata = episode.task.backend_metadata
        assert episode.policy_horizon == catalog[metadata["task_name"]] + 1000
        assert metadata["split"] == "target" and metadata["extra_episode_steps"] == 1000
        assert 0 <= episode.rollout_index < 20
        assert episode.initial_state_index == episode.rollout_index
    assert _agent_limits(config.driver.options)[0] == 200
    assert config.runtimes["robot_agent"].options["tools"] == ("vla_act",)
    # Existing recipe still offers finish and keeps its own limits and prompt.
    original = parse_robotics_run_config(
        compose_config_mapping(RUNS / "robocasa365_openpi_pi05_agentic.yaml")
    )
    assert original.driver.options["max_vla_actions"] == 100
    assert original.runtimes["robot_agent"].options["tools"] == ("vla_act", "finish")
    assert original.runtimes["robot_agent"].options["max_turns"] == 80
