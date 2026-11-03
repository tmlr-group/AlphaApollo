"""New full-tool condition composes without changing historical #606 recipes."""

from pathlib import Path

import pytest

from alphaapollo.common.execution.robotics.backends.robocasa.adapter import validate
from alphaapollo.common.execution.robotics.backends.robocasa.runtime import (
    ISSUE613_ROBOCASA_REVISION,
    ROBOSUITE_REVISION,
)
from alphaapollo.data_preprocess.robotics.prepare_robocasa import prepare
from alphaapollo.workflows._robotics.config import parse_robotics_run_config
from alphaapollo.workflows._robotics.resources import validate_composition_config
from alphaapollo.workflows.config import ConfigError, compose_config_mapping
from alphaapollo.workflows.data import load_prepared_inputs
from alphaapollo.workflows.robotics import build_robotics_episode_plan
from tests.examples.robotics.test_robotics_evaluation_runs import (
    robotics_run_environment as robotics_run_environment,
)

RUNS = Path("examples/robotics/configs/runs")
COMMON = {
    "vla_act",
    "control_arm",
    "segment",
    "detect_objects",
    "view_env_state",
    "view_camera_meta",
    "back_project",
    "inspect_image",
    "review_history",
}


@pytest.fixture
def configured(robotics_run_environment, monkeypatch, tmp_path):
    for key in ("LIBEROPRO_DATASET", "LIBEROPRO_ASSETS", "ROBOCASA_DATASET"):
        monkeypatch.setenv(f"ALPHAAPOLLO_{key}", str(tmp_path / key))
    monkeypatch.setenv("ALPHAAPOLLO_ROBOCASA_CKPT_IDENTITY", "human300/75000")
    monkeypatch.setenv("ALPHAAPOLLO_SAM3_ENDPOINT", "http://localhost:8090/mcp")


def compose(name):
    return compose_config_mapping(RUNS / f"{name}.yaml")


def checked(name):
    config = parse_robotics_run_config(compose(name))
    validate_composition_config(config)
    options = config.runtimes["robot_agent"].options
    assert options["backend"]["options"]["context_limit"] == 262144
    assert options["sampling"]["max_tokens"] == 262144
    assert options["sampling"]["provider_options"]["reasoning_effort"] == "xhigh"
    assert options["sampling"]["provider_options"]["extra_body"]["chat_template_kwargs"][
        "enable_thinking"
    ]
    assert options["image_history_messages"] is None
    assert (
        options["sampling"]["temperature"],
        options["sampling"]["top_p"],
        options["sampling"]["seed"],
    ) == (0, 1, 7)
    prompt = config.driver.options["system_prompt"]
    assert "complete original official task instruction" in prompt
    assert "No finish tool is offered" in prompt
    assert "vla_act is how the task gets done" not in prompt
    assert "no required first tool" in prompt
    assert not config.driver.options.get("vla_review", False)
    assert config.driver.options["perception"]["options"]["provider"] == "sam3-hf"
    assert config.driver.options["image_frame"] == "upright"
    assert str(config.output.directory).endswith(config.execution.run_id)
    return config


@pytest.mark.parametrize(
    "family,horizon", [("spatial", 1220), ("object", 1280), ("goal", 1300), ("10", 1520)]
)
@pytest.mark.parametrize("variant", ["task", "swap"])
def test_libero_all_tools(configured, family, horizon, variant):
    config = checked(f"liberopro_agent_all_tools_{family}_{variant}")
    assert set(config.runtimes["robot_agent"].options["tools"]) == COMMON | {
        "set_gripper",
        "retreat",
        "move_to",
        "rotate_wrist",
    }
    old = parse_robotics_run_config(compose(f"liberopro_agent_vla_{family}_{variant}"))
    assert config.evaluation_profile.suites == old.evaluation_profile.suites
    assert config.evaluation_profile.rollouts_per_task == 20
    assert config.evaluation_profile.prediction_horizon == 10
    assert config.evaluation_profile.replan_steps == 5
    assert config.evaluation_profile.settling_steps == 10
    assert config.runtimes["robot_agent"].options["max_turns"] == 6 * horizon
    assert config.driver.options["max_vla_actions"] == 100
    assert old.runtimes["robot_agent"].options["tools"] == ("vla_act",)
    assert old.runtimes["robot_agent"].options["sampling"]["max_tokens"] == 8192
    assert config.execution.run_id != old.execution.run_id
    assert config.output.directory != old.output.directory


def test_robocasa_all_tools_plan(configured, monkeypatch, tmp_path):
    revision = ISSUE613_ROBOCASA_REVISION
    dataset = prepare(
        environment_version=f"robocasa-{revision}+robosuite-{ROBOSUITE_REVISION}",
        source_revision=revision,
        suite="all",
        scene_split="target",
        extra_episode_steps=1000,
        output_root=tmp_path / "prepared",
        splits=("test",),
    )
    monkeypatch.setenv("ALPHAAPOLLO_ROBOCASA_DATASET", str(dataset.root))
    config = checked("robocasa365_agent_all_tools")
    assert set(config.runtimes["robot_agent"].options["tools"]) == COMMON | {"control_body"}
    assert config.evaluation_profile.prediction_horizon == 50
    assert config.evaluation_profile.replan_steps == 5
    assert config.runtimes["robot_agent"].options["max_turns"] == 32100
    assert config.driver.options["max_vla_actions"] == 200
    assert (
        config.deployment.options["expected"]["openpi_source_revision"]
        == "ca4c6d710db75e276bc7c866a57bd7e4aee5b6e8"
    )
    plan = build_robotics_episode_plan(config, load_prepared_inputs(config), driver_identity="test")
    assert len(plan) == 1000
    assert {episode.rollout_index for episode in plan} == set(range(20))
    for episode in plan:
        validate(episode.task)
        assert episode.task.backend_metadata["source_revision"] == revision
        assert episode.task.backend_metadata["split"] == "target"
        assert episode.task.backend_metadata["extra_episode_steps"] == 1000
        assert episode.policy_horizon == episode.task.backend_metadata["max_episode_steps"]
    old = parse_robotics_run_config(compose("robocasa365_agent_vla"))
    assert old.evaluation_profile.benchmark_revision != revision
    assert old.runtimes["robot_agent"].options["tools"] == ("vla_act",)


@pytest.mark.parametrize(
    "missing,match",
    [("perception", "requires driver.options.perception"), ("depth", "enable_depth")],
)
def test_provider_dependencies_fail_at_composition(configured, missing, match):
    raw = compose("robocasa365_agent_all_tools")
    if missing == "perception":
        del raw["driver"]["options"]["perception"]
    else:
        raw["environment"]["options"]["backend"]["options"]["enable_depth"] = False
    with pytest.raises(ConfigError, match=match):
        validate_composition_config(parse_robotics_run_config(raw))


def test_reasoning_and_context_controls_reach_backend_and_method_identity(configured, monkeypatch):
    from alphaapollo.workflows._resources import runtime
    from alphaapollo.workflows._robotics.methods import (
        _agent_method_identity,
        _validate_agent_method_options,
    )

    config = checked("robocasa365_agent_all_tools")
    spec = _validate_agent_method_options(config)
    assert spec.system_prompt == config.driver.options["system_prompt"]
    identity = _agent_method_identity(
        config, spec=spec, pi_configured_default=False, pi_runner_version=None
    )
    assert identity["generation_backend"]["config"]["context_limit"] == 262144
    assert identity["sampling"]["provider_options"]["reasoning_effort"] == "xhigh"
    observed = {}

    class Backend:
        def __init__(self, **kwargs):
            observed.update(kwargs)

    monkeypatch.setattr(runtime, "_canonical_openai_backend_type", lambda: Backend)
    runtime._build_backend(config.runtimes["robot_agent"].options["backend"], verifier_formats={})
    assert observed["context_limit"] == 262144


@pytest.mark.parametrize(
    "recipe",
    [
        f"liberopro_agent_ds_{family}_{variant}"
        for family in ("10", "goal", "object", "spatial")
        for variant in ("task", "swap")
    ]
    + ["robocasa365_agent_ds"],
)
def test_ds_grants_and_service_dependencies(configured, monkeypatch, recipe):
    monkeypatch.delenv("ALPHAAPOLLO_SAM3_ENDPOINT", raising=False)
    config = parse_robotics_run_config(compose(recipe))
    validate_composition_config(config)
    tools = {
        "view_env_state",
        "inspect_image",
        "review_history",
        "vla_act",
        "control_arm",
        "set_gripper",
        "move_to",
        "retreat",
        "rotate_wrist",
    }
    if recipe.startswith("robocasa"):
        tools.update({"control_body", "navigate_to"})
        assert config.execution.run_id == "robocasa-agent-dsn"
    assert set(config.runtimes["robot_agent"].options["tools"]) == tools
    assert config.driver.options.get("perception") is None
    assert config.environment.options["backend"]["options"]["enable_depth"] is False
    assert str(config.output.directory).endswith(config.execution.run_id)
