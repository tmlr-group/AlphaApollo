"""The Fast subset profile plans the frozen cases for both Direct and agent recipes."""

import json
from pathlib import Path

import pytest
import yaml
from alphadiana.data_preprocess.robotics import prepare_robodojo
from alphadiana.data_preprocess.robotics.protocols import robodojo_fast5x50 as fast5x50
from alphadiana.data_preprocess.robotics.protocols import robodojo_fast10 as fast10
from alphadiana.data_preprocess.robotics.protocols import robodojo_panel as panels

from alphaapollo.domains.robotics.runtime.backends.robodojo.adapter import FAST_PROTOCOL
from alphaapollo.workflows.config import ConfigError
from alphaapollo.workflows.data import load_prepared_inputs
from alphaapollo.workflows.robotics import build_robotics_episode_plan, load_configured_robotics
from alphaapollo.workflows.setup.robotics import robodojo
from alphaapollo.workflows.setup.robotics.config import parse_robot_evaluation_profile
from alphaapollo.workflows.setup.robotics.native import configure_execution

ROOT = Path(__file__).resolve().parents[5]
RUNS = ROOT / "examples/robotics/configs/runs"
PROFILE = ROOT / "alphaapollo/configs/domains/robotics/profiles/robodojo/fast10_v1.yaml"
FAST50_PROFILE = ROOT / "alphaapollo/configs/domains/robotics/profiles/robodojo/fast50_v1.yaml"
FAST100_PROFILE = ROOT / "alphaapollo/configs/domains/robotics/profiles/robodojo/fast100_v1.yaml"


def _prepared_env(tmp_path, monkeypatch, catalog, **selection):
    native = tmp_path / "native"
    monkeypatch.setattr(panels, "git_output", lambda *a: panels.ROBODOJO_REVISION)
    for case in catalog.case_specs():
        for layout in range(case["layout_id"] + 2):
            name = f"{case['runtime_task']}_{layout}.json"
            path = native / "Assets/Eval_Layout/RoboDojo/arx_x5/1" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("{}")
        module = native / "task/RoboDojo/tasks" / f"{case['runtime_task']}.py"
        module.parent.mkdir(parents=True, exist_ok=True)
        horizon = catalog.TASK_HORIZONS[case["task"]]
        module.write_text(f"class Task:\n def reset(self):\n  self.step_lim = {horizon}\n")
    build = prepare_robodojo.prepare(
        native_checkout=native,
        eval_seed=1,
        output_root=tmp_path / "prepared",
        dataset_name="prepared",
        **selection,
    )
    (tmp_path / "pi-audit").mkdir(mode=0o700)
    for name, value in {
        "ALPHAAPOLLO_ROBODOJO_DATASET": build.root,
        "ALPHAAPOLLO_ROBOTICS_ARTIFACT_ROOT": tmp_path / "artifacts",
        "ALPHAAPOLLO_ROBOTICS_RUN_DIR": tmp_path / "run",
        "APOLLO_ROBODOJO_CHECKOUT": native,
        "APOLLO_ROBODOJO_WORKER_LAUNCHER": tmp_path / "worker.sh",
        "APOLLO_ROBODOJO_POLICY_LAUNCHER": tmp_path / "policy.sh",
        "APOLLO_ROBODOJO_CHECKPOINT": tmp_path / "checkpoint",
        "APOLLO_ROBODOJO_CHECKPOINT_SHA256": "0" * 64,
        "ALPHAAPOLLO_AGENT_BASE_URL": "http://127.0.0.1:9/v1",
        "ALPHAAPOLLO_AGENT_MODEL": "constructed",
        "ALPHAAPOLLO_PI_AUDIT_DIR": tmp_path / "pi-audit",
    }.items():
        monkeypatch.setenv(name, str(value))
    return tmp_path


@pytest.fixture
def fast_env(tmp_path, monkeypatch):
    return _prepared_env(tmp_path, monkeypatch, fast10, fast=True)


@pytest.fixture
def official_loop_env(tmp_path, monkeypatch):
    return _prepared_env(tmp_path, monkeypatch, fast5x50, official_loop=True)


def _plan(config):
    return build_robotics_episode_plan(
        config, load_prepared_inputs(config), driver_identity="constructed"
    )


def test_protocol_name_matches_diana():
    assert FAST_PROTOCOL == fast10.PROTOCOL


def test_fast_profile_pins_the_preregistered_decoding():
    profile = parse_robot_evaluation_profile(yaml.safe_load(PROFILE.read_text()))
    assert (profile.prediction_horizon, profile.replan_steps) == (50, 10)
    assert (fast10.PREDICTION_HORIZON, fast10.REPLAN_STEPS) == (50, 10)


@pytest.mark.parametrize(
    "recipe,driver,timeout",
    [
        ("robodojo_fast10_direct.yaml", "direct", None),
        ("robodojo_fast10_agentic.yaml", "agent", 6000),
        pytest.param(
            "robodojo_general_served.yaml",
            "agent",
            6000,
            marks=pytest.mark.skipif(
                not (RUNS / "robodojo_general_served.yaml").is_file(),
                reason="Recipe is not part of every distribution",
            ),
        ),
    ],
)
def test_direct_and_agent_recipes_plan_the_frozen_cases(fast_env, recipe, driver, timeout):
    config = load_configured_robotics(RUNS / recipe)
    if driver == "direct":
        # Diana's Direct VLA batch runs whole task streams through the harness engine.
        config = configure_execution(config, 5)
    robodojo.validate_config(config)
    episodes = _plan(config)
    assert config.driver.type == driver
    assert config.evaluation_profile.profile_id == "robodojo_fast10_v1"
    cases = [e.task.backend_metadata["case"] for e in episodes]
    assert sorted(c["case_id"] for c in cases) == sorted(c["case_id"] for c in fast10.case_specs())
    for episode, case in zip(episodes, cases, strict=True):
        assert episode.reset_seed == case["eval_seed"] == 1
        assert episode.initial_state_index == case["layout_id"] == episode.rollout_index
        assert (episode.prediction_horizon, episode.replan_steps) == (50, 10)
        assert episode.episode_timeout_s == timeout
        assert episode.policy_horizon == fast10.TASK_HORIZONS[case["task"]]


def test_a_fresh_layout_one_episode_needs_the_restarted_layout_stream(fast_env):
    config = load_configured_robotics(
        RUNS / "robodojo_fast10_agentic.yaml",
        overrides=[
            "execution.coverage.tasks=[robodojo:33:build_tower]",
            "execution.coverage.rollouts=[1]",
        ],
    )
    with pytest.raises(Exception, match="contiguous layouts"):
        _plan(config)
    command = config.environment.options["backend"]["options"]["worker_command"]
    restarted = load_configured_robotics(
        RUNS / "robodojo_fast10_agentic.yaml",
        overrides=[
            "execution.coverage.tasks=[robodojo:33:build_tower]",
            "execution.coverage.rollouts=[1]",
            "environment.options.backend.options.worker_command="
            + json.dumps([*command, "--resume-layout-cursor", "1"]),
        ],
    )
    robodojo.validate_config(restarted)
    (episode,) = _plan(restarted)
    assert episode.task.backend_metadata["case"]["case_id"] == "build_tower__standard__g1__l1"
    assert episode.initial_state_index == 1


@pytest.mark.parametrize(
    "field,value",
    [
        ("simulator_seed", 0),
        ("replan_steps", 50),
        ("rollouts_per_task", 6),
        ("episode_timeout_s", 3000),
    ],
)
def test_fast_profile_rejects_other_protocols(field, value):
    profile = yaml.safe_load(PROFILE.read_text())
    parse_robot_evaluation_profile(profile)
    profile[field] = value
    with pytest.raises(ConfigError):
        parse_robot_evaluation_profile(profile)


@pytest.mark.skipif(
    not (RUNS / "robodojo_fast5x50_direct_officialloop.yaml").is_file(),
    reason="Recipe is not part of every distribution",
)
def test_official_loop_is_a_separate_direct_only_diagnostic(official_loop_env):
    config = load_configured_robotics(RUNS / "robodojo_fast5x50_direct_officialloop.yaml")
    robodojo.validate_config(config)
    episodes = _plan(config)
    assert config.driver.type == "direct"
    assert config.evaluation_profile.profile_id == "robodojo_fast5x50_officialloop_v1"
    cases = [e.task.backend_metadata["case"] for e in episodes]
    specs = {spec["case_id"]: spec for spec in fast5x50.case_specs()}
    assert sorted(c["case_id"] for c in cases) == sorted(specs)
    assert all(dict(c, **specs[c["case_id"]]) == dict(c) for c in cases)
    assert {(e.prediction_horizon, e.replan_steps) for e in episodes} == {(50, 50)}
    for episode, case in zip(episodes, cases, strict=True):
        assert episode.initial_state_index == case["layout_id"]
        assert episode.rollout_index == case["rollout_index"]
    agent = load_configured_robotics(
        RUNS / "robodojo_fast10_agentic.yaml",
        overrides=[
            "evaluation_profile.profile_id=robodojo_fast5x50_officialloop_v1",
            "evaluation_profile.rollouts_per_task=50",
            "evaluation_profile.replan_steps=50",
        ],
    )
    with pytest.raises(ConfigError, match="Direct VLA check only"):
        robodojo.validate_config(agent)
    profile = yaml.safe_load(PROFILE.read_text())
    profile["profile_id"] = "robodojo_fast5x50_officialloop_v1"
    with pytest.raises(ConfigError):
        parse_robot_evaluation_profile(profile)


def test_agentic_recipe_follows_the_shared_settings(fast_env):
    from alphaapollo.reasoning.agents.external.agents.pi import PI_DEFAULT_COMPACTION

    config = load_configured_robotics(RUNS / "robodojo_fast10_agentic.yaml")
    robodojo.validate_config(config)
    runtime = config.runtimes["robot_agent"]
    assert runtime.type == "external" and runtime.options["agent"] == "pi"
    session = runtime.options["session"]
    assert session["context_limit"] == 131072
    assert session["thinking"] == "medium"
    assert session["sampling"] == {"temperature": 1, "top_p": 0.95, "seed": 0}
    assert (
        session["compaction"]
        == PI_DEFAULT_COMPACTION
        == {
            "enabled": True,
            "reserveTokens": 16384,
            "keepRecentTokens": 20000,
        }
    )
    assert config.driver.options["max_vla_actions"] == 15
    assert len(_plan(config)) == 10


def test_fast50_profile_pins_group1_ten_rollouts_and_decoding():
    profile = parse_robot_evaluation_profile(yaml.safe_load(FAST50_PROFILE.read_text()))
    assert profile.profile_id == "robodojo_fast50_v1"
    assert profile.simulator_seed == 1
    assert profile.rollouts_per_task == 10
    assert (profile.prediction_horizon, profile.replan_steps) == (50, 10)


@pytest.mark.parametrize(
    "field,value",
    [
        ("simulator_seed", 0),
        ("replan_steps", 50),
        ("rollouts_per_task", 2),
        ("rollouts_per_task", 6),
        ("episode_timeout_s", 3000),
    ],
)
def test_fast50_profile_rejects_other_protocols(field, value):
    profile = yaml.safe_load(FAST50_PROFILE.read_text())
    parse_robot_evaluation_profile(profile)
    profile[field] = value
    with pytest.raises(ConfigError):
        parse_robot_evaluation_profile(profile)


@pytest.mark.parametrize("layout", [5, 6, 7, 8, 9])
def test_fast50_profile_plans_agent_heldout_layouts(official_loop_env, layout):
    base = load_configured_robotics(RUNS / "robodojo_fast10_agentic.yaml")
    command = base.environment.options["backend"]["options"]["worker_command"]
    config = load_configured_robotics(
        RUNS / "robodojo_fast10_agentic.yaml",
        overrides=[
            "evaluation_profile.profile_id=robodojo_fast50_v1",
            "evaluation_profile.rollouts_per_task=10",
            "execution.coverage.tasks=[robodojo:20:cover_blocks]",
            f"execution.coverage.rollouts=[{layout}]",
            "environment.options.backend.options.worker_command="
            + json.dumps([*command, "--resume-layout-cursor", str(layout)]),
        ],
    )
    robodojo.validate_config(config)
    (episode,) = _plan(config)
    assert episode.profile_id == "robodojo_fast50_v1"
    assert episode.episode_timeout_s == 6000
    assert episode.rollout_index == layout
    assert episode.initial_state_index == layout
    assert (
        episode.task.backend_metadata["case"]["case_id"] == f"cover_blocks__standard__g1__l{layout}"
    )


def test_fast50_profile_composes_via_hydra_defaults_and_caps_rollout_ten(
    official_loop_env, tmp_path
):
    recipe = tmp_path / "fast50_agentic_check.yaml"
    recipe.write_text(
        yaml.safe_dump(
            {
                "hydra": {"searchpath": [f"file://{RUNS}"]},
                "defaults": [
                    "robodojo_fast10_agentic",
                    {
                        "override /domains/robotics/profiles"
                        "@evaluation_profile": "robodojo/fast50_v1"
                    },
                    "_self_",
                ],
                "evaluation_profile": {"episode_timeout_s": 6000},
                "execution": {
                    "coverage": {
                        "tasks": ["robodojo:20:cover_blocks"],
                        "rollouts": [10],
                    }
                },
            },
            sort_keys=False,
        )
    )
    config = load_configured_robotics(recipe)
    assert config.evaluation_profile.profile_id == "robodojo_fast50_v1"
    assert config.evaluation_profile.rollouts_per_task == 10
    assert config.evaluation_profile.episode_timeout_s == 6000
    robodojo.validate_config(config)
    with pytest.raises(ConfigError, match="rollouts_per_task"):
        _plan(config)


def test_fast100_profile_pins_group1_twenty_rollouts_and_decoding():
    profile = parse_robot_evaluation_profile(yaml.safe_load(FAST100_PROFILE.read_text()))
    assert profile.profile_id == "robodojo_fast100_v1"
    assert profile.simulator_seed == 1
    assert profile.rollouts_per_task == 20
    assert (profile.prediction_horizon, profile.replan_steps) == (50, 10)


@pytest.mark.parametrize("layout", [10, 14, 15, 19])
def test_fast100_profile_plans_unseen_confirmation_layouts(official_loop_env, layout):
    base = load_configured_robotics(RUNS / "robodojo_fast10_agentic.yaml")
    command = base.environment.options["backend"]["options"]["worker_command"]
    config = load_configured_robotics(
        RUNS / "robodojo_fast10_agentic.yaml",
        overrides=[
            "evaluation_profile.profile_id=robodojo_fast100_v1",
            "evaluation_profile.rollouts_per_task=20",
            "execution.coverage.tasks=[robodojo:20:cover_blocks]",
            f"execution.coverage.rollouts=[{layout}]",
            "environment.options.backend.options.worker_command="
            + json.dumps([*command, "--resume-layout-cursor", str(layout)]),
        ],
    )
    robodojo.validate_config(config)
    (episode,) = _plan(config)
    assert episode.profile_id == "robodojo_fast100_v1"
    assert episode.episode_timeout_s == 6000
    assert episode.rollout_index == layout
    assert episode.initial_state_index == layout
    assert (
        episode.task.backend_metadata["case"]["case_id"] == f"cover_blocks__standard__g1__l{layout}"
    )
