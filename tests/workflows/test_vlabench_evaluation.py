"""Prepare → compose → plan → Direct driver → real harness subclass, with fake physics."""

import json
from pathlib import Path

import pytest

import alphaapollo.common.generation.vla as vla_module
from alphaapollo.common.execution.robotics.backends.vlabench import VLABenchBackend
from alphaapollo.data_preprocess.robotics import prepare_vlabench
from alphaapollo.workflows._robotics import backends
from alphaapollo.workflows._robotics.config import evaluation_profile_digest
from alphaapollo.workflows._robotics.config import parse_robotics_run_config as parse_run_config
from alphaapollo.workflows._robotics.resources import validate_composition_config
from alphaapollo.workflows.config import compose_config_mapping
from alphaapollo.workflows.data import load_prepared_inputs
from alphaapollo.workflows.robotics import build_robotics_episode_plan
from alphaapollo.workflows.robotics import main as run_cli
from tests.common.execution.robotics.test_vlabench_harness import Environment
from tests.common.generation.vla.test_vlabench_openpi import Policy
from tests.data_preprocess.robotics.test_prepare_vlabench import track_source


@pytest.fixture
def config_path(tmp_path, monkeypatch):
    source = track_source(tmp_path / "source")
    monkeypatch.setattr(prepare_vlabench, "verify_checkout", lambda path: None)
    prepared = prepare_vlabench.prepare(source_root=source, output_root=tmp_path / "data")
    for name, value in {
        "ALPHAAPOLLO_VLABENCH_DATASET": str(prepared.root),
        "ALPHAAPOLLO_ROBOTICS_ARTIFACT_ROOT": str(tmp_path / "artifacts"),
        "ALPHAAPOLLO_ROBOTICS_RUN_DIR": str(tmp_path / "run"),
        "ALPHAAPOLLO_OPENPI_CHECKPOINT_ID": "test/pi0",
    }.items():
        monkeypatch.setenv(name, value)
    return Path("examples/robotics/configs/runs/vlabench_openpi_pi0_direct.yaml")


def test_example_composes_and_plans_five_hundred_configured_episodes(config_path):
    raw = compose_config_mapping(config_path)
    raw["execution"]["coverage"]["rollouts"] = "all"
    config = parse_run_config(raw, base_dir=config_path.parent.resolve())
    assert config.evaluation_profile.numpy_seed is None
    validate_composition_config(config)
    inputs = load_prepared_inputs(config)
    plan = build_robotics_episode_plan(config, inputs, driver_identity="test")
    assert len(plan) == 500
    assert plan[0].initial_state_index == 0 and plan[-1].initial_state_index == 49
    assert {episode.policy_horizon for episode in plan} == {250}


def test_unseeded_profile_keeps_a_distinct_identity(config_path):
    from dataclasses import replace

    raw = compose_config_mapping(config_path)
    profile = parse_run_config(raw, base_dir=config_path.parent.resolve()).evaluation_profile
    assert profile.to_dict()["numpy_seed"] is None
    # A custom profile can deliberately seed NumPy; it must not reuse the
    # identity of a run that preserves the native process stream.
    custom = replace(profile, profile_id="vlabench_custom", numpy_seed=7)
    assert evaluation_profile_digest(profile) != evaluation_profile_digest(custom)


def test_direct_cli_uses_live_instruction_and_harness_through_shared_evaluator(
    config_path, tmp_path, monkeypatch
):
    pytest.importorskip("vla_eval")
    pytest.importorskip(
        "openpi_client.image_tools",
        reason="The native OpenPI client requires its supported NumPy<2 environment.",
    )
    from alphaapollo.common.execution.robotics.backends.vlabench.protocol import Benchmark

    policies, environments, applied_seeds = [], [], []
    monkeypatch.setattr(
        "alphaapollo.reasoning.robotics.evaluator._seed_numpy", applied_seeds.append
    )

    class Client(Policy):
        def __init__(self, **kwargs):
            super().__init__()
            assert kwargs["expected"]["policy_config"] == "pi0_ft_vlabench_primitive"
            policies.append(self)
            self.closed = False

        def close(self):
            self.closed = True

    def make_env(name, **options):
        env = Environment()
        step = env.step

        def successful_step(values):
            result = step(values)
            env.succeed = True
            return result

        env.step = successful_step
        environments.append(env)
        return env

    def backend_factory(value, *, artifact_store, **kwargs):
        return VLABenchBackend(
            artifact_store=artifact_store,
            factory=lambda: Benchmark(environment_factory=make_env),
            episode_loader=lambda task, index: {
                "name": "select_0",
                "horizon": 250,
                "episode_config": {},
            },
        )

    monkeypatch.setattr(vla_module, "OpenPIClientPolicy", Client)
    monkeypatch.setattr(backends, "_vlabench_robot_backend", backend_factory)
    assert (
        run_cli(
            [
                "--config",
                str(config_path),
                "--set",
                'execution.coverage.tasks=["track_1_in_distribution:0:select_0"]',
                "--quiet",
            ]
        )
        == 0
    )
    assert len(policies) == len(environments) == 1
    assert applied_seeds == []
    assert policies[0].inputs["prompt"] == "pick up the apple"
    assert policies[0].closed and environments[0].closed
    assert environments[0].steps == 1
    reports = list((tmp_path / "run/episodes").glob("*/result.json"))
    assert len(reports) == 1
    result = json.loads(reports[0].read_text())
    assert result["correct"] is True
    assert result["termination_reason"] == "task_success"


def test_formal_scope_is_rejected_before_resources_start(config_path):
    raw = compose_config_mapping(config_path)
    raw["execution"]["scope"] = "formal"
    with pytest.raises(ValueError, match="formal"):
        config = parse_run_config(raw, base_dir=config_path.parent.resolve())
        validate_composition_config(config)
