from __future__ import annotations

import importlib.resources
from pathlib import Path

import pytest

import alphaapollo.workflows._robotics.config as workflow_config
from alphaapollo.workflows._robotics.config import load_robotics_run_config as load_run_config
from alphaapollo.workflows._robotics.config import parse_robotics_run_config as parse_run_config
from alphaapollo.workflows.config import (
    ConfigError,
    compose_config_mapping,
)

REPOSITORY_ROOT = Path(__file__).parents[2]
PRESETS = REPOSITORY_ROOT / "alphaapollo" / "configs" / "preset"
EXAMPLE_CONFIGS = REPOSITORY_ROOT / "examples" / "aime" / "configs"
EXAMPLE_YAMLS = sorted(EXAMPLE_CONFIGS.glob("*.yaml"))


def _robot_profile_mapping() -> dict[str, object]:
    return {
        "profile_id": "test_profile_v1",
        "authority_revision": "authority",
        "benchmark": "test_benchmark",
        "benchmark_revision": "benchmark",
        "rollouts_per_task": 2,
        "numpy_seed": 7,
        "simulator_seed": 7,
        "simulator_seed_scope": "task_environment",
        "camera_height": 256,
        "camera_width": 256,
        "settling_action": [0.0] * 7,
        "settling_steps": 1,
        "prediction_horizon": 2,
        "replan_steps": 1,
        "invalid_episode_retries": 0,
        "initial_state_selection": "rollout_index_mod_available",
        "success_metric": "backend_task_success",
        "suites": [{"name": "suite", "task_count": 1, "policy_horizon": 10}],
    }


def _robot_run_mapping(driver_type: str = "fake") -> dict[str, object]:
    deployment = None
    runtimes: dict[str, object] = {}
    driver_options: dict[str, object] = {}
    if driver_type == "fake":
        driver_options["identity"] = "fake-v1"
    else:
        deployment = {"type": "openpi", "options": {}}
    if driver_type == "agent":
        driver_options["runtime"] = "agent"
        runtimes["agent"] = {"type": "alphaapollo", "options": {}}
    return {
        "version": 2,
        "workflow": None,
        "dataset": {"path": "data.jsonl"},
        "runtimes": runtimes,
        "verifiers": {},
        "environment": {"type": "robotics", "options": {}},
        "deployment": deployment,
        "driver": {"type": driver_type, "options": driver_options},
        "output": {"directory": "out"},
        "execution": {
            "scope": "diagnostic",
            "run_id": "run",
            "coverage": {"suites": ["suite"], "tasks": "all", "rollouts": "all"},
        },
        "scoring": {"type": "robotics_episode"},
        "evaluation_profile": _robot_profile_mapping(),
    }


_PACKAGED_ROBOT_RUN_YAML = """
defaults:
  - robotics/profiles/libero@evaluation_profile: openpi_pi05_v1
  - _self_
version: 2
workflow: null
dataset: {path: data.jsonl}
runtimes: {}
verifiers: {}
environment:
  type: robotics
  options:
    backend:
      type: fake
      options:
        initial_observation: {state: {}}
deployment: null
driver: {type: fake, options: {identity: fake-v1, stop_reason: completed}}
output: {directory: out}
execution:
  scope: diagnostic
  run_id: packaged-profile
  coverage: {suites: [libero_spatial], tasks: all, rollouts: all}
scoring: {type: robotics_episode}
"""


@pytest.mark.parametrize(
    "resource,profile_id,benchmark",
    [
        ("libero/openpi_pi05_v1", "openpi_pi05_libero_v1", "libero"),
        ("libero/libero_lifelong_v1", "libero_lifelong_v1", "libero"),
        ("liberopro_native_v1", "liberopro_native_v1", "liberopro"),
        ("robocasa/robocasa365_v1", "robocasa365_v1", "robocasa"),
    ],
)
def test_packaged_robot_evaluation_profile_composes_from_nested_group(
    tmp_path: Path, resource: str, profile_id: str, benchmark: str
) -> None:
    source = tmp_path / "run.yaml"
    source.write_text(
        _PACKAGED_ROBOT_RUN_YAML.replace(
            "robotics/profiles/libero@evaluation_profile: openpi_pi05_v1",
            f"robotics/profiles@evaluation_profile: {resource}",
        ),
        encoding="utf-8",
    )

    config = load_run_config(source)

    assert config.workflow is None
    assert config.evaluation_profile is not None
    assert config.evaluation_profile.profile_id == profile_id
    assert config.evaluation_profile.benchmark == benchmark
    assert config.evaluation_profile.task_order_index == 0
    assert config.evaluation_profile.camera_height == 256
    assert config.evaluation_profile.camera_width == 256
    assert workflow_config.is_canonical_robot_evaluation_profile(config.evaluation_profile)
    packaged = importlib.resources.files("alphaapollo.configs").joinpath(
        f"robotics/profiles/{resource}.yaml"
    )
    assert packaged.is_file()


def test_reserved_robot_profile_rejects_a_post_composition_override(tmp_path: Path) -> None:
    source = tmp_path / "run.yaml"
    source.write_text(_PACKAGED_ROBOT_RUN_YAML, encoding="utf-8")
    raw = compose_config_mapping(source)
    profile = raw["evaluation_profile"]
    assert isinstance(profile, dict)
    profile["rollouts_per_task"] = 1

    with pytest.raises(ConfigError, match="reserved for the packaged Profile"):
        parse_run_config(raw, base_dir=tmp_path)


def test_reserved_robot_profile_rejects_a_local_hydra_shadow(tmp_path: Path) -> None:
    source = tmp_path / "run.yaml"
    source.write_text(_PACKAGED_ROBOT_RUN_YAML, encoding="utf-8")
    shadow = tmp_path / "robotics" / "profiles" / "libero" / "openpi_pi05_v1.yaml"
    shadow.parent.mkdir(parents=True)
    packaged = (
        REPOSITORY_ROOT
        / "alphaapollo"
        / "configs"
        / "robotics"
        / "profiles"
        / "libero"
        / "openpi_pi05_v1.yaml"
    )
    shadow.write_text(
        packaged.read_text(encoding="utf-8").replace(
            "rollouts_per_task: 50", "rollouts_per_task: 1"
        ),
        encoding="utf-8",
    )

    with pytest.raises(ConfigError, match="reserved for the packaged Profile"):
        load_run_config(source)


def test_robotics_execution_rejects_workflow_sampling_fields(tmp_path: Path) -> None:
    raw = _robot_run_mapping()
    raw["execution"]["samples"] = 2
    with pytest.raises(ConfigError, match="unknown run.execution keys"):
        parse_run_config(raw, base_dir=tmp_path)


@pytest.mark.parametrize("scope", ["diagnostic", "formal"])
def test_robotics_execution_requires_an_explicit_valid_scope(
    tmp_path: Path,
    scope: str,
) -> None:
    raw = _robot_run_mapping()
    execution = raw["execution"]
    execution["scope"] = scope

    config = parse_run_config(raw, base_dir=tmp_path)

    assert config.execution.scope == scope


@pytest.mark.parametrize("scope", [None, "", "preview"])
def test_robotics_execution_rejects_missing_or_unknown_scope(
    tmp_path: Path,
    scope: str | None,
) -> None:
    raw = _robot_run_mapping()
    execution = raw["execution"]
    if scope is None:
        execution.pop("scope")
    else:
        execution["scope"] = scope

    with pytest.raises(ConfigError, match="requires scope='diagnostic' or 'formal'"):
        parse_run_config(raw, base_dir=tmp_path)


@pytest.mark.parametrize(
    "driver_type,changes,match",
    [
        ("fake", {"verifiers": {"unused": {"type": "fake"}}}, r"requires verifiers: \{\}"),
        ("fake", {"runtimes": {"unused": {"type": "fake"}}}, "fake driver requires runtimes"),
        ("direct", {"runtimes": {"unused": {"type": "fake"}}}, "direct driver requires runtimes"),
        ("fake", {"deployment": {"type": "openpi"}}, "fake driver rejects deployment"),
        ("direct", {"deployment": None}, "direct driver requires deployment"),
        ("agent", {"runtimes": {}}, "runtimes to contain exactly"),
        (
            "agent",
            {"runtimes": {"agent": {"type": "alphaapollo"}, "unused": {"type": "fake"}}},
            "runtimes to contain exactly",
        ),
        ("custom", {}, "driver.type must be 'fake', 'direct', or 'agent'"),
    ],
)
def test_robotics_driver_rejects_incompatible_resources(tmp_path, driver_type, changes, match):
    raw = _robot_run_mapping(driver_type)
    raw.update(changes)
    with pytest.raises(ConfigError, match=match):
        parse_run_config(raw, base_dir=tmp_path)
