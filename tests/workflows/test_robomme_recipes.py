"""Compose real RoboMME leaves and the argv emitted by their shell entrypoint."""

from __future__ import annotations

import os
import shlex
import subprocess
from pathlib import Path

import pytest
import yaml

from alphaapollo.workflows.config import compose_config_mapping, parse_run_config
from alphaapollo.workflows.resources import validate_composition_config
from alphaapollo.workflows.run import _apply_override

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "examples/robotics/run_robomme.sh"
RUNS = ROOT / "examples/robotics/configs/runs"
LEAVES = {
    "direct": "robomme_mme_direct",
    "alphaapollo": "robomme_mme_agentic",
    "pi": "robomme_mme_pi_agentic",
}
TOOLS = {"vla_act", "finish", "view_env_state", "review_history", "inspect_image"}


@pytest.fixture
def environment(tmp_path, monkeypatch):
    build = tmp_path / "prepared build"
    for half in ("public", "private"):
        (build / half).mkdir(parents=True)
        for suffix in ("parquet", "jsonl"):
            (build / half / f"test.{suffix}").touch()
    (build / "manifest.json").write_text("{}")
    values = {
        "ALPHAAPOLLO_ROBOMME_DATASET": str(build),
        "ALPHAAPOLLO_ROBOTICS_ARTIFACT_ROOT": str(tmp_path / "artifacts"),
        "ALPHAAPOLLO_ROBOTICS_RUN_DIR": str(tmp_path / "run"),
        "ALPHAAPOLLO_ROBOMME_ENDPOINT": "http://127.0.0.1:8181",
        "ALPHAAPOLLO_AGENT_BASE_URL": "http://127.0.0.1:8081/v1",
        "ALPHAAPOLLO_AGENT_MODEL": "test-model",
        "ALPHAAPOLLO_PI_PROVIDER": "test-provider",
        "ALPHAAPOLLO_AGENT_API_KEY": "SECRET-CANARY",
    }
    for key, value in values.items():
        monkeypatch.setenv(key, value)
    return {**os.environ, **values}


@pytest.mark.parametrize("driver", LEAVES)
def test_shipped_recipes_pass_preflight_with_full_800_diagnostic_coverage(environment, driver):
    configuration = parse_run_config(compose_config_mapping(RUNS / f"{LEAVES[driver]}.yaml"))
    validate_composition_config(configuration)
    assert configuration.execution.scope == "diagnostic"
    assert configuration.execution.coverage.tasks == "all"
    assert configuration.execution.coverage.rollouts == "all"
    profile = configuration.evaluation_profile
    assert profile.benchmark == "robomme"
    assert sum(suite.task_count for suite in profile.suites) * profile.rollouts_per_task == 800
    assert (profile.prediction_horizon, profile.replan_steps, profile.settling_steps) == (20, 16, 0)
    backend = configuration.environment.options["backend"]
    assert backend["type"] == "remote" and backend["options"]["version"] == 2
    assert backend["options"]["endpoint"] == environment["ALPHAAPOLLO_ROBOMME_ENDPOINT"]
    expected = configuration.deployment.options["expected"]
    assert expected["checkpoint_identity_verified"] is True
    assert expected["model_type"] == "mme_vla_suite"
    assert configuration.deployment.options["lifecycle"] == "external"
    if driver != "direct":
        assert set(configuration.runtimes["robot_agent"].options["tools"]) == TOOLS
        assert configuration.driver.options["max_vla_actions"] == 16
        assert "conditioning history" in configuration.driver.options["system_prompt"]


@pytest.mark.parametrize("driver", LEAVES)
def test_emitted_subset_command_composes_and_validates_without_services(environment, driver):
    completed = subprocess.run(
        [
            "bash",
            str(SCRIPT),
            "--driver",
            driver,
            "--task",
            "counting:0:PickXtimes",
            "--rollout",
            "0",
            "--rollout",
            "49",
            "--dataset-format",
            "jsonl",
            "--mme-port",
            "8012",
            "--dry-run",
        ],
        env=environment,
        text=True,
        capture_output=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert "SECRET-CANARY" not in completed.stdout + completed.stderr
    argv = shlex.split(completed.stdout)
    raw = compose_config_mapping(argv[argv.index("--config") + 1])
    for index, item in enumerate(argv):
        if item == "--set":
            _apply_override(raw, argv[index + 1])
    configuration = parse_run_config(raw)
    validate_composition_config(configuration)
    assert configuration.execution.coverage.tasks == ("counting:0:PickXtimes",)
    assert configuration.execution.coverage.suites == ("counting",)
    assert configuration.execution.coverage.rollouts == (0, 49)
    assert configuration.dataset.path.name == "test.jsonl"
    assert configuration.deployment.options["port"] == 8012


def test_native_backend_group_is_explicit_and_valid(environment):
    raw = compose_config_mapping(RUNS / "robomme_mme_direct.yaml")
    native = yaml.safe_load(
        (ROOT / "alphaapollo/configs/environment/robotics/robomme.yaml").read_text()
    )
    raw["environment"]["options"]["backend"] = native["options"]["backend"]
    validate_composition_config(parse_run_config(raw))


@pytest.mark.parametrize(
    "args",
    [
        ["--driver", "unknown"],
        ["--rollout", "50"],
        ["--task", 'counting:0:bad"value'],
        ["--suite", "libero"],
        ["--mme-port", "0"],
        ["--formal"],
    ],
)
def test_invalid_options_fail_before_any_service_call(environment, args):
    completed = subprocess.run(
        ["bash", str(SCRIPT), *args, "--dry-run"],
        env=environment,
        text=True,
        capture_output=True,
        check=False,
    )
    assert completed.returncode == 2 and completed.stdout == ""


def test_direct_does_not_require_agent_credentials(environment):
    for key in ("ALPHAAPOLLO_AGENT_MODEL", "ALPHAAPOLLO_AGENT_BASE_URL", "ALPHAAPOLLO_PI_PROVIDER"):
        environment.pop(key)
    completed = subprocess.run(
        ["bash", str(SCRIPT), "--dry-run"],
        env=environment,
        text=True,
        capture_output=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert "robomme_mme_direct.yaml" in completed.stdout
