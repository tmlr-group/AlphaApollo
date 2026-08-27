"""Configuration and registration tests for the unified Math entry point."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from alphaapollo.reasoning.runtime.external_agent_runtime import workflow_workspace_path
from alphaapollo.reasoning.verification import (
    Verifier,
    available_custom_verifiers,
    create_custom_verifier,
)
from alphaapollo.workflows.resources import validate_composition_config
from examples.math.main import TASKS, _display_path, configured_run
from examples.math.registry import (
    MATH_VERIFIERS,
    discover_math_tasks,
    register_math_verifiers,
)
from examples.math.verifier_support import (
    FeedbackVerifierConfig,
    candidate_process_environment,
)


def test_every_math_verifier_is_explicitly_registered() -> None:
    register_math_verifiers()

    assert set(MATH_VERIFIERS) == {task.verifier_name for task in TASKS.values()}
    assert set(MATH_VERIFIERS) <= set(available_custom_verifiers())


def test_math_task_is_discovered_from_its_local_manifest(tmp_path: Path) -> None:
    task_root = tmp_path / "sample_task"
    shutil.copytree(TASKS["jobshop"].root, task_root)
    (task_root / "task.json").write_text(
        json.dumps(
            {
                "version": 1,
                "name": "sample-task",
                "replay_bundle": "sample-replay",
            }
        ),
        encoding="utf-8",
    )
    config_path = task_root / "config.yaml"
    config_path.write_text(
        config_path.read_text(encoding="utf-8").replace("math.jobshop", "math.sample_task"),
        encoding="utf-8",
    )

    discovered = discover_math_tasks(tmp_path)

    assert tuple(discovered) == ("sample-task",)
    assert discovered["sample-task"].input_id == "flexible-job-shop-scheduling"
    assert discovered["sample-task"].verifier_name == "math.sample_task"


def test_math_task_manifest_rejects_unknown_fields(tmp_path: Path) -> None:
    task_root = tmp_path / "unsafe_task"
    task_root.mkdir()
    (task_root / "task.json").write_text(
        json.dumps(
            {
                "version": 1,
                "name": "unsafe-task",
                "replay_bundle": "unsafe-task",
                "verifier_module": "arbitrary.module",
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="unknown keys.*verifier_module"):
        discover_math_tasks(tmp_path)


def test_math_task_manifest_rejects_an_incomplete_package(tmp_path: Path) -> None:
    task_root = tmp_path / "incomplete_task"
    task_root.mkdir()
    (task_root / "task.json").write_text(
        json.dumps(
            {
                "version": 1,
                "name": "incomplete-task",
                "replay_bundle": "incomplete-task",
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="missing required files"):
        discover_math_tasks(tmp_path)


def test_math_task_rejects_a_verifier_outside_its_owned_namespace(tmp_path: Path) -> None:
    task_root = tmp_path / "jobshop"
    shutil.copytree(TASKS["jobshop"].root, task_root)
    config_path = task_root / "config.yaml"
    config_path.write_text(
        config_path.read_text(encoding="utf-8").replace("math.jobshop", "external.provider"),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="custom Verifier name must be 'math.jobshop'"):
        discover_math_tasks(tmp_path)


@pytest.mark.parametrize("task_name", tuple(TASKS))
def test_full_math_run_configs_use_native_reused_workspaces_and_custom_verifiers(
    tmp_path: Path,
    task_name: str,
) -> None:
    register_math_verifiers()
    task = TASKS[task_name]
    run_root = tmp_path / task_name
    config = configured_run(
        task,
        run_root=run_root,
        model=None,
        agent_timeout_s=30.0,
        verifier_timeout_s=15.0,
        keep_workspaces=False,
    )

    validate_composition_config(config)
    runtime = config.runtimes["solver"]
    assert runtime.type == "external"
    assert runtime.options["reuse_workspace"] is True
    assert runtime.options["keep_workspaces"] is False
    verifier = config.verifiers[task.verifier_key]
    assert verifier.type == "custom"
    custom_config = verifier.options["config"]
    assert custom_config["workspace"] == str(
        workflow_workspace_path(
            run_root / "workspaces",
            workflow_name=config.workflow.name,
            input_id=task.input_id,
            branch_index=0,
        )
    )
    assert custom_config["round_budget"] in {8, 10, 12}
    assert custom_config["timeout_s"] == 15.0
    assert config.output.directory == run_root / "apollo"


def test_display_path_accepts_publish_targets_outside_the_repository(tmp_path: Path) -> None:
    target = tmp_path / "run-data.js"

    assert _display_path(target) == str(target)


@pytest.mark.parametrize(
    ("task_name", "scaffold", "version"),
    (
        ("steiner", "optimizer.py", "round-00-scaffold.py"),
        ("robot-routing", "planner.py", "round-00-scaffold.py"),
        ("non-obtuse-mesh", "optimizer.py", "round-00-scaffold.py"),
        ("jobshop", "scheduler.py", "round-00-scaffold.py"),
        ("cgal-remeshing", "strategy.json", "round-00-scaffold.json"),
    ),
)
def test_every_math_factory_initializes_its_isolated_workspace(
    tmp_path: Path,
    task_name: str,
    scaffold: str,
    version: str,
) -> None:
    register_math_verifiers()
    task = TASKS[task_name]
    config = configured_run(
        task,
        run_root=tmp_path / task_name,
        model=None,
        agent_timeout_s=None,
        verifier_timeout_s=None,
        keep_workspaces=False,
    )
    resource = config.verifiers[task.verifier_key]
    options = resource.options
    custom_config = options["config"]

    verifier = create_custom_verifier(options["name"], custom_config)
    assert isinstance(verifier, Verifier)
    assert (Path(custom_config["workspace"]) / scaffold).is_file()
    assert (Path(custom_config["algorithm_versions"]) / version).is_file()


def test_math_verifier_config_rejects_unknown_keys() -> None:
    with pytest.raises(ValueError, match="unknown keys"):
        FeedbackVerifierConfig.from_mapping(
            {
                "suite": "suite.json",
                "workspace": "workspace",
                "algorithm_versions": "versions",
                "round_budget": 1,
                "timeout_s": 1,
                "unexpected": True,
            }
        )


def test_candidate_environment_does_not_forward_credentials(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("EXAMPLE_API_KEY", "secret")

    environment = candidate_process_environment(tmp_path)

    assert "EXAMPLE_API_KEY" not in environment
    assert environment["PWD"] == str(tmp_path)
    assert environment["PYTHONHASHSEED"] == "0"


def test_math_factory_refuses_to_overwrite_an_existing_run_workspace(tmp_path: Path) -> None:
    register_math_verifiers()
    task = TASKS["jobshop"]
    config = configured_run(
        task,
        run_root=tmp_path / task.name,
        model=None,
        agent_timeout_s=None,
        verifier_timeout_s=None,
        keep_workspaces=False,
    )
    options = config.verifiers[task.verifier_key].options

    create_custom_verifier(options["name"], options["config"])
    with pytest.raises(FileExistsError):
        create_custom_verifier(options["name"], options["config"])
