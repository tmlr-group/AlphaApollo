"""Opt-in CPU integration with a caller-provided official AppWorld installation.

Scripted public actions check transport/state/scoring, not agent task-solving quality.
No solution or private ground-truth content is read by the caller.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from alphaapollo.tool_execution.environments import EnvironmentContext
from alphaapollo.tool_execution.environments.appworld import (
    APPWORLD_VERSION,
    AppWorldEnvironment,
    AppWorldSidecarError,
)


@pytest.fixture
def appworld_python(tmp_path: Path) -> str:
    source_root = os.environ.get("APOLLO_APPWORLD_TEST_ROOT")
    python = os.environ.get("APOLLO_APPWORLD_TEST_PYTHON")
    if not source_root or not python:
        pytest.skip("requires an installed AppWorld interpreter and existing official data")
    # Reuse immutable data; never write another experiment's mutable workspace.
    (tmp_path / "data").symlink_to(Path(source_root) / "data", target_is_directory=True)
    return python


def _assert_sidecar_exited(environment: AppWorldEnvironment) -> None:
    assert environment._sidecar is not None
    process = environment._sidecar._process
    assert process is not None and process.poll() is not None


@pytest.mark.parametrize("task_id,split", [("82e2fac_1", "train"), ("50e1ac9_1", "dev")])
def test_live_official_multiturn_and_scoring(
    tmp_path: Path, appworld_python: str, task_id: str, split: str
) -> None:
    environment = AppWorldEnvironment(
        root=tmp_path,
        python_executable=appworld_python,
        experiment_prefix="apollo-integration",
        max_steps=3,
    )
    try:
        initial = environment.init(
            EnvironmentContext(
                session_id=task_id,
                actor="solver",
                task_id=task_id,
                seed=7,
                metadata={"split": split},
            )
        )
        assert initial.metadata["appworld_version"] == APPWORLD_VERSION
        first = environment.step("counter = 41\nprint(counter)")
        assert not first.done and "41" in first.observation
        second = environment.step("print(counter + 1)")
        assert not second.done and "42" in second.observation
        final = environment.step("apis.supervisor.complete_task()")
        assert final.done and final.env_action_valid
        assert final.termination_reason == "task_completed"
        assert final.previous_observation == second.observation
        assert (
            final.metadata["appworld_experiment_name"]
            == initial.metadata["appworld_experiment_name"]
        )
        official = final.metadata["official_evaluation"]
        assert isinstance(official["success"], bool)
        assert isinstance(official["num_tests"], int) and official["num_tests"] > 0
        assert official["pass_count"] + official["fail_count"] == official["num_tests"]
        assert final.reward == float(official["success"])
    finally:
        environment.close()
        environment.close()
        _assert_sidecar_exited(environment)


@pytest.mark.parametrize("second_seed", [7, 11])
def test_live_overlapping_episodes_keep_repl_logs_and_evaluation_isolated(
    tmp_path: Path, appworld_python: str, second_seed: int
) -> None:
    task_id = "82e2fac_1"
    environments = [
        AppWorldEnvironment(
            root=tmp_path,
            python_executable=appworld_python,
            experiment_prefix="apollo-concurrent",
            max_steps=3,
        )
        for _ in range(2)
    ]
    first, second = environments

    def context(seed: int) -> EnvironmentContext:
        return EnvironmentContext(
            session_id=f"{task_id}:branch-0:solve:iteration-1",
            actor="solver",
            task_id=task_id,
            seed=seed,
            metadata={"split": "train"},
        )

    def logs(experiment: str) -> Path:
        return tmp_path / "experiments" / "outputs" / experiment / "tasks" / task_id / "logs"

    try:
        first_init = first.init(context(7))
        first_name = first_init.metadata["appworld_experiment_name"]
        first.step("counter = 41\nprint('FIRST_EPISODE_ONLY')")
        first_log = logs(first_name) / "environment_io.md"
        original_log = first_log.read_text()
        assert "FIRST_EPISODE_ONLY" in original_log

        second_init = second.init(context(second_seed))
        second_name = second_init.metadata["appworld_experiment_name"]
        assert second_name != first_name
        assert first_log.read_text() == original_log
        second.step("counter = 99\nprint('SECOND_EPISODE_ONLY')")
        with ThreadPoolExecutor(max_workers=2) as executor:
            observations = list(
                executor.map(
                    lambda environment: environment.step("print(counter + 1)"), environments
                )
            )
            finals = list(
                executor.map(
                    lambda environment: environment.step("apis.supervisor.complete_task()"),
                    environments,
                )
            )
        assert [turn.observation.strip() for turn in observations] == ["42", "100"]
        for index, (name, marker, other_marker) in enumerate(
            [
                (first_name, "FIRST_EPISODE_ONLY", "SECOND_EPISODE_ONLY"),
                (second_name, "SECOND_EPISODE_ONLY", "FIRST_EPISODE_ONLY"),
            ]
        ):
            log = (logs(name) / "environment_io.md").read_text()
            assert marker in log and other_marker not in log
            terminal = finals[index]
            assert terminal.done and terminal.termination_reason == "task_completed"
            assert terminal.previous_observation == observations[index].observation
            assert terminal.metadata["appworld_experiment_name"] == name
            official = terminal.metadata["official_evaluation"]
            assert official["num_tests"] > 0
            assert terminal.reward == float(official["success"])
    finally:
        for environment in environments:
            environment.close()
            environment.close()
        for environment in environments:
            _assert_sidecar_exited(environment)


def test_live_failed_initialization_closes_the_sidecar(
    tmp_path: Path, appworld_python: str
) -> None:
    environment = AppWorldEnvironment(
        root=tmp_path,
        python_executable=appworld_python,
        experiment_prefix="apollo-failed-init",
    )
    try:
        with pytest.raises(AppWorldSidecarError, match="initialize.*failed"):
            environment.init(
                EnvironmentContext(
                    session_id="missing-task",
                    actor="solver",
                    task_id="missing-review-task",
                    metadata={"split": "train"},
                )
            )
        _assert_sidecar_exited(environment)
    finally:
        environment.close()
