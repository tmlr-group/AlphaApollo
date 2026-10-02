"""Opt-in CPU integration with a caller-provided official AppWorld installation.

Scripted public actions check transport/state/scoring, not agent task-solving quality.
No solution or private ground-truth content is read by the caller.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from alphaapollo.common.environment import EnvironmentContext
from alphaapollo.common.environment.appworld import APPWORLD_VERSION, AppWorldEnvironment


@pytest.mark.parametrize("task_id,split", [("82e2fac_1", "train"), ("50e1ac9_1", "dev")])
def test_live_official_multiturn_and_scoring(tmp_path: Path, task_id: str, split: str) -> None:
    source_root = os.environ.get("APOLLO_APPWORLD_TEST_ROOT")
    python = os.environ.get("APOLLO_APPWORLD_TEST_PYTHON")
    if not source_root or not python:
        pytest.skip("requires an installed AppWorld interpreter and existing official data")
    # Reuse immutable data; never write another experiment's mutable workspace.
    (tmp_path / "data").symlink_to(Path(source_root) / "data", target_is_directory=True)
    environment = AppWorldEnvironment(
        root=tmp_path,
        python_executable=python,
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
        official = final.metadata["official_evaluation"]
        assert isinstance(official["success"], bool)
        assert isinstance(official["num_tests"], int) and official["num_tests"] > 0
        assert official["pass_count"] + official["fail_count"] == official["num_tests"]
        assert final.reward == float(official["success"])
    finally:
        environment.close()
        environment.close()
