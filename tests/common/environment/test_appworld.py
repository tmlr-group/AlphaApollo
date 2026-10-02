"""Contract and lifecycle tests for the isolated AppWorld environment."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from alphaapollo.common.environment import EnvironmentContext, available_environments
from alphaapollo.common.environment.appworld import (
    APPWORLD_VERSION,
    AppWorldEnvironment,
    AppWorldSidecarError,
    extract_python_action,
)


class _FakeSidecar:
    version = APPWORLD_VERSION

    def __init__(
        self,
        *,
        outputs: list[str] | None = None,
        completed: list[bool] | None = None,
        evaluation: dict[str, Any] | None = None,
        execute_error: Exception | None = None,
    ) -> None:
        self.outputs = list(outputs or ["ok"])
        self.completed = list(completed or [False])
        self.evaluation = evaluation or {
            "success": False,
            "difficulty": 2,
            "num_tests": 1,
            "passes": [],
            "failures": [{"requirement": "finish the task", "trace": "SECRET"}],
        }
        self.execute_error = execute_error
        self.started = 0
        self.closed = 0
        self.initialized: list[dict[str, Any]] = []
        self.actions: list[str] = []

    def start(self) -> None:
        self.started += 1

    def initialize(self, **kwargs: Any) -> dict[str, Any]:
        self.initialized.append(kwargs)
        return {"instruction": "Send the requested playlist.", "datetime": "2026-01-01"}

    def execute(self, code: str) -> str:
        if self.execute_error is not None:
            raise self.execute_error
        self.actions.append(code)
        return self.outputs.pop(0)

    def task_completed(self) -> bool:
        return self.completed.pop(0)

    def evaluate(self) -> dict[str, Any]:
        return dict(self.evaluation)

    def close(self) -> None:
        self.closed += 1


def _environment(tmp_path: Path, sidecar: _FakeSidecar, **kwargs: Any) -> AppWorldEnvironment:
    return AppWorldEnvironment(
        root=tmp_path,
        python_executable=sys.executable,
        experiment_prefix="test",
        sidecar_factory=lambda: sidecar,
        **kwargs,
    )


def _context(*, split: str = "train") -> EnvironmentContext:
    return EnvironmentContext(
        session_id="appworld/session 1",
        actor="solver",
        task_id="task-1",
        seed=7,
        metadata={"split": split},
    )


def test_registry_exposes_appworld_without_importing_the_optional_package() -> None:
    assert "appworld" in available_environments()
    assert "appworld" not in sys.modules


@pytest.mark.parametrize(
    ("response", "expected", "valid"),
    [
        ("print('plain')", "print('plain')", True),
        ("```python\nprint(1)\n```", "print(1)", True),
        ("```py\na = 1\n```\n```\nprint(a)\n```", "a = 1\n\nprint(a)", True),
        ("```javascript\nconsole.log(1)\n```", "", False),
        ("", "", False),
    ],
)
def test_extract_python_action(response: str, expected: str, valid: bool) -> None:
    assert extract_python_action(response) == (expected, valid)


def test_multiturn_state_and_official_success_are_projected(tmp_path: Path) -> None:
    sidecar = _FakeSidecar(
        outputs=["first output", "done"],
        completed=[False, True],
        evaluation={
            "success": True,
            "difficulty": 3,
            "num_tests": 1,
            "passes": [{"requirement": "playlist sent", "label": "no_op_fail"}],
            "failures": [],
        },
    )
    environment = _environment(tmp_path, sidecar)

    initial = environment.init(_context())
    first = environment.step("```python\nx = 1\nprint(x)\n```")
    final = environment.step("print(x + 1)")

    assert "stateful Python REPL" in initial.observation
    assert "Send the requested playlist" in initial.observation
    assert sidecar.initialized[0]["max_steps"] == 40
    assert sidecar.initialized[0]["seed"] == 7
    assert first.done is False
    assert first.observation == "first output"
    assert final.done is True
    assert final.success is True
    assert final.reward == 1.0
    assert final.termination_reason == "task_completed"
    official = final.metadata["official_evaluation"]
    assert official["pass_count"] == 1
    assert official["fail_count"] == 0
    assert "trace" not in str(official)
    assert sidecar.actions == ["x = 1\nprint(x)", "print(x + 1)"]


def test_runtime_branch_suffix_is_not_sent_as_official_task_id(tmp_path: Path) -> None:
    sidecar = _FakeSidecar()
    environment = _environment(tmp_path, sidecar)
    context = EnvironmentContext(
        session_id="test",
        actor="solver",
        task_id="82e2fac_1:branch-0:solve:iteration-1",
        metadata={"split": "train"},
    )

    environment.init(context)

    assert sidecar.initialized[0]["task_id"] == "82e2fac_1"


def test_step_limit_evaluates_a_failure(tmp_path: Path) -> None:
    sidecar = _FakeSidecar(outputs=["still running"], completed=[False])
    environment = _environment(tmp_path, sidecar, max_steps=1)
    environment.init(_context(split="dev"))

    transition = environment.step("print('try')")

    assert transition.done is True
    assert transition.success is False
    assert transition.termination_reason == "max_steps"
    assert transition.metadata["split"] == "dev"


def test_official_success_must_be_boolean(tmp_path: Path) -> None:
    sidecar = _FakeSidecar(completed=[True], evaluation={"success": "false"})
    environment = _environment(tmp_path, sidecar)
    try:
        environment.init(_context())
        with pytest.raises(AppWorldSidecarError, match="success must be a bool"):
            environment.step("print(1)")
    finally:
        environment.close()


def test_sidecar_failure_is_terminal_internal_error(tmp_path: Path) -> None:
    sidecar = _FakeSidecar(execute_error=AppWorldSidecarError("server crashed"))
    environment = _environment(tmp_path, sidecar)
    environment.init(_context())

    transition = environment.step("print('try')")

    assert transition.done is True
    assert transition.success is False
    assert transition.env_action_valid is False
    assert transition.termination_reason == "internal_error"
    assert "server crashed" in transition.metadata["execution_error"]


def test_invalid_response_is_terminal_without_execution(tmp_path: Path) -> None:
    sidecar = _FakeSidecar()
    environment = _environment(tmp_path, sidecar)
    environment.init(_context())

    transition = environment.step("```javascript\nalert(1)\n```")

    assert transition.done is True
    assert transition.response_format_valid is False
    assert transition.termination_reason == "invalid_response_format"
    assert sidecar.actions == []


def test_project_response_and_cleanup_are_strict_and_idempotent(tmp_path: Path) -> None:
    sidecar = _FakeSidecar()
    environment = _environment(tmp_path, sidecar)
    environment.init(_context())

    assert environment.project_response(SimpleNamespace(content="print(1)")) == "print(1)"
    with pytest.raises(TypeError, match="content must be a string"):
        environment.project_response(SimpleNamespace(content=None))
    environment.close()
    environment.close()

    assert sidecar.closed == 1
    with pytest.raises(RuntimeError, match="closed"):
        environment.init(_context())


@pytest.mark.parametrize("split", ["test_challenge", "", None])
def test_init_rejects_unapproved_splits(tmp_path: Path, split: Any) -> None:
    sidecar = _FakeSidecar()
    environment = _environment(tmp_path, sidecar)
    context = EnvironmentContext(
        session_id="test",
        actor="solver",
        task_id="task-1",
        task_payload={"appworld_split": split},
    )
    with pytest.raises(ValueError, match="split must be"):
        environment.init(context)


def test_constructor_requires_safety_and_real_paths(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="safety_checks must be true"):
        AppWorldEnvironment(
            root=tmp_path,
            python_executable=sys.executable,
            experiment_prefix="test",
            safety_checks=False,
        )
    with pytest.raises(ValueError, match="does not exist"):
        AppWorldEnvironment(
            root=tmp_path / "missing",
            python_executable=sys.executable,
            experiment_prefix="test",
        )
