"""Contract and lifecycle tests for the isolated AppWorld environment."""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from alphaapollo.reasoning.agents.model import GenerationResponse
from alphaapollo.reasoning.runtime import AgentTask, AlphaApolloAgentRuntime
from alphaapollo.tool_execution.environments import EnvironmentContext, available_environments
from alphaapollo.tool_execution.environments.appworld import (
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
        self.evaluations = 0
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
        self.evaluations += 1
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
    assert final.previous_observation == first.observation
    assert final.raw_observation == "done"
    assert (
        final.metadata["appworld_experiment_name"] == initial.metadata["appworld_experiment_name"]
    )
    assert final.termination_reason == "task_completed"
    official = final.metadata["official_evaluation"]
    assert official["pass_count"] == 1
    assert official["fail_count"] == 0
    assert "trace" not in str(official)
    assert sidecar.actions == ["x = 1\nprint(x)", "print(x + 1)"]


@pytest.mark.parametrize("seeds", [(7, 7), (7, 9)])
@pytest.mark.parametrize("prefix", ["test", "long-prefix-" * 30])
def test_repeated_sessions_have_distinct_bounded_experiment_names(
    tmp_path: Path, seeds: tuple[int, int], prefix: str
) -> None:
    names = []
    for seed in seeds:
        sidecar = _FakeSidecar(completed=[True])
        environment = AppWorldEnvironment(
            root=tmp_path,
            python_executable=sys.executable,
            experiment_prefix=prefix,
            sidecar_factory=lambda sidecar=sidecar: sidecar,
        )
        try:
            initial = environment.init(replace(_context(), seed=seed))
            name = initial.metadata["appworld_experiment_name"]
            assert name == sidecar.initialized[0]["experiment_name"]
            assert len(name) <= 120
            suffix = name.rsplit("-", 1)[1]
            assert len(suffix) == 32 and int(suffix, 16) >= 0
            terminal = environment.step("print('done')")
            assert terminal.metadata["appworld_experiment_name"] == name
            names.append(name)
        finally:
            environment.close()
    assert names[0] != names[1]


@pytest.mark.parametrize("fallback", [None, "different-task:branch-0"])
def test_explicit_task_payload_takes_precedence_over_optional_context_id(
    tmp_path: Path, fallback: str | None
) -> None:
    sidecar = _FakeSidecar()
    environment = _environment(tmp_path, sidecar)
    context = replace(
        _context(), task_id=fallback, task_payload={"appworld_task_id": " 82e2fac_1 "}
    )
    try:
        environment.init(context)
        assert sidecar.initialized[0]["task_id"] == "82e2fac_1"
    finally:
        environment.close()


@pytest.mark.parametrize(
    ("fallback", "payload"),
    [
        (None, {}),
        ("", {}),
        ("  ", {}),
        (":branch-0", {}),
        ("valid-task", {"appworld_task_id": None}),
        ("valid-task", {"appworld_task_id": ""}),
        ("valid-task", {"appworld_task_id": "  "}),
        ("valid-task", {"appworld_task_id": 42}),
    ],
)
def test_invalid_task_id_fails_before_creating_a_sidecar(
    tmp_path: Path, fallback: str | None, payload: dict[str, Any]
) -> None:
    def must_not_create() -> None:
        pytest.fail("invalid task ID must be rejected before sidecar creation")

    environment = AppWorldEnvironment(
        root=tmp_path,
        python_executable=sys.executable,
        experiment_prefix="test",
        sidecar_factory=must_not_create,
    )
    with pytest.raises(ValueError, match="non-empty appworld_task_id or context.task_id"):
        environment.init(replace(_context(), task_id=fallback, task_payload=payload))
    environment.close()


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
    assert transition.previous_observation == "Send the requested playlist."
    assert transition.raw_observation == "still running"
    assert sidecar.evaluations == 1


@pytest.mark.parametrize("max_turns", [40, 50])
def test_runtime_reaches_environment_budget_and_evaluates_once(
    tmp_path: Path, max_turns: int
) -> None:
    sidecar = _FakeSidecar(outputs=["still running"] * 40, completed=[False] * 40)
    environment = _environment(tmp_path, sidecar)

    def generate_batch(requests: Any) -> list[GenerationResponse]:
        return [
            GenerationResponse(
                request_id=request.request_id,
                group_id=request.group_id,
                sample_id=request.sample_id,
                content="print('try')",
            )
            for request in requests
        ]

    runtime = AlphaApolloAgentRuntime(
        SimpleNamespace(generate_batch=generate_batch),
        model="fake",
        max_turns=max_turns,
        environment_factory=lambda _task: environment,
    )
    result = runtime.run_batch(
        [AgentTask(task_id="task-1", system="Solve", prompt="task", metadata={"split": "train"})]
    )[0]

    assert len(result.turns) == 40
    assert result.termination_reason == "max_steps"
    terminal = result.turns[-1].environment_transition
    assert terminal.done and terminal.success is False
    assert "official_evaluation" in terminal.metadata
    assert sidecar.evaluations == 1
    assert sidecar.closed == 1


@pytest.mark.parametrize("error", [RuntimeError("model failed"), KeyboardInterrupt()])
def test_runtime_failure_or_cancellation_closes_without_inventing_a_score(
    tmp_path: Path, error: BaseException
) -> None:
    sidecar = _FakeSidecar()
    environment = _environment(tmp_path, sidecar)

    def generate_batch(_requests: Any) -> None:
        raise error

    runtime = AlphaApolloAgentRuntime(
        SimpleNamespace(generate_batch=generate_batch),
        model="fake",
        max_turns=40,
        environment_factory=lambda _task: environment,
    )
    with pytest.raises(type(error)):
        runtime.run_batch(
            [
                AgentTask(
                    task_id="task-1", system="Solve", prompt="task", metadata={"split": "train"}
                )
            ]
        )
    assert sidecar.evaluations == 0
    assert sidecar.closed == 1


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


@pytest.mark.parametrize("failure", ["invalid_response", "execute", "evaluate"])
def test_terminal_failures_preserve_the_previous_turn_observation(
    tmp_path: Path, failure: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    sidecar = _FakeSidecar(outputs=["previous output", "latest output"], completed=[False, True])
    environment = _environment(tmp_path, sidecar)
    initial = environment.init(_context())
    first = environment.step("print('previous')")

    def fail_evaluation() -> None:
        raise AppWorldSidecarError("evaluation failed")

    if failure == "execute":
        sidecar.execute_error = AppWorldSidecarError("execution failed")
    elif failure == "evaluate":
        monkeypatch.setattr(sidecar, "evaluate", fail_evaluation)
    action = "" if failure == "invalid_response" else "print('latest')"
    try:
        terminal = environment.step(action)
        assert terminal.done
        assert terminal.previous_observation == first.observation
        assert terminal.raw_observation == terminal.observation
        assert (
            terminal.metadata["appworld_experiment_name"]
            == initial.metadata["appworld_experiment_name"]
        )
        expected = "invalid_response_format" if failure == "invalid_response" else "internal_error"
        assert terminal.termination_reason == expected
    finally:
        environment.close()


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
