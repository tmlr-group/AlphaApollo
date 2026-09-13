"""The task-owned CLI must select and preflight before creating a solver."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from alphaapollo.workflows.records import WorkflowInput
from examples.math.horizon_math import main as entry
from examples.math.horizon_math.verifier import HorizonMathEvaluationError


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> list:
    events = []
    tasks = tuple(
        WorkflowInput(input_id=f"task_{i}", problem=f"Public prompt {i}") for i in range(3)
    )
    rows = tuple({"task_id": task.input_id, "task_index": i} for i, task in enumerate(tasks))
    monkeypatch.setattr(entry, "load_tasks", lambda _: tasks)
    monkeypatch.setattr(entry, "load_qualification", lambda _: rows)
    monkeypatch.setattr(
        entry,
        "create_verifier",
        lambda config: SimpleNamespace(
            preflight=lambda task_id: events.append(("preflight", task_id))
        ),
    )
    monkeypatch.setattr(entry, "register_math_verifiers", lambda: events.append("register"))

    def run(config, *, inputs):
        events.append(("run", inputs, config))
        return [SimpleNamespace(status="completed")]

    monkeypatch.setattr(entry, "run", run)
    return events


def test_list_never_creates_a_solver(calls: list, capsys: pytest.CaptureFixture) -> None:
    assert entry.main(["--list"]) == 0
    assert '"task_2"' in capsys.readouterr().out
    assert calls == []


@pytest.mark.parametrize("selection", [["--task-index", "1"], ["--task-id", "task_1"]])
def test_exact_task_and_preflight_order(calls: list, selection: list[str]) -> None:
    assert entry.main(selection) == 0
    assert calls[:2] == [("preflight", "task_1"), "register"]
    assert len(calls[2][1]) == 1
    assert calls[2][1][0].input_id == "task_1"


def test_preflight_does_not_run_or_persist(calls: list, tmp_path: Path) -> None:
    output = tmp_path / "unused-output"
    assert entry.main(["--task-index", "1", "--preflight", "--output-directory", str(output)]) == 0
    assert calls == [("preflight", "task_1")]
    assert not output.exists()


def test_failed_dependency_never_reaches_runner(
    calls: list, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(task_id):
        raise HorizonMathEvaluationError(f"{task_id}: Sage unavailable")

    monkeypatch.setattr(entry, "create_verifier", lambda _: SimpleNamespace(preflight=fail))
    assert entry.main(["--task-id", "task_1"]) == 2
    assert calls == []


@pytest.mark.parametrize(
    "selection", [["--task-index", "-1"], ["--task-index", "3"], ["--task-id", "x"]]
)
def test_invalid_selection_never_reaches_runner(calls: list, selection: list[str]) -> None:
    assert entry.main(selection) == 2
    assert calls == []


def test_explicit_selection_required() -> None:
    with pytest.raises(SystemExit) as exc:
        entry.main([])
    assert exc.value.code == 2


def test_safe_recipe_default_preserved(calls: list, monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(config):
        assert config["allow_unsafe_host_execution"] is False
        raise ValueError("requires external sandbox acknowledgement")

    monkeypatch.setattr(entry, "create_verifier", refuse)
    assert entry.main(["--task-id", "task_0"]) == 2
    assert calls == []


def test_explicit_runtime_overrides(
    calls: list, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    options = {}

    def factory(config):
        options.update(config)
        return SimpleNamespace(preflight=lambda _: None)

    monkeypatch.setattr(entry, "create_verifier", factory)
    assert (
        entry.main(
            [
                "--task-index",
                "0",
                "--model",
                "test-model",
                "--python-executable",
                "/test/python",
                "--sage-command",
                "/test/sage",
                "--upstream-root",
                str(tmp_path),
                "--allow-unsafe-host-execution",
                "--output-directory",
                str(tmp_path / "results"),
            ]
        )
        == 0
    )
    assert options["upstream_root"] == str(tmp_path)
    assert options["python_executable"] == "/test/python"
    assert options["sage_command"] == "/test/sage"
    assert options["allow_unsafe_host_execution"] is True
    config = calls[-1][2]
    assert config.runtimes["solver"].options["model"] == "test-model"
    assert config.runtimes["solver"].options["session"]["model"] == "test-model"
    assert config.output.directory == tmp_path / "results"


@pytest.mark.parametrize("configured_model", [None, "previous-model"])
def test_model_override_reaches_the_actual_codex_command(
    calls: list, monkeypatch: pytest.MonkeyPatch, configured_model: str | None
) -> None:
    from alphaapollo.reasoning.runtime.external import session_factory
    from alphaapollo.workflows.resources import _external_session_options

    compose = entry.compose_config_mapping

    def configured(path):
        raw = compose(path)
        if configured_model is not None:
            runtime = raw["runtimes"]["solver"]["options"]
            runtime["model"] = configured_model
            runtime["session"]["model"] = configured_model
        return raw

    monkeypatch.setattr(entry, "compose_config_mapping", configured)
    assert entry.main(["--task-index", "0", "--model", "requested-model"]) == 0
    resource = calls[-1][2].runtimes["solver"]
    options = _external_session_options(resource, (), where="runtimes.solver")
    session = session_factory("codex", options)()
    try:
        command = session.argv()
        assert command.count("-m") == 1
        assert command[command.index("-m") + 1] == resource.options["model"] == "requested-model"
    finally:
        session.close()


def test_new_runs_keep_distinct_native_output_directories(calls: list) -> None:
    assert entry.main(["--task-index", "0"]) == 0
    assert entry.main(["--task-index", "0"]) == 0
    directories = [
        event[2].output.directory
        for event in calls
        if isinstance(event, tuple) and event[0] == "run"
    ]
    assert len(set(directories)) == 2
