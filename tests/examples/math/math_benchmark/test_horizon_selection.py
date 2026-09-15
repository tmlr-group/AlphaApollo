"""The task-owned CLI must select and preflight before creating a solver."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from alphaapollo.workflows.records import WorkflowInput
from examples.math.horizon_math import main as entry
from examples.math.horizon_math.verifier import HorizonMathEvaluationError, HorizonMathVerifier


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> list:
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
    compose = entry.compose_config_mapping

    def temporary_output(path):
        raw = compose(path)
        raw["output"]["directory"] = str(tmp_path / "runs")
        return raw

    monkeypatch.setattr(entry, "compose_config_mapping", temporary_output)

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
    assert config.output.directory.parent == tmp_path / "results"


@pytest.mark.parametrize("configured_model", [None, "previous-model"])
def test_model_override_reaches_the_actual_codex_command(
    calls: list, monkeypatch: pytest.MonkeyPatch, configured_model: str | None
) -> None:
    from alphaapollo.reasoning.runtime.external import session_factory
    from alphaapollo.workflows._resources.runtime import _external_session_options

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


def test_explicit_output_root_keeps_both_native_runs(
    calls: list, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from alphaapollo.workflows.run import run

    compose = entry.compose_config_mapping

    def offline_recipe(path):
        raw = compose(path)
        raw["runtimes"]["solver"]["options"] = {
            "agent": "fake",
            "model": "scripted",
            "session": {"answer": "candidate"},
        }
        # Native execution/persistence, without an official evaluator or model.
        raw["workflow"] = {
            "version": 1,
            "name": "offline-native-persistence",
            "roles": [{"id": "solver", "target": "solver", "system_prompt": "Solve."}],
            "steps": [{"id": "solve", "kind": "agent", "role": "solver", "output": True}],
            "entry_step": "solve",
            "transitions": [],
        }
        raw["verifiers"] = {}
        return raw

    def native_run(config, *, inputs):
        # Keep the actual loaded solver→verifier recipe until setup has completed.
        from dataclasses import replace

        from alphaapollo.workflows.config import parse_run_config

        configured = parse_run_config(
            offline_recipe(entry._PACKAGE / "config.yaml"), base_dir=entry._PACKAGE
        )
        return run(replace(configured, output=config.output), inputs=inputs)

    monkeypatch.setattr(entry, "run", native_run)
    root = tmp_path / "results"
    root.mkdir()
    previous = root / "trajectories.jsonl"
    previous.write_text("existing evidence\n", encoding="utf-8")
    for index in (0, 1):
        assert entry.main(["--task-index", str(index), "--output-directory", str(root)]) == 0
    runs = sorted(path for path in root.iterdir() if path.is_dir())
    assert len(runs) == 2
    ids = set()
    for directory in runs:
        result = json.loads((directory / "workflow_results.jsonl").read_text())
        ids.add(result["input_id"])
        assert (directory / "trajectories.jsonl").read_text().strip()
    assert ids == {"task_0", "task_1"}
    assert previous.read_text() == "existing evidence\n"


def test_run_directory_collision_stops_before_solver(
    calls: list, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(entry, "uuid4", lambda: SimpleNamespace(hex="fixed"))
    monkeypatch.setattr(
        entry, "datetime", SimpleNamespace(now=lambda _: SimpleNamespace(strftime=lambda _: "run"))
    )
    root = tmp_path / "results"
    existing = root / "run-fixed"
    existing.mkdir(parents=True)
    witness = existing / "trajectories.jsonl"
    witness.write_text("previous run", encoding="utf-8")

    assert entry.main(["--task-index", "0", "--output-directory", str(root)]) == 2
    assert calls == [("preflight", "task_0"), "register"]
    assert witness.read_text() == "previous run"


def test_failed_run_removes_only_its_empty_leaf(
    calls: list, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def fail(_config, *, inputs):
        raise HorizonMathEvaluationError("evaluator setup changed")

    monkeypatch.setattr(entry, "run", fail)
    root = tmp_path / "results"
    assert entry.main(["--task-index", "0", "--output-directory", str(root)]) == 2
    assert list(root.iterdir()) == []


@pytest.mark.parametrize("failure", ["missing_python", "missing_dependency"])
def test_official_startup_failure_prevents_solver(
    calls: list, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, failure: str
) -> None:
    root = tmp_path / "upstream"
    (root / "data").mkdir(parents=True)
    (root / "scripts").mkdir()
    (root / "data" / "problems_full.json").write_text(
        json.dumps(
            [
                {
                    "id": "task_0",
                    "prompt": "Public prompt 0",
                    "domain": "analysis",
                    "output_type": "constant",
                    "evaluation_mode": "ground_truth_computable",
                    "solvability": 2,
                }
            ]
        ),
        encoding="utf-8",
    )
    (root / "data" / "baselines.json").write_text("{}", encoding="utf-8")
    (root / "scripts" / "evaluate.py").write_text(
        "import alphaapollo_missing_horizon_dependency\n"
        if failure == "missing_dependency"
        else "import json\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "examples.math.horizon_math.verifier.audit_git_checkout", lambda *_a, **_kw: True
    )
    verifier = HorizonMathVerifier(
        root,
        allow_unsafe_host_execution=True,
        python_executable=(
            str(tmp_path / "missing-python") if failure == "missing_python" else sys.executable
        ),
    )
    monkeypatch.setattr(entry, "create_verifier", lambda _: verifier)
    output = tmp_path / "results"
    assert entry.main(["--task-index", "0", "--output-directory", str(output)]) == 2
    assert calls == []
    assert not output.exists()


@pytest.mark.parametrize(
    ("mode", "output_type", "missing_module"),
    (
        ("ground_truth_computable", "constant", "mpmath"),
        ("new_construction", "construction", "networkx"),
    ),
)
def test_official_runtime_dependency_failure_prevents_solver(
    calls: list,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    mode: str,
    output_type: str,
    missing_module: str,
) -> None:
    root = tmp_path / "upstream"
    (root / "data").mkdir(parents=True)
    (root / "scripts").mkdir()
    (root / "data" / "problems_full.json").write_text(
        json.dumps(
            [
                {
                    "id": "task_0",
                    "prompt": "Public prompt 0",
                    "domain": "analysis",
                    "output_type": output_type,
                    "evaluation_mode": mode,
                    "solvability": 2,
                }
            ]
        ),
        encoding="utf-8",
    )
    (root / "data" / "baselines.json").write_text("{}", encoding="utf-8")
    (root / "scripts" / "evaluate.py").write_text("import json\n", encoding="utf-8")
    python_executable = tmp_path / "fake-python"
    python_executable.write_text(
        f"#!{sys.executable}\n"
        "import sys\n"
        "code = sys.argv[sys.argv.index('-c') + 1]\n"
        f"assert {missing_module!r} in code\n"
        f'sys.stderr.write("ModuleNotFoundError: No module named {missing_module!r}\\\\n")\n'
        "raise SystemExit(1)\n",
        encoding="utf-8",
    )
    python_executable.chmod(0o755)
    monkeypatch.setattr(
        "examples.math.horizon_math.verifier.audit_git_checkout", lambda *_a, **_kw: True
    )
    verifier = HorizonMathVerifier(
        root,
        allow_unsafe_host_execution=True,
        python_executable=str(python_executable),
    )
    monkeypatch.setattr(entry, "create_verifier", lambda _: verifier)
    output = tmp_path / "results"

    assert entry.main(["--task-index", "0", "--output-directory", str(output)]) == 2
    assert calls == []
    assert not output.exists()
