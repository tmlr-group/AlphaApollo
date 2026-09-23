"""Offline orchestration tests for the unified Math benchmark entry point."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml

from alphaapollo.reasoning.verification import (
    VerificationRequest,
    VerificationResult,
    Verifier,
    register_custom_verifier,
)
from alphaapollo.reasoning.verification import registry as verifier_registry
from alphaapollo.workflows.config import ConfigError, RunConfig, parse_run_config
from alphaapollo.workflows.records import StepResult, WorkflowInput, WorkflowResult
from alphaapollo.workflows.run import run as actual_native_run
from examples.math import evaluate
from examples.math.evaluation_config import EvaluationConfig
from examples.math.registry import Benchmark


def _run_mapping(
    tmp_path: Path,
    *,
    verifier_name: str = "math.fixture",
    runtime_type: str = "external",
    external_agent: str = "fake",
) -> dict[str, Any]:
    runtime_options: dict[str, Any]
    if runtime_type == "external":
        runtime_options = {
            "agent": external_agent,
            "model": "recipe-model",
            "session": (
                {"answer": "candidate"}
                if external_agent == "fake"
                else {"sandbox": "workspace-write", "timeout_s": 30}
            ),
        }
    else:
        runtime_options = {
            "backend": {"type": "fake", "options": {"text": "candidate"}},
            "model": "recipe-model",
            "sampling": {"temperature": 0.0, "max_tokens": 32},
            "max_turns": 1,
        }
    return {
        "version": 1,
        "workflow": {
            "version": 1,
            "name": "unified-evaluation-fixture",
            "roles": [
                {
                    "id": "solver",
                    "target": "solver",
                    "system_prompt": "Return a candidate.",
                },
                {"id": "judge", "target": "benchmark_verifier"},
            ],
            "steps": [
                {"id": "solve", "kind": "agent", "role": "solver"},
                {
                    "id": "verify",
                    "kind": "verifier",
                    "role": "judge",
                    "output": True,
                },
            ],
            "entry_step": "solve",
            "transitions": [{"source": "solve", "target": "verify"}],
        },
        "dataset": {
            "path": str(tmp_path / "injected-inputs.jsonl"),
            "format": "jsonl",
            "input_key": "problem",
            "id_key": "id",
        },
        "runtimes": {"solver": {"type": runtime_type, "options": runtime_options}},
        "verifiers": {
            "benchmark_verifier": {
                "type": "custom",
                "options": {
                    "name": verifier_name,
                    "config": {
                        "upstream_root": "upstream",
                        "timeout_s": 10,
                    },
                },
            }
        },
        "environment": {"type": "none"},
        "output": {"directory": str(tmp_path / "native-output"), "format": "jsonl"},
    }


def _write_recipe(
    tmp_path: Path,
    *,
    verifier_name: str = "math.fixture",
    runtime_type: str = "external",
    external_agent: str = "fake",
) -> Path:
    path = tmp_path / "native-recipe.yaml"
    path.write_text(
        yaml.safe_dump(
            _run_mapping(
                tmp_path,
                verifier_name=verifier_name,
                runtime_type=runtime_type,
                external_agent=external_agent,
            ),
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    return path


def _request(
    tmp_path: Path,
    *,
    repeats: int = 2,
    model: str | None = None,
    run_config: Path | None = None,
) -> EvaluationConfig:
    recipe = run_config or _write_recipe(tmp_path)
    return EvaluationConfig(
        benchmark="fixture",
        verifier="math.fixture",
        tasks={"mode": "all"},
        repeats_per_task=repeats,
        run_config=recipe,
        model=model,
        output_root=tmp_path / "evaluations",
        verifier_options={"timeout_s": 25},
    )


def _catalog() -> tuple[WorkflowInput, ...]:
    return tuple(
        WorkflowInput(
            input_id=official_id,
            problem=f"Problem {official_id}",
            metadata={"benchmark": "fixture", "task_id": official_id},
        )
        for official_id in ("zeta_task", "alpha_task")
    )


def _benchmark(recipe: Path, catalog: tuple[WorkflowInput, ...]) -> Benchmark:
    return Benchmark(
        name="fixture",
        verifier_name="math.fixture",
        config_path=recipe,
        _loader=lambda _options: catalog,
    )


def _workflow_result(task_id: str, *, score: float = 1.5) -> WorkflowResult:
    verification = VerificationResult(
        request_id=f"{task_id}:verify",
        verdict="pass",
        candidate="candidate",
        feedback="accepted",
        details={
            "task_id": task_id,
            "valid": True,
            "benchmark_success": True,
            "raw_score": score,
            "score": score,
            "metrics": {"fixture": True},
        },
    )
    return WorkflowResult(
        input_id=task_id,
        workflow_name="fixture",
        steps=(StepResult(task_id, "verify", "judge", 1, 0, verification),),
        output=verification,
        selected_step_id="verify",
        selected_branch_index=0,
        status="completed",
    )


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _run_dir(output_root: Path) -> Path:
    directories = [path for path in output_root.iterdir() if path.is_dir()]
    assert len(directories) == 1
    return directories[0]


class _PreflightVerifier:
    def __init__(self, events: list[tuple[str, str]], blocked: set[str] | None = None) -> None:
        self.events = events
        self.blocked = blocked or set()

    def preflight(self, task_id: str) -> dict[str, str]:
        self.events.append(("preflight", task_id))
        if task_id in self.blocked:
            raise RuntimeError(f"dependency missing for {task_id}")
        return {"task": task_id, "ready": "yes"}

    def close(self) -> None:
        self.events.append(("close", "verifier"))


def _patch_orchestrator(
    monkeypatch: pytest.MonkeyPatch,
    request: EvaluationConfig,
    catalog: tuple[WorkflowInput, ...],
    events: list[tuple[str, str]],
    *,
    blocked: set[str] | None = None,
) -> RunConfig:
    recipe = request.run_config
    benchmark = _benchmark(recipe, catalog)
    monkeypatch.setattr(evaluate, "BENCHMARKS", {"fixture": benchmark})
    monkeypatch.setattr(
        evaluate,
        "MATH_VERIFIERS",
        {
            "math.fixture": lambda options: _PreflightVerifier(events, blocked),
        },
    )
    monkeypatch.setattr(
        evaluate,
        "_repository_state",
        lambda: {"revision": "test", "tracked_changes": False},
    )
    return parse_run_config(_run_mapping(recipe.parent), base_dir=recipe.parent)


def test_prepare_run_config_merges_options_and_applies_model_everywhere(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recipe = _write_recipe(
        tmp_path,
        verifier_name="math.horizon_math",
        external_agent="codex",
    )
    request = EvaluationConfig(
        benchmark="horizon_math",
        verifier="math.horizon_math",
        tasks={"mode": "all"},
        repeats_per_task=1,
        run_config=recipe,
        model="requested-model",
        output_root=tmp_path / "runs",
        verifier_options={"timeout_s": 42},
    )
    monkeypatch.chdir(tmp_path.parent)

    config = evaluate.prepare_run_config(request)

    options = evaluate.verifier_options(config)
    assert options["upstream_root"] == str((tmp_path / "upstream").resolve())
    assert options["timeout_s"] == 42
    runtime = config.runtimes["solver"]
    assert runtime.options["model"] == "requested-model"
    assert runtime.options["session"]["model"] == "requested-model"
    roles = {role.id: role for role in config.workflow.roles}
    assert roles["solver"].model == "requested-model"
    assert roles["judge"].model is None


def test_prepare_run_config_rejects_a_recipe_for_another_verifier(
    tmp_path: Path,
) -> None:
    request = _request(tmp_path, run_config=_write_recipe(tmp_path, verifier_name="math.algotune"))

    with pytest.raises(ConfigError, match="selected benchmark Verifier"):
        evaluate.prepare_run_config(request)


def test_prepare_run_config_requires_the_output_to_use_the_selected_verifier(
    tmp_path: Path,
) -> None:
    raw = _run_mapping(tmp_path, verifier_name="math.horizon_math")
    raw["workflow"] = {
        "version": 1,
        "name": "agent-output-bypasses-verifier",
        "roles": [
            {
                "id": "solver",
                "target": "solver",
                "system_prompt": "Return a candidate.",
            }
        ],
        "steps": [
            {
                "id": "solve",
                "kind": "agent",
                "role": "solver",
                "output": True,
            }
        ],
        "entry_step": "solve",
        "transitions": [],
    }
    recipe = tmp_path / "agent-output.yaml"
    recipe.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    request = EvaluationConfig(
        benchmark="horizon_math",
        verifier="math.horizon_math",
        tasks={"mode": "all"},
        repeats_per_task=1,
        run_config=recipe,
        model=None,
        output_root=tmp_path / "runs",
        verifier_options={},
    )

    with pytest.raises(ConfigError, match="output.*Verifier|Verifier.*output"):
        evaluate.prepare_run_config(request)


@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("extra_args", ["-m", "old-model"]),
        ("extra_args", ["--model=old-model"]),
        ("config_overrides", ['model="old-model"']),
    ),
)
def test_model_override_rejects_conflicting_external_session_model_flags(
    tmp_path: Path,
    field: str,
    value: object,
) -> None:
    raw = _run_mapping(
        tmp_path,
        verifier_name="math.horizon_math",
        external_agent="codex",
    )
    raw["runtimes"]["solver"]["options"]["session"][field] = value
    recipe = tmp_path / f"conflicting-{field}.yaml"
    recipe.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    request = EvaluationConfig(
        benchmark="horizon_math",
        verifier="math.horizon_math",
        tasks={"mode": "all"},
        repeats_per_task=1,
        run_config=recipe,
        model="requested-model",
        output_root=tmp_path / "runs",
        verifier_options={},
    )

    with pytest.raises(ConfigError, match="model.*conflict|conflict.*model"):
        evaluate.prepare_run_config(request)


def test_bind_run_config_isolates_native_output_and_external_workspaces(
    tmp_path: Path,
) -> None:
    original = parse_run_config(_run_mapping(tmp_path), base_dir=tmp_path)
    cell = tmp_path / "cell"

    bound = evaluate.bind_run_config(original, cell)

    assert bound.output.directory == cell / "apollo"
    assert bound.runtimes["solver"].options["workspace_root"] == str(cell / "workspaces/solver")
    assert original.output.directory == tmp_path / "native-output"
    assert "workspace_root" not in original.runtimes["solver"].options


def test_execute_preflights_every_task_before_solver_and_records_every_repeat(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    events: list[tuple[str, str]] = []
    request = _request(tmp_path)
    catalog = _catalog()
    config = _patch_orchestrator(monkeypatch, request, catalog, events)
    cell_directories: list[Path] = []
    workspace_roots: list[str] = []

    def run(cell_config: RunConfig, *, inputs: tuple[WorkflowInput, ...]) -> list[WorkflowResult]:
        task = inputs[0]
        events.append(("run", task.input_id))
        cell_directories.append(cell_config.output.directory)
        workspace_roots.append(cell_config.runtimes["solver"].options["workspace_root"])
        return [_workflow_result(task.input_id)]

    monkeypatch.setattr(evaluate, "native_run", run)

    assert evaluate.execute(request, config, catalog, (0, 1)) == 0

    assert events[:3] == [
        ("preflight", "zeta_task"),
        ("preflight", "alpha_task"),
        ("close", "verifier"),
    ]
    assert [event for event in events if event[0] == "run"] == [
        ("run", "zeta_task"),
        ("run", "zeta_task"),
        ("run", "alpha_task"),
        ("run", "alpha_task"),
    ]
    assert len(set(cell_directories)) == 4
    assert len(set(workspace_roots)) == 4
    run_dir = _run_dir(request.output_root)
    assert f"Evaluation artifacts: {run_dir}" in capsys.readouterr().out
    for name in (
        "resolved_config.json",
        "task_manifest.json",
        "preflight.json",
        "results.jsonl",
        "summary.json",
    ):
        assert (run_dir / name).is_file()
    manifest = _read_json(run_dir / "task_manifest.json")
    assert manifest["catalog"] == [
        {"task_id": 0, "official_task_id": "zeta_task"},
        {"task_id": 1, "official_task_id": "alpha_task"},
    ]
    assert manifest["selected"] == manifest["catalog"]
    rows = _read_jsonl(run_dir / "results.jsonl")
    assert [
        (row["task_id"], row["official_task_id"], row["repeat"], row["status"]) for row in rows
    ] == [
        (0, "zeta_task", 1, "completed"),
        (0, "zeta_task", 2, "completed"),
        (1, "alpha_task", 1, "completed"),
        (1, "alpha_task", 2, "completed"),
    ]
    assert all(row["details"]["task_id"] == row["official_task_id"] for row in rows)
    summary = _read_json(run_dir / "summary.json")
    assert summary["expected_attempts"] == summary["completed_attempts"] == 4


def test_preflight_failure_blocks_one_task_but_runs_other_selected_tasks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[tuple[str, str]] = []
    request = _request(tmp_path)
    catalog = _catalog()
    config = _patch_orchestrator(
        monkeypatch,
        request,
        catalog,
        events,
        blocked={"zeta_task"},
    )

    def run(_config: RunConfig, *, inputs: tuple[WorkflowInput, ...]) -> list[WorkflowResult]:
        events.append(("run", inputs[0].input_id))
        return [_workflow_result(inputs[0].input_id)]

    monkeypatch.setattr(evaluate, "native_run", run)

    assert evaluate.execute(request, config, catalog, (0, 1)) == 1

    rows = _read_jsonl(_run_dir(request.output_root) / "results.jsonl")
    assert [row["status"] for row in rows] == [
        "blocked",
        "blocked",
        "completed",
        "completed",
    ]
    assert [event for event in events if event[0] == "run"] == [
        ("run", "alpha_task"),
        ("run", "alpha_task"),
    ]


def test_preflight_cleanup_failure_blocks_all_tasks_without_solver_calls(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[tuple[str, str]] = []
    request = _request(tmp_path)
    catalog = _catalog()
    config = _patch_orchestrator(monkeypatch, request, catalog, events)

    class CleanupFailure(_PreflightVerifier):
        def close(self) -> None:
            raise RuntimeError("cleanup failed")

    monkeypatch.setattr(
        evaluate,
        "MATH_VERIFIERS",
        {"math.fixture": lambda _options: CleanupFailure(events)},
    )
    monkeypatch.setattr(
        evaluate,
        "native_run",
        lambda *_args, **_kwargs: pytest.fail("blocked preflight must not call the Solver"),
    )

    assert evaluate.execute(request, config, catalog, (0, 1)) == 1

    run_dir = _run_dir(request.output_root)
    reports = _read_json(run_dir / "preflight.json")
    assert [report["status"] for report in reports] == ["blocked", "blocked"]
    assert all("cleanup failed" in report["cleanup_error"] for report in reports)
    assert all("cleanup failed" in report["error"] for report in reports)
    assert {row["status"] for row in _read_jsonl(run_dir / "results.jsonl")} == {"blocked"}


def test_outer_orchestration_failure_accounts_for_every_unstarted_cell(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[tuple[str, str]] = []
    request = _request(tmp_path)
    catalog = _catalog()
    config = _patch_orchestrator(monkeypatch, request, catalog, events)
    monkeypatch.setattr(
        evaluate,
        "_preflight",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            RuntimeError("preflight orchestration failed")
        ),
    )
    monkeypatch.setattr(
        evaluate,
        "native_run",
        lambda *_args, **_kwargs: pytest.fail("unstarted cells must not call the Solver"),
    )

    assert evaluate.execute(request, config, catalog, (0, 1)) == 1

    run_dir = _run_dir(request.output_root)
    rows = _read_jsonl(run_dir / "results.jsonl")
    assert {row["status"] for row in rows} == {"not_run"}
    assert all("preflight orchestration failed" in row["error"] for row in rows)
    summary = _read_json(run_dir / "summary.json")
    assert "preflight orchestration failed" in summary["orchestration_error"]


def test_validate_only_preflights_without_calling_solver(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[tuple[str, str]] = []
    request = _request(tmp_path)
    catalog = _catalog()
    config = _patch_orchestrator(monkeypatch, request, catalog, events)
    monkeypatch.setattr(
        evaluate,
        "native_run",
        lambda *_args, **_kwargs: pytest.fail("validate-only must not call the Solver"),
    )

    assert evaluate.execute(request, config, catalog, (0, 1), validate_only=True) == 0

    run_dir = _run_dir(request.output_root)
    assert [row["status"] for row in _read_jsonl(run_dir / "results.jsonl")] == [
        "not_run",
        "not_run",
        "not_run",
        "not_run",
    ]
    assert _read_json(run_dir / "summary.json")["validate_only"] is True


def test_run_errors_and_timeouts_are_recorded_without_stopping_later_cells(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[tuple[str, str]] = []
    request = _request(tmp_path)
    catalog = _catalog()
    config = _patch_orchestrator(monkeypatch, request, catalog, events)
    calls = 0

    def run(_config: RunConfig, *, inputs: tuple[WorkflowInput, ...]) -> list[WorkflowResult]:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("provider failed")
        if calls == 2:
            raise subprocess.TimeoutExpired(["solver"], 30)
        return [_workflow_result(inputs[0].input_id)]

    monkeypatch.setattr(evaluate, "native_run", run)

    assert evaluate.execute(request, config, catalog, (0, 1)) == 1

    rows = _read_jsonl(_run_dir(request.output_root) / "results.jsonl")
    assert [row["status"] for row in rows] == [
        "error",
        "timeout",
        "completed",
        "completed",
    ]
    assert "provider failed" in rows[0]["error"]
    assert "TimeoutExpired" in rows[1]["error"]
    assert calls == 4


def test_cell_binding_failure_is_recorded_before_solver_and_later_cells_continue(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[tuple[str, str]] = []
    request = _request(tmp_path)
    catalog = _catalog()
    config = _patch_orchestrator(monkeypatch, request, catalog, events)
    original_bind = evaluate.bind_run_config
    binding_calls = 0
    solver_calls: list[str] = []

    def bind(cell_config: RunConfig, cell_dir: Path) -> RunConfig:
        nonlocal binding_calls
        binding_calls += 1
        if binding_calls == 1:
            raise ConfigError("cell binding failed")
        return original_bind(cell_config, cell_dir)

    def run(_config: RunConfig, *, inputs: tuple[WorkflowInput, ...]) -> list[WorkflowResult]:
        solver_calls.append(inputs[0].input_id)
        return [_workflow_result(inputs[0].input_id)]

    monkeypatch.setattr(evaluate, "bind_run_config", bind)
    monkeypatch.setattr(evaluate, "native_run", run)

    assert evaluate.execute(request, config, catalog, (0, 1)) == 1

    rows = _read_jsonl(_run_dir(request.output_root) / "results.jsonl")
    assert [row["status"] for row in rows] == [
        "error",
        "completed",
        "completed",
        "completed",
    ]
    assert "cell binding failed" in rows[0]["error"]
    assert solver_calls == ["zeta_task", "alpha_task", "alpha_task"]


def test_keyboard_interrupt_marks_active_and_remaining_cells(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[tuple[str, str]] = []
    request = _request(tmp_path)
    catalog = _catalog()
    config = _patch_orchestrator(monkeypatch, request, catalog, events)
    monkeypatch.setattr(
        evaluate,
        "native_run",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(KeyboardInterrupt()),
    )

    assert evaluate.execute(request, config, catalog, (0, 1)) == 130

    rows = _read_jsonl(_run_dir(request.output_root) / "results.jsonl")
    assert [row["status"] for row in rows] == [
        "cancelled",
        "not_run",
        "not_run",
        "not_run",
    ]
    assert rows[0]["error"] == "KeyboardInterrupt"
    assert all(row["error"] == "evaluation interrupted" for row in rows[1:])


def test_two_evaluations_under_one_output_root_preserve_both_runs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[tuple[str, str]] = []
    request = _request(tmp_path, repeats=1)
    catalog = _catalog()
    config = _patch_orchestrator(monkeypatch, request, catalog, events)
    monkeypatch.setattr(
        evaluate,
        "native_run",
        lambda _config, *, inputs: [_workflow_result(inputs[0].input_id)],
    )

    assert evaluate.execute(request, config, catalog, (0,)) == 0
    first = next(request.output_root.iterdir())
    witness = first / "summary.json"
    original = witness.read_text(encoding="utf-8")
    assert evaluate.execute(request, config, catalog, (0,)) == 0

    assert len([path for path in request.output_root.iterdir() if path.is_dir()]) == 2
    assert witness.read_text(encoding="utf-8") == original


def test_catalog_hash_ignores_transient_task_payload_and_public_asset_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[tuple[str, str]] = []
    request = _request(tmp_path, repeats=1)

    def catalog(payload: str, asset_path: str) -> tuple[WorkflowInput, ...]:
        return (
            WorkflowInput(
                input_id="zeta_task",
                problem="Stable problem",
                metadata={
                    "benchmark": "fixture",
                    "task_id": "zeta_task",
                    "source_revision": "stable-revision",
                    "archive_sha256": "stable-archive",
                    "task_payload": {"temporary": payload},
                    "public_asset_directory": asset_path,
                },
            ),
        )

    first_catalog = catalog("first", "/tmp/first-assets")
    config = _patch_orchestrator(monkeypatch, request, first_catalog, events)
    assert evaluate.execute(request, config, first_catalog, (0,), validate_only=True) == 0
    first_run = next(request.output_root.iterdir())
    first_hash = _read_json(first_run / "task_manifest.json")["catalog_sha256"]

    second_catalog = catalog("second", "/tmp/second-assets")
    assert evaluate.execute(request, config, second_catalog, (0,), validate_only=True) == 0
    second_run = next(path for path in request.output_root.iterdir() if path != first_run)
    second_hash = _read_json(second_run / "task_manifest.json")["catalog_sha256"]

    assert first_hash == second_hash


def test_safe_config_redacts_external_session_command_and_environment_secrets() -> None:
    safe = evaluate._safe_config(
        {
            "session": {
                "env": {"API_KEY": "environment-secret"},
                "extra_args": ["--token", "argument-secret"],
                "config_overrides": ['model="override-secret"'],
            }
        }
    )

    encoded = json.dumps(safe)
    assert "environment-secret" not in encoded
    assert "argument-secret" not in encoded
    assert "override-secret" not in encoded
    assert safe["session"] == {
        "env": "[redacted]",
        "extra_args": "[redacted]",
        "config_overrides": "[redacted]",
    }


def test_main_lists_catalog_without_preflight_or_solver(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    request = _request(tmp_path)
    catalog = _catalog()
    config = parse_run_config(_run_mapping(tmp_path), base_dir=tmp_path)
    monkeypatch.setattr(evaluate, "resolve_config", lambda _args: request)
    monkeypatch.setattr(evaluate, "prepare_run_config", lambda _request: config)
    monkeypatch.setattr(evaluate, "verifier_options", lambda _config: {})
    monkeypatch.setattr(
        evaluate,
        "BENCHMARKS",
        {"fixture": _benchmark(request.run_config, catalog)},
    )
    monkeypatch.setattr(
        evaluate,
        "_preflight",
        lambda *_args, **_kwargs: pytest.fail("--list-tasks must not preflight"),
    )
    monkeypatch.setattr(
        evaluate,
        "native_run",
        lambda *_args, **_kwargs: pytest.fail("--list-tasks must not call the Solver"),
    )

    assert evaluate.main(["--benchmark", "fixture", "--list-tasks"]) == 0

    assert capsys.readouterr().out.splitlines() == [
        "task_id\tofficial_task_id",
        "0\tzeta_task",
        "1\talpha_task",
    ]


def test_main_returns_130_and_persists_interrupt_accounting(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[tuple[str, str]] = []
    request = _request(tmp_path, repeats=1)
    catalog = _catalog()
    config = _patch_orchestrator(monkeypatch, request, catalog, events)
    benchmark = _benchmark(request.run_config, catalog)
    monkeypatch.setattr(evaluate, "resolve_config", lambda _args: request)
    monkeypatch.setattr(evaluate, "prepare_run_config", lambda _request: config)
    monkeypatch.setattr(evaluate, "BENCHMARKS", {"fixture": benchmark})
    monkeypatch.setattr(
        evaluate,
        "native_run",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(KeyboardInterrupt()),
    )

    assert evaluate.main(["--benchmark", "fixture", "--all-tasks"]) == 130

    rows = _read_jsonl(_run_dir(request.output_root) / "results.jsonl")
    assert [row["status"] for row in rows] == ["cancelled", "not_run"]


def test_main_returns_argparse_status_instead_of_raising_system_exit() -> None:
    assert evaluate.main(["--task-ids", "0", "--all-tasks"]) == 2
    assert evaluate.main(["--help"]) == 0


class _OfflineVerifier(Verifier):
    def __init__(self, closed: list[str]) -> None:
        self.closed = closed

    def preflight(self, task_id: str) -> dict[str, str]:
        return {"task_id": task_id, "runtime": "offline"}

    def verify_batch(
        self,
        requests: list[VerificationRequest] | tuple[VerificationRequest, ...],
    ) -> list[VerificationResult]:
        return [
            VerificationResult(
                request_id=request.request_id,
                verdict="pass",
                candidate=request.candidate,
                candidate_ref=request.candidate_ref,
                details={
                    "valid": True,
                    "benchmark_success": True,
                    "raw_score": 1.0,
                    "score": 1.0,
                    "metrics": {"offline": True},
                },
            )
            for request in requests
        ]

    def close(self) -> None:
        self.closed.append("closed")


def test_execute_smoke_uses_the_real_native_runner_with_a_fake_backend(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recipe = _write_recipe(tmp_path)
    request = _request(tmp_path, repeats=2, run_config=recipe)
    catalog = _catalog()[:1]
    benchmark = _benchmark(recipe, catalog)
    closed: list[str] = []

    def factory(_options: object) -> _OfflineVerifier:
        return _OfflineVerifier(closed)

    monkeypatch.setattr(verifier_registry, "_FACTORIES", {})
    register_custom_verifier("math.fixture", factory)
    monkeypatch.setattr(evaluate, "BENCHMARKS", {"fixture": benchmark})
    monkeypatch.setattr(evaluate, "MATH_VERIFIERS", {"math.fixture": factory})
    monkeypatch.setattr(evaluate, "register_math_verifiers", lambda: None)
    monkeypatch.setattr(evaluate, "native_run", actual_native_run)
    monkeypatch.setattr(
        evaluate,
        "_repository_state",
        lambda: {"revision": "test", "tracked_changes": False},
    )

    config = evaluate.prepare_run_config(request)
    assert evaluate.execute(request, config, catalog, (0,)) == 0

    run_dir = _run_dir(request.output_root)
    rows = _read_jsonl(run_dir / "results.jsonl")
    assert [row["status"] for row in rows] == ["completed", "completed"]
    assert all(row["benchmark_success"] is True for row in rows)
    for row in rows:
        native = run_dir / row["artifacts"] / "apollo"
        assert (native / "workflow_results.jsonl").is_file()
        assert (native / "trajectories.jsonl").is_file()
    assert closed == ["closed", "closed", "closed"]
