"""Offline contract tests for the AlgoTune adapter."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest

from alphaapollo.data_preprocess.math.algotune import SOURCE_REVISION, load_tasks
from alphaapollo.data_preprocess.math.task import MathTask
from alphaapollo.reasoning.verification import VerificationRequest, Verifier
from alphaapollo.reasoning.verification.math.algotune import AlgoTuneVerifier, create_verifier
from alphaapollo.workflows import WorkflowInput
from alphaapollo.workflows.config import load_run_config

FIXTURE_ROOT = Path(__file__).parent / "fixtures" / "algotune"
STANDARD_DETAIL_KEYS = {
    "benchmark",
    "task_id",
    "valid",
    "benchmark_success",
    "raw_score",
    "score",
    "score_direction",
    "metrics",
    "source_revision",
    "dataset_provenance",
    "evaluation_settings",
}
DEFAULT_CANDIDATE = (
    "class Solver:\n    def solve(self, problem, **kwargs):\n        return problem\n"
)


class _FakeEvaluator:
    def __init__(self, result: tuple[bool, float | None, str]) -> None:
        self.result = result
        self.calls: list[tuple[str, str]] = []

    def evaluate(self, task_id: str, solver_source: str) -> tuple[bool, float | None, str]:
        self.calls.append((task_id, solver_source))
        return self.result


def _request(
    candidate: str = DEFAULT_CANDIDATE,
) -> VerificationRequest:
    task = load_tasks(FIXTURE_ROOT)[0]
    return VerificationRequest(
        request_id="toy_speed:verify",
        problem=task.problem,
        candidate=candidate,
        candidate_ref="candidate-one",
        metadata={**dict(task.metadata), "workflow_input_id": task.input_id},
    )


def _verifier(
    evaluator: _FakeEvaluator | object,
    *,
    evaluation_settings: dict[str, object] | None = None,
) -> AlgoTuneVerifier:
    task = load_tasks(FIXTURE_ROOT)[0]
    return AlgoTuneVerifier(
        evaluator,
        task_inputs={task.input_id: task},
        evaluation_settings=evaluation_settings,
    )


def test_load_tasks_projects_official_layout_without_importing_task_modules() -> None:
    tasks = load_tasks(FIXTURE_ROOT)
    task_root = FIXTURE_ROOT / "AlgoTuneTasks" / "toy_speed"

    assert len(tasks) == 1
    assert isinstance(tasks[0], MathTask)
    assert tasks[0].input_id == "toy_speed"
    assert tasks[0].problem == (task_root / "description.txt").read_text(encoding="utf-8").strip()
    assert dict(tasks[0].metadata) == {
        "benchmark": "algotune",
        "task_id": "toy_speed",
        "category": "test_optimization",
        "source_url": "https://github.com/oripress/AlgoTune",
        "source_revision": SOURCE_REVISION,
        "source_path": "AlgoTuneTasks/toy_speed",
        "description_sha256": hashlib.sha256(
            (task_root / "description.txt").read_bytes()
        ).hexdigest(),
        "implementation_sha256": hashlib.sha256(
            (task_root / "toy_speed.py").read_bytes()
        ).hexdigest(),
        "score_direction": "maximize",
    }


def test_load_tasks_rejects_an_incomplete_official_task(tmp_path: Path) -> None:
    task_root = tmp_path / "AlgoTuneTasks" / "missing_source"
    task_root.mkdir(parents=True)
    (task_root / "description.txt").write_text("A task", encoding="utf-8")

    with pytest.raises(ValueError, match="missing_source.*missing_source.py"):
        load_tasks(tmp_path)


def test_verifier_accepts_historical_workflow_inputs() -> None:
    task = load_tasks(FIXTURE_ROOT)[0]
    workflow_input = WorkflowInput(
        input_id=task.input_id,
        problem=task.problem,
        metadata=task.metadata,
    )
    evaluator = _FakeEvaluator((True, 2.0, ""))
    verifier = AlgoTuneVerifier(evaluator, task_inputs={task.input_id: workflow_input})

    result = verifier.verify(_request())

    assert result.verdict == "pass"
    assert result.details["raw_score"] == 2.0
    assert len(evaluator.calls) == 1


def test_verifier_preserves_value_error_for_invalid_task_inputs() -> None:
    with pytest.raises(ValueError, match="invalid task for 'toy_speed'"):
        AlgoTuneVerifier(_FakeEvaluator((True, 2.0, "")), task_inputs={"toy_speed": object()})


def test_preflight_binds_selected_dataset_without_scoring_or_importing_task() -> None:
    task = load_tasks(FIXTURE_ROOT)[0]
    evaluator = _FakeEvaluator((True, 2.0, ""))
    provenance_calls: list[str] = []

    def provenance(task_id: str) -> dict[str, object]:
        provenance_calls.append(task_id)
        return {"task_data_sha256": "a" * 64, "dataset_files": []}

    verifier = AlgoTuneVerifier(
        evaluator,
        task_inputs={task.input_id: task},
        dataset_provenance=provenance,
    )
    with patch("builtins.__import__", side_effect=AssertionError("unexpected task import")):
        result = verifier.preflight("toy_speed")

    assert result == {
        "benchmark": "algotune",
        "task_id": "toy_speed",
        "score_direction": "maximize",
        "source_revision": SOURCE_REVISION,
        "dataset_provenance": {
            "task_data_sha256": "a" * 64,
            "dataset_files": [],
        },
        "task_interpreter_dependencies_checked": False,
        "status": "ready",
    }
    assert provenance_calls == ["toy_speed"]
    assert evaluator.calls == []


def test_preflight_rejects_unknown_task_before_resolving_dataset() -> None:
    task = load_tasks(FIXTURE_ROOT)[0]
    provenance_calls: list[str] = []
    verifier = AlgoTuneVerifier(
        _FakeEvaluator((True, 2.0, "")),
        task_inputs={task.input_id: task},
        dataset_provenance=lambda task_id: provenance_calls.append(task_id) or {},
    )

    with pytest.raises(ValueError, match="unknown AlgoTune task_id 'unknown'"):
        verifier.preflight("unknown")

    assert provenance_calls == []


def test_config_pins_source_and_requires_injected_inputs() -> None:
    repository_root = Path(__file__).resolve().parents[4]
    package_root = repository_root / "examples" / "math" / "algotune"

    config = load_run_config(package_root / "config.yaml")

    assert config.dataset.path == package_root / "prepared/tasks.jsonl"
    assert not config.dataset.path.exists()
    verifier_config = config.verifiers["benchmark"].options["config"]
    assert verifier_config == {
        "upstream_root": "upstream",
        "data_dir": "data",
        "generation_file": "upstream/reports/generation.json",
        "source_revision": SOURCE_REVISION,
        "timeout_s": 3600,
        "allow_unsafe_host_execution": False,
    }
    runtime_options = config.runtimes["solver"].options
    assert "workspace_root" not in runtime_options
    assert "keep_workspaces" not in runtime_options


def test_verifier_exposes_correctness_and_speedup() -> None:
    evaluator = _FakeEvaluator((True, 2.5, "Stable across the test split."))
    verifier = _verifier(
        evaluator,
        evaluation_settings={"evaluator": "fixture", "num_runs": 3},
    )

    result = verifier.verify(_request())

    assert result.verdict == "pass"
    assert set(result.details) == STANDARD_DETAIL_KEYS
    assert result.details["valid"] is True
    assert result.details["benchmark_success"] is True
    assert result.details["raw_score"] == 2.5
    assert result.details["score"] == 2.5
    assert dict(result.details["metrics"]) == {
        "correct": True,
        "speedup": 2.5,
        "beats_reference": True,
    }
    assert result.details["dataset_provenance"] == {}
    assert result.trust_level == 0
    assert result.false_positive_risk == 1.0
    assert result.candidate_ref == "candidate-one"
    assert evaluator.calls == [("toy_speed", _request().candidate.strip())]


def test_verifier_reports_incorrect_candidate_without_a_speedup() -> None:
    result = _verifier(_FakeEvaluator((False, None, "Wrong output on case 4."))).verify(
        _request("def solve(problem):\n    return 0\n")
    )

    assert result.verdict == "fail"
    assert result.details["valid"] is False
    assert result.details["benchmark_success"] is False
    assert result.details["raw_score"] is None
    assert result.details["metrics"]["correct"] is False
    assert result.feedback == "Wrong output on case 4."


def test_correct_slowdown_is_valid_but_does_not_beat_the_reference() -> None:
    result = _verifier(_FakeEvaluator((True, 0.75, "Correct but slower."))).verify(_request())

    assert result.verdict == "pass"
    assert result.details["valid"] is True
    assert result.details["benchmark_success"] is False
    assert result.details["score"] == 0.75
    assert result.details["metrics"]["beats_reference"] is False


def test_verifier_marks_evaluator_failure_inconclusive() -> None:
    class BrokenEvaluator:
        def evaluate(self, task_id: str, solver_source: str) -> tuple[bool, float | None, str]:
            raise RuntimeError("dataset unavailable")

    result = _verifier(BrokenEvaluator()).verify(_request())

    assert result.verdict == "inconclusive"
    assert result.details["benchmark_success"] is False
    assert "dataset unavailable" in result.details["metrics"]["evaluation_error"]


def test_factory_refuses_host_execution_without_explicit_acknowledgement(
    tmp_path: Path,
) -> None:
    upstream_root, data_dir, _, _, _ = _official_layout(tmp_path)

    with (
        patch("alphaapollo.reasoning.verification.math.algotune.audit_git_checkout") as audit,
        pytest.raises(ValueError, match="allow_unsafe_host_execution=true"),
    ):
        create_verifier(
            {
                "upstream_root": str(upstream_root),
                "data_dir": str(data_dir),
            }
        )

    audit.assert_not_called()


def test_factory_rejects_non_boolean_host_execution_acknowledgement() -> None:
    with pytest.raises(TypeError, match="must be boolean"):
        create_verifier({"allow_unsafe_host_execution": "true"})


def test_factory_refuses_unattested_source_after_acknowledgement(
    tmp_path: Path,
) -> None:
    upstream_root, data_dir, _, _, _ = _official_layout(tmp_path)

    with (
        patch(
            "alphaapollo.reasoning.verification.math.algotune.audit_git_checkout",
            return_value=False,
        ),
        pytest.raises(ValueError, match="attested Git checkout"),
    ):
        create_verifier(
            {
                "upstream_root": str(upstream_root),
                "data_dir": str(data_dir),
                "allow_unsafe_host_execution": True,
            }
        )


def test_official_verifier_rejects_source_that_becomes_unattestable(
    tmp_path: Path,
) -> None:
    upstream_root, data_dir, _, _, _ = _official_layout(tmp_path)

    with patch(
        "alphaapollo.reasoning.verification.math.algotune.audit_git_checkout",
        side_effect=(True, False),
    ):
        verifier = create_verifier(
            {
                "upstream_root": str(upstream_root),
                "data_dir": str(data_dir),
                "allow_unsafe_host_execution": True,
            }
        )
        with patch("alphaapollo.reasoning.verification.math.algotune.run_candidate_process") as run:
            result = verifier.verify(_request_for(load_tasks(upstream_root)[0]))

    assert result.verdict == "inconclusive"
    assert "no longer attestable" in result.feedback
    run.assert_not_called()


def test_create_verifier_defers_official_command_until_verification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    upstream_root, data_dir, generation_file, _, _ = _official_layout(tmp_path)
    monkeypatch.setenv("ALPHAAPOLLO_TEST_API_KEY", "must-not-reach-candidate")
    monkeypatch.setattr(
        "alphaapollo.reasoning.verification.math.algotune.audit_git_checkout",
        lambda *args, **kwargs: True,
    )

    verifier = create_verifier(
        {
            "upstream_root": str(upstream_root),
            "data_dir": str(data_dir),
            "timeout_s": 12,
            "python_executable": "/fixture/algotune-python",
            "allow_unsafe_host_execution": True,
        }
    )

    assert isinstance(verifier, Verifier)
    temporary_paths: list[Path] = []
    with patch("alphaapollo.reasoning.verification.math.algotune.run_candidate_process") as run:

        def complete(command, **kwargs):
            temporary_paths.append(Path(kwargs["env"]["TMPDIR"]))
            results_dir = Path(command[command.index("--results-dir") + 1])
            assert (results_dir / "alphaapollo" / "toy_speed" / "solver.py").read_text(
                encoding="utf-8"
            ) == ("class Solver:\n    def solve(self, problem, **kwargs):\n        return problem")
            output = Path(command[command.index("--output") + 1])
            output.write_text(
                json.dumps({"toy_speed": {"alphaapollo": {"final_speedup": "3.2500"}}}),
                encoding="utf-8",
            )
            return subprocess.CompletedProcess(command, 0, "", "")

        run.side_effect = complete
        task = load_tasks(upstream_root)[0]
        result = verifier.verify(
            VerificationRequest(
                request_id="toy_speed:verify",
                problem=task.problem,
                candidate=(
                    "Here is the solver:\n"
                    "```python\n"
                    "class Solver:\n"
                    "    def solve(self, problem, **kwargs):\n"
                    "        return problem\n"
                    "```"
                ),
                candidate_ref="candidate-one",
                metadata=dict(task.metadata),
            )
        )

    assert result.verdict == "pass"
    assert result.details["score"] == 3.25
    provenance = result.details["dataset_provenance"]
    assert (
        provenance["generation_file_sha256"]
        == hashlib.sha256(generation_file.read_bytes()).hexdigest()
    )
    assert provenance["generation_task_sha256"] == hashlib.sha256(b"{}").hexdigest()
    assert len(provenance["task_data_sha256"]) == 64
    assert provenance["task_data_file_count"] == 3
    assert [item["path"] for item in provenance["dataset_files"]] == [
        "toy_speed/toy_speed_T100ms_n4_size100_test.jsonl",
        "toy_speed/toy_speed_T100ms_n4_size100_train.jsonl",
    ]
    assert dict(result.details["evaluation_settings"]) == {
        "evaluator": "scripts/evaluate_results.py",
        "timeout_s": 12.0,
        "python_executable": "/fixture/algotune-python",
        "source_revision_verified": True,
        "candidate_execution": "official_evaluator_on_host",
        "allow_unsafe_host_execution": True,
    }
    command = run.call_args.args[0]
    assert command[0] == "/fixture/algotune-python"
    assert command[command.index("--tasks") + 1] == "toy_speed"
    assert "--num-runs" not in command
    assert run.call_args.kwargs["cwd"] == upstream_root.resolve()
    assert run.call_args.kwargs["timeout_s"] == 12.0
    child_environment = run.call_args.kwargs["env"]
    assert "ALPHAAPOLLO_TEST_API_KEY" not in child_environment
    assert child_environment["ALGOTUNE_HF_DISABLE"] == "1"
    assert child_environment["DATA_DIR"] == str(data_dir.resolve())
    assert Path(child_environment["TMPDIR"]).name.startswith("alphaapollo-algotune-")
    assert child_environment["TMP"] == child_environment["TMPDIR"]
    assert child_environment["TEMP"] == child_environment["TMPDIR"]
    assert child_environment["PYTHONDONTWRITEBYTECODE"] == "1"
    assert child_environment["PYTHONPYCACHEPREFIX"].startswith(child_environment["TMPDIR"])
    assert child_environment["XDG_CACHE_HOME"].startswith(child_environment["TMPDIR"])
    assert child_environment["PYTHONHASHSEED"] == "0"
    assert temporary_paths and all(not path.exists() for path in temporary_paths)


def test_official_evaluator_cleans_temporary_files_after_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    upstream_root, data_dir, _, _, _ = _official_layout(tmp_path)
    monkeypatch.setattr(
        "alphaapollo.reasoning.verification.math.algotune.audit_git_checkout",
        lambda *args, **kwargs: True,
    )
    verifier = create_verifier(
        {
            "upstream_root": str(upstream_root),
            "data_dir": str(data_dir),
            "allow_unsafe_host_execution": True,
        }
    )
    task = load_tasks(upstream_root)[0]
    temporary_paths: list[Path] = []

    with patch("alphaapollo.reasoning.verification.math.algotune.run_candidate_process") as run:

        def fail(command, **kwargs):
            temporary_paths.append(Path(kwargs["env"]["TMPDIR"]))
            return subprocess.CompletedProcess(command, 9, "", "fixture failure")

        run.side_effect = fail
        result = verifier.verify(_request_for(task))

    assert result.verdict == "inconclusive"
    assert "exited with code 9" in result.feedback
    assert temporary_paths and all(not path.exists() for path in temporary_paths)


def test_official_evaluator_cleans_temporary_files_after_timeout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    upstream_root, data_dir, _, _, _ = _official_layout(tmp_path)
    monkeypatch.setattr(
        "alphaapollo.reasoning.verification.math.algotune.audit_git_checkout",
        lambda *args, **kwargs: True,
    )
    verifier = create_verifier(
        {
            "upstream_root": str(upstream_root),
            "data_dir": str(data_dir),
            "timeout_s": 0.25,
            "allow_unsafe_host_execution": True,
        }
    )
    task = load_tasks(upstream_root)[0]
    temporary_paths: list[Path] = []

    with patch("alphaapollo.reasoning.verification.math.algotune.run_candidate_process") as run:

        def time_out(command, **kwargs):
            temporary_paths.append(Path(kwargs["env"]["TMPDIR"]))
            raise subprocess.TimeoutExpired(command, kwargs["timeout_s"])

        run.side_effect = time_out
        result = verifier.verify(_request_for(task))

    assert result.verdict == "inconclusive"
    assert "timed out" in result.feedback
    assert temporary_paths and all(not path.exists() for path in temporary_paths)


def test_official_verifier_rejects_root_baseline_data_changed_after_first_score(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    upstream_root, data_dir, _, _, _ = _official_layout(tmp_path)
    monkeypatch.setattr(
        "alphaapollo.reasoning.verification.math.algotune.audit_git_checkout",
        lambda *args, **kwargs: True,
    )
    root_baseline = data_dir / "toy_speed_T50ms_n2_size20_test.jsonl"
    root_baseline.write_text('{"problem": {"value": 20}}\n', encoding="utf-8")
    verifier = create_verifier(
        {
            "upstream_root": str(upstream_root),
            "data_dir": str(data_dir),
            "allow_unsafe_host_execution": True,
        }
    )
    task = load_tasks(upstream_root)[0]
    request = VerificationRequest(
        request_id="toy_speed:verify",
        problem=task.problem,
        candidate=DEFAULT_CANDIDATE,
        candidate_ref="candidate-one",
        metadata=dict(task.metadata),
    )

    with patch("alphaapollo.reasoning.verification.math.algotune.run_candidate_process") as run:

        def complete(command, **kwargs):
            output = Path(command[command.index("--output") + 1])
            output.write_text(
                json.dumps({"toy_speed": {"alphaapollo": {"final_speedup": "2.0000"}}}),
                encoding="utf-8",
            )
            return subprocess.CompletedProcess(command, 0, "", "")

        run.side_effect = complete
        first = verifier.verify(request)
        assert first.verdict == "pass"
        assert "toy_speed_T50ms_n2_size20_test.jsonl" in {
            record["path"] for record in first.details["dataset_provenance"]["dataset_files"]
        }
        root_baseline.write_text('{"problem": {"value": 999}}\n', encoding="utf-8")
        changed = verifier.verify(request)

    assert changed.verdict == "inconclusive"
    assert "changed after it was bound" in changed.feedback
    assert run.call_count == 1


def test_official_verifier_rejects_external_data_changed_during_score(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    upstream_root, data_dir, _, _, _ = _official_layout(tmp_path)
    monkeypatch.setattr(
        "alphaapollo.reasoning.verification.math.algotune.audit_git_checkout",
        lambda *args, **kwargs: True,
    )
    external_file = data_dir / "toy_speed" / "_npy_data" / "ab" / "fixture.npy"
    verifier = create_verifier(
        {
            "upstream_root": str(upstream_root),
            "data_dir": str(data_dir),
            "allow_unsafe_host_execution": True,
        }
    )
    task = load_tasks(upstream_root)[0]
    request = VerificationRequest(
        request_id="toy_speed:verify",
        problem=task.problem,
        candidate=DEFAULT_CANDIDATE,
        candidate_ref="candidate-one",
        metadata=dict(task.metadata),
    )

    with patch("alphaapollo.reasoning.verification.math.algotune.run_candidate_process") as run:

        def complete(command, **kwargs):
            output = Path(command[command.index("--output") + 1])
            output.write_text(
                json.dumps({"toy_speed": {"alphaapollo": {"final_speedup": "2.0000"}}}),
                encoding="utf-8",
            )
            external_file.write_bytes(b"changed-during-evaluation")
            return subprocess.CompletedProcess(command, 0, "", "")

        run.side_effect = complete
        result = verifier.verify(request)

    assert result.verdict == "inconclusive"
    assert "changed after it was bound" in result.feedback
    run.assert_called_once()


def test_official_verifier_rejects_generation_manifest_changed_after_creation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    upstream_root, data_dir, generation_file, _, _ = _official_layout(tmp_path)
    monkeypatch.setattr(
        "alphaapollo.reasoning.verification.math.algotune.audit_git_checkout",
        lambda *args, **kwargs: True,
    )
    verifier = create_verifier(
        {
            "upstream_root": str(upstream_root),
            "data_dir": str(data_dir),
            "allow_unsafe_host_execution": True,
        }
    )
    generation_file.write_text('{"toy_speed": {"target_time_ms": 200}}\n', encoding="utf-8")
    task = load_tasks(upstream_root)[0]

    with patch("alphaapollo.reasoning.verification.math.algotune.run_candidate_process") as run:
        result = verifier.verify(
            VerificationRequest(
                request_id="toy_speed:verify",
                problem=task.problem,
                candidate=DEFAULT_CANDIDATE,
                candidate_ref="candidate-one",
                metadata=dict(task.metadata),
            )
        )

    assert result.verdict == "inconclusive"
    assert "generation manifest changed" in result.feedback
    run.assert_not_called()


def test_verifier_rejects_mismatched_task_provenance() -> None:
    request = _request()
    request = VerificationRequest(
        request_id=request.request_id,
        problem=request.problem,
        candidate=request.candidate,
        candidate_ref=request.candidate_ref,
        metadata={**dict(request.metadata), "source_revision": "different"},
    )

    with pytest.raises(ValueError, match="mismatched source_revision"):
        _verifier(_FakeEvaluator((True, 2.0, ""))).verify(request)


def test_verifier_rejects_mismatched_workflow_input_identity() -> None:
    request = _request()
    request = VerificationRequest(
        request_id=request.request_id,
        problem=request.problem,
        candidate=request.candidate,
        candidate_ref=request.candidate_ref,
        metadata={**dict(request.metadata), "workflow_input_id": "different_task"},
    )
    evaluator = _FakeEvaluator((True, 2.0, ""))

    with pytest.raises(ValueError, match="task_id does not match workflow_input_id"):
        _verifier(evaluator).verify(request)

    assert evaluator.calls == []


def _request_for(task: MathTask) -> VerificationRequest:
    return VerificationRequest(
        request_id=f"{task.input_id}:verify",
        problem=task.problem,
        candidate=DEFAULT_CANDIDATE,
        candidate_ref="candidate-one",
        metadata={**dict(task.metadata), "workflow_input_id": task.input_id},
    )


def _official_layout(tmp_path: Path) -> tuple[Path, Path, Path, Path, Path]:
    upstream_root = tmp_path / "AlgoTune"
    task_root = upstream_root / "AlgoTuneTasks" / "toy_speed"
    task_root.mkdir(parents=True)
    (task_root / "toy_speed.py").write_text("# fixture\n", encoding="utf-8")
    (task_root / "description.txt").write_text(
        "Implement solve(problem) for this fixture.\n\nCategory: test_optimization\n",
        encoding="utf-8",
    )
    script = upstream_root / "scripts" / "evaluate_results.py"
    script.parent.mkdir()
    script.write_text("# official evaluator fixture\n", encoding="utf-8")
    generation_file = upstream_root / "reports" / "generation.json"
    generation_file.parent.mkdir()
    generation_file.write_text('{"toy_speed": {}}\n', encoding="utf-8")
    task_data = tmp_path / "data" / "toy_speed"
    task_data.mkdir(parents=True)
    train_file = task_data / "toy_speed_T100ms_n4_size100_train.jsonl"
    test_file = task_data / "toy_speed_T100ms_n4_size100_test.jsonl"
    external_file = task_data / "_npy_data" / "ab" / "fixture.npy"
    external_file.parent.mkdir(parents=True)
    external_file.write_bytes(b"fixture-numpy-content")
    train_file.write_text(
        json.dumps(
            {
                "problem": {
                    "value": {
                        "__type__": "ndarray_ref",
                        "npy_path": "_npy_data/ab/fixture.npy",
                    }
                }
            }
        )
        + "\n",
        encoding="utf-8",
    )
    test_file.write_text('{"problem": {"value": 2}}\n', encoding="utf-8")
    return upstream_root, task_data.parent, generation_file, train_file, test_file
