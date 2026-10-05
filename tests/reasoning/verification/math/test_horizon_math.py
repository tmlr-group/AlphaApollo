"""Offline contract tests for the HorizonMath adapter."""

from __future__ import annotations

import json
import os
import shlex
import sys
import tempfile
from pathlib import Path

import pytest

from alphaapollo.data_preprocess.math.horizon_math.problem import (
    UPSTREAM_REVISION,
    HorizonMathDataError,
    load_tasks,
)
from alphaapollo.reasoning.verification import VerificationRequest
from alphaapollo.reasoning.verification.math.horizon_math import (
    HorizonMathEvaluationError,
    HorizonMathVerifier,
    create_verifier,
)
from alphaapollo.workflows.config import compose_config_mapping, parse_run_config
from alphaapollo.workflows.data import load_prepared_inputs
from alphaapollo.workflows.records import WorkflowInput

FIXTURE_SOURCE = Path(__file__).parent / "fixtures" / "horizon_math"
HORIZON_ROOT = Path(__file__).resolve().parents[4] / "examples" / "math" / "horizon_math"
_DETAIL_KEYS = {
    "benchmark",
    "task_id",
    "valid",
    "benchmark_success",
    "raw_score",
    "score",
    "score_direction",
    "metrics",
    "baseline",
    "diagnostics",
    "source_revision",
    "dataset_provenance",
    "evaluation_settings",
}


def _request(task: WorkflowInput, number: int) -> VerificationRequest:
    return VerificationRequest(
        request_id=f"request-{number}",
        problem=task.problem,
        candidate="def proposed_solution():\n    return 1\n",
        metadata=task.metadata,
        candidate_ref=f"candidate-{number}",
    )


def _synthetic_official_python(tmp_path: Path) -> str:
    """Delegate fixture evaluations while simulating the upstream runtime probe."""

    executable = tmp_path / "synthetic-official-python"
    executable.write_text(
        f"#!{sys.executable}\n"
        "import os\n"
        "import sys\n"
        "code = sys.argv[sys.argv.index('-c') + 1] if '-c' in sys.argv else ''\n"
        "if 'alphaapollo-horizon-math-evaluator-ready' in code:\n"
        '    assert "minimum_python = (3, 12)" in code\n'
        "    assert \"'mpmath'\" in code\n"
        "    print('alphaapollo-horizon-math-evaluator-ready')\n"
        "    raise SystemExit(0)\n"
        "os.execv(sys.executable, [sys.executable, *sys.argv[1:]])\n",
        encoding="utf-8",
    )
    executable.chmod(0o755)
    return str(executable)


@pytest.fixture
def upstream_root(tmp_path: Path) -> Path:
    """Materialize the constructed three-mode fixture in HorizonMath's layout."""

    root = tmp_path / "HorizonMath"
    data = root / "data"
    scripts = root / "scripts"
    data.mkdir(parents=True)
    scripts.mkdir()
    for name in ("problems_full.json", "baselines.json"):
        (data / name).write_bytes((FIXTURE_SOURCE / "catalog" / name).read_bytes())
    (scripts / "evaluate.py").write_bytes((FIXTURE_SOURCE / "scripts" / "evaluate.py").read_bytes())
    return root


def test_load_tasks_projects_only_public_catalog_fields(upstream_root: Path) -> None:
    tasks = load_tasks(upstream_root)

    assert tuple(task.input_id for task in tasks) == (
        "numeric_demo",
        "best_known_demo",
        "construction_demo",
    )
    assert all(isinstance(task, WorkflowInput) for task in tasks)
    assert tasks[0].metadata["evaluation_mode"] == "ground_truth_computable"
    assert set(tasks[0].metadata) == {
        "benchmark",
        "task_id",
        "domain",
        "output_type",
        "evaluation_mode",
        "solvability",
        "source_url",
    }
    assert "numeric_value" not in tasks[0].metadata
    assert "123456789.9876543210123456789" not in repr(tasks[0])


def test_packaged_recipe_reads_an_external_catalog(upstream_root: Path) -> None:
    raw = compose_config_mapping(HORIZON_ROOT / "config.yaml")
    verifier_options = raw["verifiers"]["benchmark"]["options"]["config"]

    assert verifier_options["source_revision"] == UPSTREAM_REVISION
    assert verifier_options["allow_unsafe_host_execution"] is False
    assert raw["dataset"]["path"] == "prepared/tasks.jsonl"
    assert not {
        "workspace_root",
        "reuse_workspace",
        "keep_workspaces",
    }.intersection(raw["runtimes"]["solver"]["options"])

    raw["dataset"].update(
        path=str(upstream_root / "data" / "problems_full.json"),
        format="json",
        input_key="prompt",
        metadata_keys=["domain", "output_type", "evaluation_mode", "solvability"],
    )
    verifier_options["upstream_root"] = str(upstream_root)
    config = parse_run_config(raw, base_dir=HORIZON_ROOT)
    tasks = load_prepared_inputs(config)

    assert config.workflow.name == "horizon_math_one_shot"
    assert tuple(task.input_id for task in tasks) == (
        "numeric_demo",
        "best_known_demo",
        "construction_demo",
    )
    request = VerificationRequest(
        request_id="config-task",
        problem=tasks[0].problem,
        candidate="def proposed_solution():\n    return 1\n",
        metadata={**dict(tasks[0].metadata), "workflow_input_id": tasks[0].input_id},
    )
    result = HorizonMathVerifier(
        upstream_root,
        evaluator=lambda **_: {"success": True, "matching_digits": 20},
    ).verify(request)
    assert result.verdict == "pass"
    assert result.trust_level == 0
    assert result.false_positive_risk == 1.0


def test_load_tasks_rejects_duplicate_problem_ids(tmp_path: Path) -> None:
    data = tmp_path / "data"
    data.mkdir()
    record = {
        "id": "duplicate",
        "prompt": "A public problem.",
        "output_type": "constant",
        "domain": "number_theory",
        "evaluation_mode": "ground_truth_computable",
        "solvability": 0,
    }
    (data / "problems_full.json").write_text(
        json.dumps([record, record]),
        encoding="utf-8",
    )

    with pytest.raises(HorizonMathDataError, match="duplicate HorizonMath problem id"):
        load_tasks(tmp_path)


def test_official_cli_bridge_projects_all_three_evaluation_modes(
    upstream_root: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scratch = tmp_path / "evaluator-tmp"
    scratch.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))
    monkeypatch.setenv("EXAMPLE_API_KEY", "must-not-reach-the-evaluator")
    monkeypatch.setenv("SAGE_CMD", "ambient-sage-command-must-not-be-forwarded")
    monkeypatch.setattr(
        "alphaapollo.reasoning.verification.math.horizon_math.audit_git_checkout",
        lambda *args, **kwargs: True,
    )
    configured_sage_command = shlex.join((sys.executable, "-I"))
    resolved_sage_command = shlex.join((str(Path(sys.executable).absolute()), "-I"))
    tasks = load_tasks(upstream_root)
    verifier = create_verifier(
        {
            "upstream_root": str(upstream_root),
            "timeout_s": 5,
            "required_digits": 20,
            "python_executable": _synthetic_official_python(tmp_path),
            "sage_command": configured_sage_command,
            "allow_unsafe_host_execution": True,
        }
    )

    results = verifier.verify_batch([_request(task, index) for index, task in enumerate(tasks)])

    assert [result.request_id for result in results] == [
        "request-0",
        "request-1",
        "request-2",
    ]
    assert all(_DETAIL_KEYS == set(result.details) for result in results)
    assert all(result.verdict == "pass" for result in results)
    assert all(result.details["score_direction"] == "maximize" for result in results)

    numeric, best_known, construction = results
    assert numeric.details["raw_score"] == 24
    assert numeric.details["score"] == 24.0
    assert numeric.details["metrics"]["matching_digits"] == 24
    assert numeric.details["metrics"]["credential_forwarded"] is False
    assert numeric.details["metrics"]["sage_command"] == resolved_sage_command
    assert numeric.details["metrics"]["upstream_data_visible_from_cwd"] is False
    assert numeric.details["evaluation_settings"]["sage_command"] == resolved_sage_command
    assert numeric.details["evaluation_settings"]["candidate_execution"] == (
        "official_evaluator_on_host"
    )
    assert numeric.details["evaluation_settings"]["allow_unsafe_host_execution"] is True
    assert numeric.details["evaluation_settings"]["source_revision_verified"] is True
    assert numeric.trust_level == 0
    assert numeric.false_positive_risk == 1.0
    assert numeric.details["baseline"] is None
    assert os.environ["SAGE_CMD"] == "ambient-sage-command-must-not-be-forwarded"

    assert best_known.details["valid"] is True
    assert best_known.details["benchmark_success"] is True
    assert best_known.details["raw_score"] == 2.5
    assert best_known.details["score"] == -2.5
    assert best_known.details["metrics"]["validator_metrics"]["ratio"] == 2.5
    assert best_known.details["baseline"]["result"] == "beats_baseline"

    assert construction.details["raw_score"] == 1.0
    assert construction.details["score"] == 1.0
    assert construction.details["metrics"]["validator_message"] == "exact identity verified"
    assert list(scratch.iterdir()) == []


@pytest.mark.parametrize(
    ("evaluator_source", "timeout_s", "message"),
    (
        ("if __name__ == '__main__':\n    raise SystemExit(7)\n", 5.0, "returned no JSON"),
        (
            "import time\nif __name__ == '__main__':\n    time.sleep(10)\n",
            0.05,
            "exceeded the 0.1s timeout",
        ),
    ),
)
def test_official_cli_cleans_temporary_files_after_failure_or_timeout(
    upstream_root: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    evaluator_source: str,
    timeout_s: float,
    message: str,
) -> None:
    scratch = tmp_path / "evaluator-tmp"
    scratch.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))
    monkeypatch.setattr(
        "alphaapollo.reasoning.verification.math.horizon_math.audit_git_checkout",
        lambda *args, **kwargs: True,
    )
    (upstream_root / "scripts" / "evaluate.py").write_text(
        evaluator_source,
        encoding="utf-8",
    )
    task = load_tasks(upstream_root)[0]

    with pytest.raises(HorizonMathEvaluationError, match=message):
        create_verifier(
            {
                "upstream_root": str(upstream_root),
                "timeout_s": timeout_s,
                "python_executable": _synthetic_official_python(tmp_path),
                "allow_unsafe_host_execution": True,
            }
        ).verify(_request(task, 0))

    assert list(scratch.iterdir()) == []


def test_valid_but_below_baseline_keeps_signal_without_benchmark_success(
    upstream_root: Path,
) -> None:
    task = load_tasks(upstream_root)[1]

    def evaluate(**_: object) -> dict[str, object]:
        return {
            "problem_id": task.input_id,
            "valid": True,
            "validator_message": "valid construction below the benchmark",
            "validator_metrics": {"ratio": 2.8},
            "baseline_comparison": {
                "result": "below_baseline",
                "achieved_value": 2.8,
                "baseline_value": 2.639,
                "direction": "minimize",
            },
            "error_type": None,
            "error_message": None,
        }

    verifier = HorizonMathVerifier(upstream_root, evaluator=evaluate)
    result = verifier.verify(_request(task, 1))

    assert result.verdict == "pass"
    assert result.details["valid"] is True
    assert result.details["benchmark_success"] is False
    assert result.details["raw_score"] == 2.8
    assert result.details["score"] == -2.8


def test_missing_baseline_cannot_count_as_benchmark_success(upstream_root: Path) -> None:
    task = load_tasks(upstream_root)[1]

    def evaluate(**_: object) -> dict[str, object]:
        return {
            "problem_id": task.input_id,
            "valid": True,
            "validator_message": "valid construction without a comparable baseline",
            "validator_metrics": {"ratio": 2.5},
            "baseline_comparison": {
                "result": "no_baseline",
                "achieved_value": None,
                "baseline_value": None,
                "direction": None,
            },
            "error_type": None,
            "error_message": None,
        }

    result = HorizonMathVerifier(upstream_root, evaluator=evaluate).verify(_request(task, 1))

    assert result.verdict == "pass"
    assert result.details["valid"] is True
    assert result.details["benchmark_success"] is False
    assert result.details["raw_score"] is None
    assert result.details["score"] is None


@pytest.mark.parametrize(
    ("task_index", "evaluation", "expected_raw_score"),
    (
        (
            0,
            {
                "success": False,
                "matching_digits": None,
                "error_type": "execution",
                "error_message": "candidate failed",
            },
            0.0,
        ),
        (
            1,
            {
                "valid": False,
                "validator_message": "invalid construction",
                "baseline_comparison": {
                    "result": "below_baseline",
                    "achieved_value": 0.0,
                    "baseline_value": 2.639,
                    "direction": "minimize",
                },
            },
            0.0,
        ),
        (
            2,
            {
                "valid": False,
                "validator_message": "invalid construction",
            },
            0.0,
        ),
    ),
)
def test_invalid_results_have_no_common_score(
    upstream_root: Path,
    task_index: int,
    evaluation: dict[str, object],
    expected_raw_score: float,
) -> None:
    task = load_tasks(upstream_root)[task_index]

    result = HorizonMathVerifier(
        upstream_root,
        evaluator=lambda **_: evaluation,
    ).verify(_request(task, task_index))

    assert result.verdict == "fail"
    assert result.details["valid"] is False
    assert result.details["benchmark_success"] is False
    assert result.details["raw_score"] == expected_raw_score
    assert result.details["score"] is None


def test_numeric_partial_result_is_valid_but_does_not_pass(upstream_root: Path) -> None:
    task = load_tasks(upstream_root)[0]

    def evaluate(**_: object) -> dict[str, object]:
        return {
            "success": False,
            "matching_digits": 7,
            "actual_value": "1234567",
            "expected_value": "123456789.9876543210123456789",
            "error_type": "comparison",
            "error_message": "Only 7 digits match",
        }

    result = HorizonMathVerifier(upstream_root, evaluator=evaluate).verify(_request(task, 0))

    assert result.verdict == "pass"
    assert result.details["valid"] is True
    assert result.details["benchmark_success"] is False
    assert result.details["raw_score"] == 7
    assert result.details["score"] == 7.0


def test_verifier_rejects_mismatched_workflow_identity(upstream_root: Path) -> None:
    task = load_tasks(upstream_root)[0]
    request = _request(task, 0)
    request = VerificationRequest(
        request_id=request.request_id,
        problem=request.problem,
        candidate=request.candidate,
        candidate_ref=request.candidate_ref,
        metadata={**dict(request.metadata), "workflow_input_id": "different-task"},
    )

    with pytest.raises(ValueError, match="task_id does not match workflow_input_id"):
        HorizonMathVerifier(upstream_root, evaluator=lambda **_: {}).verify(request)


def test_verifier_rejects_catalog_changes_during_evaluation(upstream_root: Path) -> None:
    task = load_tasks(upstream_root)[0]

    def mutate_catalog(**_: object) -> dict[str, object]:
        catalog = upstream_root / "data" / "problems_full.json"
        catalog.write_text(catalog.read_text(encoding="utf-8") + "\n", encoding="utf-8")
        return {"success": True, "matching_digits": 20}

    verifier = HorizonMathVerifier(upstream_root, evaluator=mutate_catalog)

    with pytest.raises(HorizonMathEvaluationError, match="changed after verifier creation"):
        verifier.verify(_request(task, 0))


def test_factory_rejects_unknown_configuration() -> None:
    with pytest.raises(ValueError, match="unknown keys"):
        create_verifier(
            {
                "upstream_root": str(FIXTURE_SOURCE),
                "unsupported": True,
            }
        )


def test_factory_rejects_unaudited_source_revision() -> None:
    with pytest.raises(ValueError, match="audited revision"):
        create_verifier(
            {
                "upstream_root": str(FIXTURE_SOURCE),
                "source_revision": "moving-main",
            }
        )


def test_factory_refuses_host_execution_without_explicit_acknowledgement(
    upstream_root: Path,
) -> None:
    with pytest.raises(ValueError, match="allow_unsafe_host_execution=true"):
        create_verifier({"upstream_root": str(upstream_root)})


def test_factory_rejects_non_boolean_host_execution_acknowledgement(
    upstream_root: Path,
) -> None:
    with pytest.raises(TypeError, match="must be boolean"):
        create_verifier(
            {
                "upstream_root": str(upstream_root),
                "allow_unsafe_host_execution": "true",
            }
        )


def test_factory_refuses_unattested_source_after_acknowledgement(
    upstream_root: Path,
) -> None:
    with pytest.raises(ValueError, match="attested Git checkout"):
        create_verifier(
            {
                "upstream_root": str(upstream_root),
                "allow_unsafe_host_execution": True,
            }
        )


def test_verifier_rejects_source_that_becomes_unattestable(
    upstream_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    audit_results = iter((True, False))
    monkeypatch.setattr(
        "alphaapollo.reasoning.verification.math.horizon_math.audit_git_checkout",
        lambda *args, **kwargs: next(audit_results),
    )
    task = load_tasks(upstream_root)[0]
    verifier = HorizonMathVerifier(
        upstream_root,
        evaluator=lambda **_: {"success": True, "matching_digits": 20},
    )

    with pytest.raises(HorizonMathEvaluationError, match="no longer attestable"):
        verifier.verify(_request(task, 0))


def test_factory_rejects_missing_sage_executable(upstream_root: Path) -> None:
    with pytest.raises(ValueError, match="sage_command executable was not found"):
        create_verifier(
            {
                "upstream_root": str(upstream_root),
                "sage_command": "definitely-not-an-installed-sage-executable --flag",
            }
        )


def test_ambient_sage_command_is_not_forwarded_without_explicit_config(
    upstream_root: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SAGE_CMD", "ambient-sage-command-must-not-be-forwarded")
    monkeypatch.setattr(
        "alphaapollo.reasoning.verification.math.horizon_math.audit_git_checkout",
        lambda *args, **kwargs: True,
    )
    task = load_tasks(upstream_root)[0]

    result = create_verifier(
        {
            "upstream_root": str(upstream_root),
            "python_executable": _synthetic_official_python(tmp_path),
            "allow_unsafe_host_execution": True,
        }
    ).verify(_request(task, 0))

    assert result.details["metrics"]["sage_command"] is None
    assert result.details["evaluation_settings"]["sage_command"] is None
    assert os.environ["SAGE_CMD"] == "ambient-sage-command-must-not-be-forwarded"
