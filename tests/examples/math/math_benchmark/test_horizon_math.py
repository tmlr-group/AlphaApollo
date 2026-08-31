"""Offline contract tests for the HorizonMath adapter."""

from __future__ import annotations

import json
import os
import shlex
import sys
from pathlib import Path

import pytest

from alphaapollo.reasoning.verification import VerificationRequest
from alphaapollo.workflows.records import WorkflowInput
from examples.math.horizon_math import (
    UPSTREAM_REVISION,
    HorizonMathDataError,
    HorizonMathVerifier,
    create_verifier,
    load_tasks,
)

FIXTURE_SOURCE = Path(__file__).parent / "fixtures" / "horizon_math"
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
    assert tasks[0].metadata["source_revision"] == UPSTREAM_REVISION
    assert len(tasks[0].metadata["catalog_sha256"]) == 64
    assert len(tasks[0].metadata["baselines_sha256"]) == 64
    assert "numeric_value" not in tasks[0].metadata
    assert "123456789.9876543210123456789" not in repr(tasks[0])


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
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("EXAMPLE_API_KEY", "must-not-reach-the-evaluator")
    monkeypatch.setenv("SAGE_CMD", "ambient-sage-command-must-not-be-forwarded")
    configured_sage_command = shlex.join((sys.executable, "-I"))
    resolved_sage_command = shlex.join((str(Path(sys.executable).absolute()), "-I"))
    tasks = load_tasks(upstream_root)
    verifier = create_verifier(
        {
            "upstream_root": str(upstream_root),
            "timeout_s": 5,
            "required_digits": 20,
            "sage_command": configured_sage_command,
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


def test_verifier_rejects_mismatched_catalog_provenance(upstream_root: Path) -> None:
    task = load_tasks(upstream_root)[0]
    request = _request(task, 0)
    request = VerificationRequest(
        request_id=request.request_id,
        problem=request.problem,
        candidate=request.candidate,
        candidate_ref=request.candidate_ref,
        metadata={**dict(request.metadata), "catalog_sha256": "0" * 64},
    )

    with pytest.raises(ValueError, match="mismatched catalog_sha256"):
        HorizonMathVerifier(upstream_root, evaluator=lambda **_: {}).verify(request)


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
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SAGE_CMD", "ambient-sage-command-must-not-be-forwarded")
    task = load_tasks(upstream_root)[0]

    result = create_verifier({"upstream_root": str(upstream_root)}).verify(_request(task, 0))

    assert result.details["metrics"]["sage_command"] is None
    assert result.details["evaluation_settings"]["sage_command"] is None
    assert os.environ["SAGE_CMD"] == "ambient-sage-command-must-not-be-forwarded"
