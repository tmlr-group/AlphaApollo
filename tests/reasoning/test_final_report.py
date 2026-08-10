"""Regression tests for the authoritative on-disk report consumer."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path


def _write_result(
    root: Path,
    condition: str,
    problem_index: int,
    *,
    schema_version: int | None = 1,
    python_failures: int = 1,
    python_repairs: int = 0,
    extra: dict[str, object] | None = None,
) -> None:
    payload = {
        "problem_id": f"p{problem_index}",
        "problem_index": problem_index,
        "condition": condition,
        "seed": 0,
        "final_answer": "1",
        "correct": True,
        "verdict": "pass",
        "rounds": 1,
        "termination_reason": "verifier_pass",
        "solver_tool_calls": 2,
        "verifier_tool_calls": 0,
        "solver_tool_failures": python_failures,
        "verifier_tool_failures": 0,
        "solver_python_tool_failures": python_failures,
        "verifier_python_tool_failures": 0,
        "solver_python_tool_repairs": python_repairs,
        "verifier_python_tool_repairs": 0,
        "prompt_tokens": 1,
        "completion_tokens": 1,
        "wall_seconds": 0.1,
        "trajectory_location": "traj.jsonl",
        "config_digest": "digest",
    }
    if schema_version is not None:
        payload["result_schema_version"] = schema_version
    else:
        for field in (
            "solver_python_tool_failures",
            "verifier_python_tool_failures",
            "solver_python_tool_repairs",
            "verifier_python_tool_repairs",
        ):
            payload.pop(field)
    if extra is not None:
        payload.update(extra)
    path = root / condition / f"p{problem_index:04d}" / "sample-000" / "result.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _run_final_report(root: Path, *, check: bool = True) -> subprocess.CompletedProcess[str]:
    repo_root = Path(__file__).resolve().parents[2]
    env = {**os.environ, "PYTHONPATH": str(repo_root)}
    return subprocess.run(
        [sys.executable, str(repo_root / "scripts/final_report.py"), str(root)],
        cwd=repo_root,
        env=env,
        check=check,
        capture_output=True,
        text=True,
    )


def test_final_report_loads_python_counters(tmp_path: Path) -> None:
    _write_result(tmp_path, "python_code", 0, python_repairs=1)
    _write_result(tmp_path, "python_code_generic_feedback", 0)
    _write_result(tmp_path, "python_code_missing_feedback", 0)

    _run_final_report(tmp_path)

    report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert report["feedback_ablation"] == {
        "primary_metric": "repair_success_rate",
        "definition": "failed Python calls whose next Python attempt succeeds",
        "differentiated": 1.0,
        "generic": 0.0,
        "missing": 0.0,
    }


def test_final_report_rejects_legacy_schema_instead_of_publishing_partial_data(
    tmp_path: Path,
) -> None:
    _write_result(tmp_path, "python_code", 0, python_repairs=1)
    # This pre-#170 row must not be interpreted as a fourth failure with zero
    # repairs or be silently omitted from a seemingly complete report.
    _write_result(
        tmp_path,
        "python_code",
        1,
        schema_version=None,
        python_failures=100,
        python_repairs=0,
    )

    completed = _run_final_report(tmp_path, check=False)

    assert completed.returncode == 2
    assert "expected result_schema_version=1" in completed.stderr
    assert "rerun those cells with the current batch schema" in completed.stderr
    assert not (tmp_path / "report.json").exists()


def test_final_report_preserves_plan_mode_audit_fields(tmp_path: Path) -> None:
    _write_result(
        tmp_path,
        "python_code",
        0,
        extra={
            "plan_mode": "consensus",
            "n_branches": 2,
            "vote": {
                "winner": "1",
                "groups": [{"answer": "1", "count": 2, "branches": ["b0", "b1"]}],
                "abstained": [],
            },
        },
    )
    _write_result(
        tmp_path,
        "python_code",
        1,
        extra={
            "plan_mode": "custom",
            "n_branches": 3,
            "retries_exhausted": ["check"],
        },
    )

    _run_final_report(tmp_path)

    plan = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))["plan_mode"]
    assert plan["modes"] == {"consensus": 1, "custom": 1}
    assert plan["branches_per_run"] == [2, 3]
    assert plan["total_branches"] == 5
    assert plan["consensus"]["runs"][0]["winner"] == "1"
    assert plan["retries_exhausted"]["runs"][0]["verifiers"] == ["check"]
