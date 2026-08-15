"""Regression tests for the authoritative on-disk report consumer."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

from alphaapollo.common.trajectory.schemas import TRAJECTORY_SCHEMA_VERSION
from alphaapollo.workflows.evaluation.run.runner import (
    METRICS_EVIDENCE_PARTIAL,
    METRICS_EVIDENCE_UNAVAILABLE,
)
from alphaapollo.workflows.evaluation.trajectory_metrics import (
    METRICS_REDUCER_VERSION,
    materialize_trajectory_metrics,
    trajectory_digest,
)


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
    path = root / condition / f"p{problem_index:04d}" / "sample-000" / "result.json"
    path.parent.mkdir(parents=True)
    traj_path = path.parent / "traj.jsonl"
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
        "trajectory_location": str(traj_path),
        "config_digest": "digest",
    }
    if schema_version is not None:
        payload["result_schema_version"] = schema_version
        events = [
            _event(
                "EvidenceAdded",
                "solver",
                {
                    "capture_kind": "model_interaction",
                    "role": "solver",
                    "prompt_tokens": 1,
                    "completion_tokens": 1,
                },
                0,
            )
        ]
        if python_failures:
            events.append(
                _event(
                    "ToolFailed",
                    "solver",
                    {"role": "solver", "round": 0, "request": {"tool_id": "python"}},
                    len(events),
                )
            )
        success_branch = "solver" if python_repairs else "solver-replay"
        events.append(
            _event(
                "ToolCalled",
                success_branch,
                {"role": "solver", "round": 0, "request": {"tool_id": "python"}},
                len(events),
            )
        )
        traj_path.write_text("\n".join(json.dumps(event) for event in events) + "\n")
        payload = materialize_trajectory_metrics(payload, traj_path)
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
    path.write_text(json.dumps(payload), encoding="utf-8")


def _event(event_type: str, branch_id: str, payload: dict, sequence: int) -> dict:
    return {
        "type": event_type,
        "event_id": uuid.uuid4().hex,
        "session_id": "session",
        "branch_id": branch_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "payload": payload,
        "schema_version": "1.0",
        "trajectory_schema_version": TRAJECTORY_SCHEMA_VERSION,
        "sequence": sequence,
    }


def _run_final_report(root: Path, *, check: bool = True) -> subprocess.CompletedProcess[str]:
    repo_root = Path(__file__).resolve().parents[3]
    env = {**os.environ, "PYTHONPATH": str(repo_root)}
    return subprocess.run(
        [sys.executable, "-m", "alphaapollo.workflows.evaluation.final_report", str(root)],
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
    ablation = report["feedback_ablation"]

    assert ablation["primary_metric"] == "repair_success_rate"
    assert ablation["differentiated"] == 1.0
    assert ablation["generic"] == 0.0
    assert ablation["missing"] == 0.0
    # The counts carry the denominator the rate alone cannot: each arm really did have
    # one failure, so these zeros mean "repaired none of them", not "nothing to repair".
    assert ablation["counts"] == {
        "differentiated": {"repair_opportunities": 1, "repair_successes": 1},
        "generic": {"repair_opportunities": 1, "repair_successes": 0},
        "missing": {"repair_opportunities": 1, "repair_successes": 0},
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
    assert "rerun cells whose trajectory evidence is missing/old" in completed.stderr
    assert not (tmp_path / "report.json").exists()


def test_final_report_refreshes_a_stale_reducer_view(tmp_path: Path) -> None:
    _write_result(tmp_path, "python_code", 0, python_repairs=1)
    result_path = tmp_path / "python_code" / "p0000" / "sample-000" / "result.json"
    stale = json.loads(result_path.read_text())
    stale["metrics_reducer_version"] = METRICS_REDUCER_VERSION - 1
    stale["solver_tool_calls"] = 999
    stale["solver_python_tool_failures"] = 999
    result_path.write_text(json.dumps(stale))

    _run_final_report(tmp_path)

    refreshed = json.loads(result_path.read_text())
    assert refreshed["metrics_reducer_version"] == METRICS_REDUCER_VERSION
    assert refreshed["solver_tool_calls"] == 2
    assert refreshed["solver_python_tool_failures"] == 1


def test_final_report_repairs_current_reducer_metric_mismatch(tmp_path: Path) -> None:
    _write_result(tmp_path, "python_code", 0, python_repairs=1)
    result_path = tmp_path / "python_code" / "p0000" / "sample-000" / "result.json"
    tampered = json.loads(result_path.read_text())
    assert tampered["metrics_reducer_version"] == METRICS_REDUCER_VERSION
    tampered["solver_tool_calls"] = 999
    tampered["solver_python_tool_failures"] = 999
    result_path.write_text(json.dumps(tampered))

    _run_final_report(tmp_path)

    refreshed = json.loads(result_path.read_text())
    assert refreshed["solver_tool_calls"] == 2
    assert refreshed["solver_python_tool_failures"] == 1


def test_final_report_validates_and_repairs_typed_error_metrics(tmp_path: Path) -> None:
    _write_result(
        tmp_path,
        "python_code",
        0,
        python_repairs=1,
        extra={
            "final_answer": None,
            "correct": None,
            "verdict": "error",
            "termination_reason": "error",
            "metrics_evidence_status": METRICS_EVIDENCE_PARTIAL,
        },
    )
    result_path = tmp_path / "python_code" / "p0000" / "sample-000" / "result.json"
    tampered = json.loads(result_path.read_text())
    tampered["solver_tool_calls"] = 999
    tampered["prompt_tokens"] = 999
    result_path.write_text(json.dumps(tampered))

    _run_final_report(tmp_path)

    refreshed = json.loads(result_path.read_text())
    report = json.loads((tmp_path / "report.json").read_text())
    assert refreshed["solver_tool_calls"] == 2
    assert refreshed["prompt_tokens"] == 1
    assert report["metrics_evidence"] == {
        "statuses": {METRICS_EVIDENCE_PARTIAL: 1},
        "cost_metrics_are_lower_bounds": True,
    }


def test_final_report_rejects_unavailable_typed_error_metrics(tmp_path: Path) -> None:
    _write_result(
        tmp_path,
        "python_code",
        0,
        extra={
            "final_answer": None,
            "correct": None,
            "verdict": "error",
            "termination_reason": "error",
            "metrics_evidence_status": METRICS_EVIDENCE_UNAVAILABLE,
        },
    )

    completed = _run_final_report(tmp_path, check=False)

    assert completed.returncode == 2
    assert "metrics evidence is unavailable" in completed.stderr
    assert not (tmp_path / "report.json").exists()


def test_final_report_rejects_digest_bound_old_event_schema(tmp_path: Path) -> None:
    _write_result(tmp_path, "python_code", 0, python_repairs=1)
    run_dir = tmp_path / "python_code" / "p0000" / "sample-000"
    result_path = run_dir / "result.json"
    traj_path = run_dir / "traj.jsonl"
    events = [json.loads(line) for line in traj_path.read_text().splitlines()]
    for event in events:
        event.pop("trajectory_schema_version")
    traj_path.write_text("\n".join(json.dumps(event) for event in events) + "\n")
    result = json.loads(result_path.read_text())
    result["trajectory_digest"] = trajectory_digest(traj_path)
    result_path.write_text(json.dumps(result))

    completed = _run_final_report(tmp_path, check=False)

    assert completed.returncode == 2
    assert "evidence schema None" in completed.stderr
    assert not (tmp_path / "report.json").exists()


def test_final_report_rejects_missing_id_execute_failure(tmp_path: Path) -> None:
    _write_result(tmp_path, "python_code", 0, python_repairs=1)
    run_dir = tmp_path / "python_code" / "p0000" / "sample-000"
    result_path = run_dir / "result.json"
    traj_path = run_dir / "traj.jsonl"
    event = json.loads(traj_path.read_text().splitlines()[0])
    event["type"] = "ToolFailed"
    event["payload"] = {
        "role": "solver",
        "round_index": 0,
        "tool_id": None,
        "stage": "execute",
        "code": "nonzero_exit",
        "attempted": True,
    }
    traj_path.write_text(json.dumps(event) + "\n")
    result = json.loads(result_path.read_text())
    result["trajectory_digest"] = trajectory_digest(traj_path)
    result_path.write_text(json.dumps(result))

    completed = _run_final_report(tmp_path, check=False)

    assert completed.returncode == 2
    assert "no canonical tool_id" in completed.stderr
    assert not (tmp_path / "report.json").exists()


def test_final_report_rejects_digest_bound_empty_trajectory(tmp_path: Path) -> None:
    _write_result(tmp_path, "python_code", 0, python_repairs=1)
    run_dir = tmp_path / "python_code" / "p0000" / "sample-000"
    result_path = run_dir / "result.json"
    traj_path = run_dir / "traj.jsonl"
    traj_path.write_text("")
    result = json.loads(result_path.read_text())
    result["trajectory_digest"] = trajectory_digest(traj_path)
    result_path.write_text(json.dumps(result))

    completed = _run_final_report(tmp_path, check=False)

    assert completed.returncode == 2
    assert "trajectory contains no events" in completed.stderr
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
