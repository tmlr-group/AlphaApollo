"""Truth-preserving report projections for unified Math evaluation."""

from __future__ import annotations

import json
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from types import MappingProxyType, SimpleNamespace

import pytest

from alphaapollo.common.environment import EnvironmentTransition
from alphaapollo.common.generation import GenerationResponse, Provenance, ToolCall
from alphaapollo.reasoning.runtime import AgentResult, AgentTurn
from alphaapollo.reasoning.verification import VerificationResult
from alphaapollo.workflows.records import StepResult, WorkflowResult
from examples.math.evaluation_report import plain_json, project_result, summarize


class Label(Enum):
    READY = "ready"


@dataclass(frozen=True)
class ExampleRecord:
    path: Path
    label: Label
    values: tuple[int, ...]


def test_plain_json_projects_immutable_python_records() -> None:
    value = MappingProxyType({"record": ExampleRecord(Path("result.json"), Label.READY, (1, 2))})

    projected = plain_json(value)

    assert projected == {"record": {"path": "result.json", "label": "ready", "values": [1, 2]}}
    json.dumps(projected, allow_nan=False)


def test_project_result_preserves_official_evidence_without_candidate_text() -> None:
    secret_candidate = "candidate source must remain in native artifacts"
    call = ToolCall("call-1", "python", "{}")
    response = GenerationResponse(
        request_id="generation-1",
        content="done",
        tool_calls=(call,),
        usage={"input": 11, "output": 4, "cacheRead": 3},
        backend_metadata={"model": "provider-reported-model"},
    )
    transition = EnvironmentTransition(
        observation="ok",
        reward=0,
        done=True,
        termination_reason="final",
        metadata={
            "tool_request": {"call_id": "call-1", "tool_id": "python"},
            "tool_record": {"tool_id": "python", "exit_code": 0},
        },
    )
    agent = AgentResult(
        task_id="solver-result",
        final_text=secret_candidate,
        turns=(
            AgentTurn(
                index=0,
                generation_request=SimpleNamespace(model="configured-model"),
                generation_response=response,
                environment_transition=transition,
            ),
        ),
    )
    first = VerificationResult(
        request_id="verify-1",
        verdict="fail",
        candidate=secret_candidate,
        candidate_ref=agent.task_id,
        details={"valid": False, "metrics": {"attempt": 1}},
    )
    final = VerificationResult(
        request_id="verify-2",
        verdict="pass",
        candidate=secret_candidate,
        candidate_ref=agent.task_id,
        feedback="official evaluator accepted the submission",
        details={
            "valid": True,
            "benchmark_success": False,
            "raw_score": 7.5,
            "score": -7.5,
            "metrics": {"judge": "accepted"},
            "source_revision": "abc123",
        },
    )
    workflow = _workflow(agent, first, final)

    projected = project_result(workflow)

    assert projected["status"] == "completed"
    assert projected["verdict"] == "pass"
    assert projected["valid"] is True
    assert projected["benchmark_success"] is False
    assert projected["raw_score"] == 7.5
    assert projected["score"] == -7.5
    assert projected["details"]["source_revision"] == "abc123"
    assert projected["verification_history"] == [
        {
            "iteration": 1,
            "step_id": "verify",
            "branch": 0,
            "verdict": "fail",
            "details": {"valid": False, "metrics": {"attempt": 1}},
        },
        {
            "iteration": 2,
            "step_id": "verify",
            "branch": 0,
            "verdict": "pass",
            "details": final.details,
        },
    ]
    assert projected["models"] == ["provider-reported-model"]
    assert projected["tool_calls"] == {"attempted": 1, "executed": 1, "unmatched": 0}
    assert projected["tokens"] == {"input": 11, "output": 4, "cached": 3}
    assert projected["candidate_ref"] == "solver-result"
    assert projected["trajectory_refs"] == ["solver-result"]
    encoded = json.dumps(projected, allow_nan=False)
    assert secret_candidate not in encoded
    assert "configured-model" not in encoded


def test_project_result_keeps_unknown_usage_and_model_null() -> None:
    agent = AgentResult(
        task_id="solver-result",
        final_text="answer",
        turns=(
            AgentTurn(
                0,
                SimpleNamespace(model="configured-only"),
                GenerationResponse(
                    "generation-1",
                    "answer",
                    provenance=Provenance("configured-policy", "configured-tokenizer"),
                ),
                EnvironmentTransition("done", 0, True, termination_reason="final"),
            ),
        ),
    )
    workflow = WorkflowResult(
        input_id="task",
        workflow_name="benchmark",
        steps=(StepResult("task", "solve", "solver", 1, 0, agent),),
        output=agent,
        selected_step_id="solve",
        selected_branch_index=0,
        status="completed",
    )

    projected = project_result(workflow)

    assert projected["status"] == "incomplete"
    assert projected["models"] is None
    assert projected["tokens"] == {"input": None, "output": None, "cached": None}
    assert projected["valid"] is None
    assert projected["benchmark_success"] is None


def test_project_result_reports_inconclusive_reason() -> None:
    final = VerificationResult(
        request_id="verify",
        verdict="inconclusive",
        candidate="answer",
        feedback="fallback feedback",
        details={"metrics": {"error_message": "official evaluator timed out"}},
    )
    workflow = WorkflowResult(
        input_id="task",
        workflow_name="benchmark",
        steps=(StepResult("task", "verify", "verifier", 1, 0, final),),
        output=final,
        selected_step_id="verify",
        selected_branch_index=0,
        status="completed",
    )

    projected = project_result(workflow)

    assert projected["status"] == "inconclusive"
    assert projected["error"] == "official evaluator timed out"


@pytest.mark.parametrize(
    ("termination_reason", "expected_status"),
    (("timeout", "timeout"), ("external_error", "error"), ("error", "error")),
)
def test_project_result_promotes_recorded_runtime_failures_without_losing_verifier_evidence(
    termination_reason: str,
    expected_status: str,
) -> None:
    agent = AgentResult(
        task_id="solver-result",
        final_text="partial candidate",
        termination_reason=termination_reason,
    )
    final = VerificationResult(
        request_id="verify",
        verdict="fail",
        candidate="partial candidate",
        candidate_ref=agent.task_id,
        feedback="official evaluator rejected the partial candidate",
        details={
            "valid": False,
            "benchmark_success": False,
            "raw_score": None,
            "score": None,
            "metrics": {"judge": "rejected"},
        },
    )
    workflow = WorkflowResult(
        input_id="task",
        workflow_name="benchmark",
        steps=(
            StepResult("task", "solve", "solver", 1, 0, agent),
            StepResult("task", "verify", "verifier", 1, 0, final),
        ),
        output=final,
        selected_step_id="verify",
        selected_branch_index=0,
        status="completed",
    )

    projected = project_result(workflow)

    assert projected["status"] == expected_status
    assert projected["error"] == (f"agent 'solver-result' terminated with {termination_reason!r}")
    assert projected["verdict"] == "fail"
    assert projected["feedback"] == "official evaluator rejected the partial candidate"
    assert projected["details"] == final.details
    assert projected["verification_history"][0]["details"] == final.details
    assert projected["agent_failures"] == [
        {
            "task_id": "solver-result",
            "termination_reason": termination_reason,
            "affects_status": True,
        }
    ]


def test_project_result_does_not_fail_a_recovered_final_candidate() -> None:
    timed_out = AgentResult(
        task_id="solver-timeout",
        final_text="partial candidate",
        termination_reason="timeout",
    )
    recovered = AgentResult(
        task_id="solver-recovered",
        final_text="complete candidate",
        termination_reason="final",
    )
    final = VerificationResult(
        request_id="verify",
        verdict="pass",
        candidate="complete candidate",
        candidate_ref=recovered.task_id,
        feedback="accepted after recovery",
        details={
            "valid": True,
            "benchmark_success": True,
            "raw_score": 4.0,
            "score": 4.0,
        },
    )
    workflow = WorkflowResult(
        input_id="task",
        workflow_name="benchmark",
        steps=(
            StepResult("task", "solve", "solver", 1, 0, timed_out),
            StepResult("task", "solve", "solver", 2, 0, recovered),
            StepResult("task", "verify", "verifier", 1, 0, final),
        ),
        output=final,
        selected_step_id="verify",
        selected_branch_index=0,
        status="completed",
    )

    projected = project_result(workflow)

    assert projected["status"] == "completed"
    assert projected["error"] is None
    assert projected["benchmark_success"] is True
    assert projected["agent_failures"] == [
        {
            "task_id": "solver-timeout",
            "termination_reason": "timeout",
            "affects_status": False,
        }
    ]


def test_summarize_reports_coverage_and_only_within_task_score_statistics() -> None:
    manifest = [
        {"task_id": 0, "official_task_id": "alpha"},
        {"task_id": 1, "official_task_id": "beta"},
    ]
    rows = [
        _row(0, "alpha", "completed", score=1.0, success=True),
        _row(0, "alpha", "completed", score=3.0, success=False),
        _row(0, "alpha", "error"),
        _row(1, "beta", "completed", score=100.0, success=True),
        _row(1, "beta", "pending"),
    ]

    summary = summarize(rows, manifest, repeats=3)

    assert summary["selected_task_count"] == 2
    assert summary["expected_attempts"] == 6
    assert summary["recorded_attempts"] == 5
    assert summary["completed_attempts"] == 3
    assert summary["status_counts"] == {
        "completed": 3,
        "inconclusive": 0,
        "incomplete": 0,
        "pending": 1,
        "blocked": 0,
        "error": 1,
        "timeout": 0,
        "cancelled": 0,
        "not_run": 1,
        "unknown": 0,
    }
    assert summary["coverage"] == {"completed": 3, "expected": 6, "rate": 0.5}
    assert summary["benchmark_success"] == {
        "successes": 2,
        "denominator": 3,
        "rate": pytest.approx(2 / 3),
    }
    assert summary["tasks"][0]["score"] == {
        "count": 2,
        "best": 3.0,
        "mean": 2.0,
        "population_stdev": 1.0,
    }
    assert summary["tasks"][1]["score"] == {
        "count": 1,
        "best": 100.0,
        "mean": 100.0,
        "population_stdev": 0.0,
    }
    assert "score" not in summary


def test_summarize_rejects_invalid_repeat_count() -> None:
    with pytest.raises(ValueError, match="positive integer"):
        summarize([], [], repeats=0)


def test_summarize_excludes_noncompleted_scores_and_successes() -> None:
    manifest = [{"task_id": 0, "official_task_id": "alpha"}]
    rows = [
        _row(0, "alpha", "completed", score=2.0, success=True),
        _row(0, "alpha", "inconclusive", score=100.0, success=False),
        _row(0, "alpha", "error", score=1000.0, success=True),
    ]

    summary = summarize(rows, manifest, repeats=3)

    assert summary["benchmark_success"] == {
        "successes": 1,
        "denominator": 1,
        "rate": 1.0,
    }
    assert summary["tasks"][0]["score"] == {
        "count": 1,
        "best": 2.0,
        "mean": 2.0,
        "population_stdev": 0.0,
    }
    assert summary["tasks"][0]["benchmark_success"] == summary["benchmark_success"]


def _workflow(
    agent: AgentResult,
    first: VerificationResult,
    final: VerificationResult,
) -> WorkflowResult:
    return WorkflowResult(
        input_id="task",
        workflow_name="benchmark",
        steps=(
            StepResult("task", "solve", "solver", 1, 0, agent),
            StepResult("task", "verify", "verifier", 1, 0, first),
            StepResult("task", "verify", "verifier", 2, 0, final),
        ),
        output=final,
        selected_step_id="verify",
        selected_branch_index=0,
        status="completed",
    )


def _row(
    task_id: int,
    official_task_id: str,
    status: str,
    *,
    score: float | None = None,
    success: bool | None = None,
) -> dict[str, object]:
    return {
        "task_id": task_id,
        "official_task_id": official_task_id,
        "status": status,
        "score": score,
        "benchmark_success": success,
    }
