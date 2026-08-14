from __future__ import annotations

import json
from pathlib import Path

import pytest

from alphaapollo.reasoning.runtime import AgentResult
from alphaapollo.workflows.evaluation import EvaluationError, evaluate_results, load_private_rows
from alphaapollo.workflows.evaluation.graders import GraderError, extract_final_answer
from alphaapollo.workflows.workflow import WorkflowResult


def _result(task_uid: str, text: str) -> WorkflowResult:
    output = AgentResult(task_id=f"{task_uid}:solve", final_text=text)
    return WorkflowResult(
        input_id=task_uid,
        workflow_name="test",
        steps=(),
        output=output,
        selected_step_id="solve",
        selected_branch_index=0,
        status="completed",
    )


def _private(task_uid: str, answer: str = "204") -> dict[str, object]:
    return {
        "task_uid": task_uid,
        "answer": answer,
        "grader_id": "integer_answer",
        "answer_space": {"kind": "integer", "min": 0, "max": 999},
    }


def test_evaluate_results_scores_and_reports_unscoreable_answers() -> None:
    report = evaluate_results(
        (
            _result("right", "Therefore, \\boxed{204}."),
            _result("wrong", "Final answer: 205"),
            _result("missing", "I could not finish."),
        ),
        (_private("right"), _private("wrong"), _private("missing")),
    )

    assert (report.total, report.correct, report.incorrect, report.unscoreable) == (3, 1, 1, 1)
    assert report.accuracy == pytest.approx(1 / 3)


def test_evaluate_results_rejects_mismatched_public_private_ids() -> None:
    with pytest.raises(EvaluationError, match="task_uid mismatch"):
        evaluate_results((_result("public", "204"),), (_private("private"),))


def test_unknown_grader_fails_closed() -> None:
    row = _private("one")
    row["grader_id"] = "dynamic_python"
    with pytest.raises(GraderError, match="unknown grader_id"):
        evaluate_results((_result("one", "204"),), (row,))


def test_load_private_rows_rejects_duplicate_ids(tmp_path: Path) -> None:
    path = tmp_path / "private.jsonl"
    path.write_text(
        "\n".join(json.dumps(_private("same")) for _ in range(2)) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(EvaluationError, match="duplicate private task_uid"):
        load_private_rows(path)


def test_extractor_does_not_treat_arbitrary_reasoning_number_as_answer() -> None:
    assert extract_final_answer("We considered 204, but the argument is unfinished.") is None


def test_extractor_accepts_an_integer_in_a_bounded_answer_section() -> None:
    text = "Reasoning mentions 999.\n\n**Answer:**\nThe walk takes **204** minutes."
    assert extract_final_answer(text) == "204"
