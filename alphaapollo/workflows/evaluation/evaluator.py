"""Join completed Workflow outputs to private ground truth and score them."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from alphaapollo.data_preprocess import read_prepared
from alphaapollo.reasoning.runtime import AgentResult
from alphaapollo.workflows.evaluation.graders import extract_final_answer, grade_answer
from alphaapollo.workflows.workflow import WorkflowResult

__all__ = [
    "EvaluationError",
    "EvaluationReport",
    "evaluate_results",
    "load_private_rows",
    "load_prepared_private_rows",
    "validate_task_ids",
    "write_report",
]


class EvaluationError(ValueError):
    """Evaluation inputs violate the prepared-data contract."""


@dataclass(frozen=True, slots=True)
class ExampleScore:
    task_uid: str
    candidate_answer: str | None
    correct: bool | None


@dataclass(frozen=True, slots=True)
class EvaluationReport:
    total: int
    correct: int
    incorrect: int
    unscoreable: int
    accuracy: float
    scores: tuple[ExampleScore, ...]


def load_private_rows(path: Path) -> tuple[Mapping[str, Any], ...]:
    """Load normalized private JSONL rows, rejecting malformed or duplicate IDs."""

    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise EvaluationError(f"could not read private dataset {path}: {exc}") from exc
    rows: list[Mapping[str, Any]] = []
    seen: set[str] = set()
    required = {"task_uid", "answer", "grader_id", "answer_space"}
    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise EvaluationError(f"invalid private JSON on line {line_number}: {exc}") from exc
        if not isinstance(row, Mapping):
            raise EvaluationError(f"private row {line_number} must be an object")
        missing = sorted(required - set(row))
        if missing:
            raise EvaluationError(f"private row {line_number} is missing fields: {missing}")
        task_uid = row["task_uid"]
        if not isinstance(task_uid, str) or not task_uid.strip():
            raise EvaluationError(f"private row {line_number}.task_uid must be non-empty")
        if task_uid in seen:
            raise EvaluationError(f"duplicate private task_uid {task_uid!r}")
        if not isinstance(row["answer"], str) or not isinstance(row["grader_id"], str):
            raise EvaluationError(f"private row {line_number} answer/grader_id must be strings")
        if not isinstance(row["answer_space"], Mapping):
            raise EvaluationError(f"private row {line_number}.answer_space must be an object")
        seen.add(task_uid)
        rows.append(row)
    if not rows:
        raise EvaluationError("private dataset must contain at least one row")
    return tuple(rows)


def load_prepared_private_rows(
    *, source_id: str, version: str, root: Path
) -> tuple[Mapping[str, Any], ...]:
    """Load ground truth through the integrity-checked preprocessing reader."""

    try:
        tasks = read_prepared(source_id, version, root)
    except (OSError, TypeError, ValueError) as exc:
        raise EvaluationError(f"could not load prepared dataset {source_id!r}: {exc}") from exc
    return tuple(
        {
            "task_uid": task.identity.task_uid,
            "answer": task.private.answer,
            "grader_id": task.grading.grader_id,
            "answer_space": task.grading.answer_space,
        }
        for task in tasks
    )


def _final_text(result: WorkflowResult) -> str | None:
    output = result.output
    if isinstance(output, AgentResult):
        return output.final_text
    if output is not None and output.agent_result is not None:
        return output.agent_result.final_text
    return None


def validate_task_ids(task_ids: Sequence[str], private_rows: Sequence[Mapping[str, Any]]) -> None:
    """Require a one-to-one public/private join before model resources are created."""

    materialized = tuple(task_ids)
    if len(set(materialized)) != len(materialized):
        raise EvaluationError("public tasks contain duplicate task_uids")
    private_ids = [str(row["task_uid"]) for row in private_rows]
    if len(set(private_ids)) != len(private_ids):
        raise EvaluationError("private tasks contain duplicate task_uids")
    if set(materialized) != set(private_ids):
        missing_private = sorted(set(materialized) - set(private_ids))
        orphaned_private = sorted(set(private_ids) - set(materialized))
        raise EvaluationError(
            "public/private task_uid mismatch: "
            f"missing private={missing_private}, orphaned private={orphaned_private}"
        )


def evaluate_results(
    results: Sequence[WorkflowResult],
    private_rows: Sequence[Mapping[str, Any]],
) -> EvaluationReport:
    """Fail-closed join by task UID and score every completed Workflow result."""

    by_uid = {str(row["task_uid"]): row for row in private_rows}
    result_ids = [result.input_id for result in results]
    validate_task_ids(result_ids, private_rows)
    scores: list[ExampleScore] = []
    for result in results:
        row = by_uid[result.input_id]
        candidate = extract_final_answer(_final_text(result))
        correct = grade_answer(
            grader_id=str(row["grader_id"]),
            candidate=candidate,
            reference=str(row["answer"]),
            answer_space=row["answer_space"],
        )
        scores.append(ExampleScore(result.input_id, candidate, correct))
    correct_count = sum(score.correct is True for score in scores)
    incorrect_count = sum(score.correct is False for score in scores)
    unscoreable_count = sum(score.correct is None for score in scores)
    total = len(scores)
    return EvaluationReport(
        total=total,
        correct=correct_count,
        incorrect=incorrect_count,
        unscoreable=unscoreable_count,
        accuracy=correct_count / total,
        scores=tuple(scores),
    )


def write_report(report: EvaluationReport, path: Path) -> None:
    payload = asdict(report)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
