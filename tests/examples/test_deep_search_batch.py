"""Batch input isolation and resume tests."""

import json
from argparse import Namespace

from examples.deep_search.run_batch import run_task, select_tasks


def test_selection_excludes_attachments_and_private_fields(tmp_path):
    path = tmp_path / "input.jsonl"
    rows = [
        {
            "task_id": "a",
            "task_question": "Question A",
            "ground_truth": "secret",
            "file_path": "image.png",
        },
        {
            "task_id": "b",
            "task_question": "Question B",
            "ground_truth": "secret",
            "file_path": None,
        },
    ]
    path.write_text("\n".join(json.dumps(row) for row in rows))
    assert select_tasks(path, 1) == [{"task_id": "b", "question": "Question B"}]


def test_completed_task_resumes_without_calling_model(tmp_path):
    directory = tmp_path / "task-001" / "attempt-1"
    directory.mkdir(parents=True)
    (directory / "result.json").write_text(
        json.dumps(
            {
                "status": "completed",
                "answer": "Explanation\nFINAL ANSWER: 42",
            }
        )
    )
    args = Namespace(output_dir=tmp_path, attempts=1)
    row = run_task({"task_id": "a", "question": "Question"}, 1, args)
    assert row["status"] == "completed"
    assert row["answer"] == "42"


def test_unknown_is_not_a_completed_answer(tmp_path):
    directory = tmp_path / "task-001" / "attempt-1"
    directory.mkdir(parents=True)
    (directory / "result.json").write_text(
        json.dumps(
            {
                "status": "completed",
                "answer": "FINAL ANSWER: UNKNOWN",
            }
        )
    )
    row = run_task(
        {"task_id": "a", "question": "Question"}, 1, Namespace(output_dir=tmp_path, attempts=1)
    )
    assert row["status"] == "unresolved"
