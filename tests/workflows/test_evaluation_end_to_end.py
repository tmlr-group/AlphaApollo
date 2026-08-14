from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from alphaapollo.data_preprocess.persist.store import build_tasks, write_dataset
from alphaapollo.workflows.executor import WorkflowExecutor
from alphaapollo.workflows.main import main


def test_command_runs_workflow_and_writes_evaluation_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    executor_called = False
    original_run_batch = WorkflowExecutor.run_batch

    def recording_run_batch(self: WorkflowExecutor, inputs: object) -> object:
        nonlocal executor_called
        executor_called = True
        return original_run_batch(self, inputs)  # type: ignore[arg-type]

    monkeypatch.setattr(WorkflowExecutor, "run_batch", recording_run_batch)
    public = tmp_path / "public.jsonl"
    output = tmp_path / "run"
    dataset_root = tmp_path / "prepared"
    target = write_dataset("aime2024_30", dataset_root, tasks=build_tasks("aime2024_30")[:1])
    first_public = json.loads((target / "public.jsonl").read_text(encoding="utf-8").splitlines()[0])
    first_private = json.loads(
        (target / "private.jsonl").read_text(encoding="utf-8").splitlines()[0]
    )
    task_uid = first_public["task_uid"]
    public.write_text(
        json.dumps({"task_uid": task_uid, "statement": first_public["statement"]}) + "\n",
        encoding="utf-8",
    )
    config = {
        "version": 1,
        "workflow": {
            "version": 1,
            "name": "evaluation_e2e",
            "roles": [
                {
                    "id": "solver",
                    "target": "solver",
                    "system_prompt": "Solve the problem and give a boxed final answer.",
                }
            ],
            "steps": [{"id": "solve", "kind": "agent", "role": "solver", "output": True}],
            "entry_step": "solve",
        },
        "dataset": {
            "path": str(public),
            "format": "jsonl",
            "input_key": "statement",
            "id_key": "task_uid",
        },
        "runtimes": {
            "solver": {
                "type": "alphaapollo",
                "options": {
                    "backend": {
                        "type": "fake",
                        "options": {"text": f"\\boxed{{{first_private['answer']}}}"},
                    },
                    "model": "offline",
                    "sampling": {"temperature": 0.0, "max_tokens": 32},
                    "max_turns": 1,
                },
            }
        },
        "verifiers": {},
        "environment": {"type": "text_only", "options": {}},
        "output": {"directory": str(output), "format": "jsonl"},
        "evaluation": {
            "dataset_root": str(dataset_root),
            "source_id": "aime2024_30",
            "version": "v1",
        },
    }
    config_path = tmp_path / "run.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    assert main(["--config", str(config_path)]) == 0
    assert executor_called is True
    report = json.loads((output / "evaluation.json").read_text(encoding="utf-8"))
    no_tool = report["conditions"]["no_tool"]
    assert no_tool["n_runs"] == 1
    assert no_tool["n_correct"] == 1
    assert no_tool["pass_at_1"] == 1.0
    assert (output / "no_tool" / "p0000" / "sample-000" / "result.json").is_file()
    assert (output / "no_tool" / "p0000" / "sample-000" / "traj.jsonl").is_file()
    assert (output / "report.md").is_file()
