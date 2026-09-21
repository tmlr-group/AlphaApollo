"""Use the real journal writer; fixtures are constructed Agent outcomes."""

import json

from alphaapollo.workflows.config import MemoryConfig
from alphaapollo.workflows.memory import WorkflowMemorySession
from alphaapollo.workflows.memory.diagnostics import read_robotics_memory_diagnostics
from alphaapollo.workflows.memory.episode import RoboticsEpisodeMemory
from tests.workflows.memory.test_episode import _terminal_result


def test_memory_diagnostics_join_committed_writes_and_keep_missing_unavailable(tmp_path):
    path = tmp_path / "workflow-memory.jsonl"
    session = WorkflowMemorySession(
        MemoryConfig(adapter="robotics", profile="full"),
        workflow_name="fixture",
        run_id="run",
        journal_path=path,
    )
    memory = RoboticsEpisodeMemory(session)
    assert memory.recall(task_key="task", instruction="move", episode_id="episode")
    memory.stage(
        task_key="task", instruction="move", episode_id="episode", result=_terminal_result()
    )
    memory.settle(episode_id="episode", accepted=True)
    before = path.read_bytes()
    report = read_robotics_memory_diagnostics(path, run_id="run", episode_ids=["episode", "absent"])
    assert report["rejections"] == []
    assert [row["status"] for row in report["episodes"]["episode"]["events"]] == [
        "context_returned",
        "staged",
        "write_completed",
    ]
    assert report["episodes"]["absent"]["status"] == "unavailable"
    assert report["retrieval_hits"] is None
    assert path.read_bytes() == before


def test_unconfirmed_write_and_corrupt_journal_are_not_zero_writes(tmp_path):
    path = tmp_path / "workflow-memory.jsonl"
    event = {
        "version": 1,
        "run_id": "run",
        "sequence": 1,
        "kind": "robotics_episode_memory",
        "episode_id": "episode",
        "operation": "settle",
        "status": "write_unconfirmed",
        "entry_id": None,
    }
    path.write_text(json.dumps(event) + '\n{"incomplete":\n')
    report = read_robotics_memory_diagnostics(path, run_id="run", episode_ids=["episode"])
    assert report["status"] == "partial"
    assert report["episodes"]["episode"]["events"][0]["status"] == "write_unconfirmed"
    assert report["rejections"] == [{"line": 2, "code": "invalid_journal_event"}]


def test_missing_journal_does_not_create_files_or_claim_success(tmp_path):
    path = tmp_path / "absent.jsonl"
    result = read_robotics_memory_diagnostics(path, run_id="run", episode_ids=["episode"])
    assert result["status"] == result["episodes"]["episode"]["status"] == "unavailable"
    assert not path.exists()


def test_completed_write_requires_prior_intent_and_commit(tmp_path):
    path = tmp_path / "journal.jsonl"
    event = {
        "version": 1,
        "run_id": "run",
        "sequence": 1,
        "kind": "robotics_episode_memory",
        "episode_id": "episode",
        "operation": "settle",
        "status": "write_completed",
        "entry_id": "entry",
    }
    path.write_text(json.dumps(event) + "\n")
    result = read_robotics_memory_diagnostics(path, run_id="run", episode_ids=["episode"])
    assert result["rejections"] == [{"line": 1, "code": "invalid_journal_event"}]
    assert result["episodes"]["episode"]["status"] == "unavailable"
    assert result["episodes"]["episode"]["events"] == []


def test_diagnostic_failure_empty_and_rejection_states_remain_distinct(tmp_path):
    path = tmp_path / "journal.jsonl"
    states = [
        ("recall", "empty_context"),
        ("recall", "failed"),
        ("stage", "staged"),
        ("settle", "rejected"),
        ("settle", "projection_skipped"),
        ("settle", "not_staged"),
    ]
    rows = [
        {
            "version": 1,
            "run_id": "run",
            "sequence": index,
            "kind": "robotics_episode_memory",
            "episode_id": "episode",
            "operation": operation,
            "status": status,
        }
        for index, (operation, status) in enumerate(states, 1)
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    result = read_robotics_memory_diagnostics(path, run_id="run", episode_ids=["episode"])
    assert result["rejections"] == []
    assert [
        (row["operation"], row["status"]) for row in result["episodes"]["episode"]["events"]
    ] == states
    assert result["retrieval_hits"] is None
