"""Episode correlation and best-effort failures in the existing memory journal."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

from alphaapollo.reasoning.robotics import EpisodeOutcome, EpisodeValidity
from alphaapollo.reasoning.runtime import AgentResult
from alphaapollo.workflows._robotics.config import parse_robotics_run_config as parse_run_config
from alphaapollo.workflows._robotics.memory import (
    RoboticsEpisodeMemory,
    build_robotics_episode_memory,
)
from alphaapollo.workflows.config import MemoryConfig
from alphaapollo.workflows.memory import WorkflowMemorySession
from tests.reasoning.robotics.test_controller import _spec
from tests.reasoning.robotics.test_evaluator import _result
from tests.workflows.memory.test_episode import _agent_config, _terminal_result


def _session(tmp_path, *, profile="semantic"):
    return WorkflowMemorySession(
        MemoryConfig(adapter="robotics", profile=profile),
        workflow_name="evaluation:profile-v1",
        run_id="run-1",
        journal_path=tmp_path / "workflow-memory.jsonl",
    )


def _events(session, kind="robotics_episode_memory"):
    return [
        event
        for line in session.journal_path.read_text().splitlines()
        if (event := json.loads(line))["kind"] == kind
    ]


def _stage(memory, *, result=None):
    memory.stage(
        task_key="task-0",
        instruction="place the bowl",
        episode_id="episode-0",
        result=_terminal_result() if result is None else result,
    )


@pytest.mark.parametrize("outcome", [EpisodeOutcome.SUCCESS, EpisodeOutcome.FAILURE])
def test_single_agent_builder_uses_controller_outcome(tmp_path, outcome):
    config = parse_run_config(
        _agent_config(tmp_path, adapter="robotics", profile="semantic"), base_dir=tmp_path
    )
    assert config.workflow is None
    memory = build_robotics_episode_memory(config)
    assert memory is not None
    result = replace(_result(_spec(), EpisodeValidity.VALID), outcome=outcome)
    memory.stage(
        task_key="task-0",
        instruction="place the bowl",
        episode_id=result.spec.episode_id,
        # A failure claim contradicts controller success; a nonterminal Agent
        # still contributes a valid controller-measured task failure.
        result=(
            _terminal_result()
            if outcome is EpisodeOutcome.SUCCESS
            else AgentResult(task_id="stage", final_text="unfinished", turns=())
        ),
    )

    memory.settle_result(result=result, accepted=True)
    recalled = memory.recall(task_key="task-0", instruction="place the bowl", episode_id="next")

    assert '"source":"robotics-controller"' in recalled
    assert f'"success":{str(outcome is EpisodeOutcome.SUCCESS).lower()}' in recalled
    committed = _events(memory._session, "write_committed")
    settled = [event for event in _events(memory._session) if event["operation"] == "settle"]
    assert len(committed) == len(settled) == 1
    assert settled[0]["entry_id"] == committed[0]["entry_id"]
    assert settled[0]["episode_id"] == result.spec.episode_id
    assert settled[0]["status"] == "write_completed"


def test_empty_recall_and_failed_recall_have_distinct_episode_diagnostics(tmp_path, monkeypatch):
    session = _session(tmp_path)
    memory = RoboticsEpisodeMemory(session)
    assert memory.recall(task_key="task-0", instruction="place the bowl", episode_id="empty") == ""

    def fail(*args, **kwargs):
        raise OSError("private backend detail")

    monkeypatch.setattr(session, "render_context", fail)
    assert memory.recall(task_key="task-0", instruction="place the bowl", episode_id="failed") == ""

    empty, failed = _events(session)
    assert (empty["episode_id"], empty["status"]) == ("empty", "empty_context")
    assert (failed["episode_id"], failed["status"], failed["error_type"]) == (
        "failed",
        "failed",
        "OSError",
    )
    assert "private backend detail" not in session.journal_path.read_text()


def test_failed_commit_is_unconfirmed_and_existing_recovery_remains_authoritative(
    tmp_path, monkeypatch
):
    session = _session(tmp_path)
    memory = RoboticsEpisodeMemory(session)
    append = session._append_journal

    def fail_commit(record):
        if record["kind"] == "write_committed":
            raise OSError("commit journal unavailable")
        append(record)

    monkeypatch.setattr(session, "_append_journal", fail_commit)
    _stage(memory)
    memory.settle(episode_id="episode-0", accepted=True)

    assert _events(session)[-1]["status"] == "write_unconfirmed"
    assert _events(session)[-1]["error_type"] == "OSError"
    assert len(_events(session, "write_intent")) == 1
    assert _events(session, "write_committed") == []
    # The store was updated before the failed journal append. A diagnostic
    # cannot reinterpret this as no write or change the recovery protocol.
    assert '"success":false' in memory.recall(
        task_key="task-0", instruction="place the bowl", episode_id="next"
    )
    recovered = _session(tmp_path)
    assert len(_events(recovered, "write_committed")) == 1
    assert '"success":false' in RoboticsEpisodeMemory(recovered).recall(
        task_key="task-0", instruction="place the bowl", episode_id="recovered"
    )
    all_events = [json.loads(line) for line in recovered.journal_path.read_text().splitlines()]
    sequences = [event["sequence"] for event in all_events]
    assert sequences == sorted(set(sequences))


def test_diagnostic_failure_does_not_prevent_memory_work(tmp_path, monkeypatch, caplog):
    session = _session(tmp_path)
    memory = RoboticsEpisodeMemory(session)
    append = session._append_journal

    def fail_diagnostic(record):
        if record["kind"] == "robotics_episode_memory":
            raise OSError("diagnostic unavailable")
        append(record)

    monkeypatch.setattr(session, "_append_journal", fail_diagnostic)
    _stage(memory)
    memory.settle(episode_id="episode-0", accepted=True)
    recalled = memory.recall(task_key="task-0", instruction="place the bowl", episode_id="next")

    assert '"success":false' in recalled
    assert len(_events(session, "write_committed")) == 1
    assert memory._staged == {}
    assert "diagnostic failed" in caplog.text
