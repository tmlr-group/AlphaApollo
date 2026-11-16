"""Pi session ownership using constructed CLI/file fixtures."""

import json
from dataclasses import replace

import pytest

from alphaapollo.reasoning.agents.agent_runtime import AgentTask
from alphaapollo.reasoning.agents.external.agents.pi import PiSession
from alphaapollo.reasoning.agents.external.cli import CliRun


def recorder(calls):
    def run(argv, **kwargs):
        from pathlib import Path

        calls.append(argv)
        identity = argv[argv.index("--session-id") + 1]
        directory = Path(argv[argv.index("--session-dir") + 1])
        directory.mkdir(exist_ok=True)
        header = {"type": "session", "version": 3, "id": identity, "cwd": str(directory.parent)}
        (directory / f"{identity}.jsonl").write_text(json.dumps(header) + "\n")
        events = [
            header,
            {
                "type": "message_end",
                "message": {
                    "role": "assistant",
                    "content": [{"type": "text", "text": "done"}],
                    "stopReason": "stop",
                },
            },
            {"type": "agent_settled"},
        ]
        return CliRun("\n".join(json.dumps(e) for e in events), "", 0, timed_out=False)

    return run


def test_continuation_is_explicit_and_owned(tmp_path):
    calls = []
    session = PiSession(continuation=True, runner=recorder(calls))
    task = AgentTask(task_id="a", system="system", prompt="first")
    first = session.run(task, workspace=tmp_path)
    second = session.run(replace(task, task_id="b", prompt="revise"), workspace=tmp_path)
    assert not first.provider_metadata["conversation_continued"]
    assert second.provider_metadata["conversation_continued"]
    assert first.provider_metadata["session_id"] == second.provider_metadata["session_id"]
    assert "--no-session" not in calls[0]
    other = PiSession(continuation=True, runner=recorder(calls))
    third = other.run(task, workspace=tmp_path)
    assert third.provider_metadata["session_id"] != first.provider_metadata["session_id"]
    with pytest.raises(ValueError, match="workspace or system"):
        session.run(replace(task, system="other"), workspace=tmp_path)


def test_missing_session_refuses_silent_fresh_conversation(tmp_path):
    calls = []
    session = PiSession(continuation=True, runner=recorder(calls))
    task = AgentTask(task_id="a", system="", prompt="first")
    session.run(task, workspace=tmp_path)
    next((tmp_path / ".alphaapollo-pi-sessions").glob("*.jsonl")).unlink()
    with pytest.raises(RuntimeError, match="refusing fresh fallback"):
        session.run(task, workspace=tmp_path)
    assert len(calls) == 1


@pytest.mark.parametrize(
    "args", [["--no-session"], ["--session=x"], ["--continue"], ["--session-id", "other"]]
)
def test_session_flags_cannot_override_ownership(args):
    with pytest.raises(ValueError, match="owns Pi session"):
        PiSession(continuation=True, extra_args=args)


def test_default_is_still_ephemeral():
    session = PiSession()
    assert not session.supports_continuation
    assert "--no-session" in session.argv(AgentTask(task_id="a", system="", prompt="first"))
