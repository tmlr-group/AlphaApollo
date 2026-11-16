"""Pi session ownership using constructed CLI/file fixtures."""

import json
import shutil
from dataclasses import replace
from pathlib import Path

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
        header = {
            "type": "session",
            "version": 3,
            "id": identity,
            "cwd": str(kwargs["workspace"].resolve()),
        }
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
        audit_path = (kwargs.get("env") or {}).get("ALPHAAPOLLO_PI_AUDIT_PATH")
        if audit_path:
            Path(audit_path).write_text('{"type":"input"}\n')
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
    directory = Path(calls[0][calls[0].index("--session-dir") + 1])
    next(directory.glob("*.jsonl")).unlink()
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


@pytest.mark.parametrize("keep_audit", [False, True])
def test_workspace_cleanup_does_not_delete_native_conversation(tmp_path, keep_audit):
    workspace = tmp_path / "project"
    workspace.mkdir()
    audit = tmp_path / "audit"
    audit.mkdir(mode=0o700)
    calls = []
    session = PiSession(
        continuation=True,
        runner=recorder(calls),
        audit_directory=audit.resolve() if keep_audit else None,
    )
    task = AgentTask(task_id="a", system="system", prompt="first")
    first = session.run(task, workspace=workspace)
    directory = Path(calls[0][calls[0].index("--session-dir") + 1])
    assert not directory.resolve().is_relative_to(workspace.resolve())
    # Reproduce the observed cleanup class: remove the entire editable tree.
    shutil.rmtree(workspace)
    workspace.mkdir()
    second = session.run(replace(task, prompt="continue"), workspace=workspace)
    assert second.provider_metadata["conversation_continued"]
    assert second.provider_metadata["session_id"] == first.provider_metadata["session_id"]
    session.close()
    assert directory.exists() is keep_audit


def test_continuation_rejects_audit_inside_editable_workspace(tmp_path):
    audit = tmp_path / "audit"
    audit.mkdir(mode=0o700)
    calls = []
    session = PiSession(continuation=True, audit_directory=audit.resolve(), runner=recorder(calls))
    with pytest.raises(ValueError, match="outside workspace"):
        session.run(AgentTask(task_id="a", system="", prompt="first"), workspace=tmp_path)
    assert calls == []
