# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Claude Code session coverage, driven by a recorded real event stream.

The fixture in ``fixtures/claude_code_bash_stream.jsonl`` was captured from
``claude -p --output-format stream-json`` (CLI 2.1.231) and then trimmed of
machine-specific fields, so parsing is asserted against what the CLI actually
emits rather than against a hand-written guess.
"""

from __future__ import annotations

import json
import os
import shutil
import threading
from pathlib import Path
from typing import Any

import pytest
from alphacore.generation.base import SamplingOptions

from alphaapollo.reasoning.agents.agent_runtime import AgentTask
from alphaapollo.reasoning.agents.external.agents.claude_code import (
    ClaudeCodeSession,
    parse_stream_json,
)
from alphaapollo.reasoning.agents.external.cli import CliRun
from alphaapollo.reasoning.agents.external_agent_runtime import (
    ExternalAgentRuntime,
    project_outcome,
)

FIXTURE = Path(__file__).parent / "fixtures" / "claude_code_bash_stream.jsonl"
SAMPLING = SamplingOptions(temperature=1.0, max_tokens=1024)


@pytest.fixture(scope="module")
def recorded_stream() -> str:
    return FIXTURE.read_text()


def _task() -> AgentTask:
    return AgentTask(task_id="task-1", system="be terse", prompt="print the boot id")


class _Recorder:
    """Stand in for ``subprocess.run`` and remember exactly how it was called."""

    def __init__(self, stdout: str = "", stderr: str = "", returncode: int = 0) -> None:
        self.stdout = stdout
        self.stderr = stderr
        self.returncode = returncode
        self.argv: list[str] = []
        self.kwargs: dict[str, Any] = {}

    def __call__(self, argv: list[str], **kwargs: Any) -> CliRun:
        self.argv = list(argv)
        self.kwargs = dict(kwargs)
        return CliRun(self.stdout, self.stderr, self.returncode, timed_out=False)


class TestArgv:
    def test_isolation_flags_are_always_present(self) -> None:
        argv = ClaudeCodeSession().argv(_task())
        for flag in ("-p", "--safe-mode", "--no-session-persistence", "--verbose"):
            assert flag in argv
        assert argv[argv.index("--output-format") + 1] == "stream-json"

    def test_system_prompt_replaces_rather_than_appends(self) -> None:
        argv = ClaudeCodeSession().argv(_task())
        assert argv[argv.index("--system-prompt") + 1] == "be terse"
        assert "--append-system-prompt" not in argv

    def test_variadic_tools_flag_is_last_so_it_cannot_swallow_another_flag(self) -> None:
        session = ClaudeCodeSession(tools=[], extra_args=["--add-dir", "/workspace"])
        argv = session.argv(_task())
        assert argv[-2:] == ["--tools", ""]

    def test_exact_mcp_tools_are_allowed_without_enabling_builtins(self) -> None:
        session = ClaudeCodeSession(
            tools=[],
            safe_mode=False,
            mcp_servers={"alphaapollo": {"command": "bridge"}},
            mcp_auto_approve_tools={"alphaapollo": ["bash", "python"]},
        )
        argv = session.argv(_task())
        assert argv[argv.index("--allowedTools") + 1] == (
            "mcp__alphaapollo__bash,mcp__alphaapollo__python"
        )
        assert argv[-2:] == ["--tools", ""]

    def test_omitting_mcp_approvals_preserves_the_existing_argument_vector(self) -> None:
        kwargs = {
            "safe_mode": False,
            "mcp_servers": {"alphaapollo": {"command": "bridge"}},
        }
        assert "--allowedTools" not in ClaudeCodeSession(**kwargs).argv(_task())

    def test_safe_mode_can_be_disabled_explicitly(self) -> None:
        assert "--safe-mode" not in ClaudeCodeSession(safe_mode=False).argv(_task())

    def test_prompt_is_not_placed_on_the_argument_vector(self) -> None:
        recorder = _Recorder(stdout='{"type":"result","subtype":"success","result":"ok"}')
        ClaudeCodeSession(runner=recorder).run(_task(), workspace=Path("/tmp"))
        assert "print the boot id" not in recorder.argv
        assert recorder.kwargs["prompt"] == "print the boot id"

    def test_cancellation_is_forwarded_to_the_cli_runner(self, tmp_path: Path) -> None:
        recorder = _Recorder(stdout='{"type":"result","subtype":"success","result":"ok"}')
        stop = threading.Event()

        ClaudeCodeSession(runner=recorder).run(_task(), workspace=tmp_path, cancel=stop)

        assert recorder.kwargs["cancel"] is stop


_PIXEL = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC"
)


class TestInitialObservationImages:
    """Print mode has no image flag, so images ride one stream-json user message."""

    def _observation(self) -> list[dict[str, Any]]:
        return [
            {"type": "text", "text": "Robot state: ready"},
            {"type": "image", "data": _PIXEL, "mimeType": "image/png"},
        ]

    def test_images_are_sent_as_one_stream_json_user_message(self, tmp_path: Path) -> None:
        recorder = _Recorder()
        session = ClaudeCodeSession(tools=[], runner=recorder)
        prompt = session.prepare_initial_observation(
            self._observation(), prompt="fallback", workspace=tmp_path
        )
        assert prompt == "Robot state: ready"

        session.run(AgentTask(task_id="t", system="s", prompt=prompt), workspace=tmp_path)

        argv = recorder.argv
        assert argv[argv.index("--input-format") + 1] == "stream-json"
        assert argv[-2:] == ["--tools", ""]  # The variadic flag stays last.
        message = json.loads(recorder.kwargs["prompt"])
        assert message["type"] == "user"
        assert message["message"]["content"] == [
            {"type": "text", "text": "Robot state: ready"},
            {
                "type": "image",
                "source": {"type": "base64", "media_type": "image/png", "data": _PIXEL},
            },
        ]
        assert list(tmp_path.iterdir()) == []  # Nothing is staged on disk.

    def test_images_do_not_leak_into_the_next_submission(self, tmp_path: Path) -> None:
        recorder = _Recorder()
        session = ClaudeCodeSession(runner=recorder)
        session.prepare_initial_observation(self._observation(), prompt="p", workspace=tmp_path)
        session.run(_task(), workspace=tmp_path)
        session.run(_task(), workspace=tmp_path)

        assert "--input-format" not in recorder.argv
        assert recorder.kwargs["prompt"] == "print the boot id"

    def test_text_only_observation_keeps_the_plain_prompt(self, tmp_path: Path) -> None:
        recorder = _Recorder()
        session = ClaudeCodeSession(runner=recorder)
        prompt = session.prepare_initial_observation(
            [{"type": "text", "text": "just text"}], prompt="p", workspace=tmp_path
        )
        session.run(AgentTask(task_id="t", system="s", prompt=prompt), workspace=tmp_path)

        assert "--input-format" not in recorder.argv
        assert recorder.kwargs["prompt"] == "just text"

    def test_a_second_pending_observation_is_refused(self, tmp_path: Path) -> None:
        session = ClaudeCodeSession(runner=_Recorder())
        session.prepare_initial_observation(self._observation(), prompt="p", workspace=tmp_path)
        with pytest.raises(RuntimeError, match="pending initial observation"):
            session.prepare_initial_observation(self._observation(), prompt="p", workspace=tmp_path)


def test_effort_is_passed_and_validated() -> None:
    argv = ClaudeCodeSession(effort="xhigh").argv(_task())
    assert argv[argv.index("--effort") + 1] == "xhigh"
    assert "--effort" not in ClaudeCodeSession().argv(_task())
    with pytest.raises(ValueError, match="effort"):
        ClaudeCodeSession(effort="extreme")


class TestConstruction:
    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"cli": " "}, "cli must be"),
            ({"model": ""}, "model must be"),
            ({"timeout_s": 0}, "timeout_s must be"),
            ({"tools": "Bash"}, "tools must be a sequence"),
            ({"permission_mode": ""}, "permission_mode must be"),
            ({"max_budget_usd": -1}, "max_budget_usd must be"),
            ({"safe_mode": "yes"}, "safe_mode must be a bool"),
            ({"mcp_auto_approve_tools": ["bash"]}, "must be a mapping"),
        ],
    )
    def test_rejects_invalid_settings(self, kwargs: dict[str, Any], match: str) -> None:
        with pytest.raises((ValueError, TypeError), match=match):
            ClaudeCodeSession(**kwargs)

    def test_mcp_approvals_must_name_declared_servers(self) -> None:
        with pytest.raises(ValueError, match="undeclared servers.*other"):
            ClaudeCodeSession(
                safe_mode=False,
                mcp_servers={"alphaapollo": {"command": "bridge"}},
                mcp_auto_approve_tools={"other": ["bash"]},
            )

    @pytest.mark.parametrize(
        ("approvals", "match"),
        [
            ({"": ["bash"]}, "server names must be non-empty literal"),
            ({"alphaapollo": "bash"}, "must be a sequence"),
            ({"alphaapollo": []}, "must not be empty"),
            ({"alphaapollo": [""]}, "tool ids must be non-empty literal"),
            ({"alphaapollo": ["ba*"]}, "tool ids must be non-empty literal"),
            ({"alphaapollo": ["bash(command:*)"]}, "tool ids must be non-empty literal"),
            ({"alphaapollo": ["bash,Read"]}, "tool ids must be non-empty literal"),
        ],
    )
    def test_mcp_approvals_require_literal_names(self, approvals: object, match: str) -> None:
        with pytest.raises((ValueError, TypeError), match=match):
            ClaudeCodeSession(
                safe_mode=False,
                mcp_servers={"alphaapollo": {"command": "bridge"}},
                mcp_auto_approve_tools=approvals,  # type: ignore[arg-type]
            )

    def test_closed_session_refuses_to_run(self) -> None:
        session = ClaudeCodeSession()
        session.close()
        with pytest.raises(RuntimeError, match="is closed"):
            session.run(_task(), workspace=Path("/tmp"))


class TestParseRecordedStream:
    def test_events_match_the_recorded_agent_behaviour(self, recorded_stream: str) -> None:
        outcome = parse_stream_json(recorded_stream)
        assert [event.kind for event in outcome.events] == [
            "reasoning",
            "tool_call",
            "tool_result",
            "message",
        ]
        call = outcome.events[1].tool_call
        assert call is not None
        assert call.name == "Bash"
        assert json.loads(call.arguments)["command"] == "cat /proc/sys/kernel/random/boot_id"
        assert outcome.events[2].call_id == call.id
        assert outcome.events[2].failed is False

    def test_result_event_supplies_the_final_text_and_usage(self, recorded_stream: str) -> None:
        outcome = parse_stream_json(recorded_stream)
        assert outcome.termination_reason == "final"
        assert outcome.final_text == "00000000-0000-4000-8000-000000000000"
        assert outcome.usage["output_tokens"] > 0

    def test_init_event_supplies_reproducibility_metadata(self, recorded_stream: str) -> None:
        metadata = parse_stream_json(recorded_stream).provider_metadata
        assert metadata["cli_version"] == "2.1.231"
        assert metadata["permission_mode"] == "bypassPermissions"
        assert metadata["available_tools"] == ["Bash"]
        assert metadata["session_id"]

    def test_recorded_stream_projects_onto_a_two_turn_trajectory(
        self, recorded_stream: str
    ) -> None:
        result = project_outcome(
            _task(),
            parse_stream_json(recorded_stream),
            agent="claude_code",
            model="claude-sonnet-5",
            sampling=SAMPLING,
        )
        assert [turn.index for turn in result.turns] == [0, 1]
        assert [call.name for call in result.turns[0].generation_response.tool_calls] == ["Bash"]
        assert result.turns[0].environment_transition.observation.content.startswith("00000000")
        assert result.turns[1].environment_transition.done is True
        assert result.metadata["trainable"] is False


class TestParseEdgeCases:
    def test_missing_result_event_is_reported_as_an_external_error(self) -> None:
        outcome = parse_stream_json('{"type":"assistant","message":{"content":[]}}')
        assert outcome.termination_reason == "external_error"
        assert outcome.provider_metadata["missing_result_event"] is True

    def test_missing_result_keeps_the_last_non_empty_assistant_text(self) -> None:
        stream = "\n".join(
            [
                json.dumps(
                    {
                        "type": "assistant",
                        "message": {"content": [{"type": "text", "text": "completed answer"}]},
                    }
                ),
                json.dumps(
                    {
                        "type": "assistant",
                        "message": {
                            "content": [
                                {
                                    "type": "tool_use",
                                    "id": "toolu_1",
                                    "name": "Bash",
                                    "input": {"command": "echo done"},
                                }
                            ]
                        },
                    }
                ),
            ]
        )

        outcome = parse_stream_json(stream)

        assert outcome.final_text == "completed answer"
        assert outcome.termination_reason == "external_error"

    def test_max_turns_stop_is_truncation_not_failure(self) -> None:
        stream = '{"type":"result","subtype":"error_max_turns","is_error":true,"result":"partial"}'
        assert parse_stream_json(stream).termination_reason == "truncated"

    def test_execution_error_is_an_external_error(self) -> None:
        stream = '{"type":"result","subtype":"error_during_execution","is_error":true}'
        outcome = parse_stream_json(stream)
        assert outcome.termination_reason == "external_error"
        assert outcome.final_text == ""

    def test_malformed_json_fails_loudly_with_the_line_number(self) -> None:
        with pytest.raises(ValueError, match="line 2 is not valid JSON"):
            parse_stream_json('{"type":"result","subtype":"success"}\nnot-json\n')


class TestProcessFailures:
    def test_non_zero_exit_overrides_an_apparently_successful_stream(self) -> None:
        recorder = _Recorder(
            stdout='{"type":"result","subtype":"success","result":"ok"}',
            stderr="fatal: credentials missing",
            returncode=1,
        )
        outcome = ClaudeCodeSession(runner=recorder).run(_task(), workspace=Path("/tmp"))
        assert outcome.termination_reason == "external_error"
        assert outcome.provider_metadata["returncode"] == 1
        assert "credentials missing" in outcome.provider_metadata["stderr"]

    def test_timeout_keeps_the_partial_stream(self, recorded_stream: str) -> None:
        # A SIGKILL lands wherever the CLI's stdout buffer was, so the stream ends
        # mid-record. The complete records must survive that fragment.
        lines = recorded_stream.splitlines()
        partial = "\n".join(lines[:5]) + "\n" + lines[5][:40]

        def timing_out(argv: list[str], **kwargs: Any) -> CliRun:
            del argv, kwargs
            return CliRun(partial, "", -1, timed_out=True)

        outcome = ClaudeCodeSession(timeout_s=1.0, runner=timing_out).run(
            _task(), workspace=Path("/tmp")
        )
        assert outcome.termination_reason == "timeout"
        assert outcome.provider_metadata["partial_stream"] is True
        assert outcome.provider_metadata["dropped_partial_record"] is True
        assert any(event.kind == "tool_call" for event in outcome.events)

    def test_cancelled_stream_keeps_a_completed_assistant_answer(self) -> None:
        stream = '{"type":"assistant","message":{"content":"answer before stop"}}\n'

        def cancelled(argv: list[str], **kwargs: Any) -> CliRun:
            del argv, kwargs
            return CliRun(stream, "", -1, timed_out=False, cancelled=True)

        outcome = ClaudeCodeSession(runner=cancelled).run(_task(), workspace=Path("/tmp"))

        assert outcome.termination_reason == "cancelled"
        assert outcome.final_text == "answer before stop"


def test_runtime_drives_a_recorded_session_end_to_end(recorded_stream: str, tmp_path: Path) -> None:
    runtime = ExternalAgentRuntime(
        lambda: ClaudeCodeSession(runner=_Recorder(stdout=recorded_stream)),
        agent="claude_code",
        model="claude-sonnet-5",
        workspace_root=tmp_path,
    )
    results = runtime.run_batch([_task()])
    assert len(results) == 1
    assert results[0].final_text == "00000000-0000-4000-8000-000000000000"
    assert results[0].metadata["policy_source"] == "external_agent"


@pytest.mark.skipif(
    os.environ.get("ALPHAAPOLLO_LIVE_CLAUDE") != "1" or shutil.which("claude") is None,
    reason="live Claude Code run requires ALPHAAPOLLO_LIVE_CLAUDE=1 and the claude CLI",
)
def test_live_claude_code_solves_a_tool_using_task(tmp_path: Path) -> None:
    runtime = ExternalAgentRuntime(
        lambda: ClaudeCodeSession(
            model="sonnet",
            tools=["Bash"],
            permission_mode="bypassPermissions",
            timeout_s=240.0,
        ),
        agent="claude_code",
        model="sonnet",
        workspace_root=tmp_path,
    )
    task = AgentTask(
        task_id="live-1",
        system="Use the Bash tool to compute. End with exactly: Final answer: <number>",
        prompt="Compute 9/3*60 + 24 exactly using python3 and report the integer result.",
    )
    result = runtime.run(task)

    assert result.termination_reason == "final"
    assert "204" in result.final_text
    assert any(turn.generation_response.tool_calls for turn in result.turns)
    assert result.turns[-1].environment_transition.done is True
    assert all(turn.generation_response.is_trainable is False for turn in result.turns)
