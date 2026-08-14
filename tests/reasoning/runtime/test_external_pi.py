# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""pi session coverage.

Two fixtures with different provenance, kept apart on purpose:

* ``pi_empty_response.jsonl`` is a real ``pi -p --mode json`` capture (pi 0.80.10)
  of a provider rejection — pi exits zero with an empty assistant message.
* ``pi_tool_stream_constructed.jsonl`` is **constructed** from the documented
  ``--mode json`` / RPC event contract, because this workspace has no working pi
  credentials to record a real tool-using run with. It is named accordingly so it
  is never mistaken for a recording.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

from alphaapollo.common.generation.base import SamplingOptions
from alphaapollo.reasoning.runtime.agent_runtime import AgentTask
from alphaapollo.reasoning.runtime.external.pi import PiSession, parse_mode_json
from alphaapollo.reasoning.runtime.external_agent_runtime import (
    ExternalAgentRuntime,
    project_outcome,
)

FIXTURES = Path(__file__).parent / "fixtures"
SAMPLING = SamplingOptions(temperature=1.0, max_tokens=1024)


@pytest.fixture(scope="module")
def recorded_empty_stream() -> str:
    return (FIXTURES / "pi_empty_response.jsonl").read_text()


@pytest.fixture(scope="module")
def constructed_tool_stream() -> str:
    return (FIXTURES / "pi_tool_stream_constructed.jsonl").read_text()


def _task() -> AgentTask:
    return AgentTask(task_id="task-1", system="be terse", prompt="compute 9/3*60 + 24")


class _Recorder:
    def __init__(self, stdout: str = "", stderr: str = "", returncode: int = 0) -> None:
        self.stdout = stdout
        self.stderr = stderr
        self.returncode = returncode
        self.argv: list[str] = []
        self.kwargs: dict[str, Any] = {}

    def __call__(self, argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        self.argv = list(argv)
        self.kwargs = dict(kwargs)
        return subprocess.CompletedProcess(
            args=argv, returncode=self.returncode, stdout=self.stdout, stderr=self.stderr
        )


class TestArgv:
    def test_isolation_flags_are_always_present(self) -> None:
        argv = PiSession().argv(_task())
        for flag in ("-p", "--no-session", "--no-approve"):
            assert flag in argv
        assert argv[argv.index("--mode") + 1] == "json"

    def test_system_prompt_uses_the_native_flag(self) -> None:
        argv = PiSession().argv(_task())
        assert argv[argv.index("--system-prompt") + 1] == "be terse"

    def test_prompt_is_supplied_on_stdin(self) -> None:
        recorder = _Recorder(stdout="")
        PiSession(runner=recorder).run(_task(), workspace=Path("/tmp"))
        assert "compute 9/3*60 + 24" not in recorder.argv
        assert recorder.kwargs["input"] == "compute 9/3*60 + 24"

    @pytest.mark.parametrize(
        ("tool_mode", "expected"),
        [("none", "--no-tools"), ("no_builtin", "--no-builtin-tools")],
    )
    def test_tool_modes_map_to_their_flags(self, tool_mode: str, expected: str) -> None:
        assert expected in PiSession(tool_mode=tool_mode).argv(_task())

    def test_allowlist_mode_passes_the_names(self) -> None:
        argv = PiSession(tool_mode="allowlist", tools=["bash", "read"]).argv(_task())
        assert argv[argv.index("--tools") + 1] == "bash,read"

    def test_model_provider_and_thinking_are_forwarded(self) -> None:
        argv = PiSession(model="claude-sonnet-5", provider="anthropic", thinking="high").argv(
            _task()
        )
        assert argv[argv.index("--model") + 1] == "claude-sonnet-5"
        assert argv[argv.index("--provider") + 1] == "anthropic"
        assert argv[argv.index("--thinking") + 1] == "high"

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"tool_mode": "everything"}, "tool_mode must be one of"),
            ({"tool_mode": "allowlist"}, "requires at least one tool name"),
            ({"timeout_s": 0}, "timeout_s must be"),
            ({"provider": ""}, "provider must be"),
        ],
    )
    def test_rejects_invalid_settings(self, kwargs: dict[str, Any], match: str) -> None:
        with pytest.raises((ValueError, TypeError), match=match):
            PiSession(**kwargs)


class TestRecordedProviderRejection:
    def test_zero_exit_with_no_content_is_not_a_successful_empty_answer(
        self, recorded_empty_stream: str
    ) -> None:
        outcome = parse_mode_json(recorded_empty_stream)
        assert outcome.termination_reason == "external_error"
        assert outcome.provider_metadata["empty_response"] is True
        assert outcome.final_text == ""
        assert outcome.events == ()

    def test_session_and_model_identity_survive_the_failure(
        self, recorded_empty_stream: str
    ) -> None:
        metadata = parse_mode_json(recorded_empty_stream).provider_metadata
        assert metadata["session_id"]
        assert metadata["model"] == "gpt-5.6-sol"
        assert metadata["provider"] == "openai-codex"


class TestConstructedToolStream:
    def test_tool_events_carry_the_call_id_on_both_halves(
        self, constructed_tool_stream: str
    ) -> None:
        outcome = parse_mode_json(constructed_tool_stream)
        kinds = [event.kind for event in outcome.events]
        assert kinds == ["tool_call", "tool_result", "reasoning", "message"]

        call = outcome.events[0].tool_call
        assert call is not None
        assert (call.name, json.loads(call.arguments)["command"].startswith("python3")) == (
            "bash",
            True,
        )
        assert outcome.events[1].call_id == call.id
        assert outcome.events[1].content == "204"

    def test_authoritative_message_end_supplies_text_and_usage(
        self, constructed_tool_stream: str
    ) -> None:
        outcome = parse_mode_json(constructed_tool_stream)
        assert outcome.termination_reason == "final"
        assert outcome.final_text == "Final answer: 204"
        assert outcome.usage["totalTokens"] == 856

    def test_projection_yields_a_tool_turn_and_a_final_turn(
        self, constructed_tool_stream: str
    ) -> None:
        result = project_outcome(
            _task(),
            parse_mode_json(constructed_tool_stream),
            agent="pi",
            model="claude-sonnet-5",
            sampling=SAMPLING,
        )
        assert [turn.index for turn in result.turns] == [0, 1]
        assert [call.name for call in result.turns[0].generation_response.tool_calls] == ["bash"]
        assert result.turns[0].environment_transition.observation.content == "204"
        assert result.turns[1].generation_response.reasoning_content is not None
        assert result.turns[1].environment_transition.done is True
        assert result.metadata["trainable"] is False


class TestParseEdgeCases:
    def test_failed_tool_execution_is_marked(self) -> None:
        stream = "\n".join(
            [
                json.dumps(
                    {
                        "type": "tool_execution_end",
                        "toolCallId": "call_1",
                        "toolName": "bash",
                        "result": {"content": [{"type": "text", "text": "boom"}]},
                        "isError": True,
                    }
                ),
                json.dumps(
                    {
                        "type": "message_end",
                        "message": {
                            "role": "assistant",
                            "content": [{"type": "text", "text": "x"}],
                        },
                    }
                ),
                '{"type":"agent_settled"}',
            ]
        )
        result = parse_mode_json(stream).events[0]
        assert (result.failed, result.content) == (True, "boom")

    def test_missing_agent_settled_is_reported(self) -> None:
        stream = json.dumps(
            {
                "type": "message_end",
                "message": {"role": "assistant", "content": [{"type": "text", "text": "x"}]},
            }
        )
        outcome = parse_mode_json(stream)
        assert outcome.termination_reason == "external_error"
        assert outcome.provider_metadata["missing_agent_settled"] is True

    def test_user_messages_are_not_projected_as_agent_output(self) -> None:
        stream = "\n".join(
            [
                json.dumps(
                    {
                        "type": "message_end",
                        "message": {"role": "user", "content": [{"type": "text", "text": "hi"}]},
                    }
                ),
                json.dumps(
                    {
                        "type": "message_end",
                        "message": {
                            "role": "assistant",
                            "content": [{"type": "text", "text": "yo"}],
                        },
                    }
                ),
                '{"type":"agent_settled"}',
            ]
        )
        outcome = parse_mode_json(stream)
        assert [event.content for event in outcome.events] == ["yo"]

    def test_inline_tool_call_blocks_are_projected(self) -> None:
        stream = "\n".join(
            [
                json.dumps(
                    {
                        "type": "message_end",
                        "message": {
                            "role": "assistant",
                            "content": [
                                {
                                    "type": "toolCall",
                                    "id": "call_9",
                                    "name": "read",
                                    "arguments": {"path": "a.txt"},
                                }
                            ],
                        },
                    }
                ),
                '{"type":"agent_settled"}',
            ]
        )
        call = parse_mode_json(stream).events[0].tool_call
        assert call is not None
        assert (call.id, call.name) == ("call_9", "read")

    def test_unknown_event_types_are_surfaced_rather_than_dropped(self) -> None:
        stream = "\n".join(
            [
                '{"type":"widget_update","payload":{}}',
                json.dumps(
                    {
                        "type": "message_end",
                        "message": {
                            "role": "assistant",
                            "content": [{"type": "text", "text": "x"}],
                        },
                    }
                ),
                '{"type":"agent_settled"}',
            ]
        )
        metadata = parse_mode_json(stream).provider_metadata
        assert metadata["unhandled_event_types"] == ["widget_update"]

    def test_malformed_json_fails_loudly_with_the_line_number(self) -> None:
        with pytest.raises(ValueError, match="line 2 is not valid JSON"):
            parse_mode_json('{"type":"agent_settled"}\nnope\n')


class TestProcessFailures:
    def test_non_zero_exit_is_an_external_error(self) -> None:
        recorder = _Recorder(stdout="", stderr="pi: provider unavailable", returncode=2)
        outcome = PiSession(runner=recorder).run(_task(), workspace=Path("/tmp"))
        assert outcome.termination_reason == "external_error"
        assert "provider unavailable" in outcome.provider_metadata["stderr"]

    def test_timeout_keeps_the_partial_stream(self, constructed_tool_stream: str) -> None:
        partial = "\n".join(constructed_tool_stream.splitlines()[:7])

        def timing_out(argv: list[str], **kwargs: Any) -> None:
            del argv, kwargs
            raise subprocess.TimeoutExpired(cmd="pi", timeout=1.0, output=partial)

        outcome = PiSession(timeout_s=1.0, runner=timing_out).run(_task(), workspace=Path("/tmp"))
        assert outcome.termination_reason == "timeout"
        assert outcome.provider_metadata["partial_stream"] is True


def test_runtime_drives_a_constructed_session_end_to_end(
    constructed_tool_stream: str, tmp_path: Path
) -> None:
    runtime = ExternalAgentRuntime(
        lambda: PiSession(runner=_Recorder(stdout=constructed_tool_stream)),
        agent="pi",
        model="claude-sonnet-5",
        workspace_root=tmp_path,
    )
    results = runtime.run_batch([_task()])
    assert results[0].final_text == "Final answer: 204"
    assert results[0].metadata["policy_source"] == "external_agent"


@pytest.mark.skipif(
    os.environ.get("ALPHAAPOLLO_LIVE_PI") != "1" or shutil.which("pi") is None,
    reason="live pi run requires ALPHAAPOLLO_LIVE_PI=1, the pi CLI, and pi credentials",
)
def test_live_pi_solves_a_tool_using_task(tmp_path: Path) -> None:
    runtime = ExternalAgentRuntime(
        lambda: PiSession(tool_mode="allowlist", tools=["bash"], timeout_s=300.0),
        agent="pi",
        model="default",
        workspace_root=tmp_path,
    )
    task = AgentTask(
        task_id="live-pi-1",
        system="Use bash to compute. End with exactly: Final answer: <number>",
        prompt="Compute 9/3*60 + 24 exactly using python3 and report the integer result.",
    )
    result = runtime.run(task)

    assert result.termination_reason == "final"
    assert "204" in result.final_text
    assert all(turn.generation_response.is_trainable is False for turn in result.turns)
