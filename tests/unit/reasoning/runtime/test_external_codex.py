# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Codex session coverage, driven by a recorded real event stream.

``fixtures/codex_shell_stream.jsonl`` was captured from
``codex exec - --json`` (codex-cli 0.147.0). Thirty of its thirty-two startup
warnings were dropped and the remaining paths redacted; nothing else was edited,
so the projected shape is asserted against what the CLI actually emits.
"""

from __future__ import annotations

import json
import os
import shutil
import threading
from pathlib import Path
from typing import Any

import pytest

from alphaapollo.reasoning.agents.model.base import SamplingOptions
from alphaapollo.reasoning.runtime.agent_runtime import AgentTask
from alphaapollo.reasoning.runtime.external.agents.codex import CodexSession, parse_exec_json
from alphaapollo.reasoning.runtime.external.cli import CliRun
from alphaapollo.reasoning.runtime.external_agent_runtime import (
    ExternalAgentRuntime,
    project_outcome,
)

FIXTURE = Path(__file__).parent / "fixtures" / "codex_shell_stream.jsonl"
SAMPLING = SamplingOptions(temperature=1.0, max_tokens=1024)


@pytest.fixture(scope="module")
def recorded_stream() -> str:
    return FIXTURE.read_text()


def _task(system: str = "be terse") -> AgentTask:
    return AgentTask(task_id="task-1", system=system, prompt="compute 9/3*60 + 24")


class _Recorder:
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


class _SequenceRecorder:
    def __init__(self, runs: list[CliRun]) -> None:
        self.runs = list(runs)
        self.calls = 0
        self.argvs: list[list[str]] = []
        self.kwargs: list[dict[str, Any]] = []

    def __call__(self, argv: list[str], **kwargs: Any) -> CliRun:
        self.argvs.append(list(argv))
        self.kwargs.append(dict(kwargs))
        run = self.runs[self.calls]
        self.calls += 1
        return run


class TestArgv:
    def test_isolation_flags_are_always_present(self) -> None:
        argv = CodexSession().argv()
        for flag in ("exec", "--json", "--ephemeral", "--ignore-user-config", "--ignore-rules"):
            assert flag in argv
        assert argv[2] == "-"  # prompt arrives on stdin

    def test_sandbox_defaults_to_read_only(self) -> None:
        argv = CodexSession().argv()
        assert argv[argv.index("-s") + 1] == "read-only"


class TestPromptHandling:
    def test_system_prompt_is_inlined_because_codex_has_no_system_flag(self) -> None:
        recorder = _Recorder(stdout='{"type":"turn.completed","usage":{}}')
        outcome = CodexSession(runner=recorder).run(_task(), workspace=Path("/tmp"))
        assert recorder.kwargs["prompt"] == "be terse\n\ncompute 9/3*60 + 24"
        assert "--system-prompt" not in recorder.argv
        assert outcome.provider_metadata["system_prompt_inlined"] is True

    def test_cancellation_is_forwarded_to_the_cli_runner(self, tmp_path: Path) -> None:
        recorder = _Recorder(stdout='{"type":"turn.completed","usage":{}}')
        stop = threading.Event()

        CodexSession(runner=recorder).run(_task(), workspace=tmp_path, cancel=stop)

        assert recorder.kwargs["cancel"] is stop

    @pytest.mark.parametrize("sandbox", ["read-only", "workspace-write", "danger-full-access"])
    def test_continuation_resumes_the_exact_thread_without_repeating_system(
        self, tmp_path: Path, sandbox: str
    ) -> None:
        thread_id = "019fffa2-a62c-72f2-9a1a-20d51bd18ece"
        stream = (
            json.dumps({"type": "thread.started", "thread_id": thread_id})
            + "\n"
            + json.dumps({"type": "turn.completed", "usage": {}})
        )
        recorder = _SequenceRecorder(
            [
                CliRun(stream, "", 0, timed_out=False),
                CliRun(stream, "", 0, timed_out=False),
            ]
        )
        session = CodexSession(
            continuation=True,
            model="gpt-5.6-sol",
            sandbox=sandbox,
            runner=recorder,
        )

        first = session.run(_task(), workspace=tmp_path)
        second = session.run(
            AgentTask(
                task_id="task-2",
                system="be terse",
                prompt="revise using the feedback",
            ),
            workspace=tmp_path,
        )

        assert "--ephemeral" not in recorder.argvs[0]
        assert recorder.argvs[0][:3] == ["codex", "exec", "-"]
        assert recorder.argvs[1][recorder.argvs[1].index("resume") + 1] == thread_id
        # Resume has no child-level -s option; its parent exec command must
        # receive the configured policy on every invocation.
        resume_index = recorder.argvs[1].index("resume")
        assert recorder.argvs[1][:resume_index] == ["codex", "exec", "-s", sandbox]
        assert recorder.kwargs[0]["prompt"].startswith("be terse\n\n")
        assert recorder.kwargs[1]["prompt"] == "revise using the feedback"
        assert first.provider_metadata["conversation_continued"] is False
        assert second.provider_metadata["conversation_continued"] is True


def _usage_run(usage: object, *, failed: bool = False) -> CliRun:
    records = [{"type": "thread.started", "thread_id": "usage-thread"}]
    if not failed:
        records.append(
            {"type": "item.completed", "item": {"type": "agent_message", "text": "answer"}}
        )
    records.append({"type": "turn.completed", "usage": usage})
    if failed:
        records.append({"type": "turn.failed", "error": {"message": "retryable failure"}})
    return CliRun("\n".join(json.dumps(row) for row in records), "", int(failed), timed_out=False)


def _usage_metrics(outcomes: list, path: Path) -> dict:
    from alphaapollo.common.trajectory.metrics import materialize_trajectory_metrics
    from alphaapollo.workflows.data import write_trajectory_projection
    from alphaapollo.workflows.records import StepResult, WorkflowResult

    agents = [
        project_outcome(_task(), outcome, agent="codex", model="fixture", sampling=SAMPLING)
        for outcome in outcomes
    ]
    workflow = WorkflowResult(
        input_id="usage",
        workflow_name="continuation",
        steps=tuple(
            StepResult("usage", "solve", "solver", index + 1, 0, agent)
            for index, agent in enumerate(agents)
        ),
        output=agents[-1],
        selected_step_id="solve",
        selected_branch_index=0,
        status="completed",
    )
    write_trajectory_projection(workflow, path, session_id="usage")
    return materialize_trajectory_metrics({}, path)


class TestContinuationUsage:
    @pytest.mark.parametrize(
        ("first_counts", "second_counts"),
        [((50987, 273), (105076, 545)), ((51055, 267), (105333, 534))],
    )
    def test_three_turns_count_only_new_tokens_and_retain_native_evidence(
        self, tmp_path: Path, first_counts: tuple[int, int], second_counts: tuple[int, int]
    ) -> None:
        snapshots = [
            {
                "input_tokens": first_counts[0],
                "cached_input_tokens": 40000,
                "cache_write_input_tokens": 2000,
                "output_tokens": first_counts[1],
                "reasoning_output_tokens": 100,
            },
            {
                "input_tokens": second_counts[0],
                "cached_input_tokens": 80000,
                "cache_write_input_tokens": 4000,
                "output_tokens": second_counts[1],
                "reasoning_output_tokens": 200,
            },
            {
                "input_tokens": second_counts[0] + 1000,
                "cached_input_tokens": 80500,
                "cache_write_input_tokens": 4100,
                "output_tokens": second_counts[1] + 7,
                "reasoning_output_tokens": 203,
            },
        ]
        recorder = _SequenceRecorder([_usage_run(usage) for usage in snapshots])
        session = CodexSession(continuation=True, runner=recorder)
        outcomes = [session.run(_task(), workspace=tmp_path) for _ in snapshots]
        baseline = {key: 0 for key in snapshots[0]}
        for outcome, snapshot in zip(outcomes, snapshots, strict=True):
            assert outcome.usage == {key: value - baseline[key] for key, value in snapshot.items()}
            assert outcome.provider_metadata["usage_cumulative"] == snapshot
            assert outcome.provider_metadata["usage_baseline"] == baseline
            assert outcome.provider_metadata["usage_semantics"] == "incremental"
            baseline = snapshot
        metrics = _usage_metrics(outcomes, tmp_path / "usage.jsonl")
        assert metrics["prompt_tokens"] == snapshots[-1]["input_tokens"]
        assert metrics["completion_tokens"] == snapshots[-1]["output_tokens"]
        assert metrics["metrics_evidence_status"] == "complete"

    def test_one_shot_session_leaves_native_usage_unchanged(self, tmp_path: Path) -> None:
        snapshots = [
            {"input_tokens": 100, "cached_input_tokens": 80, "output_tokens": 10},
            {"input_tokens": 150, "cached_input_tokens": 120, "output_tokens": 15},
        ]
        session = CodexSession(runner=_SequenceRecorder([_usage_run(usage) for usage in snapshots]))
        for snapshot in snapshots:
            outcome = session.run(_task(), workspace=tmp_path)
            assert outcome.usage == snapshot
            assert "usage_semantics" not in outcome.provider_metadata

    @pytest.mark.parametrize("counter", ["input_tokens", "cached_input_tokens", "output_tokens"])
    @pytest.mark.parametrize("invalid", [None, True, -1, 1.5, "20", "missing", 0])
    def test_invalid_or_decreasing_counter_keeps_projection_partial(
        self, tmp_path: Path, counter: str, invalid: object
    ) -> None:
        first = {"input_tokens": 100, "cached_input_tokens": 40, "output_tokens": 10}
        second = {"input_tokens": 200, "cached_input_tokens": 80, "output_tokens": 20}
        if invalid == "missing":
            second.pop(counter)
        else:
            second[counter] = invalid
        session = CodexSession(
            continuation=True, runner=_SequenceRecorder([_usage_run(first), _usage_run(second)])
        )
        session.run(_task(), workspace=tmp_path)
        outcome = session.run(_task(), workspace=tmp_path)
        assert outcome.usage[counter] is None
        assert outcome.provider_metadata["usage_cumulative"] == second
        assert outcome.provider_metadata["usage_baseline"] == first
        assert outcome.provider_metadata["usage_errors"]
        metrics = _usage_metrics([outcome], tmp_path / "partial.jsonl")
        assert metrics["metrics_evidence_status"] == "partial"
        assert metrics["metrics_evidence_gaps"]

    def test_missing_baseline_does_not_charge_an_unobserved_round_to_the_next(
        self, tmp_path: Path
    ) -> None:
        snapshots = [
            {"input_tokens": 100, "output_tokens": 10},
            {},
            {"input_tokens": 300, "output_tokens": 30},
            {"input_tokens": 400, "output_tokens": 40},
        ]
        session = CodexSession(
            continuation=True, runner=_SequenceRecorder([_usage_run(usage) for usage in snapshots])
        )
        outcomes = [session.run(_task(), workspace=tmp_path) for _ in snapshots]
        assert outcomes[0].usage == snapshots[0]
        assert outcomes[1].usage == {"input_tokens": None, "output_tokens": None}
        assert outcomes[2].usage == {"input_tokens": None, "output_tokens": None}
        assert outcomes[3].usage == {"input_tokens": 100, "output_tokens": 10}
        metrics = _usage_metrics(outcomes, tmp_path / "missing-baseline.jsonl")
        assert metrics["prompt_tokens"] == 200
        assert metrics["completion_tokens"] == 20
        assert metrics["metrics_evidence_status"] == "partial"

    def test_cached_increment_cannot_exceed_total_input_increment(self, tmp_path: Path) -> None:
        snapshots = [
            {"input_tokens": 100, "cached_input_tokens": 50, "output_tokens": 10},
            {"input_tokens": 120, "cached_input_tokens": 100, "output_tokens": 20},
        ]
        session = CodexSession(
            continuation=True, runner=_SequenceRecorder([_usage_run(usage) for usage in snapshots])
        )
        session.run(_task(), workspace=tmp_path)
        outcome = session.run(_task(), workspace=tmp_path)
        assert outcome.usage["input_tokens"] is None
        assert (
            _usage_metrics([outcome], tmp_path / "cache.jsonl")["metrics_evidence_status"]
            == "partial"
        )

    def test_eventless_retries_use_the_baseline_before_the_whole_run(self, tmp_path: Path) -> None:
        snapshots = [
            {"input_tokens": 100, "output_tokens": 10},
            {"input_tokens": 150, "output_tokens": 15},
            {"input_tokens": 200, "output_tokens": 20},
        ]
        recorder = _SequenceRecorder(
            [
                _usage_run(snapshots[0]),
                _usage_run(snapshots[1], failed=True),
                _usage_run(snapshots[2]),
            ]
        )
        session = CodexSession(continuation=True, eventless_error_retries=1, runner=recorder)
        session.run(_task(), workspace=tmp_path)
        outcome = session.run(_task(), workspace=tmp_path)
        assert outcome.usage == {"input_tokens": 100, "output_tokens": 10}
        assert outcome.provider_metadata["usage_baseline"] == snapshots[0]
        assert outcome.provider_metadata["eventless_error_retries"] == 1

    @pytest.mark.parametrize(
        "retry_usages",
        [
            [None],
            [{"input_tokens": 150}],
            [{"input_tokens": 150, "output_tokens": True}],
            [{"input_tokens": 50, "output_tokens": 5}],
            [
                {"input_tokens": 170, "output_tokens": 17},
                {"input_tokens": 160, "output_tokens": 16},
            ],
            [{"input_tokens": 250, "output_tokens": 25}],
        ],
    )
    def test_untrusted_retry_usage_keeps_whole_run_partial_and_recovers_next_baseline(
        self, tmp_path: Path, retry_usages: list
    ) -> None:
        first = {"input_tokens": 100, "cached_input_tokens": 50, "output_tokens": 10}
        final = {"input_tokens": 200, "cached_input_tokens": 100, "output_tokens": 20}
        following = {"input_tokens": 300, "cached_input_tokens": 150, "output_tokens": 30}
        retry_runs = []
        for usage in retry_usages:
            if usage is None:
                records = [
                    {"type": "thread.started", "thread_id": "usage-thread"},
                    {
                        "type": "turn.failed",
                        "error": {
                            "message": "Codex ran out of room in the model's context window."
                        },
                    },
                ]
                retry_runs.append(
                    CliRun("\n".join(json.dumps(row) for row in records), "", 1, timed_out=False)
                )
            else:
                retry_runs.append(_usage_run(usage, failed=True))
        session = CodexSession(
            continuation=True,
            eventless_error_retries=len(retry_runs),
            runner=_SequenceRecorder(
                [_usage_run(first), *retry_runs, _usage_run(final), _usage_run(following)]
            ),
        )
        session.run(_task(), workspace=tmp_path)
        outcome = session.run(_task(), workspace=tmp_path)
        assert outcome.usage == {key: None for key in final}
        assert outcome.provider_metadata["usage_cumulative"] == final
        assert outcome.provider_metadata["usage_baseline"] == first
        assert outcome.provider_metadata["usage_errors"]
        retries = outcome.provider_metadata["usage_retry_attempts"]
        assert [attempt["usage"] for attempt in retries] == [usage or {} for usage in retry_usages]
        assert all(attempt["provider_metadata"]["error"] for attempt in retries)
        metrics = _usage_metrics([outcome], tmp_path / "retry-partial.jsonl")
        assert metrics["metrics_evidence_status"] == "partial"
        assert metrics["prompt_tokens"] == metrics["completion_tokens"] == 0
        recovered = session.run(_task(), workspace=tmp_path)
        assert recovered.usage == {key: following[key] - final[key] for key in final}
        assert recovered.provider_metadata["usage_baseline"] == final
        assert "usage_retry_attempts" not in recovered.provider_metadata
        assert (
            _usage_metrics([recovered], tmp_path / "recovered.jsonl")["metrics_evidence_status"]
            == "complete"
        )


class TestParseRecordedStream:
    def test_command_execution_becomes_a_call_and_a_result(self, recorded_stream: str) -> None:
        outcome = parse_exec_json(recorded_stream)
        kinds = [event.kind for event in outcome.events]
        # The recorded run opens with an empty `agent_message`, which carries no
        # content and must not become a turn of its own.
        assert kinds == ["tool_call", "tool_result", "message"]

        call = outcome.events[0].tool_call
        assert call is not None
        assert call.name == "shell"
        assert "python3" in json.loads(call.arguments)["command"]
        result = outcome.events[1]
        assert result.call_id == call.id
        assert result.content.strip() == "204"
        assert result.failed is False

    def test_terminal_usage_and_thread_id_are_recorded(self, recorded_stream: str) -> None:
        outcome = parse_exec_json(recorded_stream)
        assert outcome.termination_reason == "final"
        assert outcome.final_text == "204"
        assert outcome.usage["output_tokens"] > 0
        assert outcome.provider_metadata["thread_id"]

    def test_startup_warnings_are_metadata_not_turns(self, recorded_stream: str) -> None:
        outcome = parse_exec_json(recorded_stream)
        assert outcome.provider_metadata["startup_warnings"] == 2
        assert len(outcome.provider_metadata["startup_warning_sample"]) == 2
        # Config noise must not become an observation, or it would invent turns.
        assert all(event.kind != "error" for event in outcome.events)

    def test_recorded_stream_projects_onto_a_two_turn_trajectory(
        self, recorded_stream: str
    ) -> None:
        result = project_outcome(
            _task(),
            parse_exec_json(recorded_stream),
            agent="codex",
            model="gpt-5.3-codex",
            sampling=SAMPLING,
        )
        assert [turn.index for turn in result.turns] == [0, 1]
        assert [call.name for call in result.turns[0].generation_response.tool_calls] == ["shell"]
        assert result.turns[0].environment_transition.observation.content.strip() == "204"
        assert result.turns[1].environment_transition.done is True
        assert result.metadata["trainable"] is False


class TestParseEdgeCases:
    def test_mcp_tool_call_keeps_server_and_tool_identity(self) -> None:
        stream = json.dumps(
            {
                "type": "item.completed",
                "item": {
                    "id": "item_2",
                    "type": "mcp_tool_call",
                    "server": "alphaapollo",
                    "tool": "bash",
                    "arguments": {"command": "echo 1"},
                    "result": {"content": [{"type": "text", "text": "1"}]},
                    "status": "completed",
                },
            }
        )
        call, result = parse_exec_json(stream).events
        assert call.tool_call is not None
        assert call.tool_call.name == "alphaapollo.bash"
        assert result.content == "1"

    def test_mcp_error_is_reported_as_a_failed_result(self) -> None:
        stream = json.dumps(
            {
                "type": "item.completed",
                "item": {
                    "id": "item_3",
                    "type": "mcp_tool_call",
                    "server": "alphaapollo",
                    "tool": "bash",
                    "error": {"message": "sandbox denied"},
                    "status": "failed",
                },
            }
        )
        result = parse_exec_json(stream).events[1]
        assert (result.failed, result.content) == (True, "sandbox denied")

    def test_turn_failed_is_an_external_error(self) -> None:
        stream = '{"type":"turn.failed","error":{"message":"model overloaded"}}'
        outcome = parse_exec_json(stream)
        assert outcome.termination_reason == "external_error"
        assert outcome.provider_metadata["error"] == "model overloaded"

    def test_missing_turn_completion_is_an_external_error(self) -> None:
        stream = '{"type":"thread.started","thread_id":"t-1"}'
        outcome = parse_exec_json(stream)
        assert outcome.termination_reason == "external_error"
        assert outcome.provider_metadata["missing_turn_completion"] is True

    def test_malformed_json_fails_loudly_with_the_line_number(self) -> None:
        with pytest.raises(ValueError, match="line 2 is not valid JSON"):
            parse_exec_json('{"type":"turn.completed","usage":{}}\nnope\n')


class TestProcessFailures:
    def test_explicit_retry_replays_only_an_eventless_external_error(self) -> None:
        recorder = _SequenceRecorder(
            [
                CliRun(
                    '{"type":"turn.failed","error":{"message":"service unavailable"}}',
                    "",
                    1,
                    timed_out=False,
                ),
                CliRun(
                    '{"type":"turn.completed","usage":{}}',
                    "",
                    0,
                    timed_out=False,
                ),
            ]
        )

        outcome = CodexSession(eventless_error_retries=2, runner=recorder).run(
            _task(), workspace=Path("/tmp")
        )

        assert outcome.termination_reason == "final"
        assert outcome.provider_metadata["eventless_error_retries"] == 1
        assert recorder.calls == 2

    def test_explicit_retry_never_replays_after_an_action_event(self) -> None:
        stream = "\n".join(
            [
                json.dumps(
                    {
                        "type": "item.completed",
                        "item": {
                            "id": "item-1",
                            "type": "command_execution",
                            "command": "touch candidate",
                            "aggregated_output": "",
                            "exit_code": 0,
                            "status": "completed",
                        },
                    }
                ),
                '{"type":"turn.failed","error":{"message":"connection dropped"}}',
            ]
        )
        recorder = _SequenceRecorder([CliRun(stream, "", 1, timed_out=False)])

        outcome = CodexSession(eventless_error_retries=2, runner=recorder).run(
            _task(), workspace=Path("/tmp")
        )

        assert outcome.termination_reason == "external_error"
        assert recorder.calls == 1

    def test_non_zero_exit_overrides_the_stream(self) -> None:
        recorder = _Recorder(
            stdout='{"type":"turn.completed","usage":{}}',
            stderr="stream error: unauthorized",
            returncode=1,
        )
        outcome = CodexSession(runner=recorder).run(_task(), workspace=Path("/tmp"))
        assert outcome.termination_reason == "external_error"
        assert "unauthorized" in outcome.provider_metadata["stderr"]

    def test_timeout_keeps_the_partial_stream(self, recorded_stream: str) -> None:
        # A SIGKILL lands wherever the CLI's stdout buffer was, so the stream ends
        # mid-record. The complete records must survive that fragment.
        lines = recorded_stream.splitlines()
        partial = "\n".join(lines[:5]) + "\n" + lines[5][:40]

        def timing_out(argv: list[str], **kwargs: Any) -> CliRun:
            del argv, kwargs
            return CliRun(partial, "", -1, timed_out=True)

        outcome = CodexSession(timeout_s=1.0, runner=timing_out).run(
            _task(), workspace=Path("/tmp")
        )
        assert outcome.termination_reason == "timeout"
        assert outcome.provider_metadata["partial_stream"] is True
        assert outcome.provider_metadata["dropped_partial_record"] is True
        assert outcome.provider_metadata["thread_id"] == "019fffa2-a62c-72f2-9a1a-20d51bd18ece"
        assert outcome.provider_metadata["startup_warnings"] == 2


def test_runtime_drives_a_recorded_session_end_to_end(recorded_stream: str, tmp_path: Path) -> None:
    runtime = ExternalAgentRuntime(
        lambda: CodexSession(runner=_Recorder(stdout=recorded_stream)),
        agent="codex",
        model="gpt-5.3-codex",
        workspace_root=tmp_path,
    )
    results = runtime.run_batch([_task()])
    assert results[0].final_text == "204"
    assert results[0].metadata["policy_source"] == "external_agent"


@pytest.mark.skipif(
    os.environ.get("ALPHAAPOLLO_LIVE_CODEX") != "1" or shutil.which("codex") is None,
    reason="live Codex run requires ALPHAAPOLLO_LIVE_CODEX=1 and the codex CLI",
)
def test_live_codex_solves_a_tool_using_task(tmp_path: Path) -> None:
    runtime = ExternalAgentRuntime(
        lambda: CodexSession(sandbox="workspace-write", timeout_s=300.0),
        agent="codex",
        model="default",
        workspace_root=tmp_path,
    )
    task = AgentTask(
        task_id="live-codex-1",
        system="Use the shell to compute. End with exactly: Final answer: <number>",
        prompt="Compute 9/3*60 + 24 exactly using python3 and report the integer result.",
    )
    result = runtime.run(task)

    assert result.termination_reason == "final"
    assert "204" in result.final_text
    assert any(turn.generation_response.tool_calls for turn in result.turns)
    assert all(turn.generation_response.is_trainable is False for turn in result.turns)


def test_initial_images_use_standard_cli_attachments_and_are_cleaned(tmp_path: Path) -> None:
    import base64

    data = b"fixture-image"
    session = CodexSession()
    prompt = session.prepare_initial_observation(
        [
            {"type": "text", "text": "Look at the scene"},
            {"type": "image", "data": base64.b64encode(data).decode(), "mimeType": "image/png"},
        ],
        prompt="fallback",
        workspace=tmp_path,
    )
    assert prompt == "Look at the scene"
    argv = session.argv()
    image = Path(argv[argv.index("--image") + 1])
    assert image.parent == tmp_path
    assert image.read_bytes() == data
    session.close()
    assert not image.exists()


@pytest.mark.parametrize("continuation", [False, True])
def test_initial_images_are_released_between_runs(tmp_path: Path, continuation: bool) -> None:
    stream = "\n".join(
        [
            '{"type":"thread.started","thread_id":"thread-1"}',
            '{"type":"turn.completed","usage":{}}',
        ]
    )
    images = []

    def runner(argv, **kwargs):
        image = Path(argv[argv.index("--image") + 1])
        assert image.read_bytes() == b"fixture-image"
        images.append(image)
        return CliRun(stream, "", 0, timed_out=False)

    session = CodexSession(continuation=continuation, runner=runner)
    try:
        for _ in range(2):
            session.prepare_initial_observation(
                [{"type": "image", "data": "Zml4dHVyZS1pbWFnZQ==", "mimeType": "image/png"}],
                prompt="look",
                workspace=tmp_path,
            )
            assert session.run(_task(), workspace=tmp_path).termination_reason == "final"
            assert not images[-1].exists()
            assert "--image" not in session.argv()
    finally:
        session.close()
    assert len(images) == 2 and images[0] != images[1]


def test_initial_images_survive_retries_then_are_released(tmp_path: Path) -> None:
    images = []

    def runner(argv, **kwargs):
        image = Path(argv[argv.index("--image") + 1])
        assert image.read_bytes() == b"fixture-image"
        images.append(image)
        stream = (
            '{"type":"turn.failed","error":{"message":"service unavailable"}}'
            if len(images) == 1
            else '{"type":"turn.completed","usage":{}}'
        )
        return CliRun(stream, "", int(len(images) == 1), timed_out=False)

    session = CodexSession(eventless_error_retries=1, runner=runner)
    session.prepare_initial_observation(
        [{"type": "image", "data": "Zml4dHVyZS1pbWFnZQ==", "mimeType": "image/png"}],
        prompt="look",
        workspace=tmp_path,
    )
    try:
        outcome = session.run(_task(), workspace=tmp_path)
        assert outcome.termination_reason == "final"
        assert outcome.provider_metadata["eventless_error_retries"] == 1
        assert len(images) == 2 and images[0] == images[1]
        assert not images[0].exists()
        assert "--image" not in session.argv()
    finally:
        session.close()


@pytest.mark.parametrize("failure", ["runner", "parser", "continuation"])
def test_initial_images_are_released_when_run_raises(tmp_path: Path, failure: str) -> None:
    def runner(argv, **kwargs):
        assert Path(argv[argv.index("--image") + 1]).exists()
        if failure == "runner":
            raise RuntimeError("runner failed")
        stream = "not-json" if failure == "parser" else '{"type":"turn.completed","usage":{}}'
        return CliRun(stream, "", 0, timed_out=False)

    session = CodexSession(continuation=failure == "continuation", runner=runner)
    session.prepare_initial_observation(
        [{"type": "image", "data": "Zml4dHVyZS1pbWFnZQ==", "mimeType": "image/png"}],
        prompt="look",
        workspace=tmp_path,
    )
    argv = session.argv()
    image = Path(argv[argv.index("--image") + 1])
    try:
        with pytest.raises((RuntimeError, ValueError)):
            session.run(_task(), workspace=tmp_path)
        assert not image.exists()
        assert "--image" not in session.argv()
    finally:
        session.close()


def test_native_activity_is_recorded_without_consuming_robot_transitions() -> None:
    from alphaapollo.tool_execution.environments import EnvironmentTransition

    items = [
        {
            "id": "shell",
            "type": "command_execution",
            "command": "pwd",
            "aggregated_output": "/task",
            "exit_code": 0,
        },
        {
            "id": "vla",
            "type": "mcp_tool_call",
            "server": "alphaapollo",
            "tool": "vla_act",
            "arguments": {"instruction": "move", "max_actions": 1},
            "result": {"content": [{"type": "text", "text": "moved"}]},
        },
        {
            "id": "stop",
            "type": "mcp_tool_call",
            "server": "alphaapollo",
            "tool": "finish",
            "arguments": {},
            "result": {"content": [{"type": "text", "text": "stopped"}]},
        },
    ]
    stream = "\n".join(json.dumps({"type": "item.completed", "item": item}) for item in items)
    stream += "\n" + json.dumps({"type": "turn.completed", "usage": {}})
    outcome = parse_exec_json(stream)
    transitions = [
        EnvironmentTransition(
            observation="moved",
            reward=0,
            done=False,
            metadata={"tool_request": {"tool_id": "vla_act"}},
        ),
        EnvironmentTransition(
            observation="stopped",
            reward=0,
            done=True,
            termination_reason="finish",
            metadata={"tool_request": {"tool_id": "finish"}},
        ),
    ]
    result = project_outcome(
        _task(),
        outcome,
        agent="codex",
        model="m",
        sampling=SAMPLING,
        environment_transitions=transitions,
    )
    assert result.termination_reason == "finish"
    assert result.metadata["environment"]["transitions"] == 2
    assert list(result.metadata["external"]["external_tool_events"]) == [items[0]]
    assert [call.name for turn in result.turns for call in turn.generation_response.tool_calls] == [
        "alphaapollo.vla_act",
        "alphaapollo.finish",
    ]
    with pytest.raises(RuntimeError, match="did not match|did not step"):
        project_outcome(
            _task(),
            outcome,
            agent="codex",
            model="m",
            sampling=SAMPLING,
            environment_transitions=transitions[:1],
        )
