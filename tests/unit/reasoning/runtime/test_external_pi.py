# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""pi session coverage, driven by recorded real event streams.

Both fixtures were captured from ``pi -p --mode json`` (pi 0.80.10) and then
redacted: signature blobs and the host path were replaced and the 42
``message_update`` deltas the adapter ignores were dropped. Nothing structural
was edited.

* ``pi_bash_stream.jsonl`` is a tool-using run. It is the reason the adapter
  de-duplicates tool calls: pi announces the same call twice.
* ``pi_empty_response.jsonl`` is a provider rejection — pi exits zero with an
  empty assistant message.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from alphacore.generation.base import SamplingOptions

from alphaapollo.reasoning.agents.agent_runtime import AgentTask
from alphaapollo.reasoning.agents.evidence import partial_external_outcome
from alphaapollo.reasoning.agents.external.agents import pi as pi_module
from alphaapollo.reasoning.agents.external.agents.pi import (
    AUDIT_ENV,
    CONTEXT_ENV,
    CONVERSATION_ID_ENV,
    EXTENSION_PATH,
    IMAGE_HISTORY_ENV,
    INITIAL_CONTENT_ENV,
    MODEL_CALLS_ENV,
    RUN_ID_ENV,
    SAMPLING_ENV,
    SERVERS_ENV,
    TOKENIZE_TIMEOUT_ENV,
    CodexViaPiSession,
    PiConfiguredDefaultIdentity,
    PiSession,
    parse_mode_json,
    probe_pi_configured_default,
    probe_pi_model_api,
)
from alphaapollo.reasoning.agents.external.cli import CliRun
from alphaapollo.reasoning.agents.external_agent_runtime import (
    ExternalAgentRuntime,
    _external_initial_prompt,
    project_outcome,
)

FIXTURES = Path(__file__).parent / "fixtures"
SAMPLING = SamplingOptions(temperature=1.0, max_tokens=1024)


@pytest.fixture(scope="module")
def recorded_empty_stream() -> str:
    return (FIXTURES / "pi_empty_response.jsonl").read_text()


@pytest.fixture(scope="module")
def recorded_tool_stream() -> str:
    return (FIXTURES / "pi_bash_stream.jsonl").read_text()


def _task() -> AgentTask:
    return AgentTask(task_id="task-1", system="be terse", prompt="compute 9/3*60 + 24")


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


def _stream(*records: dict[str, Any]) -> str:
    """Serialize a complete synthetic pi event stream."""
    return "\n".join(json.dumps(record) for record in (*records, {"type": "agent_settled"}))


def _assistant_message(content: list[dict[str, Any]], **metadata: Any) -> dict[str, Any]:
    return {"type": "message_end", "message": {"role": "assistant", "content": content, **metadata}}


def _settled_reasoning_stream(**message_overrides: Any) -> list[dict[str, Any]]:
    metadata = {
        "provider": "test-provider",
        "model": "test-model",
        "stopReason": "stop",
        "rawStopReason": "stop",
        "usage": {"output": 23},
    }
    return [
        _assistant_message(
            [{"type": "thinking", "thinking": "The file is ready."}],
            **(metadata | message_overrides),
        ),
        {"type": "agent_end", "willRetry": False},
        {"type": "agent_settled", "aborted": False},
    ]


def test_reasoning_only_pi_stop_is_still_an_empty_chat_response() -> None:
    stream = "\n".join(map(json.dumps, _settled_reasoning_stream()))
    outcome = parse_mode_json(stream)
    assert outcome.termination_reason == "external_error"
    assert outcome.final_text == ""
    assert outcome.provider_metadata["settled_reasoning_only"] is True
    assert [event.kind for event in outcome.events] == ["reasoning"]


@pytest.mark.parametrize(
    "failure",
    ["provider", "length", "aborted", "retry", "missing_end", "early_end", "invalid_usage"],
)
def test_failed_pi_stops_do_not_offer_a_workspace_submission(failure: str) -> None:
    records = _settled_reasoning_stream()
    if failure == "provider":
        records = _settled_reasoning_stream(
            stopReason="error", errorMessage="Provider rejected request"
        )
    elif failure == "length":
        records[0]["message"]["rawStopReason"] = "length"
    elif failure == "aborted":
        records[-1]["aborted"] = True
    elif failure == "retry":
        records.insert(1, {"type": "auto_retry_start"})
    elif failure == "missing_end":
        del records[1]
    elif failure == "invalid_usage":
        records[0]["message"]["usage"]["output"] = None
    else:
        records[0], records[1] = records[1], records[0]
    outcome = parse_mode_json("\n".join(map(json.dumps, records)))
    assert outcome.termination_reason == "external_error"
    assert "settled_reasoning_only" not in outcome.provider_metadata


@pytest.mark.parametrize(
    ("workflow", "candidate_file", "process", "expected"),
    [
        (True, "solution.cpp", {}, "workspace_submission"),
        (False, "solution.cpp", {}, "external_error"),
        (True, None, {}, "external_error"),
        (True, "solution.cpp", {"returncode": 1}, "external_error"),
        (True, "solution.cpp", {"cleanup_incomplete": True}, "external_error"),
        (True, "solution.cpp", {"dropped_partial_record": True}, "external_error"),
        (True, "solution.cpp", {"timed_out": True}, "timeout"),
        (True, "solution.cpp", {"cancelled": True}, "cancelled"),
    ],
)
def test_pi_workflow_only_accepts_a_settled_reasoning_stop_after_snapshot(
    tmp_path: Path,
    workflow: bool,
    candidate_file: str | None,
    process: dict[str, Any],
    expected: str,
) -> None:
    source = b"int main() { return 0; }\n"
    stdout = "\n".join(map(json.dumps, _settled_reasoning_stream()))

    def runner(_argv: list[str], *, workspace: Path, **_kwargs: Any) -> CliRun:
        (workspace / "solution.cpp").write_bytes(source)
        return CliRun(stdout, "", **({"returncode": 0, "timed_out": False} | process))

    metadata = (
        {
            "actor": "solver",
            "workflow_input_id": "math",
            "workflow_step_id": "revise",
        }
        if workflow
        else {}
    )
    task = AgentTask(task_id="t1", system="Compile.", prompt="Keep the source.", metadata=metadata)
    runtime = ExternalAgentRuntime(
        lambda: PiSession(runner=runner),
        agent="pi",
        model="test-model",
        candidate_file=candidate_file,
        workspace_root=tmp_path,
    )
    try:
        result = runtime.run_batch([task])[0]
    finally:
        runtime.close()
    assert result.termination_reason == expected
    if expected not in {"timeout", "cancelled"}:
        assert result.metadata["external"]["settled_reasoning_only"] is True
    if expected == "workspace_submission":
        assert result.metadata["workspace_submission_reason"] == "pi_settled_reasoning_only"
    else:
        assert "workspace_submission_reason" not in result.metadata
    if candidate_file is None:
        assert result.final_text == ""
    else:
        assert result.final_text == source.decode()
        assert result.metadata["candidate_artifact"] == {
            "path": candidate_file,
            "sha256": hashlib.sha256(source).hexdigest(),
        }


def _tool_result_record(
    call_id: str,
    tool_name: str,
    content: list[dict[str, Any]],
    *,
    failed: bool = False,
    **result_fields: Any,
) -> dict[str, Any]:
    return {
        "type": "tool_execution_end",
        "toolCallId": call_id,
        "toolName": tool_name,
        "result": {"content": content, **result_fields},
        "isError": failed,
    }


def _image_task(session: PiSession, workspace: Path) -> AgentTask:
    prompt = session.prepare_initial_observation(
        [
            {"type": "text", "text": "inspect"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}},
        ],
        prompt="fallback",
        workspace=workspace,
    )
    return AgentTask(task_id="rich", system="", prompt=prompt)


class _ConsumingRecorder(_Recorder):
    def __call__(self, argv: list[str], **kwargs: Any) -> CliRun:
        self.path = Path(kwargs["env"][INITIAL_CONTENT_ENV])
        self.document = json.loads(self.path.read_text(encoding="utf-8"))
        self.path.unlink()
        return super().__call__(argv, **kwargs)


class TestArgv:
    def test_default_session_is_isolated(self) -> None:
        session = PiSession()
        argv = session.argv(_task())
        assert session.supports_continuation is False
        assert not {"--session", "--session-dir", "--continue"} & set(argv)
        for flag in ("-p", "--no-session", "--no-approve"):
            assert flag in argv
        assert argv[argv.index("--mode") + 1] == "json"

    def test_prompt_is_supplied_on_stdin(self) -> None:
        recorder = _Recorder(stdout="")
        PiSession(runner=recorder).run(_task(), workspace=Path("/tmp"))
        assert "compute 9/3*60 + 24" not in recorder.argv
        assert recorder.kwargs["prompt"] == "compute 9/3*60 + 24"

    def test_cli_startup_failure_reports_the_process_error(self, tmp_path: Path) -> None:
        # A missing node interpreter exits before the extension acknowledges any
        # option; the error must name that failure, not a missing acknowledgement.
        recorder = _Recorder(
            stderr="/usr/bin/env: 'node': No such file or directory\n", returncode=127
        )
        session = PiSession(context_limit=131072, sampling={"temperature": 1.0}, runner=recorder)
        expected = "did not acknowledge context_limit; pi process exited with code 127.*node"
        with pytest.raises(RuntimeError, match=expected):
            session.run(_task(), workspace=tmp_path)

    def test_cancellation_is_forwarded_to_the_cli_runner(self, tmp_path: Path) -> None:
        recorder = _Recorder(stdout="")
        stop = threading.Event()

        PiSession(runner=recorder).run(_task(), workspace=tmp_path, cancel=stop)

        assert recorder.kwargs["cancel"] is stop

    def test_reserved_bridge_environment_is_rebuilt_for_each_session(self, tmp_path: Path) -> None:
        stale = {
            SERVERS_ENV: '{"stale":{"command":"do-not-run"}}',
            INITIAL_CONTENT_ENV: "stale-sidecar.json",
            IMAGE_HISTORY_ENV: "99",
            SAMPLING_ENV: '{"temperature":2}',
            RUN_ID_ENV: "stale-run-id",
            "KEEP_ME": "yes",
        }
        plain_recorder = _Recorder()
        PiSession(env=stale, runner=plain_recorder).run(_task(), workspace=tmp_path)

        current = plain_recorder.kwargs["env"]
        assert set(current) == {"KEEP_ME", RUN_ID_ENV}
        assert current["KEEP_ME"] == "yes"
        assert current[RUN_ID_ENV] != "stale-run-id"

        bridge_recorder = _Recorder()
        servers = {"current": {"command": "python", "args": ["-m", "current"]}}
        PiSession(
            env=stale,
            mcp_servers=servers,
            tool_mode="no_builtin",
            runner=bridge_recorder,
        ).run(_task(), workspace=tmp_path)

        assert json.loads(bridge_recorder.kwargs["env"][SERVERS_ENV]) == servers
        assert INITIAL_CONTENT_ENV not in bridge_recorder.kwargs["env"]
        assert IMAGE_HISTORY_ENV not in bridge_recorder.kwargs["env"]
        assert bridge_recorder.kwargs["env"]["KEEP_ME"] == "yes"

    def test_explicit_bridge_disables_auto_discovered_extensions(self) -> None:
        argv = PiSession(
            mcp_servers={"current": {"command": "python"}},
            tool_mode="no_builtin",
        ).argv(_task())

        assert "--no-extensions" in argv
        assert argv[argv.index("-e") + 1].endswith("pi_extension.ts")

    def test_configured_default_does_not_override_model_identity(self) -> None:
        argv = PiSession(configured_default=True, isolate_discovery=True).argv(_task())

        assert "--provider" not in argv
        assert "--model" not in argv
        assert "--thinking" not in argv
        for flag in ("--no-skills", "--no-prompt-templates", "--no-context-files"):
            assert flag in argv

    def test_codex_via_pi_pins_the_provider_and_uses_pi_tool_controls(self) -> None:
        argv = CodexViaPiSession(model="gpt-5.4-mini", tool_mode="no_builtin").argv(_task())

        assert argv[argv.index("--provider") + 1] == "openai-codex"
        assert argv[argv.index("--model") + 1] == "gpt-5.4-mini"
        assert "--no-builtin-tools" in argv


class _ConversationRecorder(_Recorder):
    def __init__(self) -> None:
        super().__init__()
        self.session_id = "pi-conversation"
        self.calls = 0

    def __call__(self, argv: list[str], **kwargs: Any) -> CliRun:
        self.calls += 1
        path = Path(argv[argv.index("--session") + 1])
        header = {
            "type": "session",
            "version": 3,
            "id": self.session_id,
            "cwd": str(kwargs["workspace"].resolve()),
        }
        if not path.exists():
            path.write_text(json.dumps(header) + "\n", encoding="utf-8")
        self.stdout = _stream(
            header,
            _assistant_message(
                [{"type": "text", "text": f"round {self.calls}"}],
                provider="openai",
                model="test-model",
                usage={"input": 5, "output": self.calls, "totalTokens": 5 + self.calls},
            ),
        )
        return super().__call__(argv, **kwargs)


class TestSessionContinuation:
    def test_second_run_uses_the_same_private_transcript(self, tmp_path: Path) -> None:
        recorder = _ConversationRecorder()
        session = PiSession(continuation=True, runner=recorder)
        try:
            assert session.supports_continuation is True
            initial = _task()
            first = session.run(initial, workspace=tmp_path)
            path = Path(recorder.argv[recorder.argv.index("--session") + 1])
            first_arguments = list(recorder.argv)
            assert path.is_file()
            assert tmp_path not in path.parents
            assert path.parent.stat().st_mode & 0o077 == 0
            assert first_arguments[first_arguments.index("--session-dir") + 1] == str(path.parent)
            assert not {"--no-session", "--continue", "--resume"} & set(first_arguments)

            revised = AgentTask(task_id="round-2", system=initial.system, prompt="Public score: 42")
            second = session.run(revised, workspace=tmp_path)
            assert recorder.argv == first_arguments
            assert recorder.kwargs["prompt"] == revised.prompt
            assert first.final_text == "round 1"
            assert second.final_text == "round 2"
            assert second.provider_metadata["usage_by_message"][0]["output"] == 2
            assert len(second.provider_metadata["usage_by_message"]) == 1
            assert first.provider_metadata["session_id"] == recorder.session_id
            assert second.provider_metadata["session_id"] == recorder.session_id
            assert first.provider_metadata["conversation_continued"] is False
            assert second.provider_metadata["conversation_continued"] is True
            assert first.provider_metadata["pi_run_id"] != second.provider_metadata["pi_run_id"]
        finally:
            session.close()

        assert not path.parent.exists()
        with pytest.raises(RuntimeError, match="closed"):
            session.run(_task(), workspace=tmp_path)

    @pytest.mark.parametrize("fault", ["missing", "changed", "stdout"])
    def test_invalid_saved_identity_fails_without_starting_a_new_conversation(
        self, tmp_path: Path, fault: str
    ) -> None:
        recorder = _ConversationRecorder()
        session = PiSession(continuation=True, runner=recorder)
        try:
            session.run(_task(), workspace=tmp_path)
            path = Path(recorder.argv[recorder.argv.index("--session") + 1])
            if fault == "missing":
                path.unlink()
                expected_error = "requires an intact saved conversation"
                expected_invocations = 1
            elif fault == "changed":
                header = json.loads(path.read_text(encoding="utf-8"))
                header["id"] = "replacement"
                path.write_text(json.dumps(header) + "\n", encoding="utf-8")
                expected_error = "saved Pi conversation identity changed"
                expected_invocations = 1
            else:
                recorder.session_id = "different stdout ID"
                expected_error = "returned a different conversation"
                expected_invocations = 2

            with pytest.raises(RuntimeError, match=expected_error):
                session.run(_task(), workspace=tmp_path)
            with pytest.raises(RuntimeError, match="cannot resume a failed Pi conversation"):
                session.run(_task(), workspace=tmp_path)
            assert recorder.calls == expected_invocations
        finally:
            session.close()

    def test_failed_round_has_no_result_and_cannot_be_replayed(self, tmp_path: Path) -> None:
        recorder = _ConversationRecorder()
        session = PiSession(continuation=True, runner=recorder)
        try:
            session.run(_task(), workspace=tmp_path)
            recorder.returncode = 1
            with pytest.raises(
                RuntimeError, match="Pi conversation round failed.*external_error"
            ) as failure:
                session.run(_task(), workspace=tmp_path)
            # No result, but the rejected round stays available as evidence.
            rejected = partial_external_outcome(failure.value)
            assert rejected.termination_reason == "external_error"
            assert rejected.events
            with pytest.raises(RuntimeError, match="cannot resume a failed Pi conversation"):
                session.run(_task(), workspace=tmp_path)
            assert recorder.calls == 2
        finally:
            session.close()

    def test_failed_round_error_names_the_provider_failure(self, tmp_path: Path) -> None:
        """A continued round keeps no partial result, so its error must say why."""

        class _ProviderFailure(_ConversationRecorder):
            def __call__(self, argv: list[str], **kwargs: Any) -> CliRun:
                run = super().__call__(argv, **kwargs)
                if self.calls == 1:
                    return run
                header = json.loads(self.stdout.splitlines()[0])
                self.stdout = _stream(
                    header,
                    _assistant_message(
                        [],
                        provider="openai",
                        model="test-model",
                        stopReason="error",
                        errorMessage="terminated: upstream closed the stream",
                    ),
                )
                return _Recorder.__call__(self, argv, **kwargs)

        recorder = _ProviderFailure()
        session = PiSession(continuation=True, runner=recorder)
        try:
            session.run(_task(), workspace=tmp_path)
            with pytest.raises(RuntimeError) as failure:
                session.run(_task(), workspace=tmp_path)
            message = str(failure.value)
            assert "Pi conversation round failed (external_error" in message
            assert "provider_error=terminated: upstream closed the stream" in message
            assert "assistant_stop_reason=error" in message
        finally:
            session.close()

    @pytest.mark.parametrize("mismatch", ["workspace", "system"])
    def test_requires_the_original_workspace_and_system(
        self, tmp_path: Path, mismatch: str
    ) -> None:
        recorder = _ConversationRecorder()
        session = PiSession(continuation=True, runner=recorder)
        try:
            initial = _task()
            session.run(initial, workspace=tmp_path)
            workspace = tmp_path
            system = initial.system
            if mismatch == "workspace":
                workspace = tmp_path / "other"
                workspace.mkdir()
            else:
                system = "different instructions"
            revised = AgentTask(task_id="round-2", system=system, prompt="Revise the candidate.")

            with pytest.raises(RuntimeError, match="requires the original workspace and system"):
                session.run(revised, workspace=workspace)
            assert recorder.calls == 1
        finally:
            session.close()

    @pytest.mark.parametrize("flag", ["--session=other.jsonl", "--no-session", "--continue"])
    def test_rejects_external_session_selection(self, flag: str) -> None:
        with pytest.raises(ValueError, match="owns its session selection"):
            PiSession(continuation=True, extra_args=[flag])


class TestConfiguredDefaultProbe:
    def test_rpc_uses_explicit_model_and_child_environment_for_api_preflight(self, monkeypatch):
        model = {"provider": "fixture-gateway", "id": "vendor/model", "api": "openai-completions"}

        def run(argv, **kwargs):
            assert argv[argv.index("--provider") + 1] == model["provider"]
            assert argv[argv.index("--model") + 1] == "fixture-gateway/vendor/model"
            assert kwargs["env"]["PI_CODING_AGENT_DIR"] == "/fixture/agent-dir"
            assert AUDIT_ENV not in kwargs["env"]
            request = json.loads(kwargs["input"])
            assert request["type"] == "get_state"
            response = {
                "id": request["id"],
                "command": "get_state",
                "success": True,
                "data": {"messageCount": 0, "pendingMessageCount": 0, "model": model},
            }
            return subprocess.CompletedProcess(argv, 0, json.dumps(response) + "\n", "")

        monkeypatch.setattr(pi_module.subprocess, "run", run)
        options = {
            "provider": model["provider"],
            "model": "fixture-gateway/vendor/model",
            "env": {"PI_CODING_AGENT_DIR": "/fixture/agent-dir", AUDIT_ENV: "prior-audit"},
        }
        assert probe_pi_model_api(**options) == "openai-completions"
        model["id"] = "another-model"
        with pytest.raises(ValueError, match="did not resolve the configured model"):
            probe_pi_model_api(**options)

    def test_rpc_state_query_resolves_identity_without_a_model_request(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        observed: dict[str, Any] = {}

        def run(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
            observed.update(argv=argv, **kwargs)
            request = json.loads(kwargs["input"])
            response = {
                "id": request["id"],
                "type": "response",
                "command": "get_state",
                "success": True,
                "data": {
                    "messageCount": 0,
                    "pendingMessageCount": 0,
                    "thinkingLevel": "high",
                    "model": {"provider": "deepseek", "id": "deepseek-v4-vision"},
                },
            }
            return subprocess.CompletedProcess(argv, 0, json.dumps(response) + "\n", "")

        monkeypatch.setattr(pi_module.subprocess, "run", run)

        assert probe_pi_configured_default() == PiConfiguredDefaultIdentity(
            provider="deepseek",
            model="deepseek-v4-vision",
            thinking="high",
        )
        assert json.loads(observed["input"])["type"] == "get_state"
        assert Path(observed["cwd"]).name.startswith("alphaapollo-pi-default-")
        for forbidden in ("--provider", "--model", "--thinking"):
            assert forbidden not in observed["argv"]

    @pytest.mark.parametrize(
        ("stdout", "match"),
        [
            ("not-json\n", "invalid JSON"),
            (
                json.dumps(
                    {
                        "id": "alphaapollo-configured-default",
                        "command": "get_state",
                        "success": False,
                    }
                ),
                "no successful state response",
            ),
            (
                json.dumps(
                    {
                        "id": "alphaapollo-configured-default",
                        "command": "get_state",
                        "success": True,
                        "data": {
                            "messageCount": 1,
                            "pendingMessageCount": 0,
                            "thinkingLevel": "high",
                            "model": {"provider": "deepseek", "id": "deepseek-v4-vision"},
                        },
                    }
                ),
                "unexpectedly created model messages",
            ),
        ],
    )
    def test_rejects_malformed_or_unsafe_state(
        self,
        stdout: str,
        match: str,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(
            pi_module.subprocess,
            "run",
            lambda argv, **_kwargs: subprocess.CompletedProcess(argv, 0, stdout, ""),
        )

        with pytest.raises(RuntimeError, match=match):
            probe_pi_configured_default()


class TestInitialMultimodalObservation:
    def test_sidecar_encoding_stops_at_the_aggregate_byte_limit(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(pi_module, "_MAX_INITIAL_CONTENT_BYTES", 128)
        session = PiSession(runner=_Recorder())

        with pytest.raises(ValueError, match="size limit"):
            session.prepare_initial_observation(
                [
                    {"type": "text", "text": "inspect"},
                    {"type": "text", "text": "x" * 256},
                ],
                prompt="fallback",
                workspace=tmp_path,
            )

        assert not list(tmp_path.glob(".alphaapollo-initial-content-*.json"))

    def test_relative_workspace_stages_an_absolute_sidecar(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        workspace = Path("relative-workspace")

        recorder = _ConsumingRecorder()
        session = PiSession(runner=recorder)
        prompt = session.prepare_initial_observation(
            [
                {"type": "text", "text": "inspect"},
                {
                    "type": "image_url",
                    "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="},
                },
            ],
            prompt="fallback",
            workspace=workspace,
        )

        session.run(AgentTask(task_id="relative", system="", prompt=prompt), workspace=workspace)

        assert recorder.path is not None
        assert recorder.path.is_absolute()
        assert recorder.path.parent == (tmp_path / workspace).resolve()

    def test_extension_receives_ordered_image_blocks_before_the_first_turn(
        self, tmp_path: Path
    ) -> None:
        image = "iVBORw0KGgo="

        recorder = _ConsumingRecorder()
        session = PiSession(
            runner=recorder,
            tool_mode="no_builtin",
            mcp_servers={"robot": {"command": "fixture-server"}},
        )
        prompt = session.prepare_initial_observation(
            [
                {"type": "text", "text": "pick the red cube"},
                {"type": "text", "text": '{"step":0}'},
                {"type": "text", "text": "FIXED_CAMERA"},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{image}"},
                },
            ],
            prompt="fallback prompt",
            workspace=tmp_path,
        )

        task = AgentTask(task_id="rich", system="system", prompt=prompt)
        session.run(task, workspace=tmp_path)

        assert prompt.startswith("pick the red cube\n\n")
        assert "images are attached directly to the model input" in prompt
        assert "not local image filenames" in prompt
        assert "do not search the host filesystem" in prompt
        assert recorder.document == {
            "version": 1,
            "content": [
                {"type": "text", "text": '{"step":0}'},
                {"type": "text", "text": "FIXED_CAMERA"},
                {"type": "image", "data": image, "mimeType": "image/png"},
            ],
        }
        assert recorder.kwargs["prompt"] == prompt
        assert recorder.kwargs["env"][INITIAL_CONTENT_ENV]
        assert "--no-extensions" in recorder.argv
        assert recorder.argv[recorder.argv.index("-e") + 1].endswith("pi_extension.ts")
        assert not list(tmp_path.glob(".alphaapollo-initial-content-*.json"))

    def test_unconsumed_sidecar_fails_instead_of_running_text_only(self, tmp_path: Path) -> None:
        session = PiSession(runner=_Recorder())
        task = _image_task(session, tmp_path)

        with pytest.raises(RuntimeError, match="did not consume"):
            session.run(task, workspace=tmp_path)

        assert not list(tmp_path.glob(".alphaapollo-initial-content-*.json"))

    def test_process_failure_before_sidecar_consumption_preserves_stderr(
        self, tmp_path: Path
    ) -> None:
        recorder = _Recorder(
            stderr="ModuleNotFoundError: No module named 'mcp'",
            returncode=1,
        )
        session = PiSession(runner=recorder)
        task = _image_task(session, tmp_path)

        with pytest.raises(RuntimeError, match="pi process exited with code 1") as exc_info:
            session.run(task, workspace=tmp_path)

        assert "No module named 'mcp'" in str(exc_info.value)
        assert "did not consume" not in str(exc_info.value)
        assert not list(tmp_path.glob(".alphaapollo-initial-content-*.json"))

    def test_extension_error_after_consumption_still_fails_loudly(self, tmp_path: Path) -> None:
        stream = _stream(
            {
                "type": "extension_error",
                "extensionPath": str(EXTENSION_PATH),
                "event": "before_agent_start",
                "message": "attachment failed",
            },
            _assistant_message([{"type": "text", "text": "blind answer"}]),
        )

        recorder = _ConsumingRecorder(stdout=stream)
        session = PiSession(runner=recorder)
        task = _image_task(session, tmp_path)

        with pytest.raises(RuntimeError, match="failed while attaching"):
            session.run(task, workspace=tmp_path)

        assert not list(tmp_path.glob(".alphaapollo-initial-content-*.json"))

    def test_dangling_sidecar_is_not_mistaken_for_consumption(self, tmp_path: Path) -> None:
        class DanglingSidecarRecorder(_Recorder):
            def __init__(self) -> None:
                super().__init__()
                self.path: Path | None = None

            def __call__(self, argv: list[str], **kwargs: Any) -> CliRun:
                path = Path(kwargs["env"][INITIAL_CONTENT_ENV])
                self.path = path
                path.unlink()
                try:
                    path.symlink_to(path.with_name("missing-sidecar-target.json"))
                except OSError as exc:
                    pytest.skip(f"file symlinks are unavailable: {exc}")
                return super().__call__(argv, **kwargs)

        recorder = DanglingSidecarRecorder()
        session = PiSession(runner=recorder)
        task = _image_task(session, tmp_path)

        with pytest.raises(RuntimeError, match="did not consume"):
            session.run(task, workspace=tmp_path)

        assert recorder.path is not None
        assert not os.path.lexists(recorder.path)

    def test_runner_failure_removes_the_sidecar(self, tmp_path: Path) -> None:
        def fail(_argv: list[str], **_kwargs: Any) -> CliRun:
            raise RuntimeError("spawn failed")

        session = PiSession(runner=fail)
        task = _image_task(session, tmp_path)

        with pytest.raises(RuntimeError, match="spawn failed"):
            session.run(task, workspace=tmp_path)

        assert not list(tmp_path.glob(".alphaapollo-initial-content-*.json"))

    def test_remote_or_malformed_images_are_rejected_before_pi_starts(self, tmp_path: Path) -> None:
        session = PiSession(runner=_Recorder())

        with pytest.raises(ValueError, match="inline data URL"):
            session.prepare_initial_observation(
                [
                    {"type": "text", "text": "inspect"},
                    {
                        "type": "image_url",
                        "image_url": {"url": "https://example.invalid/frame.png"},
                    },
                ],
                prompt="fallback",
                workspace=tmp_path,
            )

        assert not list(tmp_path.glob(".alphaapollo-initial-content-*.json"))

    def test_close_removes_a_staged_sidecar(self, tmp_path: Path) -> None:
        session = PiSession(runner=_Recorder())
        _image_task(session, tmp_path)

        session.close()

        assert not list(tmp_path.glob(".alphaapollo-initial-content-*.json"))


class TestRecordedProviderRejection:
    def test_zero_exit_with_no_content_is_not_a_successful_empty_answer(
        self, recorded_empty_stream: str
    ) -> None:
        outcome = parse_mode_json(recorded_empty_stream)
        assert outcome.termination_reason == "external_error"
        assert outcome.provider_metadata["empty_response"] is True
        assert outcome.final_text == ""
        assert outcome.events == ()

    @pytest.mark.parametrize("visible_text", ["", "partial answer"])
    def test_length_limited_reply_preserves_budget_outcome(self, visible_text: str) -> None:
        content = [{"type": "thinking", "thinking": "unfinished reasoning"}]
        if visible_text:
            content.append({"type": "text", "text": visible_text})
        outcome = parse_mode_json(
            _stream(
                _assistant_message(
                    content,
                    stopReason="length",
                    provider="fixture",
                    model="fixture",
                    usage={"input": 9243, "output": 7141, "totalTokens": 16384},
                )
            )
        )
        assert outcome.termination_reason == "truncated"
        assert outcome.final_text == visible_text
        assert outcome.provider_metadata["assistant_stop_reason"] == "length"
        assert bool(outcome.provider_metadata.get("empty_response")) is (not visible_text)
        assert outcome.usage["output"] == 7141

    def test_length_only_reasoning_does_not_reuse_previous_text(self) -> None:
        outcome = parse_mode_json(
            _stream(
                _assistant_message([{"type": "text", "text": "earlier turn"}]),
                _assistant_message(
                    [{"type": "thinking", "thinking": "unfinished reasoning"}],
                    stopReason="length",
                ),
            )
        )
        assert outcome.termination_reason == "truncated"
        assert outcome.final_text == ""

    @pytest.mark.parametrize("failure", ["unsettled", "extension"])
    def test_length_does_not_hide_incomplete_stream_or_extension_failure(
        self, failure: str
    ) -> None:
        records = [_assistant_message([{"type": "text", "text": "partial"}], stopReason="length")]
        if failure == "extension":
            records += [
                {"type": "extension_error", "message": "fixture failure"},
                {"type": "agent_settled"},
            ]
        outcome = parse_mode_json("\n".join(json.dumps(record) for record in records))
        assert outcome.termination_reason == "external_error"

    def test_session_and_model_identity_survive_the_failure(
        self, recorded_empty_stream: str
    ) -> None:
        metadata = parse_mode_json(recorded_empty_stream).provider_metadata
        assert metadata["session_id"]
        assert metadata["model"] == "gpt-5.6-sol"
        assert metadata["provider"] == "openai-codex"
        assert metadata["assistant_stop_reason"] == "error"
        assert metadata["provider_error"] == "Provided authentication token is expired."

    def test_late_provider_error_does_not_reuse_text_from_a_tool_turn(self) -> None:
        identity = {
            "provider": "a1001-qwen",
            "model": "qwen3.8-27b-blocks234-c4-a1001-lane01",
        }
        stream = _stream(
            _assistant_message(
                [
                    {
                        "type": "toolCall",
                        "id": "call-0",
                        "name": "vla_act",
                        "arguments": {"instruction": "grasp"},
                    }
                ],
                stopReason="toolUse",
                **identity,
            ),
            _tool_result_record("call-0", "vla_act", [{"type": "text", "text": "observed-1"}]),
            _assistant_message(
                [
                    {"type": "text", "text": "stale pre-tool text"},
                    {
                        "type": "toolCall",
                        "id": "call-1",
                        "name": "vla_act",
                        "arguments": {"instruction": "lift"},
                    },
                ],
                stopReason="toolUse",
                **identity,
            ),
            _tool_result_record("call-1", "vla_act", [{"type": "text", "text": "observed-2"}]),
            _assistant_message(
                [],
                stopReason="error",
                errorMessage="400: At most 4 image(s) may be provided",
                **identity,
            ),
        )

        outcome = parse_mode_json(stream)

        assert outcome.termination_reason == "external_error"
        assert outcome.final_text == ""
        assert [event.kind for event in outcome.events] == [
            "tool_call",
            "tool_result",
            "message",
            "tool_call",
            "tool_result",
        ]
        assert outcome.provider_metadata["provider_error"] == (
            "400: At most 4 image(s) may be provided"
        )
        assert outcome.provider_metadata["assistant_message_end_count"] == 3
        assert outcome.provider_metadata["identity_consistent"] is True


class TestConfiguredDefaultIdentity:
    @staticmethod
    def _stream(*identities: tuple[str | None, str | None]) -> str:
        records: list[str] = []
        for index, (provider, model) in enumerate(identities):
            message: dict[str, Any] = {
                "role": "assistant",
                "content": [{"type": "text", "text": f"turn {index}"}],
            }
            if provider is not None:
                message["provider"] = provider
            if model is not None:
                message["model"] = model
            records.append(json.dumps({"type": "message_end", "message": message}))
        records.append('{"type":"agent_settled"}')
        return "\n".join(records)

    def test_runtime_keeps_logical_selection_separate_from_actual_episode_identity(
        self, tmp_path: Path
    ) -> None:
        runtime = ExternalAgentRuntime(
            lambda: PiSession(
                configured_default=True,
                runner=_Recorder(stdout=self._stream(("deepseek", "deepseek-v4-flash-vision-exp"))),
            ),
            agent="pi",
            model="pi-configured-default",
            workspace_root=tmp_path,
        )

        result = runtime.run(_task())

        turn = result.turns[-1]
        assert turn.generation_request.model == "pi-configured-default"
        assert turn.generation_response.backend_metadata["provider"] == "deepseek"
        assert turn.generation_response.backend_metadata["model"] == (
            "deepseek-v4-flash-vision-exp"
        )
        assert result.metadata["external"]["model"] == "deepseek-v4-flash-vision-exp"

    def test_rejects_an_observed_codex_provider(self, tmp_path: Path) -> None:
        outcome = PiSession(
            configured_default=True,
            runner=_Recorder(stdout=self._stream(("openai-codex", "gpt-5.4-mini"))),
        ).run(_task(), workspace=tmp_path)

        assert outcome.termination_reason == "external_error"
        assert "forbidden provider 'openai-codex'" in outcome.provider_metadata["identity_error"]

    @pytest.mark.parametrize(
        "identities",
        [
            ((None, "deepseek-v4-flash-vision-exp"),),
            (("deepseek", None),),
            (
                ("deepseek", "deepseek-v4-flash-vision-exp"),
                ("deepseek", "different-model"),
            ),
        ],
    )
    def test_rejects_missing_or_changing_identity(
        self,
        tmp_path: Path,
        identities: tuple[tuple[str | None, str | None], ...],
    ) -> None:
        outcome = PiSession(
            configured_default=True,
            runner=_Recorder(stdout=self._stream(*identities)),
        ).run(_task(), workspace=tmp_path)

        assert outcome.termination_reason == "external_error"
        assert outcome.provider_metadata["identity_consistent"] is False
        assert outcome.provider_metadata["identity_error"]


class TestRecordedToolStream:
    def test_one_real_call_is_reported_once_not_twice(self, recorded_tool_stream: str) -> None:
        outcome = parse_mode_json(recorded_tool_stream)
        kinds = [event.kind for event in outcome.events]
        # pi announces the call as a `toolCall` block *and* as
        # `tool_execution_start`; without de-duplication the run would report
        # two calls where the agent made one.
        assert kinds == ["reasoning", "tool_call", "tool_result", "reasoning", "message"]

        call = outcome.events[1].tool_call
        assert call is not None
        assert call.name == "bash"
        assert "python3" in json.loads(call.arguments)["command"]
        assert outcome.events[2].call_id == call.id
        assert outcome.events[2].content == "204.0\n"
        assert outcome.events[2].failed is False

    def test_authoritative_message_end_supplies_text_and_usage(
        self, recorded_tool_stream: str
    ) -> None:
        outcome = parse_mode_json(recorded_tool_stream)
        assert outcome.termination_reason == "final"
        assert outcome.final_text == "Final answer: 204"
        # Each model call has its own usage; turn_end repeats message_end.
        assert {key: value for key, value in outcome.usage.items() if key != "cost"} == {
            "input": 1500,
            "output": 128,
            "cacheRead": 0,
            "cacheWrite": 0,
            "reasoning": 77,
            "totalTokens": 1628,
        }
        assert outcome.usage["cost"] == pytest.approx(
            {
                "input": 0.001125,
                "output": 0.000576,
                "cacheRead": 0,
                "cacheWrite": 0,
                "total": 0.001701,
            }
        )

        assert outcome.usage["input"] == 1500
        assert outcome.usage["output"] == 128
        assert outcome.usage["totalTokens"] == 1628
        assert outcome.usage["cost"]["total"] == pytest.approx(0.001701)
        assert [usage["input"] for usage in outcome.provider_metadata["usage_by_message"]] == [
            693,
            807,
        ]
        assert outcome.provider_metadata["provider"] == "openai-codex"
        assert outcome.provider_metadata["model"] == "gpt-5.4-mini"

    @pytest.mark.parametrize("usage", [None, {}, {"totalTokens": 0, "cost": {"total": 0}}])
    def test_later_response_without_usage_preserves_known_evidence(
        self, recorded_tool_stream: str, usage: dict[str, Any] | None
    ) -> None:
        # Construct a closing response with missing or zero usage after the capture.
        message: dict[str, Any] = {
            "role": "assistant",
            "content": [{"type": "text", "text": "Done"}],
            "provider": "openai-codex",
            "model": "gpt-5.4-mini",
            "stopReason": "stop",
        }
        if usage is not None:
            message["usage"] = usage
        records = [json.loads(line) for line in recorded_tool_stream.splitlines()]
        end_index = next(i for i, record in enumerate(records) if record["type"] == "agent_end")
        records.insert(end_index, {"type": "message_end", "message": message})
        records[end_index + 1]["messages"] = [
            record["message"] for record in records if record["type"] == "message_end"
        ]
        stream = "\n".join(json.dumps(record) for record in records)

        outcome = parse_mode_json(stream)

        assert outcome.final_text == "Done"
        if usage:
            assert outcome.usage["totalTokens"] == 1628
            assert outcome.usage["cost"]["total"] == pytest.approx(0.001701)
        else:
            assert outcome.usage["totalTokens"] is None
            assert outcome.usage["cost"]["total"] is None
        # Missing counters leave the total unknown; earlier consumed usage is
        # still available as provider evidence, not silently replaced by zero.
        messages = outcome.provider_metadata["usage_by_message"]
        assert sum(item["totalTokens"] for item in messages[:-1]) == 1628
        assert messages[-1] == usage

    def test_projection_yields_a_tool_turn_and_a_final_turn(
        self, recorded_tool_stream: str
    ) -> None:
        result = project_outcome(
            _task(),
            parse_mode_json(recorded_tool_stream),
            agent="pi",
            model="gpt-5.4-mini",
            sampling=SAMPLING,
        )
        assert [turn.index for turn in result.turns] == [0, 1]
        assert [call.name for call in result.turns[0].generation_response.tool_calls] == ["bash"]
        assert result.turns[0].generation_response.reasoning_content is not None
        assert result.turns[0].environment_transition.observation.content == "204.0\n"
        assert result.turns[0].environment_transition.done is False
        assert result.turns[1].generation_response.content == "Final answer: 204"
        assert result.turns[1].environment_transition.done is True
        assert result.turns[0].generation_response.usage == {}
        assert result.turns[1].generation_response.usage["totalTokens"] == 1628
        assert result.turns[1].generation_response.usage["cost"]["total"] == pytest.approx(0.001701)
        assert result.metadata["trainable"] is False


class TestParseEdgeCases:
    def test_image_isolation_marker_invalidates_the_stream(self) -> None:
        stream = _stream(
            _tool_result_record(
                "call_image",
                "vla_act",
                [{"type": "text", "text": "[earlier image content omitted]"}],
                details={"alphaapolloImageIsolationError": "duplicate_tool_call_id"},
                failed=True,
            ),
            _assistant_message([{"type": "text", "text": "must not pass"}]),
        )

        outcome = parse_mode_json(stream)

        assert outcome.termination_reason == "external_error"
        assert outcome.provider_metadata["image_isolation_errors"] == [
            {
                "jsonl_line": 1,
                "tool_call_id": "call_image",
                "tool_name": "vla_act",
                "reason": "duplicate_tool_call_id",
            }
        ]

    def test_tool_result_images_are_omitted_from_recorded_events(self) -> None:
        image_data = "aW1hZ2UtcGl4ZWxz"
        stream = _stream(
            _tool_result_record(
                "call_image",
                "observe",
                [
                    {"type": "text", "text": "before"},
                    {"type": "image", "data": image_data, "mimeType": "image/png"},
                    {"type": "text", "text": "after"},
                ],
            ),
            _assistant_message([{"type": "text", "text": "done"}]),
        )

        event = parse_mode_json(stream).events[0]
        recorded_image = event.raw["result"]["content"][1]

        assert "before" in event.content
        assert "after" in event.content
        assert "image/png" in event.content
        assert image_data not in event.content
        assert recorded_image == {
            "type": "image",
            "dataOmitted": True,
            "mimeType": "image/png",
            "base64Chars": len(image_data),
        }
        assert image_data not in json.dumps(event.raw)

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

    def test_malformed_json_fails_loudly_with_the_line_number(self) -> None:
        with pytest.raises(ValueError, match="line 2 is not valid JSON"):
            parse_mode_json('{"type":"agent_settled"}\nnope\n')

    def test_a_closing_finish_call_does_not_erase_the_agent_rationale(self) -> None:
        """A successful last turn that is only a ``finish`` call keeps the reason.

        pi emits one ``message_end`` per assistant turn. A robotics agent
        normally explains itself and then calls ``finish`` in a later turn whose
        message carries no text at all. If every ``message_end`` overwrites
        ``final_text``, that empty closing turn erases the explanation, and the
        recorded trajectory no longer says why the agent stopped. ``stopReason``
        here is ``toolUse``, not ``error``, so the provider-rejection branch that
        deliberately blanks the text does not apply.
        """

        identity = {"provider": "a1001-qwen", "model": "qwen3.8-27b"}
        stream = _stream(
            _assistant_message(
                [
                    {"type": "text", "text": "The bowl is on the plate."},
                    {"type": "toolCall", "id": "call-0", "name": "view_env_state", "arguments": {}},
                ],
                stopReason="toolUse",
                **identity,
            ),
            _tool_result_record("call-0", "view_env_state", [{"type": "text", "text": "settled"}]),
            _assistant_message(
                [
                    {
                        "type": "toolCall",
                        "id": "call-1",
                        "name": "finish",
                        "arguments": {"status": "success"},
                    }
                ],
                stopReason="toolUse",
                **identity,
            ),
            _tool_result_record("call-1", "finish", [{"type": "text", "text": "done"}]),
        )

        outcome = parse_mode_json(stream)

        assert outcome.termination_reason == "final"
        assert outcome.final_text == "The bowl is on the plate."


class TestProcessFailures:
    def test_image_isolation_failure_is_raised_with_the_bounded_reason(self) -> None:
        stream = _stream(
            _tool_result_record(
                "call_image",
                "vla_act",
                [{"type": "text", "text": "omitted"}],
                details={"alphaapolloImageIsolationError": "duplicate_tool_call_id"},
                failed=True,
            )
        )

        with pytest.raises(RuntimeError, match="image isolation failed: duplicate_tool_call_id"):
            PiSession(runner=_Recorder(stdout=stream)).run(_task(), workspace=Path("/tmp"))

    def test_non_zero_exit_is_an_external_error(self) -> None:
        recorder = _Recorder(stdout="", stderr="pi: provider unavailable", returncode=2)
        outcome = PiSession(runner=recorder).run(_task(), workspace=Path("/tmp"))
        assert outcome.termination_reason == "external_error"
        assert "provider unavailable" in outcome.provider_metadata["stderr"]

    def test_timeout_keeps_the_partial_stream(self, recorded_tool_stream: str) -> None:
        # A SIGKILL lands wherever the CLI's stdout buffer was, so the stream ends
        # mid-record. The complete records must survive that fragment.
        lines = recorded_tool_stream.splitlines()
        partial = "\n".join(lines[:7]) + "\n" + lines[7][:40]

        def timing_out(argv: list[str], **kwargs: Any) -> CliRun:
            del argv, kwargs
            return CliRun(partial, "", -1, timed_out=True)

        outcome = PiSession(timeout_s=1.0, runner=timing_out).run(_task(), workspace=Path("/tmp"))
        assert outcome.termination_reason == "timeout"
        assert outcome.provider_metadata["partial_stream"] is True
        assert outcome.provider_metadata["dropped_partial_record"] is True
        assert any(event.kind == "reasoning" for event in outcome.events)


def test_runtime_drives_a_recorded_session_end_to_end(
    recorded_tool_stream: str, tmp_path: Path
) -> None:
    runtime = ExternalAgentRuntime(
        lambda: PiSession(runner=_Recorder(stdout=recorded_tool_stream)),
        agent="pi",
        model="gpt-5.4-mini",
        workspace_root=tmp_path,
    )
    results = runtime.run_batch([_task()])
    assert results[0].final_text == "Final answer: 204"
    assert results[0].metadata["policy_source"] == "external_agent"


def test_codex_via_pi_records_both_the_logical_agent_and_runner(
    recorded_tool_stream: str,
) -> None:
    outcome = CodexViaPiSession(runner=_Recorder(stdout=recorded_tool_stream)).run(
        _task(), workspace=Path("/tmp")
    )

    assert outcome.provider_metadata["agent"] == "codex_via_pi"
    assert outcome.provider_metadata["runner"] == "pi"
    assert outcome.provider_metadata["provider"] == "openai-codex"


def test_codex_via_pi_forwards_cancellation_to_its_pi_runner(tmp_path: Path) -> None:
    recorder = _Recorder(stdout="")
    stop = threading.Event()

    CodexViaPiSession(runner=recorder).run(_task(), workspace=tmp_path, cancel=stop)

    assert recorder.kwargs["cancel"] is stop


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


_NODE = shutil.which("node")


_CONTRACT = FIXTURES / "pi_extension_image_contract.mjs"


def _supports_transform_types() -> bool:
    if _NODE is None:
        return False
    probe = subprocess.run(
        [_NODE, "--experimental-transform-types", "--eval", ""],
        check=False,
        capture_output=True,
        timeout=5,
    )
    return probe.returncode == 0


@pytest.mark.parametrize(
    "contract",
    [
        _CONTRACT,
        FIXTURES / "pi_extension_sampling_contract.mjs",
        FIXTURES / "pi_extension_context_contract.mjs",
        FIXTURES / "pi_extension_image_window_contract.mjs",
        FIXTURES / "pi_extension_tokenize_deadline_contract.mjs",
        FIXTURES / "pi_extension_tokenize_fallback_contract.mjs",
        FIXTURES / "pi_extension_model_call_contract.mjs",
        FIXTURES / "pi_extension_conversation_header_contract.mjs",
        FIXTURES / "pi_extension_continuation_contract.mjs",
        FIXTURES / "pi_extension_reasoning_window_contract.mjs",
        FIXTURES / "pi_extension_idle_limit_contract.mjs",
        FIXTURES / "pi_extension_budget_withdrawal_contract.mjs",
        FIXTURES / "pi_extension_idle_nudge_contract.mjs",
        FIXTURES / "pi_extension_repetition_contract.mjs",
        FIXTURES / "pi_extension_timing_contract.mjs",
        FIXTURES / "pi_extension_system_prompt_contract.mjs",
        FIXTURES / "pi_extension_public_lifecycle_contract.mjs",
        FIXTURES / "pi_extension_compaction_summary_contract.mjs",
        FIXTURES / "pi_extension_compaction_guide_contract.mjs",
    ],
)
def test_pi_extension_contract(contract: Path) -> None:
    if not _supports_transform_types():
        if os.environ.get("CI"):
            pytest.fail("CI must provide Node.js with TypeScript transform support")
        pytest.skip("a Node.js release with TypeScript transform support is required")

    completed = subprocess.run(
        [_NODE, "--experimental-transform-types", str(contract)],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert completed.returncode == 0, completed.stderr


def test_pi_budget_refusal_reads_apollo_tool_projections() -> None:
    """The bridge's budget parser reads the payloads Apollo's MCP server actually sends."""
    if not _supports_transform_types():
        if os.environ.get("CI"):
            pytest.fail("CI must provide Node.js with TypeScript transform support")
        pytest.skip("a Node.js release with TypeScript transform support is required")
    from alphaapollo.tool_execution.environments.default.bridge import ToolBridgeResult
    from alphaapollo.tool_execution.environments.default.projection import (
        tool_response_payload,
    )
    from alphaapollo.tool_execution.tools.base import ToolResponse

    def failure(code: str, exit_code: int) -> dict[str, Any]:
        # Apollo-Bio's typed tool error: stderr JSON on a nonzero exit.
        stderr = json.dumps({"error": {"code": code, "details": {"reason": "spent"}}})
        response = ToolResponse(
            call_id="call-1", tool_id="state_predict", stderr=stderr, exit_code=exit_code
        )
        return tool_response_payload(response, max_stream_bytes=None)

    def refusal(code: str) -> dict[str, Any]:
        return ToolBridgeResult(
            refusal_code=code, refusal_message="tool budget exhausted"
        ).observation_payload()

    cases = {
        "state": (failure("state_budget_exhausted", 2), "tool"),
        "server": (refusal("budget_exhausted"), "server"),
        "routed": (refusal("tool_budget_exhausted"), "server"),
        "backend": (failure("backend_failure", 1), None),
    }
    extension = (
        Path(__file__).parents[4] / "alphaapollo/reasoning/agents/external/bridge/pi_extension.ts"
    )
    # Core's MCP server sends each payload as one sorted-key JSON text block.
    script = (
        f"const {{ budgetRefusal }} = await import({json.dumps(extension.as_uri())});\n"
        "const cases = JSON.parse(process.argv[1]);\n"
        "console.log(JSON.stringify(Object.fromEntries(Object.entries(cases).map(([name, text]) =>"
        " [name, budgetRefusal([{ type: 'text', text }]) ?? null]))));\n"
    )
    texts = {name: json.dumps(case, sort_keys=True) for name, (case, _) in cases.items()}
    completed = subprocess.run(
        [
            _NODE,
            "--experimental-transform-types",
            "--input-type=module",
            "--eval",
            script,
            json.dumps(texts),
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert completed.returncode == 0, completed.stderr
    assert json.loads(completed.stdout.strip().splitlines()[-1]) == {
        name: expected for name, (_, expected) in cases.items()
    }


@pytest.mark.parametrize(
    "sampling",
    [
        {"temperature": float("nan")},
        {"temperature": -1},
        {"temperature": 3},
        {"top_p": 0},
        {"top_p": 1.1},
        {"max_tokens": 0},
        {"seed": 1.5},
        {"seed": 2**53},
        {"seed": True},
        {"typo": 1},
    ],
)
def test_pi_rejects_invalid_sampling_before_execution(sampling: dict) -> None:
    with pytest.raises(ValueError):
        PiSession(sampling=sampling)


def test_pi_sampling_requires_extension_acknowledgement(tmp_path: Path) -> None:
    sampling = {"temperature": 0, "top_p": 1, "seed": 7, "max_tokens": 16384}
    recorder = _Recorder(stdout=_stream(_assistant_message([{"type": "text", "text": "done"}])))
    session = PiSession(sampling=sampling, runner=recorder)
    with pytest.raises(RuntimeError, match="did not acknowledge"):
        session.run(_task(), workspace=tmp_path)
    assert "-e" in recorder.argv
    assert json.loads(recorder.kwargs["env"][SAMPLING_ENV]) == sampling
    recorder.stderr = "ALPHAAPOLLO_PI_SAMPLING_APPLIED:" + json.dumps(sampling)
    outcome = session.run(_task(), workspace=tmp_path)
    assert outcome.provider_metadata["sampling"] == sampling
    assert outcome.provider_metadata["sampling_applied_requests"] == 1
    recorder.stderr += "\nALPHAAPOLLO_PI_SAMPLING_FAILURE:unsupported API"
    with pytest.raises(RuntimeError, match="unsupported API"):
        session.run(_task(), workspace=tmp_path)
    with pytest.raises(ValueError, match="configured_default"):
        PiSession(configured_default=True, sampling=sampling)


@pytest.mark.parametrize("limit", [True, 0, -1, 1.5, "262144", 2**53])
def test_pi_context_limit_rejects_invalid_inputs(limit) -> None:
    with pytest.raises(ValueError, match="context_limit"):
        PiSession(context_limit=limit)


@pytest.mark.parametrize("limit", [True, -1, 1.5, "1", 2**53])
def test_pi_continue_limit_rejects_invalid_inputs(limit) -> None:
    with pytest.raises(ValueError, match="continue_limit"):
        PiSession(continue_limit=limit)


@pytest.mark.parametrize("limit", [0, 1])
def test_pi_continue_limit_is_declared_to_the_extension(
    tmp_path, recorded_tool_stream, monkeypatch, limit
) -> None:
    # A value in the caller's environment is overridden by the declared one.
    monkeypatch.setenv(pi_module.CONTINUE_LIMIT_ENV, "7")
    recorder = _Recorder(stdout=recorded_tool_stream)
    PiSession(continue_limit=limit, runner=recorder).run(_task(), workspace=tmp_path)
    assert recorder.kwargs["env"][pi_module.CONTINUE_LIMIT_ENV] == str(limit)
    assert str(EXTENSION_PATH) in recorder.argv


def test_pi_continue_limit_absent_leaves_the_environment(
    tmp_path, recorded_tool_stream, monkeypatch
) -> None:
    monkeypatch.delenv(pi_module.CONTINUE_LIMIT_ENV, raising=False)
    recorder = _Recorder(stdout=recorded_tool_stream)
    PiSession(runner=recorder).run(_task(), workspace=tmp_path)
    assert pi_module.CONTINUE_LIMIT_ENV not in (recorder.kwargs["env"] or {})


@pytest.mark.parametrize("slack", [True, False, -1, 1.5, "2", 2**53])
def test_pi_image_history_slack_rejects_invalid_inputs(slack) -> None:
    with pytest.raises(ValueError, match="image_history_slack"):
        PiSession(image_history_messages=2, image_history_slack=slack)


@pytest.mark.parametrize("slack", [0, 4])
def test_pi_image_history_slack_requires_an_image_window(slack) -> None:
    with pytest.raises(ValueError, match="requires image_history_messages"):
        PiSession(image_history_slack=slack)


@pytest.mark.parametrize(("slack", "declared"), [(None, None), (0, None), (6, "6")])
def test_pi_image_history_slack_is_declared_to_the_extension(
    tmp_path, recorded_tool_stream, monkeypatch, slack, declared
) -> None:
    # A stale value in the caller's environment never reaches the extension.
    monkeypatch.setenv(pi_module.IMAGE_HISTORY_SLACK_ENV, "9")
    recorder = _Recorder(stdout=recorded_tool_stream)
    PiSession(image_history_messages=2, image_history_slack=slack, runner=recorder).run(
        _task(), workspace=tmp_path
    )
    env = recorder.kwargs["env"]
    assert env[IMAGE_HISTORY_ENV] == "2"
    assert env.get(pi_module.IMAGE_HISTORY_SLACK_ENV) == declared


def test_pi_image_history_slack_stale_env_is_cleared_without_window(
    tmp_path, recorded_tool_stream, monkeypatch
) -> None:
    monkeypatch.setenv(pi_module.IMAGE_HISTORY_SLACK_ENV, "9")
    recorder = _Recorder(stdout=recorded_tool_stream)
    PiSession(runner=recorder).run(_task(), workspace=tmp_path)
    assert pi_module.IMAGE_HISTORY_SLACK_ENV not in (recorder.kwargs["env"] or {})


def test_pi_context_limit_has_one_budget_authority() -> None:
    with pytest.raises(ValueError, match="mutually exclusive"):
        PiSession(context_limit=262144, sampling={"max_tokens": 8192})
    with pytest.raises(ValueError, match="configured_default"):
        PiSession(context_limit=262144, configured_default=True)


@pytest.mark.parametrize("timeout", [True, 0, -1, "300", float("nan"), float("inf"), 601])
def test_pi_rejects_invalid_tokenize_deadline(timeout) -> None:
    with pytest.raises(ValueError, match="tokenize_timeout_s"):
        PiSession(context_limit=262144, tokenize_timeout_s=timeout)


def test_pi_tokenize_deadline_requires_counting_and_fits_node_timer() -> None:
    with pytest.raises(ValueError, match="requires context_limit"):
        PiSession(tokenize_timeout_s=30)
    with pytest.raises(ValueError, match="Node timer range"):
        PiSession(context_limit=262144, timeout_s=10_000_000, tokenize_timeout_s=2**31)


@pytest.mark.parametrize("timeout,expected_ms", [(0.0005, 1), (300, 300000)])
@pytest.mark.parametrize("session_timeout", [600, None])
def test_pi_tokenize_deadline_requires_matching_receipt(
    tmp_path, recorded_tool_stream, timeout, expected_ms, session_timeout
) -> None:
    budget = {
        "context_limit": 262144,
        "prompt_tokens": 100,
        "max_tokens": 262044,
        "kind": "generation",
    }
    recorder = _Recorder(stdout=recorded_tool_stream)
    session = PiSession(
        context_limit=262144,
        tokenize_timeout_s=timeout,
        timeout_s=session_timeout,
        runner=recorder,
    )
    recorder.stderr = pi_module._CONTEXT_BUDGET_PREFIX + json.dumps(budget)
    with pytest.raises(RuntimeError, match="does not match configuration"):
        session.run(_task(), workspace=tmp_path)
    budget.update(tokenize_timeout_ms=expected_ms, tokenize_elapsed_ms=0)
    recorder.stderr = pi_module._CONTEXT_BUDGET_PREFIX + json.dumps(budget)
    outcome = session.run(_task(), workspace=tmp_path)
    assert recorder.kwargs["env"][TOKENIZE_TIMEOUT_ENV] == str(expected_ms)
    assert recorder.kwargs["timeout_s"] == session_timeout
    assert outcome.provider_metadata["context_budgets"] == [budget]
    budget["tokenize_timeout_ms"] += 1
    recorder.stderr = pi_module._CONTEXT_BUDGET_PREFIX + json.dumps(budget)
    with pytest.raises(RuntimeError, match="does not match configuration"):
        session.run(_task(), workspace=tmp_path)


def test_pi_context_budget_is_bound_to_configuration(tmp_path, recorded_tool_stream) -> None:
    budget = {
        "context_limit": 262144,
        "prompt_tokens": 100,
        "max_tokens": 262044,
        "kind": "generation",
    }
    recorder = _Recorder(stdout=recorded_tool_stream)
    session = PiSession(context_limit=262144, runner=recorder)
    with pytest.raises(RuntimeError, match="acknowledge context_limit"):
        session.run(_task(), workspace=tmp_path)
    recorder.stderr = pi_module._CONTEXT_BUDGET_PREFIX + json.dumps(budget)
    outcome = session.run(_task(), workspace=tmp_path)
    assert outcome.provider_metadata["context_budgets"] == [budget]
    assert recorder.kwargs["env"][CONTEXT_ENV] == "262144"
    assert "context_tokenize_fallbacks" not in outcome.provider_metadata
    # Requests sent with an estimate because /tokenize kept failing are counted.
    estimated = {**budget, "tokenize_fallback": True, "tokenize_failure": "HTTP 502"}
    recorder.stderr = "\n".join(
        pi_module._CONTEXT_BUDGET_PREFIX + json.dumps(row) for row in (budget, estimated, estimated)
    )
    outcome = session.run(_task(), workspace=tmp_path)
    assert outcome.provider_metadata["context_tokenize_fallbacks"] == 2
    assert outcome.provider_metadata["context_budgets"] == [budget, estimated, estimated]
    budget["max_tokens"] = 8192
    recorder.stderr = pi_module._CONTEXT_BUDGET_PREFIX + json.dumps(budget)
    with pytest.raises(RuntimeError, match="does not match"):
        session.run(_task(), workspace=tmp_path)


def test_pi_request_options_do_not_leak_between_sessions(tmp_path) -> None:
    recorder = _Recorder()
    PiSession(
        env={CONTEXT_ENV: "8192", AUDIT_ENV: "/stale", TOKENIZE_TIMEOUT_ENV: "300000"},
        runner=recorder,
    ).run(_task(), workspace=tmp_path)
    assert CONTEXT_ENV not in recorder.kwargs["env"]
    assert AUDIT_ENV not in recorder.kwargs["env"]
    assert TOKENIZE_TIMEOUT_ENV not in recorder.kwargs["env"]


def test_pi_audit_survives_workspace_cleanup(tmp_path, recorded_tool_stream) -> None:
    root = (tmp_path / "audit").resolve()
    root.mkdir(mode=0o700)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    recorder = _Recorder(stdout=recorded_tool_stream)

    def capture(argv, **kwargs):
        Path(kwargs["env"][AUDIT_ENV]).write_text('{"type":"input"}\n')
        return recorder(argv, **kwargs)

    session = PiSession(audit_directory=root, runner=capture)
    outcome = session.run(_task(), workspace=workspace)
    capture = Path(outcome.provider_metadata["audit_directory"])
    assert capture.parent == root
    assert recorder.kwargs["env"][AUDIT_ENV] == str(capture / "events.jsonl")
    assert str(EXTENSION_PATH) in recorder.argv
    shutil.rmtree(workspace)
    assert (capture / "native-session.jsonl").read_text() == recorded_tool_stream
    task_capture = json.loads((capture / "task.json").read_text())
    assert task_capture["prompt"] == _task().prompt
    assert task_capture["pi_run_id"] == recorder.kwargs["env"][RUN_ID_ENV]
    assert task_capture["pi_run_id"] == outcome.provider_metadata["pi_run_id"]
    assert outcome.provider_metadata["audit_files"]["native-session.jsonl"]["bytes"] > 0
    assert all(path.stat().st_mode & 0o077 == 0 for path in capture.iterdir())


def test_pi_audit_keeps_partial_failure(tmp_path) -> None:
    root = (tmp_path / "audit").resolve()
    root.mkdir(mode=0o700)

    def interrupted(argv, **kwargs):
        Path(kwargs["env"][AUDIT_ENV]).write_text('{"type":"input","text":"partial"}\n')
        raise RuntimeError("controlled launch failure")

    with pytest.raises(RuntimeError, match="controlled launch failure"):
        PiSession(audit_directory=root, runner=interrupted).run(_task(), workspace=tmp_path)
    capture = next(root.iterdir())
    assert "partial" in (capture / "events.jsonl").read_text()
    assert not (capture / "native-session.jsonl").exists()


def test_pi_rejects_non_private_or_replaced_audit_root(tmp_path) -> None:
    root = (tmp_path / "audit").resolve()
    root.mkdir(mode=0o755)
    root.chmod(0o755)
    with pytest.raises(ValueError, match="private"):
        PiSession(audit_directory=root)
    root.chmod(0o700)
    session = PiSession(audit_directory=root, runner=_Recorder())
    root.rename(tmp_path / "original")
    root.symlink_to(tmp_path / "original", target_is_directory=True)
    with pytest.raises(ValueError, match="symlinks"):
        session.run(_task(), workspace=tmp_path)


@pytest.mark.parametrize("termination_reason", ["timeout", "cancelled"])
def test_pi_counting_deadline_preserves_process_interruption(tmp_path, termination_reason) -> None:
    def interrupted(argv, **kwargs):
        return CliRun(
            "",
            "ALPHAAPOLLO_PI_SAMPLING_FAILURE:request preparation aborted",
            -9,
            timed_out=termination_reason == "timeout",
            cancelled=termination_reason == "cancelled",
        )

    outcome = PiSession(
        context_limit=262144, tokenize_timeout_s=1, timeout_s=1, runner=interrupted
    ).run(_task(), workspace=tmp_path)
    assert outcome.termination_reason == termination_reason
    assert outcome.provider_metadata["context_budgets"] == []


@pytest.mark.parametrize("termination_reason", ["timeout", "cancelled"])
@pytest.mark.parametrize("acknowledged", [False, True], ids=["before-request", "after-request"])
def test_pi_sampling_preserves_process_interruption(
    tmp_path: Path, termination_reason: str, acknowledged: bool
) -> None:
    sampling = {"temperature": 0}
    usage = {"input": 10, "output": 2} if acknowledged else {}
    stdout = (
        _stream(_assistant_message([{"type": "text", "text": "partial answer"}], usage=usage))
        if acknowledged
        else ""
    )
    stderr = "pi process interrupted"
    if acknowledged:
        stderr += "\nALPHAAPOLLO_PI_SAMPLING_APPLIED:" + json.dumps(sampling)

    def interrupted(argv: list[str], **kwargs: Any) -> CliRun:
        del argv, kwargs
        return CliRun(
            stdout,
            stderr,
            -9,
            timed_out=termination_reason == "timeout",
            cancelled=termination_reason == "cancelled",
        )

    outcome = PiSession(timeout_s=1.0, sampling=sampling, runner=interrupted).run(
        _task(), workspace=tmp_path
    )

    assert outcome.termination_reason == termination_reason
    assert outcome.usage == usage
    assert outcome.provider_metadata["partial_stream"] is True
    assert "pi process interrupted" in outcome.provider_metadata["stderr"]
    assert outcome.provider_metadata["sampling"] == sampling
    assert outcome.provider_metadata["sampling_applied_requests"] == int(acknowledged)
    if termination_reason == "timeout":
        assert outcome.provider_metadata["timeout_s"] == 1.0
    else:
        assert outcome.provider_metadata["cancelled_by_runtime"] is True


@pytest.mark.parametrize("missing_usage", [None, {}, {"input": True, "output": -1}])
def test_incomplete_message_usage_does_not_become_a_complete_invocation(
    missing_usage: object,
) -> None:
    records = [
        {
            "type": "message_end",
            "message": {"role": "assistant", "content": "first", "usage": missing_usage},
        },
        {
            "type": "message_end",
            "message": {
                "role": "assistant",
                "content": "final",
                "usage": {"input": 10, "output": 2},
            },
        },
        {"type": "agent_settled"},
    ]
    outcome = parse_mode_json("\n".join(json.dumps(record) for record in records))
    assert outcome.usage["input"] is None
    assert outcome.usage["output"] is None
    assert outcome.provider_metadata["usage_by_message"] == [
        missing_usage,
        {"input": 10, "output": 2},
    ]


@pytest.mark.parametrize("tool_mode", ["none", "no_builtin"])
def test_isolated_custom_prompt_is_scoped_per_run(tmp_path, tool_mode):
    from alphaapollo.reasoning.agents.external.agents.pi import EXACT_SYSTEM_ENV

    parent = {EXACT_SYSTEM_ENV: "stale private prompt", "KEEP_ME": "yes"}
    recorder = _Recorder()
    session = PiSession(tool_mode=tool_mode, isolate_discovery=True, env=parent, runner=recorder)
    task = AgentTask(task_id="exact", system="Use only public observations.", prompt="Proceed.")
    session.run(task, workspace=tmp_path)
    assert recorder.kwargs["env"][EXACT_SYSTEM_ENV] == task.system
    assert parent[EXACT_SYSTEM_ENV] == "stale private prompt"
    assert "-e" in recorder.argv
    session.run(AgentTask(task_id="next", system="", prompt="Proceed."), workspace=tmp_path)
    assert EXACT_SYSTEM_ENV not in recorder.kwargs["env"]


@pytest.mark.parametrize(
    "options", [{"tool_mode": "default"}, {"tool_mode": "none", "isolate_discovery": False}]
)
def test_native_or_discoverable_sessions_keep_native_prompt_behavior(tmp_path, options):
    from alphaapollo.reasoning.agents.external.agents.pi import EXACT_SYSTEM_ENV

    recorder = _Recorder()
    session = PiSession(env={EXACT_SYSTEM_ENV: "stale"}, runner=recorder, **options)
    session.run(_task(), workspace=tmp_path)
    assert EXACT_SYSTEM_ENV not in recorder.kwargs["env"]


def test_pi_routing_id_changes_between_invocations_without_mutating_parent(
    tmp_path, monkeypatch, recorded_tool_stream
) -> None:
    monkeypatch.setenv(RUN_ID_ENV, "inherited-stale-id")
    ids = []

    def capture(argv, **kwargs):
        # A custom model file resolves this variable once for the CLI process;
        # all requests/retries inside that process therefore share this ID.
        run_id = kwargs["env"][RUN_ID_ENV]
        assert len(bytes.fromhex(run_id)) == 16
        assert kwargs["env"]["OPENAI_API_KEY"] == "test-key"
        ids.append(run_id)
        return CliRun(recorded_tool_stream, "", 0, timed_out=False)

    original = {RUN_ID_ENV: "caller-stale-id", "OPENAI_API_KEY": "test-key"}
    session = PiSession(env=original, runner=capture)
    outcomes = [session.run(_task(), workspace=tmp_path) for _ in range(2)]
    assert ids[0] != ids[1]
    assert [outcome.provider_metadata["pi_run_id"] for outcome in outcomes] == ids
    assert original == {RUN_ID_ENV: "caller-stale-id", "OPENAI_API_KEY": "test-key"}
    assert os.environ[RUN_ID_ENV] == "inherited-stale-id"


def test_concurrent_pi_invocations_have_isolated_routing_ids(
    tmp_path, monkeypatch, recorded_tool_stream
) -> None:
    monkeypatch.setenv(RUN_ID_ENV, "parent-id")
    barrier = threading.Barrier(2)

    def invoke(index):
        seen = []

        def capture(argv, **kwargs):
            value = kwargs["env"][RUN_ID_ENV]
            barrier.wait(timeout=5)
            assert kwargs["env"][RUN_ID_ENV] == value
            assert os.environ[RUN_ID_ENV] == "parent-id"
            seen.append(value)
            return CliRun(recorded_tool_stream, "", 0, timed_out=False)

        workspace = tmp_path / str(index)
        workspace.mkdir()
        outcome = PiSession(runner=capture).run(_task(), workspace=workspace)
        assert outcome.provider_metadata["pi_run_id"] == seen[0]
        return seen[0]

    with ThreadPoolExecutor(max_workers=2) as executor:
        ids = list(executor.map(invoke, range(2)))
    assert len(set(ids)) == 2
    assert os.environ[RUN_ID_ENV] == "parent-id"


@pytest.mark.parametrize("tool_mode", ["none", "no_builtin"])
def test_routing_and_exact_prompt_share_one_invocation_environment(tmp_path, tool_mode):
    from alphaapollo.reasoning.agents.external.agents.pi import EXACT_SYSTEM_ENV

    parent = {RUN_ID_ENV: "stale-id", EXACT_SYSTEM_ENV: "stale-prompt", "KEEP_ME": "yes"}
    recorder = _Recorder()
    session = PiSession(tool_mode=tool_mode, isolate_discovery=True, env=parent, runner=recorder)
    ids = []
    for index, system in enumerate(("First public prompt.", "Second public prompt.", "")):
        outcome = session.run(
            AgentTask(task_id=str(index), system=system, prompt="Proceed."), workspace=tmp_path
        )
        env = recorder.kwargs["env"]
        ids.append(env[RUN_ID_ENV])
        assert outcome.provider_metadata["pi_run_id"] == ids[-1]
        assert env.get(EXACT_SYSTEM_ENV) == (system or None)
        assert env["KEEP_ME"] == "yes"
    assert len(set(ids)) == 3
    assert parent == {RUN_ID_ENV: "stale-id", EXACT_SYSTEM_ENV: "stale-prompt", "KEEP_ME": "yes"}


def test_conversation_header_id_is_fresh_per_invocation_and_recorded(
    tmp_path, recorded_tool_stream
) -> None:
    ids = []

    def capture(argv, **kwargs):
        ids.append(kwargs["env"][CONVERSATION_ID_ENV])
        assert ids[-1] == kwargs["env"][RUN_ID_ENV]
        acknowledged = "ALPHAAPOLLO_PI_CONVERSATION_HEADER:1\n" * 2
        return CliRun(recorded_tool_stream, "startup note\n" + acknowledged, 0, timed_out=False)

    parent = {CONVERSATION_ID_ENV: "stale-conversation"}
    session = PiSession(conversation_header=True, env=parent, runner=capture)
    outcomes = [session.run(_task(), workspace=tmp_path) for _ in range(2)]
    # One episode is one invocation: its turns share the ID, the next episode gets another.
    assert ids[0] != ids[1] and "stale-conversation" not in ids
    assert [outcome.provider_metadata["conversation_header"] for outcome in outcomes] == [
        {"name": "X-Conversation-ID", "id": value, "requests": 2} for value in ids
    ]


@pytest.mark.parametrize("options", [{}, {"conversation_header": False}])
def test_conversation_header_is_off_unless_enabled(tmp_path, recorded_tool_stream, options) -> None:
    # Off by default: a Pi session sends no routing header and records none, as on main.
    recorder = _Recorder(stdout=recorded_tool_stream)
    outcome = PiSession(env={CONVERSATION_ID_ENV: "stale"}, runner=recorder, **options).run(
        _task(), workspace=tmp_path
    )
    assert CONVERSATION_ID_ENV not in recorder.kwargs["env"]
    assert "conversation_header" not in outcome.provider_metadata
    with pytest.raises(TypeError, match="conversation_header must be a bool"):
        PiSession(conversation_header="yes")


@pytest.mark.parametrize("enabled", [1, "true", None])
def test_public_lifecycle_opt_in_requires_boolean(enabled):
    with pytest.raises(TypeError, match="must be a bool"):
        PiSession(experimental_public_lifecycle_continuation=enabled)


def test_public_lifecycle_requires_environment_and_original_deadline(tmp_path):
    with pytest.raises(ValueError, match="Environment MCP bridge"):
        PiSession(experimental_public_lifecycle_continuation=True)
    session = PiSession(
        experimental_public_lifecycle_continuation=True,
        tool_mode="no_builtin",
        mcp_servers={"environment": {"command": "unused"}},
    )
    with pytest.raises(ValueError, match="prepared public Environment"):
        session.run(_task(), workspace=tmp_path)
    with pytest.raises(ValueError, match="wall time including model calls"):
        session.prepare_initial_observation(
            "receipt",
            prompt="",
            workspace=tmp_path,
            environment_metadata={"exclude_model_time": True, "deadline_monotonic": 1.0},
        )
    with pytest.raises(ValueError, match="original wall-time deadline"):
        session.prepare_initial_observation("receipt", prompt="", workspace=tmp_path)


def test_public_lifecycle_uses_public_receipt_and_preserves_original_deadline(
    tmp_path, monkeypatch
):
    runner = _Recorder()
    session = PiSession(
        experimental_public_lifecycle_continuation=True,
        tool_mode="no_builtin",
        mcp_servers={"environment": {"command": "unused"}},
        runner=runner,
    )
    receipt = {
        "environment_terminated": False,
        "next_action_required": True,
        "episode_steps_used": 820,
        "max_episode_steps": 1050,
        "remaining_steps": 230,
        "remaining_calls": 2,
    }
    monkeypatch.setattr(pi_module, "time", SimpleNamespace(time=lambda: 1000, monotonic=lambda: 25))
    deadline = 145
    prompt = _external_initial_prompt(
        session,
        "task\n\n" + json.dumps(receipt),
        prompt="task",
        workspace=tmp_path,
        memory_context="Previous episode: tried once.",
        environment_metadata={"deadline_monotonic": deadline, "public_lifecycle_receipt": receipt},
    )
    assert prompt.endswith("Previous episode: tried once.")
    session.run(_task(), workspace=tmp_path)
    effective = json.loads(runner.kwargs["env"]["ALPHAAPOLLO_PI_PUBLIC_LIFECYCLE"])
    assert effective["deadline_unix_s"] == 1120
    assert effective["receipt"] == receipt
    with pytest.raises(ValueError, match="prepared public Environment"):
        session.run(_task(), workspace=tmp_path)


def test_pi_plain_environment_prompt_is_unchanged(tmp_path):
    session = PiSession()
    assert (
        session.prepare_initial_observation(
            "task\n\nplain receipt", prompt="task", workspace=tmp_path
        )
        == "task\n\nplain receipt"
    )


def test_pi_sampling_accepts_skip_special_tokens() -> None:
    session = PiSession(sampling={"temperature": 0, "seed": 7, "skip_special_tokens": False})

    assert session._sampling == {"temperature": 0, "seed": 7, "skip_special_tokens": False}


def test_pi_reports_model_calls_only_while_a_budget_clock_is_active(tmp_path) -> None:
    from alphaapollo.reasoning.model_call_clock import ModelCallClock, activate_model_call_clock

    recorder = _Recorder()
    session = PiSession(env={MODEL_CALLS_ENV: "1"}, runner=recorder)
    session.run(_task(), workspace=tmp_path)
    assert MODEL_CALLS_ENV not in recorder.kwargs["env"]
    assert str(EXTENSION_PATH) not in recorder.argv
    with activate_model_call_clock(ModelCallClock()):
        session.run(_task(), workspace=tmp_path)
    # A plain session must load the reporting extension, not only set its switch.
    assert recorder.kwargs["env"][MODEL_CALLS_ENV] == "1"
    assert recorder.argv[-2:] == ["-e", str(EXTENSION_PATH)]
    assert "--no-extensions" not in recorder.argv
    session.run(_task(), workspace=tmp_path)
    assert MODEL_CALLS_ENV not in recorder.kwargs["env"]
    assert str(EXTENSION_PATH) not in recorder.argv


@pytest.mark.parametrize("marked", [True, False])
def test_idle_limit_abort_ends_the_run_like_a_final_reply(tmp_path, marked):
    identity = {"provider": "qwen", "model": "qwen3.8-27b"}
    stream = _stream(
        _assistant_message(
            [{"type": "toolCall", "id": "c1", "name": "inspect_image", "arguments": {}}],
            stopReason="toolUse",
            **identity,
        ),
        _tool_result_record("c1", "inspect_image", [{"type": "text", "text": "same view"}]),
        _assistant_message(
            [], stopReason="error", errorMessage="This operation was aborted", **identity
        ),
    )
    stderr = 'ALPHAAPOLLO_PI_IDLE_LIMIT:{"type": "alphaapollo_idle_limit"}\n' if marked else ""

    outcome = PiSession(runner=_Recorder(stream, stderr)).run(_task(), workspace=tmp_path)

    if marked:
        assert outcome.termination_reason == "final"
        assert outcome.provider_metadata["harness_stop"] == "idle_limit"
    else:
        # Without the harness marker an abort stays a provider error.
        assert outcome.termination_reason == "external_error"


def _pi_agent_dir(tmp_path: Path, settings: dict[str, Any] | None) -> dict[str, str]:
    agent_dir = tmp_path / "pi-agent"
    agent_dir.mkdir()
    if settings is not None:
        (agent_dir / "settings.json").write_text(json.dumps(settings))
    return {**os.environ, "PI_CODING_AGENT_DIR": str(agent_dir)}


def test_pi_records_its_effective_compaction_settings(tmp_path, recorded_empty_stream):
    from alphaapollo.reasoning.agents.external.agents.pi import PI_DEFAULT_COMPACTION

    env = _pi_agent_dir(tmp_path, {"compaction": {"keepRecentTokens": 30000}})
    session = PiSession(env=env, runner=_Recorder(stdout=recorded_empty_stream))
    outcome = session._run_once(_task(), workspace=tmp_path, cancel=None)
    assert outcome.provider_metadata["compaction_settings"] == {
        **PI_DEFAULT_COMPACTION,
        "keepRecentTokens": 30000,
    }


def test_pi_refuses_a_run_whose_compaction_differs_from_the_declared(tmp_path):
    from alphaapollo.reasoning.agents.external.agents.pi import PI_DEFAULT_COMPACTION

    recorder = _Recorder()
    env = _pi_agent_dir(tmp_path, {"compaction": {"enabled": False}})
    session = PiSession(env=env, compaction=PI_DEFAULT_COMPACTION, runner=recorder)
    with pytest.raises(RuntimeError, match="compaction settings"):
        session._run_once(_task(), workspace=tmp_path, cancel=None)
    assert recorder.argv == []
    with pytest.raises(ValueError, match="compaction"):
        PiSession(compaction={"enabled": True})


@pytest.mark.skipif(
    importlib.util.find_spec("alphaapollo.domains.robotics.tools.control_body") is None,
    reason="needs the full robotics tool catalog, which not every distribution ships",
)
def test_pi_extension_records_ungranted_and_truncated_tool_refusals(tmp_path):
    """Ungranted or truncated tool calls rejected before execute() still step the Environment."""

    if not _supports_transform_types():
        if os.environ.get("CI"):
            pytest.fail("CI must provide Node.js with TypeScript transform support")
        pytest.skip("a Node.js release with TypeScript transform support is required")

    import sys

    from alphaapollo.domains.robotics.tools import VLA_ACT_SPEC
    from alphaapollo.reasoning.agents.external.bridge.environment_socket import (
        ENVIRONMENT_SOCKET_NAME,
    )
    from alphaapollo.tool_execution.tools import ToolCatalog

    robot_env = pytest.importorskip("tests.unit.common.environment.test_robot_environment")
    external_runtime = pytest.importorskip(
        "tests.unit.reasoning.runtime.test_external_agent_runtime"
    )

    physical = robot_env.ScriptedBridge([robot_env._ok_result()])
    environment = robot_env._environment(tool_bridge=physical, catalog=ToolCatalog((VLA_ACT_SPEC,)))
    driver = tmp_path / "ungranted_refusal_driver.mjs"
    driver.write_text(
        """
import { pathToFileURL } from "node:url";
const [extensionPath] = process.argv.slice(2);
const { default: install } = await import(pathToFileURL(extensionPath).href);
const tools = new Map();
const hooks = new Map();
const context = { abort() { process.exitCode = 1; } };
await install({
  registerTool(tool) { tools.set(tool.name, tool); },
  on(name, callback) {
    const list = hooks.get(name) ?? [];
    list.push(callback);
    hooks.set(name, list);
  },
  setActiveTools() {},
});
const emit = async (event) => {
  for (const hook of hooks.get(event.type) ?? []) await hook(event, context);
  process.stdout.write(JSON.stringify(event) + "\\n");
};
const usage = {
  input: 1, output: 1, cacheRead: 0, cacheWrite: 0, totalTokens: 2,
  cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
};
try {
  await emit({ type: "session", id: "s1", version: 3 });
  // Turn 0: ungranted workspace tool ("ls") rejected before execute().
  const turn0 = {
    role: "assistant", api: "openai-completions", provider: "fixture", model: "fixture",
    stopReason: "toolUse", timestamp: Date.now(), usage,
    content: [{ type: "toolCall", id: "c_ls", name: "ls", arguments: { path: "/workspace" } }],
  };
  await emit({ type: "message_end", message: turn0 });
  await emit({
    type: "tool_execution_start", toolCallId: "c_ls", toolName: "ls", args: { path: "/workspace" },
  });
  await emit({
    type: "tool_execution_end", toolCallId: "c_ls", toolName: "ls", isError: true,
    result: { content: [{ type: "text", text: "Tool ls not found" }] },
  });
  await emit({
    type: "message_end",
    message: {
      role: "toolResult", toolCallId: "c_ls", toolName: "ls", isError: true,
      content: [{ type: "text", text: "Tool ls not found" }], timestamp: Date.now(),
    },
  });
  // Turn 1: length-truncated tool call with blank name and non-object salvaged arguments.
  const turn1 = {
    role: "assistant", api: "openai-completions", provider: "fixture", model: "fixture",
    stopReason: "length", timestamp: Date.now(), usage,
    content: [{ type: "toolCall", id: "c_trunc", name: "  ", arguments: "incomplete" }],
  };
  await emit({ type: "message_end", message: turn1 });
  await emit({
    type: "tool_execution_start", toolCallId: "c_trunc", toolName: "  ", args: "incomplete",
  });
  await emit({
    type: "tool_execution_end", toolCallId: "c_trunc", toolName: "  ", isError: true,
    result: { content: [{ type: "text", text: "Tool call was truncated" }] },
  });
  await emit({
    type: "message_end",
    message: {
      role: "toolResult", toolCallId: "c_trunc", toolName: "  ", isError: true,
      content: [{ type: "text", text: "Tool call was truncated" }], timestamp: Date.now(),
    },
  });
  // Turn 2: valid granted tool call executes normally.
  const args = { instruction: "pick the red cube" };
  const turn2 = {
    role: "assistant", api: "openai-completions", provider: "fixture", model: "fixture",
    stopReason: "toolUse", timestamp: Date.now(), usage,
    content: [{ type: "toolCall", id: "c_ok", name: "vla_act", arguments: args }],
  };
  await emit({ type: "message_end", message: turn2 });
  await emit({ type: "tool_execution_start", toolCallId: "c_ok", toolName: "vla_act", args });
  const executed = await tools.get("vla_act").execute("c_ok", args);
  await emit({
    type: "tool_execution_end", toolCallId: "c_ok", toolName: "vla_act", isError: false,
    result: executed,
  });
  await emit({
    type: "message_end",
    message: {
      role: "toolResult", toolCallId: "c_ok", toolName: "vla_act", isError: false,
      content: executed.content, timestamp: Date.now(),
    },
  });
  // Turn 3: final assistant text.
  await emit({
    type: "message_end",
    message: {
      role: "assistant", api: "openai-completions", provider: "fixture", model: "fixture",
      stopReason: "stop", timestamp: Date.now(), usage,
      content: [{ type: "text", text: "Finished." }],
    },
  });
  await emit({ type: "agent_settled" });
} finally {
  for (const hook of hooks.get("session_shutdown") ?? []) await hook({}, context);
}
""",
        encoding="utf-8",
    )

    class Session:
        def run(self, _task, *, workspace):
            child_env = os.environ.copy()
            child_env["ALPHAAPOLLO_MCP_SERVERS"] = json.dumps(
                {
                    "robot": {
                        "command": sys.executable,
                        "args": [
                            "-m",
                            "alphaapollo.reasoning.agents.external.bridge.mcp_server",
                            "--environment-socket",
                            str(workspace / ENVIRONMENT_SOCKET_NAME),
                            "--tools",
                            "vla_act",
                        ],
                    }
                }
            )
            repo_root = str(Path(__file__).resolve().parents[4])
            child_env["PYTHONPATH"] = repo_root + os.pathsep + child_env.get("PYTHONPATH", "")
            completed = subprocess.run(
                [_NODE, "--experimental-transform-types", str(driver), str(EXTENSION_PATH)],
                cwd=workspace,
                env=child_env,
                text=True,
                capture_output=True,
                timeout=30,
                check=False,
            )
            assert completed.returncode == 0, completed.stderr
            return parse_mode_json(completed.stdout)

        def close(self):
            pass

    runtime = external_runtime._runtime(
        Session, environment_factory=lambda _task: environment, workspace_root=tmp_path / "ws"
    )
    result = runtime.run(
        AgentTask(task_id="t1", system="Use tools.", prompt="pick the red cube", tools=("vla_act",))
    )
    assert result.final_text == "Finished."
    assert len(physical.dispatched) == 1
    turns = environment.execution_evidence["turns"]
    assert [turn["disposition"] for turn in turns[:3]] == [
        "rejected",
        "rejected",
        "dispatch_returned",
    ]
    assert turns[0]["external_rejection"] is True
    assert turns[0]["request"]["tool_id"] == "ls"
    assert turns[1]["external_rejection"] is True
    assert turns[1]["request"]["tool_id"] == "tool"
