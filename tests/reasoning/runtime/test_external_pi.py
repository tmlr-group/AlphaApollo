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

import json
import os
import shutil
import subprocess
import threading
from pathlib import Path
from typing import Any

import pytest

from alphaapollo.common.generation.base import SamplingOptions
from alphaapollo.reasoning.runtime.agent_runtime import AgentTask
from alphaapollo.reasoning.runtime.external.agents import pi as pi_module
from alphaapollo.reasoning.runtime.external.agents.pi import (
    EXTENSION_PATH,
    IMAGE_HISTORY_ENV,
    INITIAL_CONTENT_ENV,
    SERVERS_ENV,
    CodexViaPiSession,
    PiConfiguredDefaultIdentity,
    PiSession,
    parse_mode_json,
    probe_pi_cli_version,
    probe_pi_configured_default,
)
from alphaapollo.reasoning.runtime.external.cli import CliRun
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
        assert recorder.kwargs["prompt"] == "compute 9/3*60 + 24"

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
            "KEEP_ME": "yes",
        }
        plain_recorder = _Recorder()
        PiSession(env=stale, runner=plain_recorder).run(_task(), workspace=tmp_path)

        assert plain_recorder.kwargs["env"] == {"KEEP_ME": "yes"}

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

    def test_image_history_limit_is_private_extension_configuration(self, tmp_path: Path) -> None:
        recorder = _Recorder()
        PiSession(
            image_history_messages=2,
            isolate_discovery=True,
            runner=recorder,
        ).run(_task(), workspace=tmp_path)

        assert recorder.kwargs["env"][IMAGE_HISTORY_ENV] == "2"
        assert "2" not in recorder.argv
        assert recorder.argv[recorder.argv.index("-e") + 1].endswith("pi_extension.ts")

    def test_explicit_bridge_disables_auto_discovered_extensions(self) -> None:
        argv = PiSession(
            mcp_servers={"current": {"command": "python"}},
            tool_mode="no_builtin",
        ).argv(_task())

        assert "--no-extensions" in argv
        assert argv[argv.index("-e") + 1].endswith("pi_extension.ts")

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

    def test_codex_via_pi_rejects_a_different_provider(self) -> None:
        with pytest.raises(ValueError, match="fixed to 'openai-codex'"):
            CodexViaPiSession(provider="openai")

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"tool_mode": "everything"}, "tool_mode must be one of"),
            ({"tool_mode": "allowlist"}, "requires at least one tool name"),
            ({"timeout_s": 0}, "timeout_s must be"),
            ({"provider": ""}, "provider must be"),
            ({"isolate_discovery": "yes"}, "isolate_discovery"),
            ({"configured_default": "yes"}, "configured_default"),
            ({"image_history_messages": 0}, "image_history_messages"),
            (
                {"configured_default": True, "provider": "anthropic"},
                "configured_default cannot be combined",
            ),
            (
                {"configured_default": True, "model": "claude-sonnet-5"},
                "configured_default cannot be combined",
            ),
            (
                {"configured_default": True, "thinking": "high"},
                "configured_default cannot be combined",
            ),
        ],
    )
    def test_rejects_invalid_settings(self, kwargs: dict[str, Any], match: str) -> None:
        with pytest.raises((ValueError, TypeError), match=match):
            PiSession(**kwargs)


class TestCliVersion:
    def test_probe_records_exact_stdout(self, monkeypatch: pytest.MonkeyPatch) -> None:
        observed: dict[str, Any] = {}

        def run(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
            observed.update(argv=argv, **kwargs)
            return subprocess.CompletedProcess(argv, 0, "pi 0.80.10\n", "")

        monkeypatch.setattr(pi_module.subprocess, "run", run)

        assert probe_pi_cli_version() == "pi 0.80.10"
        assert observed["argv"] == ["pi", "--version"]
        assert observed["timeout"] == 10.0


class TestConfiguredDefaultProbe:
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

        class ConsumingRecorder(_Recorder):
            def __init__(self) -> None:
                super().__init__()
                self.path: Path | None = None

            def __call__(self, argv: list[str], **kwargs: Any) -> CliRun:
                self.path = Path(kwargs["env"][INITIAL_CONTENT_ENV])
                self.path.unlink()
                return super().__call__(argv, **kwargs)

        recorder = ConsumingRecorder()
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

        class ConsumingRecorder(_Recorder):
            def __init__(self) -> None:
                super().__init__()
                self.document: dict[str, Any] | None = None

            def __call__(self, argv: list[str], **kwargs: Any) -> CliRun:
                path = Path(kwargs["env"][INITIAL_CONTENT_ENV])
                self.document = json.loads(path.read_text(encoding="utf-8"))
                path.unlink()
                return super().__call__(argv, **kwargs)

        recorder = ConsumingRecorder()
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

    def test_text_only_observation_does_not_claim_images_are_available(
        self, tmp_path: Path
    ) -> None:
        session = PiSession(runner=_Recorder())
        prompt = session.prepare_initial_observation(
            [{"type": "text", "text": "no camera observation"}],
            prompt="fallback",
            workspace=tmp_path,
        )

        assert prompt == "no camera observation"
        assert not list(tmp_path.iterdir())

    def test_standalone_pi_image_input_keeps_its_prompt(self, tmp_path: Path) -> None:
        session = PiSession(runner=_Recorder())
        try:
            prompt = session.prepare_initial_observation(
                [
                    {"type": "text", "text": "inspect this local image"},
                    {"type": "image", "data": "iVBORw0KGgo=", "mimeType": "image/png"},
                ],
                prompt="fallback",
                workspace=tmp_path,
            )
            assert prompt == "inspect this local image"
        finally:
            session.close()

    def test_unconsumed_sidecar_fails_instead_of_running_text_only(self, tmp_path: Path) -> None:
        session = PiSession(runner=_Recorder())
        prompt = session.prepare_initial_observation(
            [
                {"type": "text", "text": "inspect"},
                {
                    "type": "image_url",
                    "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="},
                },
            ],
            prompt="fallback",
            workspace=tmp_path,
        )

        with pytest.raises(RuntimeError, match="did not consume"):
            session.run(AgentTask(task_id="rich", system="", prompt=prompt), workspace=tmp_path)

        assert not list(tmp_path.glob(".alphaapollo-initial-content-*.json"))

    def test_process_failure_before_sidecar_consumption_preserves_stderr(
        self, tmp_path: Path
    ) -> None:
        recorder = _Recorder(
            stderr="ModuleNotFoundError: No module named 'mcp'",
            returncode=1,
        )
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
            workspace=tmp_path,
        )

        with pytest.raises(RuntimeError, match="pi process exited with code 1") as exc_info:
            session.run(AgentTask(task_id="rich", system="", prompt=prompt), workspace=tmp_path)

        assert "No module named 'mcp'" in str(exc_info.value)
        assert "did not consume" not in str(exc_info.value)
        assert not list(tmp_path.glob(".alphaapollo-initial-content-*.json"))

    def test_extension_error_after_consumption_still_fails_loudly(self, tmp_path: Path) -> None:
        stream = "\n".join(
            [
                json.dumps(
                    {
                        "type": "extension_error",
                        "extensionPath": str(EXTENSION_PATH),
                        "event": "before_agent_start",
                        "message": "attachment failed",
                    }
                ),
                json.dumps(
                    {
                        "type": "message_end",
                        "message": {
                            "role": "assistant",
                            "content": [{"type": "text", "text": "blind answer"}],
                        },
                    }
                ),
                '{"type":"agent_settled"}',
            ]
        )

        class FailingExtensionRecorder(_Recorder):
            def __call__(self, argv: list[str], **kwargs: Any) -> CliRun:
                Path(kwargs["env"][INITIAL_CONTENT_ENV]).unlink()
                return super().__call__(argv, **kwargs)

        recorder = FailingExtensionRecorder(stdout=stream)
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
            workspace=tmp_path,
        )

        with pytest.raises(RuntimeError, match="failed while attaching"):
            session.run(AgentTask(task_id="rich", system="", prompt=prompt), workspace=tmp_path)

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
        prompt = session.prepare_initial_observation(
            [
                {"type": "text", "text": "inspect"},
                {
                    "type": "image_url",
                    "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="},
                },
            ],
            prompt="fallback",
            workspace=tmp_path,
        )

        with pytest.raises(RuntimeError, match="did not consume"):
            session.run(AgentTask(task_id="rich", system="", prompt=prompt), workspace=tmp_path)

        assert recorder.path is not None
        assert not os.path.lexists(recorder.path)

    def test_unrelated_extension_error_does_not_masquerade_as_attachment_failure(
        self, tmp_path: Path
    ) -> None:
        stream = "\n".join(
            [
                json.dumps(
                    {
                        "type": "extension_error",
                        "extensionPath": str(tmp_path / "unrelated.ts"),
                        "event": "before_agent_start",
                        "message": "unrelated failure",
                    }
                ),
                json.dumps(
                    {
                        "type": "message_end",
                        "message": {
                            "role": "assistant",
                            "content": [{"type": "text", "text": "saw the image"}],
                        },
                    }
                ),
                '{"type":"agent_settled"}',
            ]
        )

        class ConsumingRecorder(_Recorder):
            def __call__(self, argv: list[str], **kwargs: Any) -> CliRun:
                Path(kwargs["env"][INITIAL_CONTENT_ENV]).unlink()
                return super().__call__(argv, **kwargs)

        recorder = ConsumingRecorder(stdout=stream)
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
            workspace=tmp_path,
        )

        outcome = session.run(
            AgentTask(task_id="rich", system="", prompt=prompt), workspace=tmp_path
        )

        assert outcome.final_text == "saw the image"
        assert outcome.provider_metadata["extension_error"] == "unrelated failure"

    def test_runner_failure_removes_the_sidecar(self, tmp_path: Path) -> None:
        def fail(_argv: list[str], **_kwargs: Any) -> CliRun:
            raise RuntimeError("spawn failed")

        session = PiSession(runner=fail)
        prompt = session.prepare_initial_observation(
            [
                {"type": "text", "text": "inspect"},
                {
                    "type": "image_url",
                    "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="},
                },
            ],
            prompt="fallback",
            workspace=tmp_path,
        )

        with pytest.raises(RuntimeError, match="spawn failed"):
            session.run(AgentTask(task_id="rich", system="", prompt=prompt), workspace=tmp_path)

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
        session.prepare_initial_observation(
            [
                {"type": "text", "text": "inspect"},
                {
                    "type": "image_url",
                    "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="},
                },
            ],
            prompt="fallback",
            workspace=tmp_path,
        )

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
                                    "id": "call-0",
                                    "name": "vla_act",
                                    "arguments": {"instruction": "grasp"},
                                }
                            ],
                            "stopReason": "toolUse",
                            **identity,
                        },
                    }
                ),
                json.dumps(
                    {
                        "type": "tool_execution_end",
                        "toolCallId": "call-0",
                        "toolName": "vla_act",
                        "result": {"content": [{"type": "text", "text": "observed-1"}]},
                        "isError": False,
                    }
                ),
                json.dumps(
                    {
                        "type": "message_end",
                        "message": {
                            "role": "assistant",
                            "content": [
                                {"type": "text", "text": "stale pre-tool text"},
                                {
                                    "type": "toolCall",
                                    "id": "call-1",
                                    "name": "vla_act",
                                    "arguments": {"instruction": "lift"},
                                },
                            ],
                            "stopReason": "toolUse",
                            **identity,
                        },
                    }
                ),
                json.dumps(
                    {
                        "type": "tool_execution_end",
                        "toolCallId": "call-1",
                        "toolName": "vla_act",
                        "result": {"content": [{"type": "text", "text": "observed-2"}]},
                        "isError": False,
                    }
                ),
                json.dumps(
                    {
                        "type": "message_end",
                        "message": {
                            "role": "assistant",
                            "content": [],
                            "stopReason": "error",
                            "errorMessage": "400: At most 4 image(s) may be provided",
                            **identity,
                        },
                    }
                ),
                '{"type":"agent_settled"}',
            ]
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

    def test_accepts_one_consistent_non_codex_identity(self, tmp_path: Path) -> None:
        outcome = PiSession(
            configured_default=True,
            runner=_Recorder(
                stdout=self._stream(
                    ("deepseek", "deepseek-v4-flash-vision-exp"),
                    ("deepseek", "deepseek-v4-flash-vision-exp"),
                )
            ),
        ).run(_task(), workspace=tmp_path)

        assert outcome.termination_reason == "final"
        assert outcome.provider_metadata["provider"] == "deepseek"
        assert outcome.provider_metadata["model"] == "deepseek-v4-flash-vision-exp"
        assert outcome.provider_metadata["assistant_message_end_count"] == 2
        assert outcome.provider_metadata["identity_consistent"] is True
        assert outcome.provider_metadata["identity_verified"] is False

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
        assert outcome.provider_metadata["provider"] == "openai-codex"
        assert outcome.provider_metadata["model"] == "gpt-5.4-mini"

    @pytest.mark.parametrize("usage", [None, {}, {"totalTokens": 0, "cost": {"total": 0}}])
    def test_later_response_without_usage_preserves_consumed_tokens(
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
        assert outcome.usage["totalTokens"] == 1628
        assert outcome.usage["cost"]["total"] == pytest.approx(0.001701)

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
        stream = "\n".join(
            [
                json.dumps(
                    {
                        "type": "tool_execution_end",
                        "toolCallId": "call_image",
                        "toolName": "vla_act",
                        "result": {
                            "content": [
                                {"type": "text", "text": "[earlier image content omitted]"}
                            ],
                            "details": {"alphaapolloImageIsolationError": "duplicate_tool_call_id"},
                        },
                        "isError": True,
                    }
                ),
                json.dumps(
                    {
                        "type": "message_end",
                        "message": {
                            "role": "assistant",
                            "content": [{"type": "text", "text": "must not pass"}],
                        },
                    }
                ),
                '{"type":"agent_settled"}',
            ]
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

    def test_tool_result_images_are_omitted_from_recorded_events(self) -> None:
        image_data = "aW1hZ2UtcGl4ZWxz"
        stream = "\n".join(
            [
                json.dumps(
                    {
                        "type": "tool_execution_end",
                        "toolCallId": "call_image",
                        "toolName": "observe",
                        "result": {
                            "content": [
                                {"type": "text", "text": "before"},
                                {
                                    "type": "image",
                                    "data": image_data,
                                    "mimeType": "image/png",
                                },
                                {"type": "text", "text": "after"},
                            ]
                        },
                        "isError": False,
                    }
                ),
                json.dumps(
                    {
                        "type": "message_end",
                        "message": {
                            "role": "assistant",
                            "content": [{"type": "text", "text": "done"}],
                        },
                    }
                ),
                '{"type":"agent_settled"}',
            ]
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
        stream = "\n".join(
            [
                json.dumps(
                    {
                        "type": "message_end",
                        "message": {
                            "role": "assistant",
                            "content": [
                                {"type": "text", "text": "The bowl is on the plate."},
                                {
                                    "type": "toolCall",
                                    "id": "call-0",
                                    "name": "view_env_state",
                                    "arguments": {},
                                },
                            ],
                            "stopReason": "toolUse",
                            **identity,
                        },
                    }
                ),
                json.dumps(
                    {
                        "type": "tool_execution_end",
                        "toolCallId": "call-0",
                        "toolName": "view_env_state",
                        "result": {"content": [{"type": "text", "text": "settled"}]},
                        "isError": False,
                    }
                ),
                json.dumps(
                    {
                        "type": "message_end",
                        "message": {
                            "role": "assistant",
                            "content": [
                                {
                                    "type": "toolCall",
                                    "id": "call-1",
                                    "name": "finish",
                                    "arguments": {"status": "success"},
                                }
                            ],
                            "stopReason": "toolUse",
                            **identity,
                        },
                    }
                ),
                json.dumps(
                    {
                        "type": "tool_execution_end",
                        "toolCallId": "call-1",
                        "toolName": "finish",
                        "result": {"content": [{"type": "text", "text": "done"}]},
                        "isError": False,
                    }
                ),
                '{"type":"agent_settled"}',
            ]
        )

        outcome = parse_mode_json(stream)

        assert outcome.termination_reason == "final"
        assert outcome.final_text == "The bowl is on the plate."


class TestProcessFailures:
    def test_image_isolation_failure_is_raised_with_the_bounded_reason(self) -> None:
        stream = "\n".join(
            [
                json.dumps(
                    {
                        "type": "tool_execution_end",
                        "toolCallId": "call_image",
                        "toolName": "vla_act",
                        "result": {
                            "content": [{"type": "text", "text": "omitted"}],
                            "details": {"alphaapolloImageIsolationError": "duplicate_tool_call_id"},
                        },
                        "isError": True,
                    }
                ),
                '{"type":"agent_settled"}',
            ]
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


def test_pi_extension_preserves_mcp_image_content() -> None:
    if not _supports_transform_types():
        if os.environ.get("CI"):
            pytest.fail("CI must provide Node.js with TypeScript transform support")
        pytest.skip("a Node.js release with TypeScript transform support is required")

    completed = subprocess.run(
        [_NODE, "--experimental-transform-types", str(_CONTRACT)],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert completed.returncode == 0, completed.stderr
