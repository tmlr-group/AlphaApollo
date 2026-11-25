"""agy (Antigravity CLI) session coverage, driven by a recorded real event stream.

``fixtures/agy_mcp_stream.jsonl`` was captured on 2026-11-23 from agy 1.5.14
running ``--output-format stream-json`` with a custom agent that had
``tools: []`` and one stdio MCP server (``probe``). The model called
``mcp_probe_echo`` and reported that file, shell, web and subagent tools were
unavailable. Home and data paths were replaced with ``/home/user`` and
``/data/user``. No test here starts the real CLI.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from alphaapollo.reasoning.agents.agent_runtime import AgentTask
from alphaapollo.reasoning.agents.external import available_agents, session_factory
from alphaapollo.reasoning.agents.external.agents import agy_hook
from alphaapollo.reasoning.agents.external.agents.agy import AgySession, parse_stream_json
from alphaapollo.reasoning.agents.external.bridge.mcp_config import alphaapollo_bridge
from alphaapollo.reasoning.agents.external.cli import CliRun

FIXTURE = Path(__file__).parent / "fixtures" / "agy_mcp_stream.jsonl"


def _task() -> AgentTask:
    return AgentTask(task_id="task-1", system="Robot system prompt.", prompt="cover the blocks")


def _bridge() -> dict[str, Any]:
    return {"alphaapollo": alphaapollo_bridge(tool_ids=("observe", "move"), environment_socket="s")}


def _session(tmp_path: Path, **options: Any) -> AgySession:
    cli = tmp_path / "bin" / "agy"
    cli.parent.mkdir(exist_ok=True)
    cli.write_text("#!/bin/sh\n")
    cli.chmod(0o755)
    return AgySession(
        cli=str(cli), mcp_servers=_bridge(), state_dir=str(tmp_path / "gemini"), **options
    )


class _Recorder:
    def __init__(self, stdout: str = "", returncode: int = 0) -> None:
        self.stdout = stdout
        self.returncode = returncode
        self.argv: list[str] = []
        self.kwargs: dict[str, Any] = {}

    def __call__(self, argv: list[str], **kwargs: Any) -> CliRun:
        self.argv = list(argv)
        self.kwargs = dict(kwargs)
        return CliRun(self.stdout, "", self.returncode, timed_out=False)


def test_agy_is_registered() -> None:
    assert "agy" in available_agents()
    with pytest.raises(ValueError, match="at least one MCP server"):
        session_factory("agy", {})()


class TestRecordedStream:
    def test_projects_mcp_call_result_and_final_answer(self) -> None:
        outcome = parse_stream_json(
            FIXTURE.read_text(), tool_names={"mcp_probe_echo": "mcp__probe__echo"}
        )
        kinds = [event.kind for event in outcome.events]
        assert kinds.count("tool_call") == 1 and kinds.count("tool_result") == 1
        call = next(event for event in outcome.events if event.kind == "tool_call")
        assert call.tool_call is not None and call.tool_call.name == "mcp__probe__echo"
        assert json.loads(call.tool_call.arguments) == {"text": "probe-ok"}
        result = next(event for event in outcome.events if event.kind == "tool_result")
        assert result.call_id == call.tool_call.id and "probe-ok" in result.content
        assert outcome.termination_reason == "final"
        assert "probe-ok" in outcome.final_text
        assert outcome.usage["total_tokens"] > 0
        assert outcome.provider_metadata["non_mcp_tool_steps"] == []
        assert outcome.provider_metadata["status"] == "SUCCESS"
        assert outcome.provider_metadata["conversation_id"]

    def test_streamed_text_deltas_join_into_one_message(self) -> None:
        outcome = parse_stream_json(
            FIXTURE.read_text(), tool_names={"mcp_probe_echo": "mcp__probe__echo"}
        )
        messages = [event.content for event in outcome.events if event.kind == "message"]
        assert any("Succeeded" in message and "Failed" in message for message in messages)

    def test_unallowed_tool_step_is_flagged(self) -> None:
        outcome = parse_stream_json(FIXTURE.read_text(), tool_names={})
        assert outcome.provider_metadata["non_mcp_tool_steps"] == ["mcp_probe_echo"]

    def test_media_reads_are_counted_not_reported_as_steps(self) -> None:
        step = {
            "event": "step_update",
            "step_update": {
                "step_index": 4,
                "state": "DONE",
                "step_type": "tool",
                "tool_name": "read_file",
                "tool_info": {"name": "read_file", "parameters": {"Path": "/x/media_0.png"}},
            },
        }
        outcome = parse_stream_json(json.dumps(step))
        assert [event.kind for event in outcome.events] == []
        assert outcome.provider_metadata["media_reads"] == 1
        assert outcome.provider_metadata["media_read_failures"] == 0
        assert outcome.provider_metadata["non_mcp_tool_steps"] == []

    def test_error_result_is_external_error(self) -> None:
        stream = json.dumps(
            {"event": "result", "result": {"status": "ERROR", "response": "", "error": "boom"}}
        )
        outcome = parse_stream_json(stream)
        assert outcome.termination_reason == "external_error"
        assert outcome.provider_metadata["error"] == "boom"

    def test_missing_result_is_recorded(self) -> None:
        outcome = parse_stream_json("")
        assert outcome.termination_reason == "external_error"
        assert outcome.provider_metadata["missing_result_event"] is True


class TestRunFilesAndArgv:
    def test_agent_has_only_media_read_and_eager_bridge_tools(self, tmp_path: Path) -> None:
        recorder = _Recorder(FIXTURE.read_text())
        session = _session(tmp_path, runner=recorder, model="gemini-4-neon", effort="low")
        workspace = tmp_path / "ws"
        workspace.mkdir()
        session.run(_task(), workspace=workspace)

        agent = (workspace / ".agents" / "agents" / "alphaapollo.md").read_text()
        front = dict(line.split(": ", 1) for line in agent.split("---")[1].strip().splitlines())
        assert json.loads(front["tools"]) == ["view_file"]
        assert json.loads(front["subagent"]) is False
        assert json.loads(front["commandExecutionPolicy"]) == "off"
        (server,) = json.loads(front["mcpServers"])
        assert server["name"] == "alphaapollo"
        assert server["cwd"] == str(workspace)
        assert server["enabledTools"] == ["observe", "move"]
        assert server["tools"] == {"observe": {"eager": True}, "move": {"eager": True}}
        assert "Robot system prompt." in agent and "open it with view_file" in agent

        private = workspace / ".alphaapollo-agy"
        settings = json.loads((private / "settings.json").read_text())
        media = tmp_path / "gemini" / "antigravity-cli" / "brain"
        assert settings["permissions"]["allow"] == ["mcp(alphaapollo/*)", f"read_file({media})"]
        assert "command(*)" in settings["permissions"]["deny"]
        assert "write_file(*)" in settings["permissions"]["deny"]
        assert settings["useG1Credits"] is False
        assert settings["trustedWorkspaces"] == [str(workspace)]
        policy = json.loads((private / "policy.json").read_text())
        assert policy["allowed"] == ["mcp_alphaapollo_observe", "mcp_alphaapollo_move"]
        assert policy["media_root"] == str(media)
        hooks = json.loads((workspace / ".agents" / "hooks.json").read_text())
        assert hooks["alphaapollo-tools-only"]["PreToolUse"][0]["matcher"] == "*"

        assert json.loads(recorder.kwargs["prompt"]) == {
            "event": "user",
            "message": {"content": "cover the blocks"},
        }

    def test_argv_sandboxes_agy_and_mounts_the_run_mcp_config(self, tmp_path: Path) -> None:
        session = _session(tmp_path, proxy="http://127.0.0.1:17911", memory_max="3G", effort="low")
        workspace = tmp_path / "ws"
        workspace.mkdir()
        argv = session.argv(_task(), workspace)
        assert argv[:3] == ["systemd-run", "--user", "--scope"]
        assert "MemoryMax=3G" in argv
        bwrap = argv.index("bwrap")
        assert "--clearenv" in argv and "--die-with-parent" in argv
        state = str(tmp_path / "gemini")
        mount = argv.index(str(Path(state) / "config" / "mcp_config.json"))
        assert argv[mount - 2] == "--ro-bind"
        assert argv[mount - 1] == str(workspace / ".alphaapollo-agy" / "mcp_config.json")
        proxy = [
            argv[i + 2]
            for i, arg in enumerate(argv)
            if arg == "--setenv" and argv[i + 1] == "HTTPS_PROXY"
        ]
        assert proxy == ["http://127.0.0.1:17911"]
        agy = argv.index(str((tmp_path / "bin" / "agy").resolve()), bwrap + 1)
        # The binary is mounted read-only and then run with the stream flags.
        tail = argv[argv.index("--chdir") + 2 :]
        assert tail[0] == argv[agy]
        assert tail[1:5] == ["--input-format", "stream-json", "--output-format", "stream-json"]
        assert tail[tail.index("--agent") + 1] == "alphaapollo"
        assert tail[tail.index("--effort") + 1] == "low"
        assert "-p" not in tail

    def test_symlinked_import_targets_are_mounted(self, tmp_path: Path) -> None:
        target = tmp_path / "checkout" / "pkg"
        target.mkdir(parents=True)
        site = tmp_path / "site"
        site.mkdir()
        (site / "pkg").symlink_to(target)
        argv = _session(tmp_path, sandbox_read_only=[str(site)]).argv(_task(), tmp_path / "ws")
        mounts = {argv[i + 1] for i, arg in enumerate(argv) if arg == "--ro-bind"}
        assert str(site) in mounts and str(target) in mounts

    def test_home_is_hidden_except_mounted_paths(self, tmp_path: Path) -> None:
        argv = _session(tmp_path).argv(_task(), tmp_path)
        assert argv[argv.index("--tmpfs", argv.index("/tmp")) + 1] == str(Path.home())

    def test_home_tmp_and_state_ancestors_in_sys_path_are_not_mounted(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        import sys

        home = Path.home()
        state = tmp_path / "gemini"
        workspace = tmp_path / "ws"
        workspace.mkdir()
        monkeypatch.setattr(
            sys, "path", [str(home), str(home.parent), "/tmp", str(tmp_path), *sys.path]
        )
        argv = _session(tmp_path).argv(_task(), workspace)
        ro_mounts = {argv[i + 1] for i, arg in enumerate(argv) if arg == "--ro-bind"}
        assert str(home) not in ro_mounts
        assert str(home.parent) not in ro_mounts
        assert "/tmp" not in ro_mounts
        assert str(tmp_path) not in ro_mounts
        # State and per-run mcp_config.json are mounted after all import ro-binds.
        mcp_target = str(state / "config" / "mcp_config.json")
        state_idx = argv.index(str(state))
        mcp_idx = argv.index(mcp_target)
        assert state_idx < mcp_idx
        for i, arg in enumerate(argv):
            if (
                arg == "--ro-bind"
                and argv[i + 2] != mcp_target
                and argv[i + 1] != str((tmp_path / "bin" / "agy").resolve())
            ):
                assert i < state_idx

    def test_initial_images_are_replaced_by_a_note(self, tmp_path: Path) -> None:
        recorder = _Recorder(FIXTURE.read_text())
        session = _session(tmp_path, runner=recorder)
        observation = [
            {"type": "text", "text": "Task: cover the blocks."},
            {"type": "image", "data": "aGk=", "mimeType": "image/png"},
        ]
        text = session.prepare_initial_observation(observation, prompt="p", workspace=tmp_path)
        assert text.startswith("Task: cover the blocks.")
        assert "1 image(s)" in text and "observation tool" in text
        outcome = session.run(_task(), workspace=tmp_path)
        assert outcome.provider_metadata["initial_images_omitted"] == 1


class TestValidation:
    def test_rejects_http_servers(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="stdio"):
            AgySession(mcp_servers={"web": {"url": "http://x"}}, mcp_tools={"web": ["a"]})

    def test_needs_tool_names_for_foreign_servers(self) -> None:
        with pytest.raises(ValueError, match="mcp_tools"):
            AgySession(mcp_servers={"x": {"command": "x"}})

    @pytest.mark.parametrize(
        "options",
        [
            {"effort": "huge"},
            {"memory_max": "lots"},
            {"proxy": "127.0.0.1:1"},
            {"agent_name": "a b"},
        ],
    )
    def test_rejects_bad_options(self, options: dict[str, Any]) -> None:
        with pytest.raises(ValueError):
            AgySession(mcp_servers=_bridge(), **options)


class TestHook:
    POLICY = {
        "allowed": ["mcp_alphaapollo_move"],
        "servers": ["alphaapollo"],
        "media_root": "/home/u/.gemini/antigravity-cli/brain",
    }
    MEDIA = "/home/u/.gemini/antigravity-cli/brain/conv-1/.system_generated/steps/3/media_0.png"

    @pytest.mark.parametrize(
        ("name", "path", "conversation", "decision"),
        [
            ("read_file", MEDIA, "conv-1", "allow"),
            ("view_file", MEDIA, "conv-1", "allow"),
            ("read_file", MEDIA, "conv-2", "deny"),
            ("read_file", MEDIA.replace("media_0", "transcript"), "conv-1", "deny"),
            ("read_file", MEDIA + "/../../../../../../../../etc/passwd", "conv-1", "deny"),
            ("read_file", "/etc/hostname", "conv-1", "deny"),
            ("write_to_file", MEDIA, "conv-1", "deny"),
            ("read_file", MEDIA, None, "deny"),
        ],
    )
    def test_only_this_conversations_saved_images_can_be_read(
        self, name: str, path: str, conversation: str | None, decision: str
    ) -> None:
        event = {"toolCall": {"name": name, "args": {"Path": path}}}
        if conversation is not None:
            event["conversationId"] = conversation
        assert agy_hook.decide(event, self.POLICY)["decision"] == decision

    @pytest.mark.parametrize(
        ("call", "decision"),
        [
            ({"name": "mcp_alphaapollo_move", "args": {}}, "allow"),
            ({"name": "call_mcp_tool", "args": {"ServerName": "alphaapollo"}}, "allow"),
            (
                {
                    "name": "call_mcp_tool",
                    "args": {"ServerName": "alphaapollo", "ToolName": "move"},
                },
                "allow",
            ),
            (
                {
                    "name": "call_mcp_tool",
                    "args": {"ServerName": "alphaapollo", "ToolName": "other"},
                },
                "deny",
            ),
            ({"name": "call_mcp_tool", "args": {"ServerName": "other"}}, "deny"),
            ({"name": "run_command", "args": {"CommandLine": "ls"}}, "deny"),
            ({"name": "view_file", "args": {}}, "deny"),
            ({"name": "invoke_subagent", "args": {}}, "deny"),
            ({}, "deny"),
        ],
    )
    def test_only_granted_mcp_tools_pass(self, call: dict, decision: str) -> None:
        assert agy_hook.decide({"toolCall": call}, self.POLICY)["decision"] == decision

    @pytest.mark.parametrize(
        ("args", "conversation"),
        [
            ({"AbsolutePath": MEDIA, "Path": "/etc/hostname"}, "conv-1"),
            ({"AbsolutePath": "/etc/hostname", "Path": MEDIA}, "conv-1"),
            ({"Path": MEDIA + "\x00.png"}, "conv-1"),
            ({"Path": MEDIA}, "conv-1\x00"),
        ],
    )
    def test_hook_rejects_dual_key_smuggling_and_null_bytes(
        self, args: dict[str, str], conversation: str
    ) -> None:
        event = {"toolCall": {"name": "read_file", "args": args}, "conversationId": conversation}
        assert agy_hook.decide(event, self.POLICY)["decision"] == "deny"

    def test_main_logs_each_decision(self, tmp_path: Path, monkeypatch, capsys) -> None:
        import io

        policy = tmp_path / "policy.json"
        policy.write_text(json.dumps(self.POLICY))
        log = tmp_path / "log.jsonl"
        payload = {"toolCall": {"name": "run_command"}, "stepIdx": 3}
        monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(payload)))
        assert agy_hook.main(["hook", str(policy), str(log)]) == 0
        assert json.loads(capsys.readouterr().out)["decision"] == "deny"
        record = json.loads(log.read_text())
        assert record["tool"] == "run_command" and record["step"] == 3
