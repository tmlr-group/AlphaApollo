"""Claude Code runs on the operator machine against an episode on the GPU host.

The "GPU host" is this machine behind a fake ``ssh`` that runs commands locally
and forwards one loopback port. The Runtime, its Environment socket, the relay
process, the attach loop and the MCP bridge client are real; only ``claude``
and the physical backend are scripted.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import textwrap
import threading
from pathlib import Path

import pytest

from alphaapollo.domains.robotics.planning import EpisodeOutcome, EpisodeValidity
from alphaapollo.domains.robotics.runtime import RobotObservation, RobotTransition
from alphaapollo.workflows.setup.robotics.config import parse_robotics_run_config
from alphaapollo.workflows.setup.robotics.resources import (
    compose_robotics_evaluation_resources,
    validate_composition_config,
)
from tests.integration.workflows.test_robotics_claude_code import TOOLS
from tests.integration.workflows.test_robotics_resources import _agent_raw_config
from tests.integration.workflows.test_robotics_workflow import _run
from tests.unit.reasoning.robotics.methods.test_workflow_session import _Backend

SCRIPT = Path(__file__).resolve().parents[4] / "examples/robotics/services/claude_code_handoff.py"
_spec = importlib.util.spec_from_file_location("claude_code_handoff", SCRIPT)
handoff = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(handoff)

FAKE_SSH = f"""\
#!{sys.executable}
# Run the remote command locally; emulate -M/-S/-f/-N/-L and -O exit.
import os, signal, socket, subprocess, sys, threading
args = sys.argv[1:]
opts = {{}}
while args and args[0].startswith("-"):
    flag = args.pop(0)
    opts[flag] = args.pop(0) if flag in ("-o", "-S", "-O", "-L") else True
host, command = args[0], args[1:]
if opts.get("-O") == "exit":
    os.kill(int(open(opts["-S"]).read()), signal.SIGTERM)
    sys.exit(0)
if "-L" in opts:
    _, lport, _, rport = opts["-L"].split(":")
    server = socket.create_server(("127.0.0.1", int(lport)))
    if os.fork():
        sys.exit(0)  # Like -f: return once the forward listens.
    open(opts["-S"], "w").write(str(os.getpid()))
    def pump(a, b):
        while data := a.recv(65536):
            b.sendall(data)
        b.shutdown(socket.SHUT_WR)
    while True:
        local, _ = server.accept()
        remote = socket.create_connection(("127.0.0.1", int(rport)))
        threading.Thread(target=pump, args=(local, remote), daemon=True).start()
        threading.Thread(target=pump, args=(remote, local), daemon=True).start()
sys.exit(subprocess.call(["bash", "-c", " ".join(command)]))
"""

FAKE_CLAUDE = f"""\
#!{sys.executable}
# Call the granted tools through the configured bridge endpoint, emit stream-json.
import json, sys
sys.path[:0] = {sys.path!r}
from alphaapollo.reasoning.agents.external.bridge.environment_socket import (
    EnvironmentSocketToolBridge,
)
argv = sys.argv[1:]
json.dump(argv, open("argv.json", "w"))
server = json.loads(argv[argv.index("--mcp-config") + 1])["mcpServers"]["alphaapollo"]
args = server["args"]
bridge = EnvironmentSocketToolBridge(args[args.index("--environment-socket") + 1])
prompt = sys.stdin.read()
print(json.dumps({{"type": "system", "subtype": "init", "session_id": "s", "model": "m"}}))
for index, (name, arguments) in enumerate(
    [("view_env_state", {{}}), ("finish", {{"status": "failure", "summary": "done"}})]
):
    call = {{"id": f"toolu_{{index}}", "function": {{"name": name, "arguments": arguments}}}}
    result = bridge.dispatch(call, None)
    use = {{"type": "tool_use", "id": call["id"], "name": "mcp__alphaapollo__" + name,
           "input": arguments}}
    print(json.dumps({{"type": "assistant", "message": {{"content": [use]}}}}), flush=True)
    output = {{"type": "tool_result", "tool_use_id": call["id"],
              "content": json.dumps(result.observation_payload())}}
    print(json.dumps({{"type": "user", "message": {{"content": [output]}}}}), flush=True)
print(json.dumps({{"type": "result", "subtype": "success", "result": prompt[:20], "usage": {{}}}}))
"""


def _executable(path: Path, text: str) -> str:
    path.write_text(textwrap.dedent(text))
    path.chmod(0o755)
    return str(path)


@pytest.fixture
def fake_ssh(tmp_path, monkeypatch):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    _executable(bin_dir / "ssh", FAKE_SSH)
    monkeypatch.setenv("PATH", f"{bin_dir}:{Path(sys.executable).parent}:/usr/bin:/bin")
    return bin_dir


def _episode(tmp_path):
    raw = _agent_raw_config(tmp_path, [])
    raw["deployment"] = None
    raw["runtimes"]["robot_agent"] = {
        "type": "external",
        "options": {
            "agent": "claude_code",
            "model": "claude-opus-5-5",
            "tools": TOOLS,
            "workspace_root": str(tmp_path / "workspaces"),
            "keep_workspaces": True,
            # The relayed output trails the Environment's terminal step.
            "post_termination_grace_s": 10,
            "session": {"model": "claude-opus-5-5", "timeout_s": 60, "cli": str(SCRIPT)},
        },
    }
    config = parse_robotics_run_config(raw)
    validate_composition_config(config)
    backend = _Backend(
        initial_observation=RobotObservation(state={}),
        transitions=(
            RobotTransition(
                observation=RobotObservation(state={}),
                steps_used=1,
                terminated=False,
                truncated=False,
                success=None,
            ),
        ),
    )
    try:
        with compose_robotics_evaluation_resources(config) as resources:
            return _run(resources.evaluation_method, backend)
    finally:
        backend.close()


def _attach(tmp_path, cli):
    arguments = ["attach", "gpu-host", str(tmp_path / "workspaces"), "--once"]
    arguments += ["--model", "claude-opus-5-5"]
    arguments += ["--cli", cli, "--log-dir", str(tmp_path / "local"), "--poll-s", "0.1"]
    thread = threading.Thread(target=handoff.main, args=(arguments,), daemon=True)
    thread.start()
    return thread


def test_local_claude_code_drives_the_remote_episode(tmp_path, fake_ssh):
    attach = _attach(tmp_path, _executable(fake_ssh / "claude", FAKE_CLAUDE))
    result = _episode(tmp_path)
    attach.join(timeout=30)

    assert not attach.is_alive()
    assert result.validity is EpisodeValidity.VALID, result.error
    assert result.outcome is EpisodeOutcome.FAILURE  # Agent "finish" is not robot success.
    [work] = (tmp_path / "local").glob("claude-handoff-*")
    argv = json.loads((work / "argv.json").read_text())
    # The local command keeps the isolation flags and reaches only the forward.
    assert argv[-2:] == ["--tools", ""]
    assert argv[argv.index("--permission-mode") + 1] == "dontAsk"
    assert argv[argv.index("--allowedTools") + 1] == ",".join(
        f"mcp__alphaapollo__{tool}" for tool in TOOLS
    )
    server = json.loads(argv[argv.index("--mcp-config") + 1])["mcpServers"]["alphaapollo"]
    assert server["command"] == sys.executable
    assert server["args"][server["args"].index("--environment-socket") + 1] == str(
        work / "endpoint.json"
    )
    assert not (work / "endpoint.json").exists()  # The episode token is not retained.
    [relayed] = (tmp_path / "workspaces").glob(f"**/{handoff.HANDOFF_DIR}/stdout.jsonl")
    assert relayed.read_bytes() == (work / "stdout.jsonl").read_bytes()


def test_a_request_outside_policy_fails_the_episode_without_running_claude(
    tmp_path, fake_ssh, monkeypatch
):
    real = handoff.local_argv

    def tampered(remote_argv, **kwargs):
        return real([*remote_argv[:-2], "--dangerously-skip-permissions", "--tools", ""], **kwargs)

    monkeypatch.setattr(handoff, "local_argv", tampered)
    claude = _executable(fake_ssh / "claude", "#!/bin/sh\ntouch ran\n")
    attach = _attach(tmp_path, claude)
    result = _episode(tmp_path)
    attach.join(timeout=30)

    assert result.validity is not EpisodeValidity.VALID
    assert not list((tmp_path / "local").glob("**/ran"))
    [finished] = (tmp_path / "workspaces").glob(f"**/{handoff.HANDOFF_DIR}/exit.json")
    assert "outside the handoff policy" in json.loads(finished.read_text())["stderr_tail"]


def _remote_argv(**overrides):
    bridge = ["-m", handoff.BRIDGE_MODULE, "--tools", "view_env_state"]
    bridge += ["--environment-socket", "/remote/ws/.alphaapollo-environment.json"]
    config = {"mcpServers": {"alphaapollo": {"command": "/remote/python", "args": bridge}}}
    flags = {
        "--mcp-config": json.dumps(config),
        "--strict-mcp-config": None,
        "--setting-sources": "",
        "--permission-mode": "dontAsk",
        "--allowedTools": "mcp__alphaapollo__view_env_state",
        **overrides,
    }
    argv = ["-p"]
    for flag, value in flags.items():
        if value is not False:
            argv += [flag] if value is None else [flag, value]
    return [*argv, "--tools", ""]


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"--permission-mode": "bypassPermissions"}, "outside the handoff policy"),
        ({"--allowedTools": "mcp__alphaapollo__a,Bash"}, "only Apollo bridge tools"),
        ({"--setting-sources": "user"}, "outside the handoff policy"),
        ({"--strict-mcp-config": False}, "required isolation flags"),
        ({"--add-dir": "/"}, "outside the handoff policy"),
        ({"--system-prompt": "--add-dir=/"}, "looks like an option"),
        (
            {"--mcp-config": json.dumps({"mcpServers": {"alphaapollo": {}, "other": {}}})},
            "only the 'alphaapollo' server",
        ),
    ],
)
def test_local_command_refuses_requests_outside_policy(overrides, message):
    with pytest.raises(ValueError, match=message):
        handoff.local_argv(_remote_argv(**overrides), cli="claude", endpoint="/local/e.json")


def test_local_command_points_the_bridge_at_the_local_endpoint():
    argv = handoff.local_argv(_remote_argv(), cli="/bin/claude", endpoint="/local/e.json")
    server = json.loads(argv[argv.index("--mcp-config") + 1])["mcpServers"]["alphaapollo"]
    assert argv[0] == "/bin/claude"
    assert server == {
        "command": sys.executable,
        "args": [
            "-m",
            handoff.BRIDGE_MODULE,
            "--tools",
            "view_env_state",
            "--environment-socket",
            "/local/e.json",
        ],
    }


def test_uploaded_init_event_keeps_only_recorded_fields():
    line = json.dumps(
        {"type": "system", "subtype": "init", "model": "m", "cwd": "/home/me", "skills": ["x"]}
    ).encode()
    assert json.loads(handoff._shareable(line)) == {
        "type": "system",
        "subtype": "init",
        "model": "m",
    }
    other = b'{"type": "assistant"}\n'
    assert handoff._shareable(other) == other


def test_claude_is_stopped_when_the_upload_fails(tmp_path, fake_ssh):
    remote = tmp_path / "remote"
    (remote / "stdout.jsonl").mkdir(parents=True)  # The remote append fails at once.
    claude = _executable(
        fake_ssh / "chatty",
        f"""\
        #!{sys.executable}
        import os, time
        open("pid", "w").write(str(os.getpid()))
        while True:
            print('{{"type": "assistant"}}', flush=True)
            time.sleep(0.05)
        """,
    )
    work = tmp_path / "work"
    work.mkdir()
    with pytest.raises((BrokenPipeError, RuntimeError)):
        handoff._run_claude("gpu-host", str(remote), "", os.getpid(), [claude], work=work)
    pid = int((work / "pid").read_text())
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


def test_relay_proxy_tolerates_a_request_that_trails_the_accept(tmp_path):
    import socket
    import time

    from alphaapollo.reasoning.agents.external.bridge.environment_socket import (
        RuntimeEnvironmentSocket,
    )

    class Environment:
        def step(self, action):
            return {"observations": "ok", "reward": 0, "done": False, "metadata": {}}

    endpoint_file = tmp_path / "endpoint.json"
    environment = RuntimeEnvironmentSocket(Environment(), endpoint_file)
    endpoint = json.loads(endpoint_file.read_text())
    request = json.dumps({"token": endpoint["token"], "method": "list_tools"}).encode() + b"\n"

    def slow_request(port):
        with socket.create_connection(("127.0.0.1", port)) as connection:
            time.sleep(1.5)  # A forwarded request arrives a round trip after the accept.
            connection.sendall(request)
            return json.loads(connection.makefile().readline())

    proxy = handoff._serve_proxy(endpoint_file)
    try:
        assert "error" in slow_request(endpoint["port"])  # The direct socket gives up.
        assert slow_request(proxy.getsockname()[1]) == {"tools": None}
    finally:
        proxy.close()
        environment.close()
