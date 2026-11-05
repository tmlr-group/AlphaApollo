"""Constructed HTTP and Core adapter contracts; never a Linux/model acceptance claim."""

from __future__ import annotations

import http.client
import http.server
import importlib.util
import json
import os
import shutil
import subprocess
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from alphaapollo.reasoning.agents import AgentTask
from alphaapollo.reasoning.agents.external.agents.pi import PiSession

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = ROOT / "examples/standalone_domains"


def load(name):
    spec = importlib.util.spec_from_file_location(name, EXAMPLES / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


common = load("check_endpoint_profile")
adapter = load("isolated_pi_runner")
software = load("check_software_endpoint")


@contextmanager
def serve(handler):
    server = http.server.HTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    try:
        yield server
    finally:
        if hasattr(handler, "cancel"):
            handler.cancel()
        server.shutdown()
        server.server_close()
        thread.join(2)
        assert not thread.is_alive()


def payload():
    return {
        "model": "qwen",
        "stream": True,
        "temperature": 0,
        "top_p": 1,
        "seed": 0,
        "max_tokens": 1024,
        "messages": [{"role": "user", "content": "fixture"}],
    }


def test_streaming_gate_delivers_first_event_before_upstream_finishes(tmp_path):
    release = threading.Event()
    received = []

    class Upstream(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            received.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(b'data: {"first":true}\n\n')
            self.wfile.flush()
            assert release.wait(2), "proxy buffered the stream until EOF"
            self.wfile.write(b"data: [DONE]\n\n")

    report = {"requests": []}
    with serve(Upstream) as upstream:
        gate = common.build_gate(
            report,
            tmp_path,
            "qwen",
            12,
            lambda: None,
            upstream.server_port,
            streaming=True,
            max_tokens=1024,
            request_seconds=3,
        )
        with serve(gate) as proxy:
            client = http.client.HTTPConnection("127.0.0.1", proxy.server_port, timeout=3)
            try:
                client.request(
                    "POST",
                    "/v1/chat/completions",
                    json.dumps(payload()),
                    {"Content-Type": "application/json"},
                )
                response = client.getresponse()
                assert response.status == 200
                assert response.read(22) == b'data: {"first":true}\n\n'
                release.set()
                assert response.read() == b"data: [DONE]\n\n"
            finally:
                release.set()
                client.close()
    assert received[0]["chat_template_kwargs"] == {"enable_thinking": False}
    assert (tmp_path / "response-0.sse").read_bytes().endswith(b"data: [DONE]\n\n")
    assert not report.get("gate_errors")


def test_streaming_trickle_cannot_extend_absolute_deadline(tmp_path):
    stopped = threading.Event()

    class Upstream(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            try:
                while not stopped.wait(0.01):
                    self.wfile.write(b"data: x\n\n")
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass

    report = {"requests": []}
    with serve(Upstream) as upstream:
        gate = common.build_gate(
            report,
            tmp_path,
            "qwen",
            12,
            lambda: None,
            upstream.server_port,
            streaming=True,
            max_tokens=1024,
            request_seconds=0.15,
        )
        with serve(gate) as proxy:
            client = http.client.HTTPConnection("127.0.0.1", proxy.server_port, timeout=2)
            started = time.monotonic()
            try:
                client.request(
                    "POST",
                    "/v1/chat/completions",
                    json.dumps(payload()),
                    {"Content-Type": "application/json"},
                )
                client.getresponse().read()
            finally:
                client.close()
                stopped.set()
            assert time.monotonic() - started < 1
    assert "absolute request deadline exceeded" in report["gate_errors"]


@pytest.mark.parametrize(
    "field,value",
    [
        ("max_tokens", 1025),
        ("stream", False),
        ("model", "other"),
        ("max_completion_tokens", 1024),
        ("max_output_tokens", 1024),
        ("max_new_tokens", 1024),
        ("n", 2),
        ("n", True),
    ],
)
def test_software_streaming_request_refuses_budget_or_identity_changes(field, value):
    request = payload()
    request[field] = value
    with pytest.raises(AssertionError):
        common.validate_request(request, "qwen", streaming=True, max_tokens=1024)


def configured(tmp_path):
    workspace_root = tmp_path / "workspaces"
    workspace = workspace_root / "selected"
    workspace.mkdir(parents=True)
    (workspace / "arithmetic.py").write_text(adapter.SOURCE)
    cfg = {
        "output": str(tmp_path),
        "workspace_root": str(workspace_root),
        "wrapper": "/test/pi-wrapper",
        "system": "fixture",
        "alias": "qwen",
        "image": "sha256:" + "a" * 64,
        "instance_id": "b" * 32,
        "deadline": time.monotonic() + 5,
        "container_base_url": "http://host.containers.internal:12345/v1",
        "assets": {"sibling-sentinel.txt": "sentinel-hash"},
    }
    (tmp_path / "ownership-started.json").write_text(
        json.dumps({"instance_id": cfg["instance_id"], "image": cfg["image"]})
    )
    return cfg, workspace


class Backend:
    last = None
    cancelled = False

    def __init__(self, *, profile, instance_id, runner):
        type(self).last = self
        self.profile = profile
        self.container_name = "apollo_pod_" + instance_id
        self.released = False
        self.commands = []

    def exec_argv_with_timeout(self, argv, *, timeout_seconds):
        self.commands.append(argv)
        if argv[-1].endswith("identity.py"):
            return SimpleNamespace(
                exit_code=0,
                stdout=json.dumps(
                    {
                        "pi_version": "0.85.1",
                        "assets": {"sibling-sentinel.txt": "sentinel-hash"},
                        "sibling_sha256": "sentinel-hash",
                    }
                ),
                stderr="",
            )
        return SimpleNamespace(exit_code=0, stdout="5 immutable checks passed\n", stderr="")

    def exec_file_argv(self, argv, *, stdin_path=None, stdout_path=None, timeout_seconds):
        self.commands.append(argv)
        if stdin_path:
            self.input = json.loads(Path(stdin_path).read_text())
        if stdout_path:
            Path(stdout_path).write_text(json.dumps({"source": "def add(a,b):\n    return a+b\n"}))

    def exec_stream_with_timeout(self, command, *, timeout_seconds, cancellation):
        self.commands.append(command)
        if type(self).cancelled:
            until = time.monotonic() + 1
            while not cancellation.cancelled and time.monotonic() < until:
                time.sleep(0.01)
            assert cancellation.cancelled
            return SimpleNamespace(exit_code=130, stdout="", stderr="cancelled", sandbox=None)
        rows = [
            {
                "type": "message_end",
                "message": {
                    "role": "assistant",
                    "provider": "acceptance",
                    "model": "qwen",
                    "stopReason": "stop",
                    "content": [{"type": "text", "text": "done"}],
                },
            },
            {"type": "agent_settled"},
        ]
        return SimpleNamespace(
            exit_code=0, stdout="\n".join(map(json.dumps, rows)) + "\n", stderr="", sandbox=None
        )

    def release(self):
        self.released = True


def test_public_pi_session_uses_only_the_selected_core_sandbox(tmp_path):
    cfg, workspace = configured(tmp_path)
    sibling = tmp_path / "unselected.txt"
    sibling.write_text("preserve")
    runner = adapter.IsolatedPiRunner(
        cfg,
        backend_factory=Backend,
        profile_factory=lambda **kw: SimpleNamespace(**kw),
        ownership_probe=lambda *args: None,
    )
    session = PiSession(
        cli=cfg["wrapper"],
        model="qwen",
        provider="acceptance",
        thinking="off",
        tool_mode="allowlist",
        tools=("bash", "read", "edit", "write"),
        isolate_discovery=True,
        runner=runner,
    )
    result = session.run(AgentTask("fixture", "fixture", "repair"), workspace=workspace)
    assert result.final_text == "done"
    backend = Backend.last
    assert backend.released
    assert backend.profile.podman_network_mode == adapter.NETWORK_MODE
    assert backend.profile.read_only_root and backend.profile.run_as_user == "1000:1000"
    assert backend.input == {
        "source": adapter.SOURCE,
        "prompt": "repair",
        "base_url": cfg["container_base_url"],
        "alias": "qwen",
    }
    assert sibling.read_text() == "preserve"
    assert (workspace / "arithmetic.py").read_text().endswith("return a+b\n")
    pi_command = next(cmd for cmd in backend.commands if isinstance(cmd, str))
    assert (
        "/opt/pi/node_modules/.bin/pi" in pi_command
        and "/opt/pi/acceptance/budget.mjs" in pi_command
    )
    assert str(tmp_path) not in pi_command


def test_isolated_pi_cancellation_releases_backend_without_export(tmp_path, monkeypatch):
    cfg, workspace = configured(tmp_path)
    monkeypatch.setattr(Backend, "cancelled", True)
    runner = adapter.IsolatedPiRunner(
        cfg,
        backend_factory=Backend,
        profile_factory=lambda **kw: SimpleNamespace(**kw),
        ownership_probe=lambda *args: None,
    )
    session = PiSession(
        cli=cfg["wrapper"],
        model="qwen",
        provider="acceptance",
        thinking="off",
        tool_mode="allowlist",
        tools=("bash", "read", "edit", "write"),
        isolate_discovery=True,
    )
    cancel = threading.Event()
    cancel.set()
    result = runner(
        session.argv(AgentTask("fixture", "fixture", "repair")),
        prompt="repair",
        workspace=workspace,
        timeout_s=5,
        cancel=cancel,
    )
    assert result.cancelled and Backend.last.released
    assert not (tmp_path / "sandbox-result.json").exists()
    assert (workspace / "arithmetic.py").read_text() == adapter.SOURCE


@pytest.mark.parametrize("kind", ["request", "tool"])
def test_real_pi_0851_extension_runner_stops_before_excess_operation(tmp_path, kind):
    node = os.environ.get("ALPHAAPOLLO_TEST_NODE") or shutil.which("node")
    sdk = os.environ.get("ALPHAAPOLLO_PI_SDK_ROOT")
    if not node or not sdk:
        pytest.skip("explicit local Node and pinned Pi SDK source required; no download")
    sdk = Path(sdk)
    assert json.loads((sdk / "package.json").read_text())["version"] == "0.85.1"
    script = tmp_path / "check.mjs"
    script.write_text("""
import { pathToFileURL } from 'node:url';
const { default: install } = await import(pathToFileURL(process.argv[2]));
const { ExtensionRunner } = await import(pathToFileURL(process.argv[3]));
const handlers = new Map();
install({ on: (name, callback) => handlers.set(name, [callback]) });
const runner = new ExtensionRunner([{ path: 'immutable-guard', handlers }], {}, '.', {}, {});
for (let i=1; i<=40; i++) {
 if (process.argv[4] === 'tool') await runner.emitToolCall({
  type:'tool_call', toolName:'bash', toolCallId:String(i) });
 else {
  const payload = await runner.emitBeforeProviderRequest({
   model:'qwen', max_tokens:9000, max_completion_tokens:9000 });
  if (payload.max_tokens !== 1024 || 'max_completion_tokens' in payload ||
      payload.stream !== true) process.exit(90);
 }
 console.log('executed');
}
""")
    cp = subprocess.run(
        [
            node,
            str(script),
            str(adapter.ASSETS / "budget.mjs"),
            str(sdk / "dist/core/extensions/runner.js"),
            kind,
        ],
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert cp.returncode == 73, cp.stderr
    assert len(cp.stdout.splitlines()) == (32 if kind == "tool" else 12)
    ledger = [
        json.loads(line.split(":", 1)[1])
        for line in cp.stderr.splitlines()
        if line.startswith("APOLLO_SOFTWARE_BUDGET:")
    ]
    assert ledger[-1]["type"] == "denied"


def test_public_repair_workflow_roundtrips_only_selected_snapshot(tmp_path, monkeypatch):
    from alphacore.execution.workspace import WorkspaceSnapshotter

    from alphaapollo.domains.software import repair_workspace, workspace_identity
    from alphaapollo.reasoning.agents import external
    from alphaapollo.workflows.config import parse_run_config

    cfg, initial = configured(tmp_path)
    store = WorkspaceSnapshotter(tmp_path / "snapshots")
    source_ref = store.snapshot(initial)
    shutil.rmtree(initial)
    runner = adapter.IsolatedPiRunner(
        cfg,
        backend_factory=Backend,
        profile_factory=lambda **kw: SimpleNamespace(**kw),
        ownership_probe=lambda *args: None,
    )
    original = external.session_factory

    def sessions(agent, options=None):
        if agent == "pi":
            return lambda: PiSession(**dict(options or {}), runner=runner)
        return original(agent, options)

    monkeypatch.setattr(external, "session_factory", sessions)
    runtime = {
        "type": "external",
        "options": {
            "agent": "pi",
            "model": "qwen",
            "workspace_root": cfg["workspace_root"],
            "workspace_binding_identity": workspace_identity(source_ref),
            "session": {
                "cli": cfg["wrapper"],
                "model": "qwen",
                "provider": "acceptance",
                "thinking": "off",
                "isolate_discovery": True,
                "tool_mode": "allowlist",
                "tools": ["bash", "read", "edit", "write"],
            },
        },
    }
    raw = common.mapping(tmp_path, runtime, {"type": "none", "options": {}}, [])
    raw["workflow"]["roles"][0]["system_prompt"] = "fixture"
    result = repair_workspace(
        parse_run_config(raw, base_dir=tmp_path),
        runtime="solver",
        task_id="repair",
        instruction="repair",
        snapshotter=store,
        source_ref=source_ref,
    )
    assert len(result.workspaces) == len(result.workflows) == 1
    assert result.workflows[0].status == "completed"
    restored = tmp_path / "restored"
    store.restore(restored, result.workspaces[0].snapshot_ref)
    assert (restored / "arithmetic.py").read_text() == "def add(a,b):\n    return a+b\n"
    assert result.workspaces[0].snapshot_ref != source_ref
    assert not list(Path(cfg["workspace_root"]).iterdir())
    assert Backend.last.released


def test_owned_cleanup_targets_full_id_and_bounds_every_command(tmp_path, monkeypatch):
    cfg, _ = configured(tmp_path)
    identity = "c" * 64
    (tmp_path / "owned-container.json").write_text(
        json.dumps(
            {
                "id": identity,
                "name": "apollo_pod_" + cfg["instance_id"],
                "image": cfg["image"],
            }
        )
    )
    seen = []

    def run(argv, **kwargs):
        seen.append((argv, kwargs))
        return SimpleNamespace(returncode=1)

    def default(argv, **kwargs):
        seen.append((argv, kwargs))
        return SimpleNamespace(exit_code=0)

    monkeypatch.setattr(adapter.subprocess, "run", run)
    monkeypatch.setattr(adapter, "default_runner", default)
    assert adapter.remove_owned(cfg)["status"] == "removed"
    assert [argv for argv, _ in seen] == [
        ["podman", "kill", identity],
        ["podman", "rm", "-f", identity],
        ["podman", "container", "exists", identity],
    ]
    assert [kw.get("timeout_seconds", kw.get("timeout")) for _, kw in seen] == [5, 5, 5]


def test_software_acceptance_requires_real_matched_tool_results(tmp_path):
    rows = []
    ledger = [{"type": "request", "requests": 1}]
    for index, (command, text) in enumerate(
        (
            ("python3 /opt/pi/acceptance/negative.py", "APOLLO652_REAL_PERMISSION_DENIAL"),
            (
                "python3 /opt/pi/acceptance/checks.py /workspace/arithmetic.py",
                "5 immutable checks passed",
            ),
        ),
        start=1,
    ):
        call = str(index)
        rows.extend(
            [
                {
                    "type": "tool_execution_start",
                    "toolCallId": call,
                    "toolName": "bash",
                    "args": {"command": command},
                },
                {
                    "type": "tool_execution_end",
                    "toolCallId": call,
                    "toolName": "bash",
                    "isError": False,
                    "result": {"content": [{"type": "text", "text": text}]},
                },
            ]
        )
        ledger.append({"type": "tool", "tools": index, "toolCallId": call})
    path = tmp_path / "pi.stdout.jsonl"
    path.write_text("\n".join(map(json.dumps, rows)))
    (tmp_path / "pi.stderr.log").write_text(
        "\n".join("APOLLO_SOFTWARE_BUDGET:" + json.dumps(row) for row in ledger)
    )
    assert software.confirm_tool_proofs(tmp_path)["tools"] == 2
    rows[1]["isError"] = True
    path.write_text("\n".join(map(json.dumps, rows)))
    with pytest.raises(AssertionError, match="actual immutable tool proof"):
        software.confirm_tool_proofs(tmp_path)
    path.write_text(json.dumps({"type": "message_end", "text": "APOLLO652_REAL_PERMISSION_DENIAL"}))
    with pytest.raises(AssertionError):
        software.confirm_tool_proofs(tmp_path)


def test_streaming_eof_without_terminal_frame_is_not_success(tmp_path):
    class Upstream(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(b'data: {"partial":true}\n\n')

    report = {"requests": []}
    with serve(Upstream) as upstream:
        gate = common.build_gate(
            report,
            tmp_path,
            "qwen",
            12,
            lambda: None,
            upstream.server_port,
            streaming=True,
            max_tokens=1024,
        )
        with serve(gate) as proxy:
            client = http.client.HTTPConnection("127.0.0.1", proxy.server_port, timeout=3)
            try:
                client.request("POST", "/v1/chat/completions", json.dumps(payload()))
                assert b"partial" in client.getresponse().read()
            finally:
                client.close()
    assert report.get("gate_errors")
    assert not report.get("responses")
