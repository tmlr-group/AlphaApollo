"""Batch input isolation and resume tests."""

import json
import os
import signal
import subprocess
import sys
import threading
import time
from argparse import Namespace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from examples.deep_search.run_batch import run_task, select_tasks
from examples.react_mcp.run import Config, runtime_fingerprint


def test_selection_excludes_attachments_and_private_fields(tmp_path):
    path = tmp_path / "input.jsonl"
    rows = [
        {
            "task_id": "a",
            "task_question": "Question A",
            "ground_truth": "secret",
            "file_path": "image.png",
        },
        {
            "task_id": "b",
            "task_question": "Question B",
            "ground_truth": "secret",
            "file_path": None,
        },
    ]
    path.write_text("\n".join(json.dumps(row) for row in rows))
    assert select_tasks(path, 1) == [{"task_id": "b", "question": "Question B"}]


def test_completed_task_resumes_without_calling_model(tmp_path):
    directory = tmp_path / "task-001" / "attempt-1"
    directory.mkdir(parents=True)
    (directory / "result.json").write_text(
        json.dumps(
            {
                "status": "completed",
                "answer": "Explanation\nFINAL ANSWER: 42",
            }
        )
    )
    args = Namespace(output_dir=tmp_path, attempts=1)
    row = run_task({"task_id": "a", "question": "Question"}, 1, args)
    assert row["status"] == "completed"
    assert row["answer"] == "42"


def test_unknown_is_not_a_completed_answer(tmp_path):
    directory = tmp_path / "task-001" / "attempt-1"
    directory.mkdir(parents=True)
    (directory / "result.json").write_text(
        json.dumps(
            {
                "status": "completed",
                "answer": "FINAL ANSWER: UNKNOWN",
            }
        )
    )
    row = run_task(
        {"task_id": "a", "question": "Question"}, 1, Namespace(output_dir=tmp_path, attempts=1)
    )
    assert row["status"] == "unresolved"


def test_runtime_fingerprint_tracks_all_forwarded_settings_without_exposing_values(monkeypatch):
    cfg = Config(
        server={
            "command": "python",
            "env_keys": ["CUSTOM_PROVIDER", "CUSTOM_SUMMARIZER", "CUSTOM_CREDENTIAL"],
        },
        allowed_tools=["arbitrary_tool"],
    )
    monkeypatch.setenv("ALPHAAPOLLO_BASE_URL", "https://model.example/v1")
    monkeypatch.setenv("ALPHAAPOLLO_MODEL", "model-a")
    monkeypatch.setenv("CUSTOM_PROVIDER", "provider-a")
    monkeypatch.setenv("CUSTOM_SUMMARIZER", "summarizer-a")
    monkeypatch.setenv("CUSTOM_CREDENTIAL", "private-credential")
    original = runtime_fingerprint(cfg)
    assert len(original) == 64
    assert "private-credential" not in original
    for key in (
        "CUSTOM_PROVIDER",
        "CUSTOM_SUMMARIZER",
        "CUSTOM_CREDENTIAL",
        "ALPHAAPOLLO_BASE_URL",
        "ALPHAAPOLLO_MODEL",
        "OPENAI_API_KEY",
    ):
        with monkeypatch.context() as changed:
            changed.setenv(key, "different-value")
            assert runtime_fingerprint(cfg) != original
    monkeypatch.setenv("UNFORWARDED_SETTING", "different-value")
    assert runtime_fingerprint(cfg) == original
    changed_command = cfg.model_copy(
        update={"server": cfg.server.model_copy(update={"command": "another-server"})}
    )
    changed_args = cfg.model_copy(
        update={"server": cfg.server.model_copy(update={"args": ["--different-setting"]})}
    )
    assert runtime_fingerprint(changed_command) != original
    assert runtime_fingerprint(changed_args) != original


def test_resume_refuses_changed_effective_configuration(tmp_path, monkeypatch):
    from examples.deep_search import run_batch

    source = tmp_path / "input.jsonl"
    source.write_text(json.dumps({"task_id": "a", "Question": "Question"}) + "\n")
    configuration = tmp_path / "config.yaml"
    configuration.write_text(
        "server:\n  command: python\n  env_keys: [CUSTOM_SUMMARIZER]\nallowed_tools: [add]\n"
    )
    output = tmp_path / "batch"
    attempt = output / "task-001" / "attempt-1"
    attempt.mkdir(parents=True)
    (attempt / "result.json").write_text(
        json.dumps({"status": "completed", "answer": "FINAL ANSWER: 42"})
    )
    monkeypatch.setenv("ALPHAAPOLLO_MODEL", "fixture-model")
    monkeypatch.setenv("ALPHAAPOLLO_BASE_URL", "https://unused.example/v1")
    monkeypatch.setenv("CUSTOM_SUMMARIZER", "summarizer-a")
    monkeypatch.setattr(
        "sys.argv",
        [
            "run_batch",
            "--input-path",
            str(source),
            "--output-dir",
            str(output),
            "--config",
            str(configuration),
            "--env-file",
            str(tmp_path / "absent.env"),
            "--limit",
            "1",
            "--attempts",
            "1",
        ],
    )
    assert run_batch.main() == 0
    manifest = json.loads((output / "batch.json").read_text())
    assert manifest["version"] == 2
    assert "summarizer-a" not in json.dumps(manifest)
    monkeypatch.setenv("CUSTOM_SUMMARIZER", "summarizer-b")
    with pytest.raises(ValueError, match="batch inputs changed"):
        run_batch.main()


@pytest.mark.skipif(os.name != "posix", reason="POSIX process-group ownership")
def test_batch_timeout_stops_busy_mcp_server_and_its_worker(tmp_path, monkeypatch):
    class ModelEndpoint(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            body = json.dumps(
                {
                    "id": "fixture-response",
                    "object": "chat.completion",
                    "created": 0,
                    "model": "fixture",
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "tool_calls",
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": "slow-call",
                                        "type": "function",
                                        "function": {"name": "slow", "arguments": "{}"},
                                    }
                                ],
                            },
                        }
                    ],
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    def running(pid):
        state = subprocess.run(
            ["ps", "-p", str(pid), "-o", "stat="],
            check=False,
            capture_output=True,
            text=True,
        ).stdout.strip()
        return bool(state) and not state.startswith("Z")

    marker = tmp_path / "processes.json"
    server_script = tmp_path / "server.py"
    server_script.write_text(
        "import json, os, subprocess, sys, time\n"
        "from pathlib import Path\n"
        "from mcp.server.fastmcp import FastMCP\n"
        "server = FastMCP('lifecycle-fixture')\n"
        "@server.tool()\n"
        "def slow() -> str:\n"
        "    worker = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])\n"
        "    Path(sys.argv[1]).write_text(json.dumps({'server': os.getpid(), "
        "'worker': worker.pid, 'group': os.getpgrp()}))\n"
        "    time.sleep(30)\n"
        "    return 'done'\n"
        "server.run(transport='stdio')\n"
    )
    configuration = tmp_path / "server.yaml"
    configuration.write_text(
        json.dumps(
            {
                "server": {"command": sys.executable, "args": [str(server_script), str(marker)]},
                "allowed_tools": ["slow"],
                "tool_timeout_s": 30,
            }
        )
    )
    endpoint = ThreadingHTTPServer(("127.0.0.1", 0), ModelEndpoint)
    thread = threading.Thread(target=endpoint.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setenv("ALPHAAPOLLO_BASE_URL", f"http://127.0.0.1:{endpoint.server_port}/v1")
    monkeypatch.setenv("ALPHAAPOLLO_MODEL", "fixture")
    monkeypatch.setenv("OPENAI_API_KEY", "fixture-key")
    try:
        result = run_task(
            {"task_id": "fixture", "question": "Call the slow tool"},
            1,
            Namespace(output_dir=tmp_path, attempts=1, config=configuration, timeout=3),
        )
        assert result["status"] == "unresolved"
        assert marker.exists(), (tmp_path / "task-001/attempt-1.log").read_text()
        processes = json.loads(marker.read_text())
        deadline = time.monotonic() + 5
        while any(running(processes[key]) for key in ("server", "worker")):
            assert time.monotonic() < deadline, "MCP work survived the batch timeout"
            time.sleep(0.05)
        saved = json.loads((tmp_path / "task-001/attempt-1/result.json").read_text())
        assert saved["status"] == "timeout"
    finally:
        endpoint.shutdown()
        endpoint.server_close()
        thread.join(timeout=2)
        if marker.exists():
            group = json.loads(marker.read_text())["group"]
            assert group != os.getpgrp()
            try:
                os.killpg(group, signal.SIGKILL)
            except ProcessLookupError:
                pass
