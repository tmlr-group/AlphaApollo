"""Batch input isolation and resume tests."""

import concurrent.futures
import json
import os
import signal
import subprocess
import sys
import threading
import time
from argparse import Namespace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from examples.basic.deep_search.run_batch import run_task, select_tasks
from examples.basic.react_mcp.run import Config, runtime_fingerprint


def _batch_argv(tmp_path):
    source = tmp_path / "input.jsonl"
    source.write_text(
        "\n".join(json.dumps({"task_id": str(i), "Question": "Offline fixture"}) for i in (1, 2))
        + "\n"
    )
    configuration = tmp_path / "config.yaml"
    configuration.write_text(
        json.dumps({"server": {"command": "python"}, "allowed_tools": ["add"]})
    )
    return [
        "run_batch",
        "--input-path",
        str(source),
        "--output-dir",
        str(tmp_path / "batch"),
        "--config",
        str(configuration),
        "--env-file",
        str(tmp_path / "absent.env"),
        "--limit",
        "2",
        "--workers",
        "1",
        "--attempts",
        "2",
        "--timeout",
        "30",
    ]


def _read_process_marker(path):
    deadline = time.monotonic() + 5
    while True:
        try:
            return json.loads(path.read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            assert time.monotonic() < deadline, "stub runner did not start"
            time.sleep(0.01)


def _kill_fixture_group(group):
    assert group != os.getpgrp()
    try:
        os.killpg(group, signal.SIGKILL)
    except ProcessLookupError:
        pass


def _assert_process_stopped(pid):
    deadline = time.monotonic() + 5
    while True:
        state = subprocess.run(
            ["ps", "-p", str(pid), "-o", "stat="], check=False, capture_output=True, text=True
        ).stdout.strip()
        if not state or state.startswith("Z"):
            return
        assert time.monotonic() < deadline, "owned stub runner survived cancellation"
        time.sleep(0.01)


@pytest.mark.skipif(os.name != "posix", reason="POSIX process-group ownership")
@pytest.mark.parametrize("termination", [signal.SIGINT, signal.SIGKILL])
def test_batch_cancellation_or_parent_loss_stops_active_and_queued_attempts(tmp_path, termination):
    stub = tmp_path / "stub.py"
    stub.write_text(
        "import json, os, sys, time\n"
        "from pathlib import Path\n"
        "out = Path(sys.argv[1]); out.mkdir(parents=True)\n"
        "Path(sys.argv[2]).write_text(json.dumps({'runner': os.getpid(), 'group': os.getpgrp()}))\n"
        "time.sleep(30)\n"
    )
    argv_path = tmp_path / "argv.json"
    argv_path.write_text(json.dumps(_batch_argv(tmp_path)))
    driver = """
import json, sys
from pathlib import Path
from examples.basic.deep_search import run_batch
root = Path(sys.argv[1])
actual_supervision = run_batch.supervised_command
def stub_command(command, **options):
    out = Path(command[command.index("--output-dir") + 1])
    marker = root / ("started-" + out.parent.name + "-" + out.name + ".json")
    return actual_supervision(
        [sys.executable, str(root / "stub.py"), str(out), str(marker)], **options
    )
run_batch.supervised_command = stub_command
sys.argv = json.loads((root / "argv.json").read_text())
raise SystemExit(run_batch.main())
"""
    with (tmp_path / "batch.log").open("w") as log:
        process = subprocess.Popen(
            [sys.executable, "-c", driver, str(tmp_path)],
            stdout=log,
            stderr=log,
            start_new_session=True,
        )
        try:
            marker = _read_process_marker(tmp_path / "started-task-001-attempt-1.json")
            process.send_signal(termination)
            assert process.wait(timeout=5) != 0
            _assert_process_stopped(marker["runner"])
            assert not (tmp_path / "started-task-002-attempt-1.json").exists()
            assert not (tmp_path / "started-task-001-attempt-2.json").exists()
            assert not (tmp_path / "batch/task-001/attempt-1/result.json").exists()
            assert "cancellation" not in json.loads((tmp_path / "batch/batch.json").read_text())
        finally:
            if process.poll() is None:
                _kill_fixture_group(process.pid)
                process.wait(timeout=5)
            for path in tmp_path.glob("started-*.json"):
                _kill_fixture_group(json.loads(path.read_text())["group"])


@pytest.mark.skipif(os.name != "posix", reason="POSIX process-group ownership")
@pytest.mark.parametrize("termination", [signal.SIGTERM, signal.SIGKILL])
def test_unexpected_supervisor_exit_stops_each_runner_before_retry(
    tmp_path, monkeypatch, termination
):
    from examples.basic.deep_search import run_batch

    actual_supervision = run_batch.supervised_command

    def stub_command(command, **options):
        out = Path(command[command.index("--output-dir") + 1])
        script = (
            "import json, os, signal, sys, time\n"
            "from pathlib import Path\n"
            "out=Path(sys.argv[1]); out.mkdir(parents=True)\n"
            "(out/'processes.json').write_text(json.dumps({'runner':os.getpid(),"
            "'group':os.getpgrp()}))\n"
            "os.kill(os.getppid(), int(sys.argv[2]))\n"
            "time.sleep(30)\n"
        )
        return actual_supervision(
            [sys.executable, "-c", script, str(out), str(int(termination))], **options
        )

    monkeypatch.setattr(run_batch, "supervised_command", stub_command)
    args = Namespace(output_dir=tmp_path, attempts=2, config=tmp_path / "unused", timeout=2)
    started = time.monotonic()
    try:
        result = run_task({"task_id": "fixture", "question": "Offline fixture"}, 1, args)
        assert result["status"] == "unresolved"
        assert time.monotonic() - started < args.timeout, "runner inherited supervisor lifetime FD"
        markers = list((tmp_path / "task-001").glob("attempt-*/processes.json"))
        assert len(markers) == 2
        for marker in markers:
            _assert_process_stopped(json.loads(marker.read_text())["runner"])
    finally:
        for marker in (tmp_path / "task-001").glob("attempt-*/processes.json"):
            _kill_fixture_group(json.loads(marker.read_text())["group"])


@pytest.mark.skipif(os.name != "posix", reason="POSIX process-group ownership")
@pytest.mark.parametrize("completion", ["exit", "cancel", "timeout"])
def test_owned_group_cleanup_precedes_reaping_the_supervisor(monkeypatch, completion):
    from examples.basic.deep_search import run_batch

    calls = []
    cancellation = threading.Event()
    read_fd, write_fd = os.pipe()

    class Process:
        pid = 12345
        args = ["fixture"]

        def poll(self):
            raise AssertionError("poll would release the group leader PID before cleanup")

        def wait(self):
            assert calls == ["kill"]
            calls.append("wait")

    def kill(group, sig):
        assert group == Process.pid and sig == signal.SIGKILL
        calls.append("kill")

    monkeypatch.setattr(os, "killpg", kill)
    try:
        if completion == "exit":
            os.close(write_fd)
            write_fd = None
            run_batch._wait_for_attempt(Process(), 1, cancellation, lifetime_fd=read_fd)
        else:
            if completion == "cancel":
                cancellation.set()
            error = (
                concurrent.futures.CancelledError
                if completion == "cancel"
                else subprocess.TimeoutExpired
            )
            with pytest.raises(error):
                run_batch._wait_for_attempt(Process(), 0, cancellation, lifetime_fd=read_fd)
        assert calls == ["kill", "wait"]
    finally:
        os.close(read_fd)
        if write_fd is not None:
            os.close(write_fd)


@pytest.mark.skipif(os.name != "posix", reason="POSIX process-group ownership")
@pytest.mark.parametrize("completed,cancelled", [(True, False), (True, True), (False, True)])
def test_group_permission_error_requires_completion_and_preserves_cancellation(
    monkeypatch, completed, cancelled
):
    from examples.basic.deep_search import run_batch

    read_fd, write_fd = os.pipe()
    calls = []
    cancellation = threading.Event()

    class Process:
        pid = 12345
        args = ["fixture"]

        def poll(self):
            raise AssertionError("group leader must remain unreaped")

        def wait(self):
            calls.append("wait")

    def denied(*args):
        calls.append("kill")
        raise PermissionError("fixture group has no signalable members")

    monkeypatch.setattr(os, "killpg", denied)
    try:
        if completed:
            os.close(write_fd)
            write_fd = None
        if cancelled:
            cancellation.set()
            error = concurrent.futures.CancelledError if completed else PermissionError
            with pytest.raises(error):
                run_batch._wait_for_attempt(Process(), 1, cancellation, lifetime_fd=read_fd)
        else:
            run_batch._wait_for_attempt(Process(), 1, cancellation, lifetime_fd=read_fd)
        assert calls == ["kill", "wait"]
    finally:
        os.close(read_fd)
        if write_fd is not None:
            os.close(write_fd)


@pytest.mark.skipif(os.name != "posix", reason="POSIX process-group ownership")
@pytest.mark.parametrize("answer", ["42", "UNKNOWN"])
def test_between_attempt_cancellation_preserves_results_and_cannot_launch_retry(
    tmp_path, monkeypatch, answer
):
    from examples.basic.deep_search import run_batch

    cancellation = threading.Event()
    actual_supervision = run_batch.supervised_command
    actual_wait = run_batch._wait_for_attempt
    launched = []

    def stub_command(command, **options):
        out = Path(command[command.index("--output-dir") + 1])
        launched.append(out)
        script = (
            "import json, sys\n"
            "from pathlib import Path\n"
            "out = Path(sys.argv[1]); out.mkdir(parents=True)\n"
            "(out / 'result.json').write_text(json.dumps({'status':'completed',"
            "'answer':'FINAL ANSWER: ' + sys.argv[2]}))\n"
        )
        return actual_supervision([sys.executable, "-c", script, str(out), answer], **options)

    def cancel_after_exit(*args, **kwargs):
        actual_wait(*args, **kwargs)
        cancellation.set()

    monkeypatch.setattr(run_batch, "supervised_command", stub_command)
    monkeypatch.setattr(run_batch, "_wait_for_attempt", cancel_after_exit)
    args = Namespace(output_dir=tmp_path, attempts=2, config=tmp_path / "unused", timeout=5)
    task = {"task_id": "fixture", "question": "Offline fixture"}
    if answer == "UNKNOWN":
        with pytest.raises(concurrent.futures.CancelledError):
            run_task(task, 1, args, cancellation=cancellation)
    else:
        assert run_task(task, 1, args, cancellation=cancellation)["answer"] == answer
    assert len(launched) == 1
    assert not (tmp_path / "task-001/attempt-2").exists()
    assert json.loads((launched[0] / "result.json").read_text()) == {
        "status": "completed",
        "answer": "FINAL ANSWER: " + answer,
    }


@pytest.mark.skipif(os.name != "posix", reason="POSIX process-group ownership")
@pytest.mark.parametrize("completed", [False, True])
def test_timeout_retries_partial_json_and_preserves_completed_results(
    tmp_path, monkeypatch, completed
):
    from examples.basic.deep_search import run_batch

    actual_supervision = run_batch.supervised_command
    result = {"status": "completed", "answer": "FINAL ANSWER: 42"}
    launched = []

    def stub_command(command, **options):
        out = Path(command[command.index("--output-dir") + 1])
        launched.append(out)
        content = json.dumps(result) if completed or out.name == "attempt-2" else "{"
        script = (
            "import sys, time\n"
            "from pathlib import Path\n"
            "out = Path(sys.argv[1]); out.mkdir(parents=True)\n"
            "(out / 'result.json').write_text(sys.argv[2])\n"
            "if out.name == 'attempt-1': time.sleep(30)\n"
        )
        return actual_supervision([sys.executable, "-c", script, str(out), content], **options)

    monkeypatch.setattr(run_batch, "supervised_command", stub_command)
    args = Namespace(output_dir=tmp_path, attempts=2, config=tmp_path / "unused", timeout=1)
    assert (
        run_task({"task_id": "fixture", "question": "Offline fixture"}, 1, args)["answer"] == "42"
    )
    assert len(launched) == (1 if completed else 2)
    assert json.loads((tmp_path / "task-001/attempt-1/result.json").read_text()) == (
        result if completed else {"status": "timeout"}
    )
    interrupted = tmp_path / "task-001/attempt-1/result.before-timeout.json"
    if completed:
        assert not interrupted.exists()
    else:
        assert interrupted.read_text() == "{"


@pytest.mark.skipif(os.name != "posix", reason="POSIX process-group ownership")
@pytest.mark.parametrize(
    "content", ["{", "", "[]", '{"status":"completed","answer":42}', b"\xe7\x95"]
)
def test_resume_keeps_incomplete_attempt_files_and_runs_the_next_attempt(
    tmp_path, monkeypatch, content
):
    from examples.basic.deep_search import run_batch

    first = tmp_path / "task-001/attempt-1"
    first.mkdir(parents=True)
    original = content if isinstance(content, bytes) else content.encode("utf-8")
    (first / "result.json").write_bytes(original)
    (first / "events.jsonl").write_text("interrupted journal")
    actual_supervision = run_batch.supervised_command
    launched = []

    def stub_command(command, **options):
        out = Path(command[command.index("--output-dir") + 1])
        launched.append(out)
        script = (
            "from pathlib import Path; import sys; out=Path(sys.argv[1]); out.mkdir(); "
            "(out/'result.json').write_text(sys.argv[2])"
        )
        return actual_supervision(
            [
                sys.executable,
                "-c",
                script,
                str(out),
                json.dumps({"status": "completed", "answer": "FINAL ANSWER: 42"}),
            ],
            **options,
        )

    monkeypatch.setattr(run_batch, "supervised_command", stub_command)
    args = Namespace(output_dir=tmp_path, attempts=2, config=tmp_path / "unused", timeout=5)
    assert (
        run_task({"task_id": "fixture", "question": "Offline fixture"}, 1, args)["answer"] == "42"
    )
    assert [path.name for path in launched] == ["attempt-2"]
    assert (first / "result.json").read_bytes() == original
    assert (first / "events.jsonl").read_text() == "interrupted journal"


@pytest.mark.parametrize("error", [KeyboardInterrupt, RuntimeError])
def test_interrupted_submission_cancels_even_an_unregistered_active_future(
    tmp_path, monkeypatch, error
):
    from examples.basic.deep_search import run_batch

    started, finished, cancellation = threading.Event(), threading.Event(), threading.Event()

    def task(*args, cancellation):
        started.set()
        assert cancellation.wait(timeout=2)
        finished.set()

    class InterruptedPool(concurrent.futures.ThreadPoolExecutor):
        def submit(self, *args, **kwargs):
            super().submit(*args, **kwargs)
            assert started.wait(timeout=2)
            raise error("interrupted after submit, before registration")

    monkeypatch.setattr(run_batch, "run_task", task)
    monkeypatch.setattr(run_batch.concurrent.futures, "ThreadPoolExecutor", InterruptedPool)
    monkeypatch.setattr(sys, "argv", _batch_argv(tmp_path))
    with pytest.raises(error, match="before registration"):
        run_batch.main(cancellation=cancellation)
    assert cancellation.is_set()
    assert finished.is_set()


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


@pytest.mark.parametrize("answer", ["42", "北京"])
def test_completed_task_resumes_without_calling_model(tmp_path, answer):
    directory = tmp_path / "task-001" / "attempt-1"
    directory.mkdir(parents=True)
    (directory / "result.json").write_text(
        json.dumps(
            {
                "status": "completed",
                "answer": "Explanation\nFINAL ANSWER: " + answer,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    args = Namespace(output_dir=tmp_path, attempts=1)
    row = run_task({"task_id": "a", "question": "Question"}, 1, args)
    assert row["status"] == "completed"
    assert row["answer"] == answer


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
    from examples.basic.deep_search import run_batch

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
