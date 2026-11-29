"""Backend containment, approval races and real owned-process cleanup."""

import hashlib
import json
import signal
import sys
import threading
import time

import pytest
from alphacore.execution.sandbox._podman.runner import streaming_runner

from alphaapollo.task_service.errors import RequestError
from alphaapollo.task_service.service import TaskService
from alphaapollo.task_service.storage import atomic_json
from alphaapollo.task_service.tasks.control import TaskControl, operation_views
from alphaapollo.tool_execution.control import RunControl, StopRequested
from alphaapollo.tool_execution.tools.base import ExecutionContext, ToolRequest
from alphaapollo.tool_execution.tools.scoped import ScopedWorkspaceExecutor


@pytest.fixture
def workspace(tmp_path):
    root = tmp_path.resolve() / "workspace"
    root.mkdir()
    contents = {
        "settings.json": '{"multiplier": 1}\n',
        "test_project.py": "import json\nfrom pathlib import Path\n"
        'assert json.loads(Path("settings.json").read_text())["multiplier"] == 7\n'
        'print("PASS existing test")\n',
    }
    for name, text in contents.items():
        (root / name).write_text(text)
    hashes = {name: hashlib.sha256(text.encode()).hexdigest() for name, text in contents.items()}
    folder = tmp_path / "task"
    folder.mkdir()
    control = TaskControl(folder, time.monotonic() + 5)
    executor = ScopedWorkspaceExecutor(
        str(root), hashes, "settings.json", "test_project.py", control
    )
    yield root, executor, control
    executor.close()


def edit(call="edit-1", **changes):
    return ToolRequest(
        call, "edit", {"path": "settings.json", "oldText": "1", "newText": "7", **changes}
    )


CONTEXT = ExecutionContext("task-session", branch_id="attempt-1")


def decide(control, decision="allow", change=None):
    def decision_worker():
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            pending = [r for r in operation_views(control.folder) if r["state"] == "pending"]
            if pending:
                record = pending[0]
                if change:
                    change()
                atomic_json(
                    control.operations / (record["id"] + ".decision.json"),
                    {"id": record["id"], "decision": decision},
                )
                return
            time.sleep(0.005)

    thread = threading.Thread(target=decision_worker)
    thread.start()
    return thread


def test_approved_patch_then_actual_test_and_no_replay(workspace):
    root, executor, control = workspace
    responder = decide(control)
    assert executor.preflight(edit(), CONTEXT) is None
    response = executor.execute(edit(), CONTEXT)
    responder.join()
    assert response.exit_code == 0
    assert json.loads((root / "settings.json").read_text()) == {"multiplier": 7}
    assert executor.preflight(edit(), CONTEXT).code == "duplicate_call"
    responder = decide(control)
    result = executor.execute(
        ToolRequest("test-1", "run_tests", {"command": "project_tests"}), CONTEXT
    )
    responder.join()
    assert result.exit_code == 0 and "PASS existing test" in result.stdout
    records = operation_views(control.folder)
    assert len(records) == 2 and all(r["state"] == "completed" for r in records)
    test = next(r for r in records if r["proposal"]["tool"] == "run_tests")
    assert test["result"]["process_returncode"] == 0
    assert test["result"]["descendant_cleanup"] == "unknown"
    assert control.cleanup_unknown
    assert test["proposal"]["context"]["branch_id"] == "attempt-1"


def test_stop_receipt_does_not_certify_native_descendant_cleanup(tmp_path, monkeypatch):
    import os
    from types import SimpleNamespace

    import alphaapollo.task_service.tasks.worker as worker

    root, folder = tmp_path / "workspace", tmp_path / "task"
    root.mkdir()
    folder.mkdir()
    release, late = tmp_path / "release-child", tmp_path / "late-write"
    script = (
        "import os, time\nfrom pathlib import Path\n"
        "if os.fork() == 0:\n"
        " deadline = time.monotonic() + 5\n"
        f" while not Path({str(release)!r}).exists() and time.monotonic() < deadline:\n"
        "  time.sleep(.01)\n"
        f" if Path({str(release)!r}).exists():\n"
        f"  Path({str(late)!r}).write_text(str(time.monotonic()))\n"
        " os._exit(0)\nos._exit(0)\n"
    )
    contents = {"settings.json": '{"multiplier": 1}\n', "test_project.py": script}
    for name, body in contents.items():
        (root / name).write_text(body)
    revisions = {name: hashlib.sha256(body.encode()).hexdigest() for name, body in contents.items()}
    control = TaskControl(folder, time.monotonic() + 10)
    atomic_json(
        folder / "request.json",
        {
            "id": folder.name,
            "attempt": "controlled-cleanup",
            "prompt": "Synthetic cleanup fault",
            "recipe": {
                "runtimes": {
                    "solver": {
                        "options": {
                            "backend": {
                                "options": {"local_profile": {"limits": {"experiment_s": 10}}}
                            }
                        }
                    }
                }
            },
        },
    )

    def controlled_workflow(_config, **options):
        assert options["execution_control"] is control
        executor = ScopedWorkspaceExecutor(
            str(root), revisions, "settings.json", "test_project.py", control
        )
        try:
            result = executor.execute(
                ToolRequest("test-1", "run_tests", {"command": "project_tests"}), CONTEXT
            )
            assert result.exit_code == 0
            assert not control.cleanup_errors
            control.cancel()
            control.check()
        finally:
            executor.close()

    monkeypatch.setattr(worker, "TaskControl", lambda *_: control)
    monkeypatch.setattr(worker, "supports_boundary", lambda _: False)
    monkeypatch.setattr(worker, "parse_run_config", lambda value: value)
    monkeypatch.setattr(worker, "run_workflow", controlled_workflow)
    monkeypatch.setattr(
        worker, "threading", SimpleNamespace(Thread=lambda **_: SimpleNamespace(start=lambda: None))
    )
    monkeypatch.setattr(
        worker, "signal", SimpleNamespace(SIGTERM=signal.SIGTERM, signal=lambda *_: None)
    )
    monkeypatch.setattr(sys, "argv", ["worker", str(folder), str(os.getppid())])
    responder = decide(control)
    try:
        assert worker.main() == 130
        receipt = json.loads((folder / "stopped.json").read_text())
        receipt_at = time.monotonic()
        assert receipt["client_dispatch"] == "confirmed_stopped"
        assert receipt["owned_tool_cleanup"] == "unknown"
        assert receipt["backend_outcome"] == "unknown"
        assert not late.exists()
        release.touch()
        deadline = time.monotonic() + 3
        while not late.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert float(late.read_text()) > receipt_at
    finally:
        release.touch()
        responder.join(timeout=4)
        deadline = time.monotonic() + 6
        while not late.exists() and time.monotonic() < deadline:
            time.sleep(0.01)


@pytest.mark.parametrize("ambiguous", [False, True])
def test_restart_after_actual_write_counts_effect_once(workspace, registry, monkeypatch, ambiguous):
    """Real policy/tool/write with injected process-loss window; no model claim."""
    import os

    root, executor, control = workspace
    counter = control.folder / "effect-count.json"
    original_replace = os.replace
    count = 0

    def counted_replace(source, target, **kwargs):
        nonlocal count
        original_replace(source, target, **kwargs)
        if target == "settings.json":
            count += 1
            atomic_json(counter, {"applied": count})
            if ambiguous:
                # BaseException models loss before the executor can write a receipt.
                raise KeyboardInterrupt("injected crash after effect")

    monkeypatch.setattr(os, "replace", counted_replace)
    responder = decide(control)
    if ambiguous:
        with pytest.raises(KeyboardInterrupt):
            executor.execute(edit(), CONTEXT)
    else:
        assert executor.execute(edit(), CONTEXT).exit_code == 0
    responder.join()
    executor.close()
    atomic_json(
        control.folder / "task.json",
        {
            "id": control.folder.name,
            "project_id": "local",
            "status": "running",
            "events": [{"seq": 1, "state": "running"}],
            "ownership_version": 1,
            "attempt": "write-fixture",
            "config_digest": "fixture",
        },
    )
    service = TaskService(registry, control.folder.parent)
    try:
        view = service.view(control.folder.name)
        assert view["status"] == "interrupted"
        assert view["operations"][0]["state"] == ("uncertain" if ambiguous else "completed")
        with pytest.raises(RequestError, match="reconciliation"):
            service.continue_task(control.folder.name, {"idempotency_key": "retry"}, resume=False)
        assert json.loads(counter.read_text()) == {"applied": 1}
        assert json.loads((root / "settings.json").read_text())["multiplier"] == 7
    finally:
        service.shutdown()


def test_denial_cannot_write_or_spawn(workspace, monkeypatch):
    root, executor, control = workspace
    monkeypatch.setattr(
        "alphaapollo.tool_execution.tools.scoped.streaming_runner",
        lambda *a, **k: pytest.fail("unauthorized spawn"),
    )
    before = (root / "settings.json").read_bytes()
    responder = decide(control, "deny")
    error = executor.preflight(edit(), CONTEXT)
    responder.join()
    assert error.code == "permission_denied"
    assert (root / "settings.json").read_bytes() == before
    assert operation_views(control.folder)[0]["state"] == "denied"


@pytest.mark.parametrize(
    "changes",
    [
        {"path": "../canary"},
        {"path": "/etc/passwd"},
        {"path": "test_project.py"},
        {"newText": "__import__('os')"},
        {"newText": "1001"},
        {"newText": "true"},
    ],
)
def test_direct_executor_rejects_escape_and_executable_edits(workspace, changes):
    root, executor, control = workspace
    before = (root / "settings.json").read_bytes()
    assert executor.execute(edit(**changes), CONTEXT).exit_code != 0
    assert (root / "settings.json").read_bytes() == before
    assert operation_views(control.folder) == []


def test_direct_executor_requires_approval_and_rejects_commands(workspace):
    _, executor, control = workspace
    executor.control = None
    assert executor.preflight(edit(), CONTEXT).code == "approval_required"
    assert (
        executor.execute(ToolRequest("evil", "run_tests", {"command": "sh"}), CONTEXT).exit_code
        != 0
    )
    assert not operation_views(control.folder)


@pytest.mark.parametrize("change_kind", ["revision", "symlink", "test_revision"])
def test_approval_becomes_stale_while_waiting(workspace, change_kind):
    root, executor, control = workspace

    def change():
        if change_kind == "revision":
            (root / "settings.json").write_text('{"multiplier": 3}\n')
        elif change_kind == "test_revision":
            (root / "test_project.py").write_text('print("changed")')
        else:
            target = root.parent / "canary"
            target.write_text('{"multiplier": 1}\n')
            (root / "settings.json").unlink()
            (root / "settings.json").symlink_to(target)

    responder = decide(control, change=change)
    error = executor.preflight(edit(), CONTEXT)
    responder.join()
    assert error.code == "stale_or_invalid_action"
    assert operation_views(control.folder)[0]["state"] == "stale"


def test_changed_arguments_or_session_cannot_reuse_grant(workspace):
    _, executor, control = workspace
    responder = decide(control)
    assert executor.preflight(edit(), CONTEXT) is None
    responder.join()
    assert executor.preflight(edit(), ExecutionContext("other")).code == "session_mismatch"
    assert executor.preflight(edit(newText="8"), CONTEXT).code == "stale_or_invalid_action"


def test_stop_pending_approval_prevents_write(workspace):
    root, executor, control = workspace
    thread = threading.Timer(0.05, lambda: atomic_json(control.folder / "stop.json", {}))
    thread.start()
    with pytest.raises(StopRequested):
        executor.preflight(edit(), CONTEXT)
    thread.join()
    assert json.loads((root / "settings.json").read_text())["multiplier"] == 1
    assert operation_views(control.folder)[0]["state"] == "denied"


def test_group_stop_kills_term_ignoring_descendant(tmp_path):
    pid_file = tmp_path / "child.pid"
    script = (
        "import os,signal,time\n"
        "pid=os.fork()\n"
        "if pid == 0:\n"
        " signal.signal(signal.SIGTERM,signal.SIG_IGN)\n"
        f" open({str(pid_file)!r},'w').write(str(os.getpid()))\n"
        " while True: time.sleep(.1)\n"
        "while True: time.sleep(.1)\n"
    )
    control = RunControl()

    def cancel():
        end = time.monotonic() + 3
        while not pid_file.exists() and time.monotonic() < end:
            time.sleep(0.01)
        control.cancel()

    thread = threading.Thread(target=cancel)
    thread.start()
    result = streaming_runner(
        [sys.executable, "-c", script], cancellation=control, timeout_seconds=5
    )
    thread.join()
    assert result.cancelled and result.exit_code == 130
    assert result.process_returncode in {-signal.SIGTERM, -signal.SIGKILL}
    pid = int(pid_file.read_text())
    # A dead child can briefly remain as a zombie until the OS reaps it.
    import subprocess

    status = subprocess.run(
        ["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True
    ).stdout.strip()
    assert not status or status.startswith("Z")
    for path in (result.stdout_capture_path, result.stderr_capture_path):
        if path:
            path.unlink(missing_ok=True)


def test_output_budget_and_timeout_stop_owned_process():
    for script, options, expected in [
        (
            'import time; print("x" * 8192, flush=True); time.sleep(20)',
            {"max_capture_bytes": 1024, "timeout_seconds": 2},
            "output_limit_exceeded",
        ),
        ("import time; time.sleep(20)", {"timeout_seconds": 0.05}, "timed_out"),
    ]:
        result = streaming_runner([sys.executable, "-c", script], **options)
        assert getattr(result, expected)
        assert result.process_returncode in {-signal.SIGTERM, -signal.SIGKILL}
        assert len(result.stdout.encode()) <= 1024
        for path in (result.stdout_capture_path, result.stderr_capture_path):
            if path:
                path.unlink(missing_ok=True)


def test_stop_approved_scoped_process_preserves_failed_receipt(tmp_path):
    import subprocess

    root = tmp_path.resolve() / "workspace"
    root.mkdir()
    folder = tmp_path.resolve() / "task"
    folder.mkdir()
    marker = folder / "child.pid"
    script = (
        "import os, signal, time\n"
        "deadline = time.monotonic() + 6\n"
        'print("slow fixture started", flush=True)\n'
        "pid = os.fork()\n"
        "if pid == 0:\n"
        " signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        f" open({str(marker)!r}, 'w').write(str(os.getpid()))\n"
        "while time.monotonic() < deadline: time.sleep(.01)\n"
    )
    contents = {"settings.json": '{"multiplier": 1}\n', "test_project.py": script}
    for name, body in contents.items():
        (root / name).write_text(body)
    revisions = {name: hashlib.sha256(body.encode()).hexdigest() for name, body in contents.items()}
    control = TaskControl(folder, time.monotonic() + 10)
    executor = ScopedWorkspaceExecutor(
        str(root), revisions, "settings.json", "test_project.py", control
    )
    request = ToolRequest("slow-test", "run_tests", {"command": "project_tests"})
    responder = decide(control)

    def cancel():
        end = time.monotonic() + 3
        while not marker.exists() and time.monotonic() < end:
            time.sleep(0.01)
        control.cancel()

    canceller = threading.Thread(target=cancel)
    try:
        assert executor.preflight(request, CONTEXT) is None
        responder.join(timeout=4)
        assert operation_views(folder)[0]["state"] == "approved"
        assert not marker.exists()
        canceller.start()
        start = time.monotonic()
        with pytest.raises(StopRequested):
            executor.execute(request, CONTEXT)
        assert time.monotonic() - start < 3
        canceller.join(timeout=4)
        record = operation_views(folder)[0]
        assert record["state"] == "failed"
        result = record["result"]
        assert result["cancelled"] and not result["timed_out"]
        assert result["exit_code"] == 130
        assert result["process_returncode"] in {-signal.SIGTERM, -signal.SIGKILL}
        assert "slow fixture started" in result["stdout"]
        assert not control.cleanup_errors
        status = subprocess.run(
            ["/bin/ps", "-o", "stat=", "-p", marker.read_text()],
            capture_output=True,
            text=True,
            timeout=1,
        )
        assert status.returncode in {0, 1} and not status.stderr
        assert not status.stdout.strip() or status.stdout.strip().startswith("Z")
    finally:
        control.cancel()
        responder.join(timeout=4)
        if canceller.ident is not None:
            canceller.join(timeout=4)
        executor.close()


def test_already_stopped_does_not_spawn(monkeypatch):
    control = RunControl()
    control.cancel()
    monkeypatch.setattr(
        "alphacore.execution.sandbox._podman.runner.subprocess.Popen",
        lambda *a, **k: pytest.fail("spawn after stop"),
    )
    result = streaming_runner([sys.executable, "-c", "pass"], cancellation=control)
    assert result.cancelled and result.process_pid is None


@pytest.mark.parametrize("rows", ["123 Z\n", "123 S\n", "", "malformed\n"])
def test_darwin_zombie_workaround_requires_positive_evidence(monkeypatch, rows):
    from types import SimpleNamespace

    import alphacore.execution.process_group as groups

    monkeypatch.setattr(groups.sys, "platform", "darwin")
    monkeypatch.setattr(groups.os, "getpgid", lambda pid: pid)
    monkeypatch.setattr(groups.time, "sleep", lambda _: None)

    def signal_group(group, sig):
        if sig == 9:
            raise PermissionError("Darwin group signal")

    monkeypatch.setattr(groups.os, "killpg", signal_group)
    monkeypatch.setattr(groups.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=rows))
    if rows == "123 Z\n":
        groups.stop_process_group(SimpleNamespace(pid=123))
    else:
        with pytest.raises(PermissionError):
            groups.stop_process_group(SimpleNamespace(pid=123))
