"""Docker CLI lifecycle doubles; no daemon or model is needed."""

import subprocess
import sys
import time
from types import SimpleNamespace

import pytest
from alphacore.execution.sandbox._podman.runner import PodmanResult

from alphaapollo.task_service.storage import atomic_json
from alphaapollo.task_service.tasks.control import TaskControl, operation_views
from alphaapollo.tool_execution.control import RunControl, StopRequested
from alphaapollo.tool_execution.sandbox import approved_python as sandbox
from alphaapollo.tool_execution.sandbox.approved_python import runtime as inspect_runtime

from .test_approved_python import IMAGE, python_executor, request  # noqa: F401
from .test_scoped import CONTEXT, decide


@pytest.mark.parametrize(
    "case",
    ["pre_stop", "after_create_stop", "deadline", "remaining", "rm_error", "rm_nonzero", "ok"],
)
def test_container_ownership_deadlines_and_cleanup(tmp_path, monkeypatch, case):
    control = TaskControl(tmp_path, time.monotonic() + 30)
    calls = []
    if case == "pre_stop":
        control.cancel()

    def runner(argv, **options):
        action = argv[1]
        calls.append((action, options))
        if action == "create":
            if case == "after_create_stop":
                control.cancel()
            if case == "deadline":
                control.deadline = time.monotonic() - 1
            if case == "remaining":
                control.deadline = time.monotonic() + 1
        if action == "start" and case.startswith("rm_"):
            control.cancel()
        if action == "rm":
            if case == "rm_error":
                raise OSError("Controlled daemon cleanup failure")
            if case == "rm_nonzero":
                return PodmanResult("", "Removal failed", 1)
        return PodmanResult("42\n" if action == "start" else "container", "", 0)

    monkeypatch.setattr(sandbox, "streaming_runner", runner)
    error = {
        "pre_stop": StopRequested,
        "after_create_stop": StopRequested,
        "deadline": TimeoutError,
        "rm_error": OSError,
        "rm_nonzero": RuntimeError,
    }.get(case)

    def execute():
        return sandbox.execute("print(42)", IMAGE, ["docker"], {}, control, 10, "owned")

    if error:
        with pytest.raises(error):
            execute()
    else:
        result = execute()
        assert result["stdout"] == "42\n" and result["container_removed"]
    assert bool(control.cleanup_errors) == case.startswith("rm_")
    actions = [call[0] for call in calls]
    if case == "pre_stop":
        assert not actions
    elif case in {"after_create_stop", "deadline"}:
        assert actions == ["create", "rm"]
    else:
        assert actions == ["create", "start", "rm"]
    if case == "remaining":
        assert 0 < calls[1][1]["timeout_seconds"] <= 1
        assert calls[2][1]["timeout_seconds"] == 5


def test_inspection_timeout_after_approval_invalidates_grant(python_executor, monkeypatch):  # noqa: F811
    executor, control, calls = python_executor
    responder = decide(control)
    assert executor.preflight(request(), CONTEXT) is None
    responder.join()
    # Exercise the real inspector with a controlled CLI timeout on revalidation.
    monkeypatch.setattr(sandbox, "runtime", inspect_runtime)
    monkeypatch.setattr(sandbox.shutil, "which", lambda _: "/fixture/docker")

    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired("docker", 5)

    monkeypatch.setattr(sandbox.subprocess, "run", timeout)
    error = executor.preflight(request(), CONTEXT)
    assert error.code == "python_unavailable" and "five seconds" in error.message
    assert not executor.grants and not calls
    assert operation_views(control.folder)[0]["state"] == "stale"


def test_runtime_inspection_uses_remaining_deadline(monkeypatch):
    monkeypatch.setattr(sandbox.shutil, "which", lambda _: "/fixture/docker")
    original_run = subprocess.run
    calls = []

    def stalled_inspection(argv, **kwargs):
        calls.append(kwargs["timeout"])
        return original_run([sys.executable, "-c", "import time; time.sleep(2)"], **kwargs)

    monkeypatch.setattr(subprocess, "run", stalled_inspection)
    started = time.monotonic()
    with pytest.raises(TimeoutError, match="deadline expired"):
        inspect_runtime(IMAGE, control=RunControl(timeout_s=0.15))
    assert time.monotonic() - started < 1
    assert len(calls) == 1 and 0 < calls[0] <= 0.15


def test_worker_does_not_certify_cleanup_when_cancelled_removal_fails(tmp_path, monkeypatch):
    import alphaapollo.task_service.tasks.worker as worker

    control = TaskControl(tmp_path, time.monotonic() + 30)
    atomic_json(
        tmp_path / "request.json",
        {
            "id": "cleanup-failure",
            "prompt": "Synthetic",
            "recipe": {
                "runtimes": {
                    "solver": {
                        "options": {
                            "backend": {
                                "options": {"local_profile": {"limits": {"experiment_s": 30}}}
                            }
                        }
                    }
                }
            },
        },
    )

    def runner(argv, **options):
        if argv[1] == "start":
            control.cancel()
        if argv[1] == "rm":
            raise OSError("Controlled removal failure")
        return PodmanResult("", "", 0)

    monkeypatch.setattr(sandbox, "streaming_runner", runner)
    monkeypatch.setattr(worker, "TaskControl", lambda *_: control)
    monkeypatch.setattr(worker, "supports_boundary", lambda _: False)
    monkeypatch.setattr(worker, "parse_run_config", lambda value: value)
    monkeypatch.setattr(
        worker,
        "run_workflow",
        lambda *a, **kw: sandbox.execute("print(1)", IMAGE, ["docker"], {}, control, 10, "owned"),
    )
    monkeypatch.setattr(
        worker, "threading", SimpleNamespace(Thread=lambda **_: SimpleNamespace(start=lambda: None))
    )
    monkeypatch.setattr(worker, "signal", SimpleNamespace(SIGTERM=15, signal=lambda *_: None))
    monkeypatch.setattr(sys, "argv", ["worker", str(tmp_path), "1"])
    assert worker.main() == 1
    assert control.cleanup_errors and (tmp_path / "failure.json").exists()
    assert not (tmp_path / "stopped.json").exists()
