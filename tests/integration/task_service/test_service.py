import json
import subprocess
import sys
import threading
import time

import pytest
import yaml

from alphaapollo.task_service.errors import RequestError
from alphaapollo.task_service.service import TaskService
from alphaapollo.task_service.storage import atomic_json


def install_profile(service):
    from .conftest import ROOT

    raw = yaml.safe_load((ROOT / "examples/basic/local_inference/workflow.yaml").read_text())
    service.profiles[("local", "tiny")] = {"recipe": raw}


def submission(**overrides):
    return {
        "project_id": "local",
        "profile_id": "tiny",
        "prompt": "2 + 3",
        "idempotency_key": "request-1",
        **overrides,
    }


def test_busy_idempotency_content_conflict_and_child_cleanup(service, monkeypatch):
    install_profile(service)
    launched = []
    original = subprocess.Popen

    def launch(args, **kwargs):
        assert args[1:4] == ["-I", "-m", "alphaapollo.task_service.tasks.worker"]
        process = original([sys.executable, "-c", "import time; time.sleep(30)"], **kwargs)
        launched.append(process)
        return process

    monkeypatch.setattr(subprocess, "Popen", launch)
    first, created = service.submit(submission())
    assert created and first["status"] == "running"
    repeated, created = service.submit(submission())
    assert not created and repeated["id"] == first["id"] and len(launched) == 1
    with pytest.raises(RequestError, match="different content"):
        service.submit(submission(prompt="changed"))
    with pytest.raises(RequestError, match="already active"):
        service.submit(submission(idempotency_key="request-2"))
    service.shutdown()
    assert launched[0].poll() is not None
    task = service.view(first["id"])
    assert task["status"] == "interrupted"
    assert [e["seq"] for e in task["events"]] == [1, 2, 3, 4]
    assert [e["state"] for e in task["events"]] == [
        "accepted",
        "running",
        "stop_requested",
        "interrupted",
    ]
    assert "not confirmed stopped" in task["failure"]["message"]


def test_restart_preserves_finished_history_and_never_replays(registry, tmp_path):
    state = tmp_path / "persisted"
    folder = state / "previous"
    folder.mkdir(parents=True)
    atomic_json(
        folder / "task.json",
        {
            "id": "previous",
            "project_id": "local",
            "status": "running",
            "events": [{"seq": 1, "state": "running"}],
            "worker_pid": 1,
        },
    )
    service = TaskService(registry, state)
    try:
        assert service.worker is None
        assert service.view("previous")["status"] == "interrupted"
        assert service.view("history-local-prior")["status"] == "completed"
        assert json.loads((folder / "task.json").read_text())["status"] == "interrupted"
    finally:
        service.shutdown()


def test_second_service_cannot_own_same_state(service, registry):
    with pytest.raises(ValueError, match="another workbench"):
        TaskService(registry, service.state)


@pytest.mark.parametrize(
    "changes",
    [
        {"prompt": ""},
        {"prompt": "x" * 4001},
        {"idempotency_key": "../escape"},
        {"prompt": 3},
        {"profile_id": "remote"},
        {"command": "echo"},
    ],
)
def test_preflight_rejects_before_child_or_task_directory(service, changes):
    install_profile(service)
    with pytest.raises(RequestError):
        service.submit(submission(**changes))
    assert not service.jobs and service.worker is None


def test_failed_worker_releases_admission(service, monkeypatch):
    install_profile(service)
    original = subprocess.Popen
    monkeypatch.setattr(
        subprocess,
        "Popen",
        lambda args, **kwargs: original([sys.executable, "-c", "raise SystemExit(4)"], **kwargs),
    )
    first, _ = service.submit(submission())
    deadline = time.monotonic() + 5
    while service.worker is not None and time.monotonic() < deadline:
        threading.Event().wait(0.02)
    assert service.view(first["id"])["status"] == "failed"
    second, created = service.submit(submission(idempotency_key="retry"))
    assert created and second["id"] != first["id"]


def test_post_launch_persistence_failure_reaps_child(service, monkeypatch):
    import alphaapollo.task_service.tasks.lifecycle as module

    install_profile(service)
    original_launch, original_write = subprocess.Popen, module.atomic_json
    children = []

    def launch(args, **kwargs):
        child = original_launch([sys.executable, "-c", "import time;time.sleep(30)"], **kwargs)
        children.append(child)
        return child

    def write(path, value):
        if path.name == "task.json" and value["status"] == "running":
            raise OSError("injected persistence failure")
        original_write(path, value)

    monkeypatch.setattr(subprocess, "Popen", launch)
    monkeypatch.setattr(module, "atomic_json", write)
    task, _ = service.submit(submission())
    assert task["status"] == "failed" and children[0].poll() is not None
    assert service.worker is None


def test_unknown_saved_state_is_visible_without_breaking_startup(registry, tmp_path):
    state = tmp_path / "bad-state"
    folder = state / "bad"
    folder.mkdir(parents=True)
    atomic_json(folder / "task.json", {"id": "bad", "project_id": "local", "status": "impossible"})
    service = TaskService(registry, state)
    try:
        assert service.view("bad")["failure"]["category"] == "record_invalid"
    finally:
        service.shutdown()


def test_terminal_persistence_failure_releases_child_and_stops_admission(service, monkeypatch):
    import alphaapollo.task_service.tasks.lifecycle as module

    install_profile(service)
    original_launch, original_write = subprocess.Popen, module.atomic_json
    monkeypatch.setattr(
        subprocess,
        "Popen",
        lambda args, **kwargs: original_launch(
            [sys.executable, "-c", "raise SystemExit(4)"], **kwargs
        ),
    )

    def write(path, value):
        if path.name == "task.json" and value["status"] == "failed":
            raise OSError("injected terminal persistence failure")
        original_write(path, value)

    monkeypatch.setattr(module, "atomic_json", write)
    task, _ = service.submit(submission())
    deadline = time.monotonic() + 5
    while service.worker is not None and time.monotonic() < deadline:
        threading.Event().wait(0.02)
    assert service.worker is None and service.closing
    assert service.view(task["id"])["failure"]["category"] == "persistence_failed"
