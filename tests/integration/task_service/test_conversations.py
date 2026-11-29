"""Canonical-history and durable pending-input contracts; controlled providers only."""

import copy
import json
import subprocess
import sys
import time

import pytest
from alphacore.generation.base import BackendCapabilities, GenerationBackend, GenerationResponse

import alphaapollo.workflows.setup.runtime as runtime
from alphaapollo.task_service.conversations.history import (
    bound_history,
    completed_history,
    validate_history,
)
from alphaapollo.task_service.errors import RequestError
from alphaapollo.task_service.service import TaskService
from alphaapollo.task_service.storage import atomic_json, read_json
from alphaapollo.task_service.tasks.control import TaskControl
from alphaapollo.task_service.tasks.recovery import binding
from alphaapollo.workflows import WorkflowInput, run_workflow
from alphaapollo.workflows.config import config_digest, parse_run_config

from .test_recovery import boundary  # noqa: F401 — shared real-tool fixture


def test_conversation_capacity_rejects_invisible_creation_and_branch(conversation):
    store, _, _ = conversation
    for index in range(99):
        store.create(
            {"id": f"c{index:03}", "title": "Public", "project_id": "local", "profile_id": "read"}
        )
    assert len(store.inventory()["conversations"]) == 100
    # Idempotent retries remain readable at capacity.
    assert (
        store.create(
            {"id": "c000", "title": "Public", "project_id": "local", "profile_id": "read"}
        )["id"]
        == "c000"
    )
    with pytest.raises(RequestError, match="100"):
        store.create(
            {"id": "overflow", "title": "Public", "project_id": "local", "profile_id": "read"}
        )
    with pytest.raises(RequestError, match="100"):
        store.mutate("a", "branch", {"id": "overflow", "task_id": "first", "title": "Branch"})
    assert not (store.root / "overflow.json").exists()
    legacy = {**store.read("c000"), "id": "z-legacy"}
    store.save(legacy)
    assert store.inventory()["notices"]
    assert store.read("z-legacy")["id"] == "z-legacy"


def test_inventory_exposes_saved_creation_time_without_inventing_legacy_dates(conversation):
    store, _, _ = conversation
    saved = store.read("a")
    assert store.inventory()["conversations"][0]["created_at"] == saved["created_at"]
    saved.pop("created_at")
    store.save(saved)
    assert store.inventory()["conversations"][0]["created_at"] is None
    assert "created_at" not in store.read("a")


@pytest.mark.parametrize("field", ["title", "parent"])
@pytest.mark.parametrize("malformation", ["missing", "wrong_type"])
def test_malformed_saved_conversation_does_not_break_inventory(conversation, field, malformation):
    from alphaapollo.task_service.api import read_resource

    store, _, _ = conversation
    damaged = {**store.read("a"), "id": "damaged"}
    if malformation == "missing":
        del damaged[field]
    else:
        damaged[field] = 123
    store.save(damaged)
    path = store.root / "damaged.json"
    before = path.read_bytes()

    response = read_resource(store.service, "/api/v1/conversations")
    assert response.status == 200
    assert [item["id"] for item in response.body["conversations"]] == ["a"]
    assert response.body["notices"]
    with pytest.raises(RequestError) as error:
        read_resource(store.service, "/api/v1/conversations/damaged")
    assert error.value.code == "conversation_invalid"
    assert error.value.status == 409
    assert path.read_bytes() == before


@pytest.fixture
def conversation(service, request, monkeypatch):
    _, raw, _, observed = request.getfixturevalue("boundary")
    service.profiles[("local", "read")] = {"recipe": raw}
    store = service.conversations
    initial = store.create(
        {"id": "a", "title": "First", "project_id": "local", "profile_id": "read"}
    )
    folder = service.state / "first"
    folder.mkdir()
    recipe = copy.deepcopy(raw)
    recipe["output"]["directory"] = str(folder / "run")
    control = TaskControl(folder, time.monotonic() + 30)
    run_workflow(
        parse_run_config(recipe),
        inputs=[WorkflowInput("first", "Read notes.txt")],
        execution_control=control,
    )
    identity = binding(recipe, "")
    ancestry = {
        "kind": "conversation",
        "conversation_id": "a",
        "message_id": "initial",
        "binding": identity,
    }
    job = {
        "id": "first",
        "status": "completed",
        "project_id": "local",
        "profile_id": "read",
        "prompt": "Read notes.txt",
        "title": "Read notes.txt",
        "events": [{"seq": 1, "state": "completed"}],
        "config_digest": config_digest(parse_run_config(recipe)),
        "ancestry": ancestry,
    }
    atomic_json(folder / "task.json", job)
    atomic_json(
        folder / "request.json",
        {"recipe": recipe, "prompt": "Read notes.txt", "conversation": ancestry},
    )
    service.jobs["first"] = job
    initial["inputs"] = [
        {
            "id": "initial",
            "prompt": "Read notes.txt",
            "mode": "followup",
            "head": None,
            "state": "queued",
        }
    ]
    initial.pop("tasks")
    initial.pop("workspace_notice")
    store.save(initial)
    return store, raw, observed


@pytest.mark.parametrize("answer_only", [False, True])
def test_followup_uses_exact_committed_tool_context_and_new_user_once(
    conversation, monkeypatch, answer_only
):
    store, raw, observed = conversation
    saved = completed_history(store.service.state / "first")
    assert saved["messages"][-1]["role"] == "assistant"
    tools = [m for m in saved["messages"] if m["role"] == "tool"]
    assert tools and "CEDAR-7351" in tools[0]["content"]
    received = []

    class Followup(GenerationBackend):
        capabilities = BackendCapabilities(False, False, True, "remote_engine")

        def _generate_batch(self, requests):
            received.extend(requests)
            return [
                GenerationResponse(
                    request_id=r.request_id,
                    group_id=r.group_id,
                    sample_id=r.sample_id,
                    content="CEDAR-7351",
                    finish_reason="stop",
                )
                for r in requests
            ]

    monkeypatch.setattr(runtime, "_build_backend", lambda *a, **k: Followup())
    recipe = copy.deepcopy(raw)
    folder = store.service.state / "followup"
    folder.mkdir()
    recipe["output"]["directory"] = str(folder / "run")
    control = TaskControl(folder, time.monotonic() + 30)
    control.history = validate_history(store.service.state, saved, recipe)
    control.answer_from_history = answer_only
    run_workflow(
        parse_run_config(recipe),
        inputs=[WorkflowInput("followup", "Repeat that token only")],
        execution_control=control,
    )
    assert list(received[0].messages) == saved["messages"] + [
        {"role": "user", "content": "Repeat that token only"}
    ]
    assert bool(received[0].tools) is not answer_only
    assert len(received) == 1 and len(observed) == 3  # No old read replay.


@pytest.mark.parametrize(
    "action",
    [
        "<python_code>print(1)</python_code>",
        {"tool_calls": [{"id": "x", "function": {"name": "read", "arguments": "{}"}}]},
    ],
)
def test_history_answer_refuses_tool_ingress(conversation, action):
    store, _, _ = conversation
    control = TaskControl(store.service.state, time.monotonic() + 30)
    control.answer_from_history = True
    with pytest.raises(ValueError, match="no new tool"):
        control.validate_action(action)


def queue(store, identity="a", message="next", mode="followup"):
    ids = store.tasks(store.read(identity))
    return store.mutate(
        identity,
        "input",
        {
            "id": message,
            "prompt": "Repeat that token only",
            "mode": mode,
            "head": ids[-1] if ids else None,
        },
    )


def test_branch_is_frozen_prefix_and_independent_input_identity(conversation):
    store, _, _ = conversation
    before = read_json(store.root, "a.json")
    child = store.mutate("a", "branch", {"id": "b", "task_id": "first", "title": "Alternative"})
    assert child["parent"]["conversation_id"] == "a"
    assert child["parent"]["task_id"] == "first"
    assert child["parent"]["sha256"] == completed_history(store.service.state / "first")["sha256"]
    assert child["ancestors"] == ["first"] and child["inputs"] == []
    queue(store, "b")
    assert read_json(store.root, "a.json") == before
    store.create(
        {"id": "isolated", "title": "Separate", "project_id": "local", "profile_id": "read"}
    )
    assert store.view(store.read("isolated"))["tasks"] == []


def test_pending_survives_restart_without_dispatch_and_can_be_removed(
    conversation, registry, monkeypatch
):
    store, raw, _ = conversation
    queue(store)
    state = store.service.state
    store.service.lock_file.close()
    monkeypatch.setattr("subprocess.Popen", lambda *a, **k: pytest.fail("unexpected dispatch"))
    # Test registry has no profiles; install before reading this optional index.
    restarted = TaskService(registry, state)
    restarted.profiles[("local", "read")] = {"recipe": raw}
    try:
        view = restarted.conversations.view(restarted.conversations.read("a"))
        assert view["inputs"][-1]["state"] == "queued"
        assert restarted.worker is None
        removed = restarted.conversations.mutate("a", "remove", {"id": "next"})
        assert removed["inputs"][-1]["state"] == "removed"
        with pytest.raises(RequestError, match="Removed"):
            restarted.conversations.mutate("a", "apply", {"id": "next"})
    finally:
        restarted.shutdown()


def test_apply_lost_acknowledgement_discovers_task_once(conversation, monkeypatch):
    store, _, _ = conversation
    queue(store)
    launches = []

    def lost_ack(request, *, ancestry):
        launches.append(request)
        job = copy.deepcopy(store.service.jobs["first"])
        job.update(id="child", status="running", ancestry=ancestry)
        (store.service.state / "child").mkdir()
        atomic_json(store.service.state / "child/task.json", job)
        store.service.jobs["child"] = job
        raise OSError("lost acknowledgement")

    monkeypatch.setattr(store.service, "submit", lost_ack)
    with pytest.raises(OSError):
        store.mutate("a", "apply", {"id": "next"})
    repeated = store.mutate("a", "apply", {"id": "next"})
    assert len(launches) == 1 and repeated["inputs"][-1]["task_id"] == "child"
    with pytest.raises(RequestError, match="already started"):
        store.mutate("a", "remove", {"id": "next"})


def test_active_input_is_held_and_steering_only_requests_stop(conversation, monkeypatch):
    store, _, _ = conversation
    job = store.service.jobs["first"]
    job["status"] = "running"
    store.service.worker = object()  # Controlled slow worker; no live server.
    stops = []
    monkeypatch.setattr(store.service, "stop", lambda task: stops.append(task))
    monkeypatch.setattr(store.service, "submit", lambda *a, **k: pytest.fail("early dispatch"))
    try:
        queue(store, mode="steer")
        assert stops == ["first"]
        with pytest.raises(RequestError, match="settle"):
            store.mutate("a", "apply", {"id": "next"})
        assert store.view(store.read("a"))["inputs"][-1]["state"] == "queued"
    finally:
        store.service.worker = None
        job["status"] = "completed"


def test_workspace_change_and_corrupt_history_refuse_before_dispatch(conversation, monkeypatch):
    store, raw, _ = conversation
    queue(store)
    monkeypatch.setattr(store.service, "submit", lambda *a, **k: pytest.fail("invalid dispatch"))
    from pathlib import Path

    (Path(raw["environment"]["options"]["workspace_root"]) / "notes.txt").write_text("changed")
    with pytest.raises(RequestError):
        store.mutate("a", "apply", {"id": "next"})
    assert store.view(store.read("a"))["inputs"][-1]["state"] == "queued"


def test_history_bound_refuses_without_trimming():
    with pytest.raises(ValueError, match="6,000"):
        bound_history([], "x" * 6000)
    with pytest.raises(ValueError, match="16 messages"):
        bound_history([{"role": "user", "content": "x"}] * 16, "x")


@pytest.mark.parametrize(
    "field,value", [("agent_trajectory_schema_version", 999), ("task_id", "foreign")]
)
def test_noncanonical_history_is_refused(conversation, field, value):
    store, _, _ = conversation
    path = store.service.state / "first/run/trajectories.jsonl"
    data = json.loads(path.read_text())
    data[field] = value
    path.write_text(json.dumps(data) + "\n")
    with pytest.raises(ValueError):
        completed_history(path.parent.parent)


def test_branch_pins_digest_and_message_ids_are_conversation_scoped(conversation):
    store, _, _ = conversation
    store.mutate("a", "branch", {"id": "b", "task_id": "first", "title": "Branch"})
    queued = queue(store, "b", message="initial")
    assert queued["inputs"][0]["state"] == "queued"
    path = store.service.state / "first/run/trajectories.jsonl"
    data = json.loads(path.read_text())
    data["metadata"]["changed"] = True
    path.write_text(json.dumps(data) + "\n")
    with pytest.raises(RequestError, match="changed"):
        store.mutate("b", "apply", {"id": "initial"})


def test_steering_retry_requests_stop_and_preserves_goal(conversation, monkeypatch):
    store, _, _ = conversation
    job = store.service.jobs["first"]
    job["status"] = "running"
    store.service.worker = object()
    stops = []
    monkeypatch.setattr(store.service, "stop", lambda task: stops.append(task))
    try:
        queue(store, mode="steer")
        queue(store, mode="steer")
        assert stops == ["first", "first"]
        job["status"] = "stopped"
        store.service.worker = None
        launches = []
        monkeypatch.setattr(
            store.service, "submit", lambda request, **kwargs: launches.append(request)
        )
        store.mutate("a", "apply", {"id": "next"})
        assert launches[0]["prompt"].startswith("Read notes.txt\n\n")
        assert "Repeat that token only" in launches[0]["prompt"]
        assert store.service.recovery("first")["new_attempt"] is False
        with pytest.raises(RequestError, match="conversation"):
            store.service.continue_task("first", {"idempotency_key": "retry"}, resume=False)
    finally:
        store.service.worker = None
        job["status"] = "completed"


def test_controlled_slow_worker_holds_followup_until_stop_settles(conversation, monkeypatch):
    store, _, _ = conversation
    original = subprocess.Popen
    children = []
    code = """
import json, pathlib, sys, time
folder = pathlib.Path(sys.argv[1])
deadline = time.monotonic() + 10
while not (folder / 'stop.json').exists() and time.monotonic() < deadline:
    time.sleep(.02)
(folder / 'stopped.json').write_text(json.dumps({
    'client_dispatch':'confirmed_stopped', 'owned_tool_cleanup':'confirmed',
    'backend_outcome':'unknown'}))
raise SystemExit(130)
"""

    def launch(args, **kwargs):
        if args[1:4] != ["-I", "-m", "alphaapollo.task_service.tasks.worker"]:
            return original(args, **kwargs)
        child = original([sys.executable, "-c", code, args[4]], **kwargs)
        children.append(child)
        return child

    monkeypatch.setattr(subprocess, "Popen", launch)
    queue(store, message="slow")
    started = store.mutate("a", "apply", {"id": "slow"})
    head = started["tasks"][-1]["id"]
    queue(store, message="held")
    with pytest.raises(RequestError, match="settle"):
        store.mutate("a", "apply", {"id": "held"})
    assert len(children) == 1
    store.mutate("a", "remove", {"id": "held"})
    queue(store, message="steering", mode="steer")  # Real service Stop marker.
    assert (store.service.state / head / "stop.json").exists()
    store.service.monitor.join(timeout=5)
    assert store.service.worker is None
    assert store.service.jobs[head]["status"] == "stopped"
    applied = store.mutate("a", "apply", {"id": "steering"})
    assert len(children) == 2
    assert applied["tasks"][-1]["ancestry"]["parent_id"] == head
    new = applied["tasks"][-1]["id"]
    store.service.stop(new)
    store.service.monitor.join(timeout=5)


def test_oversize_steering_is_rejected_before_stop(conversation, monkeypatch):
    store, _, _ = conversation
    job = store.service.jobs["first"]
    job.update(status="running", prompt="x" * 3990)
    store.service.worker = object()
    monkeypatch.setattr(
        store.service, "stop", lambda *a: pytest.fail("invalid steering stopped task")
    )
    try:
        with pytest.raises(RequestError, match="4,000"):
            queue(store, mode="steer")
        assert len(store.read("a")["inputs"]) == 1
    finally:
        store.service.worker = None
        job["status"] = "completed"


@pytest.mark.parametrize("retained_prefix", [False, True])
def test_steering_byte_bound_is_checked_before_persistence_or_stop(
    conversation, monkeypatch, retained_prefix
):
    store, _, _ = conversation
    record = store.read("a")
    if retained_prefix:
        path = store.service.state / "first/run/trajectories.jsonl"
        data = json.loads(path.read_text())
        data["final_text"] = "x" * 5800
        data["turns"][-1]["generation_response"]["content"] = data["final_text"]
        path.write_text(json.dumps(data) + "\n")
        active = copy.deepcopy(store.service.jobs["first"])
        active.update(id="active", status="running", prompt="Original short goal")
        active["ancestry"]["message_id"] = "active-message"
        store.service.jobs["active"] = active
        record["inputs"].append(
            {
                "id": "active-message",
                "prompt": active["prompt"],
                "mode": "followup",
                "state": "queued",
            }
        )
        store.save(record)
        prompt = "New short instruction"
    else:
        active = store.service.jobs["first"]
        active.update(status="running", prompt="字" * 1500)
        prompt = "字" * 600
    before = read_json(store.root, "a.json")
    store.service.worker = object()
    monkeypatch.setattr(
        store.service, "stop", lambda *a: pytest.fail("oversized input stopped work")
    )
    try:
        with pytest.raises(RequestError, match="6,000"):
            store.mutate(
                "a",
                "input",
                {"id": "steer", "prompt": prompt, "mode": "steer", "head": active["id"]},
            )
        assert read_json(store.root, "a.json") == before
    finally:
        store.service.worker = None
        active["status"] = "stopped"


def test_legacy_history_requires_explicit_current_setup_binding(conversation):
    from alphaapollo.task_service.conversations.transitions import make_setup, validate_setup

    store, raw, _ = conversation
    folder = store.service.state / "first"
    request = read_json(folder, "request.json")
    request["conversation"]["binding"].pop("components")
    atomic_json(folder / "request.json", request)
    task = read_json(folder, "task.json")
    task["ancestry"]["binding"].pop("components")
    atomic_json(folder / "task.json", task)
    history = completed_history(folder)
    with pytest.raises(ValueError):
        validate_history(store.service.state, history, raw)
    source = {"task_id": "first", "sha256": history["sha256"]}
    transition = make_setup(store.service.state, source, raw)
    assert "components" not in transition["from_binding"]
    assert "alphacore" in transition["to_binding"]["components"]
    validate_setup(store.service.state, transition, source, raw)
    assert "components" not in read_json(folder, "request.json")["conversation"]["binding"]
