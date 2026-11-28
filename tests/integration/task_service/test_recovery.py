"""Controlled faults exercise real tools/runtime; these are not live-model claims."""

import hashlib
import json
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path

import pytest
from alphacore.generation.base import (
    BackendCapabilities,
    GenerationBackend,
    GenerationResponse,
    ToolCall,
)

import alphaapollo.workflows.setup.runtime as runtime
from alphaapollo.task_service.errors import RequestError
from alphaapollo.task_service.service import TaskService
from alphaapollo.task_service.storage import atomic_json, read_json
from alphaapollo.task_service.tasks.control import TaskControl, operation_views
from alphaapollo.task_service.tasks.recovery import (
    binding,
    digest,
    execution_lease,
    read_checkpoint,
    validate_resume,
)
from alphaapollo.tool_execution.control import StopRequested
from alphaapollo.tool_execution.tools.readonly import ReadOnlyWorkspaceExecutor
from alphaapollo.workflows import WorkflowInput, run_workflow
from alphaapollo.workflows.config import compose_config_mapping, parse_run_config

from .test_control import active_job
from .test_service import install_profile, submission


@pytest.fixture
def boundary(tmp_path, monkeypatch):
    folder = tmp_path / "parent"
    folder.mkdir()
    root = tmp_path / "workspace"
    root.mkdir()
    content = b"Secret synthetic token: CEDAR-7351\n"
    (root / "notes.txt").write_bytes(content)
    raw = compose_config_mapping(
        Path(__file__).parents[3] / "examples/basic/local_inference/readonly_stream.yaml"
    )
    raw["environment"]["options"].update(
        workspace_root=str(root), files={"notes.txt": hashlib.sha256(content).hexdigest()}
    )
    raw["output"]["directory"] = str(folder / "run")
    local = raw["runtimes"]["solver"]["options"]["backend"]["options"]["local_profile"]
    # Tiny synthetic artifact is only an identity fixture, never served as a model.
    artifact = tmp_path / "fixture.bin"
    artifact.write_bytes(b"fixture")
    local.update(artifact_path=str(artifact), server_manifest=str(artifact))
    local["artifact"]["sha256"] = hashlib.sha256(b"fixture").hexdigest()
    observed = []

    class Fake(GenerationBackend):
        capabilities = BackendCapabilities(False, False, True, "remote_engine")

        def _generate_batch(self, requests):
            results = []
            for request in requests:
                observed.append(request)
                calls = (
                    ()
                    if request.messages[-1]["role"] == "tool"
                    else (ToolCall("real-read", "read", '{"path":"notes.txt"}'),)
                )
                results.append(
                    GenerationResponse(
                        request_id=request.request_id,
                        group_id=request.group_id,
                        sample_id=request.sample_id,
                        content="CEDAR-7351 (notes.txt)" if not calls else "",
                        tool_calls=calls,
                        finish_reason="tool_calls" if calls else "stop",
                    )
                )
            return results

    monkeypatch.setattr(runtime, "_build_backend", lambda *a, **k: Fake())
    control = TaskControl(folder, time.monotonic() + 30)
    control.boundary_binding = binding(raw, "Read notes.txt")
    atomic_json(folder / "pause-read.json", {})
    with pytest.raises(StopRequested):
        run_workflow(
            parse_run_config(raw),
            inputs=[WorkflowInput(folder.name, "Read notes.txt")],
            execution_control=control,
        )
    checkpoint = read_checkpoint(folder)
    assert len(observed) == 1
    return folder, raw, checkpoint, observed


def test_real_read_saved_then_new_generation_without_replaying_tool(boundary, monkeypatch):
    folder, raw, checkpoint, observed = boundary
    monkeypatch.setattr(
        ReadOnlyWorkspaceExecutor, "execute", lambda *a: pytest.fail("read replayed")
    )
    child = folder.parent / "child"
    child.mkdir()
    atomic_json(child / "pause-read.json", {})
    raw["output"]["directory"] = str(child / "run")
    assert validate_resume(folder, raw, "Read notes.txt") == checkpoint
    control = TaskControl(child, time.monotonic() + 30)
    control.resume = checkpoint
    run_workflow(
        parse_run_config(raw),
        inputs=[WorkflowInput("child", "Read notes.txt")],
        execution_control=control,
    )
    assert len(observed) == 2
    assert list(observed[1].messages) == checkpoint["messages"]
    assert not observed[1].tools and observed[1].tool_choice is None
    assert observed[1].request_id != observed[0].request_id
    result = json.loads((child / "run/trajectories.jsonl").read_text())
    assert len(result["turns"]) == 1 and result["turns"][0]["index"] == 0
    assert "CEDAR-7351" in result["final_text"]
    assert result["turns"][0]["generation_response"]["usage"] == {}


def test_explicit_resume_acknowledgement_is_idempotent(boundary, registry, monkeypatch):
    folder, raw, checkpoint, _ = boundary
    atomic_json(
        folder / "task.json",
        {
            "id": folder.name,
            "project_id": "local",
            "profile_id": "tiny",
            "prompt": "Read notes.txt",
            "status": "stopped",
            "events": [{"seq": 1, "state": "stopped"}],
        },
    )
    service = TaskService(registry, folder.parent)
    service.profiles[("local", "tiny")] = {"recipe": raw}
    original = subprocess.Popen
    launches = []

    def launch(args, **kwargs):
        if args[1:4] != ["-I", "-m", "alphaapollo.task_service.tasks.worker"]:
            return original(args, **kwargs)
        child = original([sys.executable, "-c", "raise SystemExit(4)"], **kwargs)
        launches.append(child)
        return child

    monkeypatch.setattr(subprocess, "Popen", launch)
    request = {"idempotency_key": "explicit-resume", "checkpoint_sha256": checkpoint["sha256"]}
    try:
        first, created = service.continue_task(folder.name, request, resume=True)
        repeated, repeated_created = service.continue_task(folder.name, request, resume=True)
        assert created and not repeated_created and len(launches) == 1
        assert first["id"] == repeated["id"] != folder.name
        assert first["ancestry"]["parent_id"] == folder.name
        assert first["ancestry"]["checkpoint_sha256"] == checkpoint["sha256"]
    finally:
        service.shutdown()


def test_empty_initial_conversation_is_actionable_corruption(boundary):
    folder, raw, checkpoint, _ = boundary
    count = len(checkpoint["turn"]["generation_request"]["messages"])
    checkpoint["turn"]["generation_request"]["messages"] = []
    checkpoint["messages"] = checkpoint["messages"][count:]
    checkpoint["sha256"] = digest({k: v for k, v in checkpoint.items() if k != "sha256"})
    atomic_json(folder / "read-boundary.json", checkpoint)
    with pytest.raises(ValueError, match="initial conversation"):
        validate_resume(folder, raw, "Read notes.txt")


@pytest.mark.parametrize(
    "field",
    ["prompt", "workspace", "config", "model", "manifest", "transcript", "foreign", "operation"],
)
def test_changed_or_ambiguous_evidence_rejected_before_generation(boundary, field):
    folder, raw, checkpoint, observed = boundary
    prompt = "Read notes.txt"
    local = raw["runtimes"]["solver"]["options"]["backend"]["options"]["local_profile"]
    if field == "prompt":
        prompt = "changed"
    elif field == "workspace":
        (Path(raw["environment"]["options"]["workspace_root"]) / "notes.txt").write_text("changed")
    elif field == "config":
        raw["runtimes"]["solver"]["options"]["sampling"]["max_tokens"] = 128
    elif field in {"model", "manifest"}:
        Path(local["artifact_path"]).write_bytes(b"changed")
    elif field in {"transcript", "foreign"}:
        if field == "transcript":
            checkpoint["messages"][-1]["content"] = "fabricated"
        else:
            checkpoint["task_id"] = "another"
        checkpoint["sha256"] = digest({k: v for k, v in checkpoint.items() if k != "sha256"})
        atomic_json(folder / "read-boundary.json", checkpoint)
    else:
        atomic_json(folder / "operations" / "ambiguous.json", {"state": "started"})
    with pytest.raises(ValueError):
        validate_resume(folder, raw, prompt)
    assert len(observed) == 1


@pytest.mark.parametrize(
    "action",
    [
        "<python_code>print(1)</python_code>",
        "<python_code>unfinished",
        {"tool_calls": [{"id": "new", "function": {"name": "edit", "arguments": "{}"}}]},
    ],
)
def test_resume_denies_all_tool_ingress(boundary, action):
    folder, _, checkpoint, _ = boundary
    control = TaskControl(folder, time.monotonic() + 30)
    control.resume = checkpoint
    with pytest.raises(ValueError, match="no new tool"):
        control.validate_action(action)


def test_boundary_storage_failure_stops_before_next_request(boundary, monkeypatch):
    folder, raw, _, observed = boundary
    (folder / "pause-read.json").unlink()
    child = folder.parent / "disk-failure"
    child.mkdir()
    atomic_json(child / "pause-read.json", {})
    raw["output"]["directory"] = str(child / "run")
    control = TaskControl(child, time.monotonic() + 30)
    control.boundary_binding = binding(raw, "Read notes.txt")
    monkeypatch.setattr(
        "alphaapollo.task_service.tasks.control.atomic_json",
        lambda *a: (_ for _ in ()).throw(OSError("disk full")),
    )
    with pytest.raises(OSError, match="disk full"):
        run_workflow(
            parse_run_config(raw),
            inputs=[WorkflowInput(child.name, "Read notes.txt")],
            execution_control=control,
        )
    assert len(observed) == 2
    assert not (child / "read-boundary.json").exists()


def test_ordinary_read_completion_cannot_resume_an_earlier_boundary(boundary):
    folder, raw, _, observed = boundary
    child = folder.parent / "ordinary"
    child.mkdir()
    raw["output"]["directory"] = str(child / "run")
    control = TaskControl(child, time.monotonic() + 30)
    control.boundary_binding = binding(raw, "Read notes.txt")
    run_workflow(
        parse_run_config(raw),
        inputs=[WorkflowInput(child.name, "Read notes.txt")],
        execution_control=control,
    )
    assert len(observed) == 3
    assert not (child / "read-boundary.json").exists()


def test_execution_lease_survives_parent_descriptor_close(service):
    lease = execution_lease(service.state)
    child = subprocess.Popen(
        [sys.executable, "-c", "import sys;sys.stdin.read()"],
        stdin=subprocess.PIPE,
        pass_fds=(lease.fileno(),),
    )
    try:
        lease.close()
        assert execution_lease(service.state) is None
        install_profile(service)
        with pytest.raises(RequestError, match="still exiting"):
            service.submit(submission())
        assert not service.jobs
    finally:
        child.communicate(timeout=5)
    released = execution_lease(service.state)
    assert released is not None
    released.close()


def test_restarted_service_waits_for_survivor_and_then_admits_new_work(
    registry, tmp_path, monkeypatch
):
    first = TaskService(registry, tmp_path / "survivor-state")
    job = active_job(first)
    job.update(ownership_version=1, attempt="surviving")
    folder = first.state / job["id"]
    atomic_json(folder / "task.json", job)
    operation = "a" * 64
    atomic_json(
        folder / "operations" / (operation + ".json"),
        {"id": operation, "state": "pending", "proposal": {"tool": "edit"}},
    )
    lease = execution_lease(first.state)
    original = subprocess.Popen
    child = original(
        [sys.executable, "-c", "import sys;sys.stdin.read()"],
        stdin=subprocess.PIPE,
        pass_fds=(lease.fileno(),),
    )
    lease.close()
    first.lock_file.close()  # Simulated service death; the owned child survives.
    recovered = TaskService(registry, first.state)
    try:
        install_profile(recovered)
        view = recovered.view(job["id"])
        assert view["failure"]["category"] == "worker_surviving"
        assert view["operations"][0]["state"] == "uncertain"
        with pytest.raises(RequestError, match="approval cannot enable"):
            recovered.decide(job["id"], {"id": operation, "decision": "allow"})
        with pytest.raises(RequestError, match="still exiting"):
            recovered.submit(submission())
        child.communicate(timeout=5)
        recovered.inventory()
        assert recovered.jobs[job["id"]]["status"] == "interrupted"
        monkeypatch.setattr(
            subprocess,
            "Popen",
            lambda args, **kwargs: original(
                [sys.executable, "-c", "raise SystemExit(4)"], **kwargs
            ),
        )
        task, created = recovered.submit(submission())
        assert created and task["id"] != job["id"]
    finally:
        if child.poll() is None:
            child.communicate(timeout=5)
        recovered.shutdown()


@pytest.mark.parametrize("initial", ["accepted", "running"])
def test_saved_completion_survives_service_crash(registry, tmp_path, monkeypatch, initial):
    service = TaskService(registry, tmp_path / "state")
    job = active_job(service)
    job.update(status=initial, ownership_version=1, attempt="nonce")
    folder = service.state / job["id"]
    atomic_json(folder / "task.json", job)
    service.lock_file.close()  # Controlled parent crash fixture; no child exists.
    monkeypatch.setattr(
        "alphaapollo.task_service.tasks.views.project_run",
        lambda p: {
            "complete": True,
            "outputs": [{"text": "answer", "input_id": job["id"]}],
            "identity": {"config_digest": "config"},
        },
    )
    recovered = TaskService(registry, service.state)
    try:
        assert recovered.jobs[job["id"]]["status"] == "completed"
        assert recovered.worker is None
    finally:
        recovered.shutdown()


@pytest.mark.parametrize("field", ["created_at", "started_at", "ended_at"])
@pytest.mark.parametrize("value", ["not-a-timestamp", "", 42, False, [], {}])
def test_invalid_saved_timing_is_quarantined_before_public_reads(registry, tmp_path, field, value):
    from alphaapollo.task_service.api import read_resource

    state = tmp_path / "state"
    original = {
        "id": "damaged",
        "project_id": "local",
        "status": "failed",
        "events": [{"seq": 1, "state": "failed"}],
        "created_at": "2026-11-28T10:00:00+00:00",
        "started_at": "2026-11-28T10:00:01+00:00",
        "ended_at": "2026-11-28T10:00:03.500000+00:00",
        field: value,
    }
    path = state / "damaged" / "task.json"
    path.parent.mkdir(parents=True)
    atomic_json(path, original)
    before = path.read_bytes()
    service = TaskService(registry, state)
    try:
        for suffix in ("", "/events", "/artifacts/answer"):
            response = read_resource(service, "/api/v1/tasks/damaged" + suffix)
            assert response.status == 200
            if suffix != "/artifacts/answer":
                task = response.body["task"]
                assert task["failure"]["category"] == "record_invalid"
                assert task["elapsed_s"] is None
        assert read_resource(service, "/api/v1/tasks/history-local-prior").status == 200
        assert path.read_bytes() == before
        assert service.worker is None
        install_profile(service)
        with pytest.raises(RequestError, match="Legacy workers"):
            service.submit(submission())
    finally:
        service.shutdown()


@pytest.mark.parametrize("timing", ["absent", "null", "recorded"])
def test_valid_and_legacy_saved_timing_remains_readable(registry, tmp_path, timing):
    from alphaapollo.task_service.api import read_resource

    state = tmp_path / "state"
    original = {
        "id": "previous",
        "project_id": "local",
        "status": "failed",
        "events": [{"seq": 1, "state": "failed"}],
    }
    if timing != "absent":
        original.update(
            created_at="2026-11-28T10:00:00+00:00" if timing == "recorded" else None,
            started_at="2026-11-28T10:00:01+00:00" if timing == "recorded" else None,
            ended_at="2026-11-28T12:00:03.500000+02:00" if timing == "recorded" else None,
        )
    path = state / "previous" / "task.json"
    path.parent.mkdir(parents=True)
    atomic_json(path, original)
    before = path.read_bytes()
    service = TaskService(registry, state)
    try:
        task = read_resource(service, "/api/v1/tasks/previous").body["task"]
        assert task["status"] == "failed" and task["failure"] is None
        assert task["elapsed_s"] == (2.5 if timing == "recorded" else None)
        assert not service.legacy_quarantine
        assert service.worker is None
        assert path.read_bytes() == before
    finally:
        service.shutdown()


@pytest.mark.parametrize(
    "corrupt",
    [
        {"events": None},
        {"ancestry": "broken"},
        {"ancestry": ["broken"]},
        {"ancestry": []},
        {"ancestry": False},
        {"ancestry": 0},
    ],
)
def test_corrupt_records_and_receipts_remain_visible(registry, tmp_path, corrupt):
    state = tmp_path / "bad"
    folder = state / "broken"
    folder.mkdir(parents=True)
    original = {
        "id": "broken",
        "project_id": "local",
        "status": "running",
        "events": [{"seq": 1, "state": "running"}],
        **corrupt,
    }
    atomic_json(folder / "task.json", original)
    (folder / "operations").mkdir()
    (folder / "operations/bad.json").write_text("{broken")
    atomic_json(folder / "read-boundary.json", [])
    service = TaskService(registry, state)
    try:
        listed = next(job for job in service.inventory() if job["id"] == "broken")
        assert listed["failure"]["category"] == "record_invalid"
        view = service.view("broken")
        assert view["failure"]["category"] == "record_invalid"
        assert view["operations"][0]["state"] == "uncertain"
        assert not view["recovery"]["available"]
        assert read_json(folder, "task.json") == original
        install_profile(service)
        with pytest.raises(RequestError, match="Legacy workers"):
            service.submit(submission())
    finally:
        service.shutdown()


def test_removed_project_does_not_release_legacy_worker_quarantine(registry, tmp_path):
    state = tmp_path / "removed-project"
    folder = state / "hidden"
    folder.mkdir(parents=True)
    atomic_json(
        folder / "task.json",
        {
            "id": "hidden",
            "project_id": "removed",
            "status": "running",
            "events": [{"seq": 1, "state": "running"}],
            "worker_pid": 1,
        },
    )
    service = TaskService(registry, state)
    try:
        assert "hidden" not in service.jobs
        assert "hidden" in service.legacy_quarantine
        install_profile(service)
        with pytest.raises(RequestError, match="Legacy workers"):
            service.submit(submission())
    finally:
        service.shutdown()


@pytest.mark.parametrize("receipt", ["completed", "started"])
def test_write_counter_preserved_and_ambiguous_effect_never_replayed(
    service, registry, monkeypatch, receipt
):
    # The effect/receipt crash window is injected deterministically, not by an LLM.
    job = active_job(service)
    job.update(ownership_version=1, attempt="nonce")
    folder = service.state / job["id"]
    counter = folder / "effect-count.txt"
    counter.write_text("1")
    atomic_json(
        folder / "operations/write.json",
        {
            "id": "write",
            "state": receipt,
            "proposal": {"tool": "edit"},
            "result": {"effect_count": 1} if receipt == "completed" else {},
        },
    )
    atomic_json(folder / "task.json", job)
    service.lock_file.close()
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: pytest.fail("automatic replay"))
    recovered = TaskService(registry, service.state)
    try:
        view = recovered.view(job["id"])
        assert view["status"] == "interrupted"
        assert "Reconciliation required" in view["recovery"]["reason"]
        with pytest.raises(RequestError, match="reconciliation"):
            recovered.continue_task(job["id"], {"idempotency_key": "retry"}, resume=False)
        assert counter.read_text() == "1"
        assert operation_views(folder, True)[0]["state"] == (
            "completed" if receipt == "completed" else "uncertain"
        )
    finally:
        recovered.shutdown()


@pytest.mark.parametrize("provider", ["alphacore", "alphacore_gui"])
def test_core_identity_is_bound_and_changed_provider_refuses_resume(
    boundary, monkeypatch, provider
):
    import alphaapollo.task_service.tasks.recovery as recovery

    folder, raw, checkpoint, observed = boundary
    core = checkpoint["binding"]["components"][provider]
    assert core["component"] == provider
    assert core["version"] == version(provider.replace("_", "-"))
    assert core["package_origin"] and len(core["package_sha256"]) == 64
    monkeypatch.setattr(
        recovery,
        "component_identity" if provider == "alphacore" else "_gui_identity",
        lambda: {**core, "package_sha256": "0" * 64},
    )
    with pytest.raises(ValueError, match="changed"):
        validate_resume(folder, raw, "Read notes.txt")
    assert read_checkpoint(folder) == checkpoint
    assert len(observed) == 1


def test_legacy_boundary_remains_readable_but_cannot_silently_resume(boundary):
    folder, raw, checkpoint, observed = boundary
    checkpoint["binding"].pop("components")
    checkpoint["sha256"] = digest({k: v for k, v in checkpoint.items() if k != "sha256"})
    atomic_json(folder / "read-boundary.json", checkpoint)
    assert read_checkpoint(folder) == checkpoint
    with pytest.raises(ValueError, match="changed"):
        validate_resume(folder, raw, "Read notes.txt")
    assert len(observed) == 1
