"""Stop/approval API races use controlled tasks, never the model server."""

import json

import pytest

from alphaapollo.task_service.errors import RequestError
from alphaapollo.task_service.storage import atomic_json
from alphaapollo.task_service.tasks.control import action_digest

from .test_http import request


def active_job(service, name="controlled"):
    job = {
        "id": name,
        "status": "running",
        "project_id": "local",
        "profile_id": "tiny",
        "config_digest": "config",
        "events": [{"seq": 1, "state": "running"}],
        "failure": None,
    }
    folder = service.state / name
    folder.mkdir()
    (folder / "operations").mkdir()
    service.jobs[name] = job
    atomic_json(folder / "task.json", job)
    return job


def test_stop_completion_race_and_idempotency(service, monkeypatch):
    job = active_job(service)
    monkeypatch.setattr(
        "alphaapollo.task_service.tasks.views.project_run",
        lambda p: {
            "complete": True,
            "outputs": [{"text": "done", "input_id": job["id"]}],
            "identity": {"config_digest": "config"},
        },
    )
    first = service.stop(job["id"])
    assert first["status"] == "stop_requested"
    assert service.stop(job["id"])["events"] == first["events"]
    service._settle(job, 0)
    assert service.stop(job["id"])["status"] == "completed"
    assert [e["state"] for e in job["events"]] == ["running", "stop_requested", "completed"]


def test_worker_exit_without_receipt_does_not_claim_stopped(service):
    job = active_job(service)
    service.stop(job["id"])
    service._settle(job, 130)
    assert job["status"] == "failed"
    assert "unknown" in job["failure"]["message"]


@pytest.mark.parametrize("cleanup", ["confirmed", "unknown"])
def test_actual_stop_receipt_and_capacity_retained(service, cleanup):
    job = active_job(service)
    sentinel = object()
    service.worker = sentinel
    service.stop(job["id"])
    assert service.worker is sentinel
    service.worker = None
    folder = service.state / job["id"]
    atomic_json(folder / "stopping.json", {"dispatch_disabled": True})
    assert service.view(job["id"])["status"] == "stopping"
    atomic_json(
        folder / "stopped.json",
        {
            "client_dispatch": "confirmed_stopped",
            "owned_tool_cleanup": cleanup,
            "backend_outcome": "unknown",
        },
    )
    service._settle(job, 130)
    assert job["status"] == "stopped"
    assert job["failure"]["backend_outcome"] == "unknown"
    assert job["failure"]["owned_tool_cleanup"] == cleanup


@pytest.mark.parametrize("receipt", ["{broken", "[]", "{}", '{"owned_tool_cleanup":"unknown"}'])
def test_malformed_receipt_cannot_confirm_stop(service, receipt):
    job = active_job(service)
    (service.state / job["id"] / "stopped.json").write_text(receipt)
    service._settle(job, 130)
    assert job["status"] == "failed"
    assert job["failure"]["category"] == "invalid_stop_receipt"


def test_approval_api_retries_binding_stop_and_bypass(server):
    service = server.service
    job = active_job(service)
    proposal = {"call_id": "call", "arguments": {"path": "settings.json"}}
    identity = action_digest(proposal)
    folder = service.state / job["id"] / "operations"
    atomic_json(
        folder / (identity + ".json"), {"id": identity, "proposal": proposal, "state": "pending"}
    )
    route = f"/api/v1/tasks/{job['id']}/approval"
    headers = {"Origin": server.origin, "X-Alpha-Request": "1", "Content-Type": "application/json"}
    body = json.dumps({"id": identity, "decision": "deny"})
    assert request(server, route, method="POST", body=body)[0] == 403
    assert request(server, route, method="POST", body=body, headers=headers)[0] == 200
    assert request(server, route, method="POST", body=body, headers=headers)[0] == 200
    assert (
        request(
            server,
            route,
            method="POST",
            body=json.dumps({"id": identity, "decision": "allow"}),
            headers=headers,
        )[0]
        == 409
    )
    with pytest.raises(RequestError, match="only operation"):
        service.decide(job["id"], {"id": identity, "decision": "allow", "arguments": {}})
    service.stop(job["id"])
    assert request(server, route, method="POST", body=body, headers=headers)[0] == 409


def test_environment_cleanup_failure_is_not_confirmed():
    from alphaapollo.tool_execution.control import RunControl
    from alphaapollo.workflows.setup.environment import _OwnedEnvironment

    class Broken:
        def close(self):
            raise OSError("injected cleanup")

    control = RunControl()
    with pytest.raises(OSError):
        _OwnedEnvironment(Broken(), control).close()
    assert control.cleanup_errors


def test_shutdown_storage_failure_still_stops_and_releases(service, monkeypatch):
    from unittest.mock import Mock

    job = active_job(service)
    process = Mock()
    process.poll.return_value = None
    service.worker = process

    def fail(*args, **kwargs):
        raise OSError("injected disk failure")

    monkeypatch.setattr("alphaapollo.task_service.tasks.lifecycle.atomic_json", fail)
    service.shutdown()
    process.terminate.assert_called_once()
    process.wait.assert_called_once_with(timeout=12)
    assert service.lock_file.closed
    assert job["status"] == "interrupted"
    service.worker = None
