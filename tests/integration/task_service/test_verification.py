"""Artifact assertions use real verifier witnesses and never reuse stale bytes."""

import hashlib
import json

import pytest

from alphaapollo.task_service.api import RequestError, mutate_resource, read_resource

TASK = "history-local-prior"
ROUTE = f"/api/v1/tasks/{TASK}/verification"


def plan(service, *, maximum=3):
    content = read_resource(service, f"/api/v1/tasks/{TASK}/artifacts/answer").body
    return {
        "artifact_id": "answer",
        "expected_sha256": hashlib.sha256(content).hexdigest(),
        "claims": [
            {"id": "present", "operator": "contains", "text": "untrusted"},
            {"id": "counterexample", "operator": "excludes", "text": "untrusted"},
            {"id": "missing", "operator": "contains", "text": "not present"},
        ],
        "budget": {"max_claims": maximum, "max_bytes": 65536, "max_seconds": 1},
    }


def test_actual_witness_roundtrip_counterevidence_coverage_and_idempotence(service):
    body = plan(service, maximum=2)
    result = mutate_resource(service, ROUTE, body).body["verification"]
    row = result["receipts"][0]
    assert row["status"] == "current"
    assert row["result"]["outcome"] == "incomplete"
    assert row["result"]["coverage"] == {
        "declared": 3,
        "checked": 2,
        "supported": 1,
        "refuted": 1,
        "uncovered": 1,
    }
    counter = row["result"]["claims"][1]
    assert counter["evidence"]["candidate_sha256"] == body["expected_sha256"]
    assert "untrusted" in counter["evidence"]["excerpt"]
    assert row["result"]["usage"]["model_calls"] == 0
    assert row["certified"] is False
    assert mutate_resource(service, ROUTE, body).body["verification"] == result
    assert service.worker is None
    assert "CANARY" not in json.dumps(result)


def test_edits_invalidate_saved_receipt_and_stale_submissions(service, evidence):
    body = plan(service)
    first = mutate_resource(service, ROUTE, body).body["verification"]["receipts"][0]
    receipt = service.state / "verification" / TASK / (first["id"] + ".json")
    before = receipt.read_bytes()
    source = evidence / "workflow_results.jsonl"
    changed = json.loads(source.read_text())
    changed["output"]["final_text"] = "edited artifact"
    source.write_text(json.dumps(changed) + "\n")
    current = read_resource(service, ROUTE).body["verification"]["receipts"][0]
    assert current["status"] == "stale"
    assert receipt.read_bytes() == before
    with pytest.raises(RequestError) as caught:
        mutate_resource(service, ROUTE, body)
    assert caught.value.code == "stale_verification"
    newer = mutate_resource(service, ROUTE, plan(service)).body["verification"]["receipts"]
    assert {r["status"] for r in newer} == {"current", "stale"}
    assert receipt.read_bytes() == before


def test_changed_witness_cannot_preserve_current_verification(service):
    row = mutate_resource(service, ROUTE, plan(service)).body["verification"]["receipts"][0]
    digest = row["witness"]["hash"]
    blob = service.state / "verification" / TASK / "witnesses" / digest[:2] / digest
    blob.write_bytes(b"{}")
    before = blob.read_bytes()
    assert read_resource(service, ROUTE).body["verification"]["receipts"][0]["status"] == "invalid"
    assert blob.read_bytes() == before


@pytest.mark.parametrize(
    "change",
    [
        {"artifact_id": "../private"},
        {"artifact_id": "missing"},
        {"claims": [{"id": "bad", "operator": [], "text": "bad"}]},
        {"claims": [{"id": "a", "operator": "shell", "text": "true"}]},
        {"budget": {"max_claims": True, "max_bytes": 65536, "max_seconds": 1}},
        {"budget": {"max_claims": 3, "max_bytes": 1, "max_seconds": 1}},
    ],
)
def test_invalid_inputs_never_create_receipts(service, change):
    body = {**plan(service), **change}
    with pytest.raises(RequestError):
        mutate_resource(service, ROUTE, body)
    assert not (service.state / "verification" / TASK).exists()
    assert service.worker is None


def test_receipts_survive_service_restart_with_canonical_readback(registry, tmp_path):
    from alphaapollo.task_service.service import TaskService

    first = TaskService(registry, tmp_path / "persisted")
    try:
        row = mutate_resource(first, ROUTE, plan(first)).body["verification"]["receipts"][0]
    finally:
        first.shutdown()
    second = TaskService(registry, tmp_path / "persisted")
    try:
        assert read_resource(second, ROUTE).body["verification"]["receipts"][0] == row
    finally:
        second.shutdown()


def test_registered_attachment_is_bounded_before_read(service, evidence, monkeypatch):
    from alphaapollo.task_service.tasks import api

    (evidence / "large.txt").write_bytes(b"x" * 65537)
    service.histories[TASK]["artifacts"] = {"large": "large.txt"}
    original = api.read_bytes
    limits = []

    def observe(root, name, **kwargs):
        if name == "large.txt":
            limits.append(kwargs["limit"])
        return original(root, name, **kwargs)

    monkeypatch.setattr(api, "read_bytes", observe)
    body = {**plan(service), "artifact_id": "large"}
    with pytest.raises(RequestError):
        mutate_resource(service, ROUTE, body)
    assert limits == [65536]
    assert not (service.state / "verification" / TASK).exists()


def test_unknown_task_cannot_create_any_receipt_path(service):
    with pytest.raises(RequestError):
        mutate_resource(service, "/api/v1/tasks/not-registered/verification", plan(service))
    assert not (service.state / "verification").exists()


def test_http_verification_roundtrip_reuses_authenticated_business_boundary(server):
    from .test_http import request

    status, _, payload = request(
        server,
        ROUTE,
        method="POST",
        body=json.dumps(plan(server.service)),
        headers={
            "Origin": server.origin,
            "X-Alpha-Request": "1",
            "Content-Type": "application/json",
        },
    )
    assert status == 200
    row = json.loads(payload)["verification"]["receipts"][0]
    assert row["status"] == "current"
    status, _, payload = request(server, ROUTE)
    assert status == 200
    assert json.loads(payload)["verification"]["receipts"][0] == row


def test_unlisted_artifact_cannot_create_an_always_stale_receipt(service, evidence):
    (evidence / "extra.txt").write_text("public")
    service.histories[TASK]["artifacts"] = {f"extra-{i}": "extra.txt" for i in range(40)}
    body = {**plan(service), "artifact_id": "extra-39"}
    with pytest.raises(RequestError, match="inspection scope"):
        mutate_resource(service, ROUTE, body)
    assert not (service.state / "verification").exists()


def test_incomplete_task_does_not_accept_empty_projection_as_verification(service, evidence):
    body = plan(service)
    (evidence / "local-run.json").write_text("{}")
    with pytest.raises(RequestError) as caught:
        mutate_resource(service, ROUTE, body)
    assert caught.value.code == "incomplete_evidence"
    assert not (service.state / "verification").exists()
