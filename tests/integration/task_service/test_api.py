"""The public business facade preserves the existing HTTP wire projections."""

import json

import pytest

from alphaapollo.task_service.api import (
    WORKBENCH_API_VERSION,
    RequestError,
    mutate_resource,
    read_resource,
    validate_mutation_route,
)

from .test_http import request


@pytest.mark.parametrize(
    "path",
    [
        "/api/v1/bootstrap",
        "/api/v1/models",
        "/api/v1/tasks",
        "/api/v1/conversations",
        "/api/v1/tasks/history-local-prior",
        "/api/v1/tasks/history-local-prior/events",
        "/api/v1/tasks/history-local-prior/artifacts/answer",
        "/api/v1/tasks/history-local-prior/artifacts/trajectory",
        "/api/v1/tasks/history-local-prior/artifacts/configuration",
        "/api/v1/tasks/history-local-prior/artifacts/provenance",
    ],
)
def test_http_and_public_api_have_identical_authorized_projections(server, path):
    assert WORKBENCH_API_VERSION == 1
    response = read_resource(server.service, path, asset_digest=server.asset_digest)
    status, headers, body = request(server, path)
    assert status == response.status == 200
    assert headers["Content-Type"].startswith(response.mime)
    expected = (
        response.body
        if isinstance(response.body, bytes)
        else json.dumps(response.body, ensure_ascii=False, allow_nan=False).encode()
    )
    assert body == expected
    assert "CANARY" not in body.decode()


@pytest.mark.parametrize(
    ("path", "body", "code"),
    [
        ("/api/v1/tasks/history-local-prior/stop", {}, "unknown_task"),
        ("/api/v1/tasks/history-local-prior/stop", {"extra": 1}, "invalid_stop"),
        ("/api/v1/tasks/history-local-prior/pause-read", {"extra": 1}, "invalid_pause"),
        ("/api/v1/tasks/history-local-prior/unrecognized", {}, "unknown_route"),
    ],
)
def test_mutation_errors_preserve_business_code_and_http_status(server, path, body, code):
    with pytest.raises(RequestError) as caught:
        mutate_resource(server.service, path, body)
    status, _, payload = request(
        server,
        path,
        method="POST",
        body=json.dumps(body),
        headers={
            "Origin": server.origin,
            "X-Alpha-Request": "1",
            "Content-Type": "application/json",
        },
    )
    assert status == caught.value.status
    assert json.loads(payload)["error"]["code"] == caught.value.code == code
    assert server.service.worker is None


def test_public_api_cannot_read_unregistered_artifacts(service):
    with pytest.raises(RequestError, match="not registered"):
        read_resource(service, "/api/v1/tasks/history-local-prior/artifacts/private.json")
    with pytest.raises(RequestError, match="not found"):
        read_resource(service, "/api/v1/../../private")


def test_unknown_mutation_route_is_rejected_before_body_framing(server):
    path = "/api/v1/tasks/unknown/unsupported"
    with pytest.raises(RequestError) as caught:
        validate_mutation_route(path)
    status, _, payload = request(
        server,
        path,
        method="POST",
        body=b"not-json",
        headers={
            "Origin": server.origin,
            "X-Alpha-Request": "1",
            "Content-Type": "text/plain",
        },
    )
    assert status == caught.value.status == 404
    assert json.loads(payload)["error"]["code"] == "unknown_route"
