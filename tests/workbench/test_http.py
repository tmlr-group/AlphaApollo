import json
from http.client import HTTPConnection

import pytest


def request(server, path, *, method="GET", body=None, headers=None):
    conn = HTTPConnection("127.0.0.1", server.server_port, timeout=3)
    base = {"Cookie": f"alpha_session={server.session}"}
    base.update(headers or {})
    conn.request(method, path, body=body, headers=base)
    response = conn.getresponse()
    result = response.status, dict(response.getheaders()), response.read()
    conn.close()
    return result


def test_session_assets_inventory_and_projection(server):
    status, headers, body = request(server, "/")
    assert status == 200 and b"Alpha" in body
    assert "HttpOnly; SameSite=Strict" in headers["Set-Cookie"]
    assert headers["Cache-Control"] == "no-store"
    for path in ("/app.js", "/style.css", "/api/v1/bootstrap", "/api/v1/tasks"):
        assert request(server, path)[0] == 200
    status, _, body = request(server, "/api/v1/tasks/history-local-prior")
    assert status == 200 and b"CANARY" not in body
    assert json.loads(body)["task"]["status"] == "completed"


@pytest.mark.parametrize(
    "headers",
    [
        {"Origin": "null"},
        {"Origin": "https://evil.invalid"},
        {"Origin": "http://127.0.0.1:1"},
        {"Host": "evil.invalid"},
        {"Cookie": ""},
        {"X-Alpha-Request": ""},
        {"Origin": ""},
        {"Sec-Fetch-Site": "cross-site"},
        {"Transfer-Encoding": "chunked"},
    ],
)
def test_rejected_submission_has_no_side_effect(server, headers):
    valid = {"Origin": server.origin, "X-Alpha-Request": "1", "Content-Type": "application/json"}
    valid.update(headers)
    status, response_headers, _ = request(
        server, "/api/v1/tasks", method="POST", body="{}", headers=valid
    )
    assert status in {400, 403}
    assert "Access-Control-Allow-Origin" not in response_headers
    assert not server.service.jobs


def test_bad_host_never_bootstraps_cookie(server):
    status, headers, _ = request(server, "/", headers={"Host": "evil.invalid"})
    assert status == 403 and "Set-Cookie" not in headers


@pytest.mark.parametrize(
    "path",
    [
        "/api/v2/tasks",
        "/api/v1/unknown",
        "/api/v1/tasks/missing",
        "/api/v1/tasks/history-local-prior/artifacts/worker.log",
        "/../pyproject.toml",
        "/api/v1/tasks/history-local-prior/artifacts/%2e%2e%2fsecret",
    ],
)
def test_unknown_version_and_unregistered_paths_are_rejected(server, path):
    assert request(server, path)[0] == 404


def test_progress_cursor_order_and_snapshot_recovery(server):
    status, _, body = request(server, "/api/v1/tasks/history-local-prior/events?after=999")
    assert status == 200
    data = json.loads(body)
    assert data["reset"] and data["cursor"] == 0 and data["events"] == []
    assert data["task"]["status"] == "completed"


def test_invalid_body_and_browser_options_are_rejected(server):
    headers = {"Origin": server.origin, "X-Alpha-Request": "1", "Content-Type": "application/json"}
    for body in ("not-json", "[]", '{"endpoint":"http://remote.invalid"}', '{"command":"run"}'):
        assert request(server, "/api/v1/tasks", method="POST", body=body, headers=headers)[0] == 400
    assert not server.service.jobs


def test_duplicate_host_is_rejected(server):
    conn = HTTPConnection("127.0.0.1", server.server_port)
    conn.putrequest("GET", "/")
    conn.putheader("Host", "evil.invalid")
    conn.endheaders()
    response = conn.getresponse()
    assert response.status == 400
    response.read()
    conn.close()


def test_registered_text_png_and_unavailable_artifacts(server):
    import base64
    from pathlib import Path

    registered = server.service.histories["history-local-prior"]
    root = Path(registered["directory"])
    registered["artifacts"] = {
        "notes": "notes.md",
        "plot": "plot.png",
        "missing": "missing.txt",
        "unsupported": "raw.json",
        "large": "large.txt",
    }
    (root / "notes.md").write_text("# Public fixture\n<script>inert text</script>")
    (root / "plot.png").write_bytes(
        base64.b64decode(
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8"
            "/x8AAwMCAO+jHn8AAAAASUVORK5CYII="
        )
    )
    (root / "raw.json").write_text('{"gold_answer":"CANARY"}')
    (root / "large.txt").write_bytes(b"x" * (2 * 1024 * 1024 + 1))
    prefix = "/api/v1/tasks/history-local-prior/artifacts/"
    status, headers, body = request(server, prefix + "notes")
    assert status == 200 and headers["Content-Type"].startswith("text/plain")
    assert b"<script>inert text</script>" in body
    assert request(server, prefix + "plot")[1]["Content-Type"] == "image/png"
    assert request(server, prefix + "missing")[0] == 404
    assert request(server, prefix + "unsupported")[0] == 415
    assert request(server, prefix + "large")[0] == 400
