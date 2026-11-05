"""Offline Web contracts using constructed provider replies, not live API evidence."""

from __future__ import annotations

import base64
import json
import os
import socket
import subprocess
import sys
from pathlib import Path

import alphacore.execution.tools.web._http as _http
import pytest

from alphaapollo.records.trajectory import TrajectoryQuery, TrajectoryStore
from alphaapollo.records.trajectory.recorder import (
    EnvironmentCaptureKind,
    EnvironmentTrajectoryReader,
    TrajectoryEnvironmentEventSink,
)
from alphaapollo.records.trajectory.schemas import TrajectoryEventType
from alphaapollo.tool_execution.environments.default import (
    DefaultEnvironment,
    ExecutorToolBridge,
    RoutedToolBridge,
)
from alphaapollo.tool_execution.tools.base import ExecutionContext, ToolError, ToolRequest
from alphaapollo.tool_execution.tools.registry import ToolCatalog
from alphaapollo.tool_execution.tools.web import WEB_TOOL_SPECS, WebToolExecutor, web_environment
from alphaapollo.tool_execution.tools.web.web_search import search_results
from alphaapollo.tool_execution.workspace import ArtifactStore

CONTEXT = ExecutionContext(session_id="web-test", timeout_s=2)
SOURCE_MARKER = "UNTRUSTED_WEB_FIXTURE_CONTENT"


def test_network_worker_runs_from_installed_core_and_rejects_unsafe_url(tmp_path):
    executor = WebToolExecutor(artifact_dir=tmp_path)
    # Exercise the real isolated child without making a network request.
    try:
        assert executor._request({"url": "file:///etc/passwd"}, 10) == {"error": "invalid_url"}
    finally:
        executor.close()


def action(tool, arguments):
    return {"id": "call", "function": {"name": tool, "arguments": arguments}}


def wire_reply(payload, *, mime="application/json"):
    content = json.dumps(payload).encode() if isinstance(payload, dict) else payload
    return {
        "url": "https://example.org/",
        "content_type": mime,
        "body_base64": base64.b64encode(content).decode(),
    }


@pytest.mark.parametrize("allowed", [None, ("web_fetch",)])
def test_direct_executor_bridge_publishes_its_granted_web_catalog(tmp_path, allowed):
    executor = WebToolExecutor(artifact_dir=tmp_path)
    bridge = ExecutorToolBridge(executor, allowed_tool_ids=allowed)
    try:
        assert executor.catalog.list_specs() == WEB_TOOL_SPECS
        assert [spec.tool_id for spec in bridge.tool_specs()] == (
            ["web_search", "web_fetch"] if allowed is None else ["web_fetch"]
        )
    finally:
        bridge.close()


@pytest.mark.parametrize(
    "provider,reply,host,body_key,header",
    [
        (
            "serper",
            {"organic": [{"title": "A", "link": "https://example.org/", "snippet": "B"}]},
            "google.serper.dev",
            "q",
            "X-API-KEY",
        ),
        (
            "tavily",
            {"results": [{"title": "A", "url": "https://example.org/", "content": "B"}]},
            "api.tavily.com",
            "query",
            "Authorization",
        ),
        (
            "exa",
            {"results": [{"title": "A", "url": "https://example.org/", "highlights": ["B"]}]},
            "api.exa.ai",
            "query",
            "x-api-key",
        ),
    ],
)
def test_provider_request_and_durable_response(
    tmp_path, monkeypatch, provider, reply, host, body_key, header
):
    executor = WebToolExecutor(artifact_dir=tmp_path, provider=provider, api_key="test-secret")
    observed = []

    def request(wire, timeout):
        observed.append(wire)
        assert timeout == 2
        return wire_reply(reply)

    monkeypatch.setattr(executor, "_request", request)
    response = executor.execute(ToolRequest("1", "web_search", {"query": "question"}), CONTEXT)
    assert response.exit_code == 0
    data = json.loads(response.stdout)
    assert data["provider"] == provider
    assert data["results"][0]["snippet"] == "B"
    assert host in observed[0]["url"]
    assert observed[0]["body"][body_key] == "question"
    assert "test-secret" in observed[0]["headers"][header]
    assert response.artifacts[0].contamination_flags == ["untrusted_web_content"]
    evidence = Path(response.artifacts[0].location).read_text()
    assert json.loads(evidence)["response"] == reply
    assert "test-secret" not in evidence + response.stdout + response.stderr


@pytest.mark.parametrize(
    "tool_id,arguments,reply",
    [
        (
            "web_search",
            {"query": "question"},
            wire_reply(
                {
                    "results": [
                        {
                            "url": "https://example.org/",
                            "title": "Fixture",
                            "content": SOURCE_MARKER,
                        }
                    ]
                }
            ),
        ),
        (
            "web_fetch",
            {"url": "https://example.org/"},
            wire_reply(SOURCE_MARKER.encode(), mime="text/plain"),
        ),
    ],
)
def test_web_evidence_is_excluded_from_clean_trajectory_exports(
    tmp_path, monkeypatch, tool_id, arguments, reply
):
    executor = WebToolExecutor(artifact_dir=tmp_path / "web", api_key="fixture-key")
    monkeypatch.setattr(executor, "_request", lambda *_: reply)
    store = TrajectoryStore(
        jsonl_path=tmp_path / "events.jsonl", artifacts=ArtifactStore(tmp_path / "captures")
    )
    environment = DefaultEnvironment(
        tool_bridge=ExecutorToolBridge(executor, allowed_tool_ids=[tool_id]),
        event_sink=TrajectoryEnvironmentEventSink(store),
        max_observation_stream_bytes=64 * 1024,
    )
    try:
        environment.init(session_id="web-trajectory", actor="researcher")
        transition = environment.step(action(tool_id, arguments))
        assert SOURCE_MARKER in transition["observations"]
        assert transition["metadata"]["observation"]["contamination_flags"] == [
            "untrusted_web_content"
        ]
        query = TrajectoryQuery(event_types=(TrajectoryEventType.TOOL_CALLED,))
        events = store.export(query)
        assert len(events) == 1
        evidence = [ref for ref in events[0].artifact_refs if ref.created_by == tool_id]
        assert len(evidence) == 1
        assert evidence[0].contamination_flags == ["untrusted_web_content"]
        assert Path(evidence[0].location).is_absolute()
        assert Path(evidence[0].location).is_file()
        assert (
            store.export(TrajectoryQuery(event_types=query.event_types, exclude_contaminated=True))
            == []
        )
        reader = EnvironmentTrajectoryReader(store)
        view = reader.read_session("web-trajectory")
        source_kinds = {
            EnvironmentCaptureKind.TOOL_RESPONSE,
            EnvironmentCaptureKind.ENVIRONMENT_OBSERVATION,
        }
        source_records = [record for record in view.records if record.kind in source_kinds]
        assert len(source_records) == 2
        assert all(SOURCE_MARKER in json.dumps(record.content) for record in source_records)
        assert all(
            record.contamination_flags == ("untrusted_web_content",) for record in source_records
        )
        clean_events = store.export(TrajectoryQuery(exclude_contaminated=True))
        assert not any(
            event.payload.get("capture_kind") in {kind.value for kind in source_kinds}
            for event in clean_events
        )
        clean_view = reader.read_session("web-trajectory", exclude_contaminated=True)
        assert all(record.kind not in source_kinds for record in clean_view.records)
        assert all(SOURCE_MARKER not in json.dumps(record.content) for record in clean_view.records)
    finally:
        environment.close()
        store.close()


@pytest.mark.parametrize(
    "provider,field", [("serper", "organic"), ("tavily", "results"), ("exa", "results")]
)
def test_empty_and_malformed_are_distinct(provider, field):
    assert search_results(provider, {field: []}, 5) == []
    with pytest.raises(ValueError):
        search_results(provider, {"error": "service unavailable"}, 5)


def test_fetch_html_evidence_and_projection_are_not_shell_truncated(tmp_path, monkeypatch):
    executor = WebToolExecutor(artifact_dir=tmp_path)
    text = "界" * 2000
    monkeypatch.setattr(
        executor,
        "_request",
        lambda *_: wire_reply(
            f"<p>{text}</p><script>secret-script</script>".encode(), mime="text/html; charset=utf-8"
        ),
    )
    bridge = ExecutorToolBridge(executor, allowed_tool_ids=["web_fetch"])
    result = bridge.dispatch(action("web_fetch", {"url": "https://example.org/"}), CONTEXT)
    assert result.record is not None
    output = json.loads(result.observation_payload(max_stream_bytes=64 * 1024)["stdout"])
    assert output["text"] == text
    assert not output["truncated"]
    bounded = result.observation_payload()
    assert bounded["ok"] is False
    assert bounded["stdout"] == ""
    assert bounded["error"]["code"] == "observation_too_large"
    assert result.record.stdout == result.response.stdout
    assert json.loads(result.record.stdout)["text"] == text
    evidence = json.loads(Path(result.response.artifacts[0].location).read_text())
    assert "secret-script" in base64.b64decode(evidence["body_base64"]).decode()
    bridge.close()
    assert (
        executor.execute(
            ToolRequest("2", "web_fetch", {"url": "https://example.org/"}), CONTEXT
        ).exit_code
        != 0
    )


@pytest.mark.parametrize(
    "status,code", [(401, "authentication_failed"), (429, "rate_limited"), (500, "http_error")]
)
def test_http_failures_not_empty_results(tmp_path, monkeypatch, status, code):
    executor = WebToolExecutor(artifact_dir=tmp_path, api_key="secret")
    monkeypatch.setattr(
        executor, "_request", lambda *_: {"error": "http_error", "http_status": status}
    )
    response = executor.execute(ToolRequest("1", "web_search", {"query": "q"}), CONTEXT)
    assert response.exit_code != 0 and not response.stdout and not response.artifacts
    assert json.loads(response.stderr)["error"] == code


def test_schema_allowlist_and_global_budget(tmp_path, monkeypatch):
    executor = WebToolExecutor(artifact_dir=tmp_path, api_key="secret")
    monkeypatch.setattr(executor, "_request", lambda *_: wire_reply({"results": []}))
    catalog = ToolCatalog(WEB_TOOL_SPECS)
    assert isinstance(
        catalog.resolve(ToolRequest("0", "web_search", {"query": "q", "key": "x"})), ToolError
    )
    child = ExecutorToolBridge(executor, allowed_tool_ids=["web_search"])
    router = RoutedToolBridge({"web_search": child}, catalog=catalog, max_tool_calls=1)
    assert router.dispatch(action("web_search", {"query": "q"}), CONTEXT).record
    assert router.dispatch(action("web_search", {"query": "q"}), CONTEXT).refused
    router.close()


def test_deployment_only_for_granted_tools(tmp_path, monkeypatch):
    monkeypatch.delenv("ALPHAAPOLLO_WEB_ARTIFACT_DIR", raising=False)
    assert web_environment(["bash"]) == {}
    with pytest.raises(ValueError, match="ARTIFACT_DIR"):
        web_environment(["web_fetch"])
    monkeypatch.setenv("ALPHAAPOLLO_WEB_ARTIFACT_DIR", str(tmp_path))
    monkeypatch.setenv("ALPHAAPOLLO_WEB_SEARCH_PROVIDER", "exa")
    monkeypatch.setenv("EXA_API_KEY", "test-exa")
    monkeypatch.setenv("TAVILY_API_KEY", "test-tavily")
    config = web_environment(["web_search"])
    assert config["EXA_API_KEY"] == "test-exa" and "TAVILY_API_KEY" not in config
    assert "EXA_API_KEY" not in web_environment(["web_fetch"])


@pytest.mark.parametrize(
    "url",
    [
        "file:///etc/passwd",
        "http://u:p@example.org/",
        "ftp://example.org/",
        "http://example.org:22/",
        "https://example.org/\r\nInjected:yes",
    ],
)
def test_invalid_urls(url):
    with pytest.raises(ValueError):
        _http.checked_url(url)


@pytest.mark.parametrize(
    "address", ["127.0.0.1", "10.0.0.1", "169.254.169.254", "::1", "::ffff:127.0.0.1"]
)
def test_public_dns_validation(address, monkeypatch):
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda *a, **k: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (address, 80))],
    )
    with pytest.raises(ValueError, match="non_public"):
        _http._public_addresses("host.example", 80)


def test_worker_rejects_private_address_without_network():
    result = subprocess.run(
        [sys.executable, "-I", _http.__file__],
        input=json.dumps({"url": "http://127.0.0.1/"}),
        capture_output=True,
        text=True,
        timeout=5,
    )
    assert result.returncode == 0
    assert json.loads(result.stdout)["error"] == "non_public_address"


def test_timeout_is_reported_and_subprocess_has_no_secret_argv(tmp_path, monkeypatch):
    executor = WebToolExecutor(artifact_dir=tmp_path, api_key="secret")

    def run(args, **kwargs):
        assert "secret" not in str(args)
        assert "secret" in kwargs["input"]
        assert kwargs["timeout"] == 2
        assert json.loads(kwargs["input"])["timeout_s"] == 2
        raise subprocess.TimeoutExpired(args, 2)

    monkeypatch.setattr(subprocess, "run", run)
    response = executor.execute(ToolRequest("1", "web_search", {"query": "q"}), CONTEXT)
    assert response.exit_code == 124
    assert "secret" not in response.stderr


def test_transport_pins_address_and_rechecks_redirect(monkeypatch):
    """A public page redirect cannot connect to a private destination."""
    addresses, connections = [], []

    def resolve(host, port, **kwargs):
        addresses.append(host)
        ip = "93.184.216.34" if host == "example.org" else "127.0.0.1"
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, port))]

    class Sock:
        def __init__(self, *args):
            pass

        def settimeout(self, value):
            pass

        def connect(self, address):
            connections.append(address)

        def close(self):
            pass

    class Response:
        status = 302

        def getheader(self, name, default=None):
            return "http://internal.example/" if name == "Location" else default

    class Connection:
        def __init__(self, *args, **kwargs):
            pass

        def request(self, *args):
            pass

        def getresponse(self):
            return Response()

        def close(self):
            pass

    monkeypatch.setattr(socket, "getaddrinfo", resolve)
    monkeypatch.setattr(socket, "socket", Sock)
    monkeypatch.setattr(_http.http.client, "HTTPConnection", Connection)
    with pytest.raises(ValueError, match="non_public_address"):
        _http.request_bytes({"url": "http://example.org/"})
    assert addresses == ["example.org", "internal.example"]
    assert connections == [("93.184.216.34", 80)]
    with pytest.raises(ValueError, match="redirect_rejected"):
        _http.request_bytes(
            {"url": "http://example.org/", "body": {}, "headers": {"Authorization": "secret"}}
        )


def test_transport_rejects_oversize_body_and_closes(monkeypatch):
    closed = []

    class Sock:
        def __init__(self, *args):
            pass

        def settimeout(self, value):
            pass

        def connect(self, address):
            pass

        def close(self):
            closed.append("socket")

    class Response:
        status = 200

        def getheader(self, name, default=None):
            return default

        def read(self, count):
            assert count == _http.MAX_BYTES + 1
            return b"a" * count

    class Connection:
        def __init__(self, *args, **kwargs):
            pass

        def request(self, *args):
            pass

        def getresponse(self):
            return Response()

        def close(self):
            closed.append("connection")

    monkeypatch.setattr(
        _http,
        "_public_addresses",
        lambda *args: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 80))],
    )
    monkeypatch.setattr(socket, "socket", Sock)
    monkeypatch.setattr(_http.http.client, "HTTPConnection", Connection)
    with pytest.raises(ValueError, match="response_too_large"):
        _http.request_bytes({"url": "http://example.org/"})
    assert closed == ["connection", "socket"]


@pytest.mark.parametrize(
    "mime,code",
    [("application/zip", "unsupported_content_type"), ("text/plain", "offset_out_of_range")],
)
def test_fetch_rejects_unsupported_type_and_bad_offset(tmp_path, monkeypatch, mime, code):
    executor = WebToolExecutor(artifact_dir=tmp_path)
    monkeypatch.setattr(executor, "_request", lambda *_: wire_reply(b"abc", mime=mime))
    response = executor.execute(
        ToolRequest(
            "f",
            "web_fetch",
            {
                "url": "https://example.org/",
                "start_char": 4,
            },
        ),
        CONTEXT,
    )
    assert json.loads(response.stderr)["error"] == code
    assert not response.artifacts


def test_fetch_slice_identifies_truncation_and_retains_full_text(tmp_path, monkeypatch):
    executor = WebToolExecutor(artifact_dir=tmp_path)
    monkeypatch.setattr(executor, "_request", lambda *_: wire_reply(b"abcdef", mime="text/plain"))
    response = executor.execute(
        ToolRequest(
            "f",
            "web_fetch",
            {
                "url": "https://example.org/",
                "start_char": 2,
                "max_chars": 2,
            },
        ),
        CONTEXT,
    )
    result = json.loads(response.stdout)
    assert (result["text"], result["start_char"], result["end_char"]) == ("cd", 2, 4)
    assert result["truncated"] and result["total_chars"] == 6
    assert json.loads(Path(response.artifacts[0].location).read_text())["text"] == "abcdef"


def test_total_deadline_kills_and_reaps_worker(tmp_path, monkeypatch):
    import alphaapollo.tool_execution.tools.web.executor as module

    pid_file = tmp_path / "pid"
    (tmp_path / "_http.py").write_text(
        "import os, pathlib, time\n"
        f"pathlib.Path({str(pid_file)!r}).write_text(str(os.getpid()))\n"
        "time.sleep(30)\n"
    )
    run = subprocess.run

    def stalled_worker(argv, **kwargs):
        assert argv == [sys.executable, "-I", "-m", "alphacore.execution.tools.web._http"]
        return run([sys.executable, "-I", str(tmp_path / "_http.py")], **kwargs)

    monkeypatch.setattr(module.subprocess, "run", stalled_worker)
    executor = WebToolExecutor(artifact_dir=tmp_path)
    response = executor.execute(
        ToolRequest("f", "web_fetch", {"url": "https://example.org/"}),
        ExecutionContext(session_id="deadline", timeout_s=0.5),
    )
    assert response.exit_code == 124
    pid = int(pid_file.read_text())
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


@pytest.mark.parametrize("tls", [False, True])
def test_connection_falls_back_across_validated_addresses_and_keeps_tls_host(monkeypatch, tls):
    addresses = [
        (socket.AF_INET6, socket.SOCK_STREAM, 6, "", ("2606:4700:4700::1111", 443, 0, 0)),
        (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("1.1.1.1", 443)),
    ]
    sockets, attempted, tls_hosts = [], [], []

    class Sock:
        def __init__(self, family, *args):
            self.family, self.closed, self.timeouts = family, False, []
            sockets.append(self)

        def settimeout(self, timeout):
            self.timeouts.append(timeout)

        def connect(self, address):
            attempted.append(address)
            if self.family == socket.AF_INET6:
                raise OSError("Network unreachable")

        def close(self):
            self.closed = True

    class TLSContext:
        def wrap_socket(self, sock, *, server_hostname):
            tls_hosts.append(server_hostname)
            return sock

    monkeypatch.setattr(_http, "_public_addresses", lambda host, port: addresses)
    monkeypatch.setattr(_http.time, "monotonic", lambda: 0)
    monkeypatch.setattr(socket, "socket", Sock)
    monkeypatch.setattr(_http.ssl, "create_default_context", TLSContext)
    result = _http._connect_public("source.example", 443, tls=tls, deadline=20)

    assert attempted == [address[4] for address in addresses]
    assert sockets[0].closed
    assert not result.closed
    assert result is sockets[1]
    assert sockets[0].timeouts == [10]
    assert tls_hosts == (["source.example"] if tls else [])
    result.close()


def test_connection_fallback_reserves_time_and_closes_every_failed_socket(monkeypatch):
    now = [0.0]
    attempts, closed = [], []
    addresses = [
        (socket.AF_INET, socket.SOCK_STREAM, 6, "", (address, 80))
        for address in ("1.1.1.1", "8.8.8.8", "9.9.9.9")
    ]

    class Sock:
        def __init__(self, *args):
            self.timeout = None

        def settimeout(self, timeout):
            self.timeout = timeout

        def connect(self, address):
            attempts.append((address, self.timeout))
            now[0] += self.timeout
            raise TimeoutError("connection timed out")

        def close(self):
            closed.append(self)

    monkeypatch.setattr(_http, "_public_addresses", lambda *args: addresses)
    monkeypatch.setattr(_http.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(socket, "socket", Sock)
    with pytest.raises(TimeoutError):
        _http._connect_public("source.example", 80, tls=False, deadline=9)
    assert [address for address, _ in attempts] == [address[4] for address in addresses]
    assert [timeout for _, timeout in attempts] == [3, 3, 3]
    assert now[0] == 9
    assert len(closed) == 3


def test_expired_connection_deadline_does_not_create_a_socket(monkeypatch):
    monkeypatch.setattr(_http.time, "monotonic", lambda: 1)
    monkeypatch.setattr(
        _http,
        "_public_addresses",
        lambda *args: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("1.1.1.1", 80))],
    )
    monkeypatch.setattr(socket, "socket", lambda *args: pytest.fail("deadline expired"))
    with pytest.raises(TimeoutError):
        _http._connect_public("source.example", 80, tls=False, deadline=1)


def test_worker_timeout_is_reported_as_timeout(tmp_path, monkeypatch):
    executor = WebToolExecutor(artifact_dir=tmp_path)
    monkeypatch.setattr(executor, "_request", lambda *_: {"error": "timeout"})
    response = executor.execute(
        ToolRequest("call", "web_fetch", {"url": "https://example.org"}), CONTEXT
    )
    assert response.exit_code == 124
    assert json.loads(response.stderr)["error"] == "timeout"


@pytest.mark.parametrize("timeout", [True, 0, -1, float("nan"), float("inf"), "30"])
def test_worker_rejects_invalid_system_timeouts_before_network(timeout):
    with pytest.raises(ValueError, match="invalid_timeout"):
        _http.request_bytes({"url": "https://example.org", "timeout_s": timeout})


def test_dns_answers_are_all_validated_before_any_connection(monkeypatch):
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda *args, **kwargs: [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("1.1.1.1", 80)),
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 80)),
        ],
    )
    monkeypatch.setattr(socket, "socket", lambda *args: pytest.fail("unsafe DNS answer"))
    with pytest.raises(ValueError, match="non_public_address"):
        _http._connect_public("source.example", 80, tls=False, deadline=10)
