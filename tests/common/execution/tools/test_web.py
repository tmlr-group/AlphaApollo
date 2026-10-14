"""Offline Web contracts using constructed provider replies, not live API evidence."""

from __future__ import annotations

import base64
import json
import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest

from alphaapollo.common.environment.default import ExecutorToolBridge, RoutedToolBridge
from alphaapollo.common.execution.tools.base import ExecutionContext, ToolError, ToolRequest
from alphaapollo.common.execution.tools.registry import ToolCatalog
from alphaapollo.common.execution.tools.web import (
    WEB_TOOL_SPECS,
    WebToolExecutor,
    _http,
    web_environment,
)
from alphaapollo.common.execution.tools.web.web_search import search_results

CONTEXT = ExecutionContext(session_id="web-test", timeout_s=2)


def action(tool, arguments):
    return {"id": "call", "function": {"name": tool, "arguments": arguments}}


def wire_reply(payload, *, mime="application/json"):
    content = json.dumps(payload).encode() if isinstance(payload, dict) else payload
    return {
        "url": "https://example.org/",
        "content_type": mime,
        "body_base64": base64.b64encode(content).decode(),
    }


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
    evidence = Path(response.artifacts[0].location).read_text()
    assert json.loads(evidence)["response"] == reply
    assert "test-secret" not in evidence + response.stdout + response.stderr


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
    output = json.loads(result.observation_payload()["stdout"])
    assert output["text"] == text
    assert not output["truncated"]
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
    import alphaapollo.common.execution.tools.web.executor as module

    pid_file = tmp_path / "pid"
    (tmp_path / "_http.py").write_text(
        "import os, pathlib, time\n"
        f"pathlib.Path({str(pid_file)!r}).write_text(str(os.getpid()))\n"
        "time.sleep(30)\n"
    )
    monkeypatch.setattr(module, "__file__", str(tmp_path / "executor.py"))
    executor = WebToolExecutor(artifact_dir=tmp_path)
    response = executor.execute(
        ToolRequest("f", "web_fetch", {"url": "https://example.org/"}),
        ExecutionContext(session_id="deadline", timeout_s=0.5),
    )
    assert response.exit_code == 124
    pid = int(pid_file.read_text())
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)
