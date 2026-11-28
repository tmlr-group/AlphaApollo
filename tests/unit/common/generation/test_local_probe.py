"""Real loopback responses exercise the whole local probe timeout."""

import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

from alphaapollo.reasoning.agents.model.local import server_properties
from alphaapollo.task_service.models.config import properties
from alphaapollo.task_service.models.tokens import TokenMeter
from alphaapollo.workflows.config import compose_config_mapping

ROOT = Path(__file__).resolve().parents[4]


@pytest.fixture
def endpoint():
    state = {"phase": "fast", "calls": []}
    stop = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def answer(self):
            body = state.get("raw", b'{"is_sleeping":false,"input_tokens":7,"tokens":[]}')
            if self.command == "POST":
                state["body"] = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            state["calls"].append((self.command, self.path))
            if state["phase"] == "redirect":
                self.send_response(307)
                self.send_header("Location", "/redirected")
                self.end_headers()
                return
            headers = f"HTTP/1.1 200 OK\r\nContent-Length: {len(body)}\r\n\r\n".encode()
            try:
                if state["phase"] != "headers":
                    self.wfile.write(headers)
                if state["phase"] == "bulk":
                    self.wfile.write(body)
                    return
                for part in headers if state["phase"] == "headers" else body:
                    self.wfile.write(bytes([part]))
                    self.wfile.flush()
                    if stop.wait(0.04 if state["phase"] != "fast" else 0.001):
                        return
                if state["phase"] == "headers":
                    self.wfile.write(body)
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass

        do_GET = answer
        do_POST = answer

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}", state
    stop.set()
    server.shutdown()
    server.server_close()
    thread.join(3)
    assert not thread.is_alive()


def invoke(client, base):
    if client == "metadata":
        return server_properties(base + "/v1", timeout=0.2)
    if client == "manager":
        return properties(base)
    raw = compose_config_mapping(ROOT / "examples/basic/local_inference/workflow.yaml")
    options = raw["runtimes"]["solver"]["options"]["backend"]["options"]
    options.update(base_url=base + "/v1", timeout=0.2)
    return TokenMeter(options).post(
        "/tokenize", {"content": "", "add_special": False, "with_pieces": False}
    )


@pytest.mark.parametrize("client", ["metadata", "manager", "counter"])
@pytest.mark.parametrize("phase", ["headers", "body"])
def test_trickled_response_cannot_extend_probe_timeout(endpoint, client, phase):
    base, state = endpoint
    state["phase"] = phase
    started = time.monotonic()
    if client == "metadata":
        assert invoke(client, base) == {"status": "unavailable"}
    else:
        with pytest.raises(TimeoutError):
            invoke(client, base)
    assert time.monotonic() - started < (1.5 if client == "manager" else 1)
    assert len(state["calls"]) == 1


@pytest.mark.parametrize("client", ["metadata", "manager", "counter"])
def test_fragmented_complete_response_still_works(endpoint, monkeypatch, client):
    base, state = endpoint
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")
    monkeypatch.setenv("ALL_PROXY", "http://127.0.0.1:9")
    result = invoke(client, base)
    if client == "metadata":
        assert result["status"] == "server_reported"
    else:
        assert result["is_sleeping"] is False
    assert state["calls"] == [("POST", "/tokenize") if client == "counter" else ("GET", "/props")]
    if client == "counter":
        assert state["body"] == {"content": "", "add_special": False, "with_pieces": False}


@pytest.mark.parametrize("outcome", ["success", "timeout", "cancel", "callback_error"])
def test_probe_workers_are_settled_before_return(endpoint, monkeypatch, outcome):
    from alphacore.execution import owned_process

    from alphaapollo.reasoning.agents.model import _local_probe

    base, state = endpoint
    spawned = []
    original = owned_process.run_process_group

    def tracked(*args, **kwargs):
        kwargs["on_spawn"] = spawned.append
        return original(*args, **kwargs)

    monkeypatch.setattr(owned_process, "run_process_group", tracked)
    if outcome != "success":
        state["phase"] = "body"

    def cancelled():
        if state["calls"] and outcome == "callback_error":
            raise RuntimeError("synthetic cancellation callback failed")
        return bool(state["calls"]) and outcome == "cancel"

    if outcome == "success":
        assert _local_probe.request(base + "/props", timeout=2)["is_sleeping"] is False
    else:
        expected = {
            "timeout": TimeoutError,
            "cancel": InterruptedError,
            "callback_error": RuntimeError,
        }
        with pytest.raises(expected[outcome]):
            _local_probe.request(
                base + "/props", timeout=0.2 if outcome == "timeout" else 3, cancelled=cancelled
            )
    assert len(spawned) == 1
    with pytest.raises(ChildProcessError):
        os.waitpid(spawned[0], os.WNOHANG)
    with pytest.raises(ProcessLookupError):
        os.killpg(spawned[0], 0)


@pytest.mark.parametrize("kind", ["redirect", "oversize", "nesting"])
def test_unusable_response_is_refused_without_retry(endpoint, kind):
    from alphaapollo.reasoning.agents.model import _local_probe

    base, state = endpoint
    state["phase"] = "redirect" if kind == "redirect" else "bulk"
    if kind == "oversize":
        state["raw"] = b" " * (_local_probe.RESPONSE_LIMIT + 1)
    elif kind == "nesting":
        state["raw"] = b"[" * 2000 + b"0" + b"]" * 2000
    with pytest.raises(ValueError):
        _local_probe.request(base + "/props", timeout=2)
    assert state["calls"] == [("GET", "/props")]


@pytest.mark.parametrize("timeout", [0, True, float("nan")])
def test_invalid_timeout_is_refused_before_io(endpoint, timeout):
    from alphaapollo.reasoning.agents.model import _local_probe

    base, state = endpoint
    with pytest.raises(ValueError):
        _local_probe.request(base + "/props", timeout=timeout)
    assert not state["calls"]


@pytest.mark.parametrize(
    "path,body",
    [("/v1/chat/completions", {}), ("/tokenize", None), ("/props", {}), ("/props?token=x", None)],
)
def test_probe_cannot_dispatch_generation_or_other_paths(endpoint, path, body):
    from alphaapollo.reasoning.agents.model import _local_probe

    base, state = endpoint
    with pytest.raises(ValueError):
        _local_probe.request(base + path, body=body, timeout=2)
    assert not state["calls"]


def test_probe_request_bound_and_core_capability_fail_before_io(endpoint, monkeypatch):
    from alphacore.execution import owned_process

    from alphaapollo.reasoning.agents.model import _local_probe

    base, state = endpoint
    with pytest.raises(ValueError, match="256 KiB"):
        _local_probe.request(
            base + "/tokenize", body={"content": "x" * _local_probe.REQUEST_LIMIT}, timeout=2
        )
    monkeypatch.setattr(owned_process, "PROCESS_GROUP_API_VERSION", 1)
    with pytest.raises(RuntimeError, match="API v2"):
        _local_probe.request(base + "/props", timeout=2)
    assert not state["calls"]


def test_counter_uses_deadline_set_after_construction(endpoint):
    base, state = endpoint
    state["phase"] = "body"
    raw = compose_config_mapping(ROOT / "examples/basic/local_inference/workflow.yaml")
    options = raw["runtimes"]["solver"]["options"]["backend"]["options"]
    options.update(base_url=base + "/v1", timeout=5)
    meter = TokenMeter(options)
    options["local_profile"]["dispatch_deadline"] = time.monotonic() + 0.2
    started = time.monotonic()
    with pytest.raises(TimeoutError):
        meter.post("/tokenize", {"content": ""})
    assert time.monotonic() - started < 1
    assert state["calls"] == [("POST", "/tokenize")]
    state["calls"].clear()
    options["local_profile"]["dispatch_deadline"] = time.monotonic() - 1
    with pytest.raises(TimeoutError):
        meter.post("/tokenize", {"content": ""})
    assert not state["calls"]


@pytest.mark.parametrize("client", ["metadata", "context"])
def test_stop_interrupts_inflight_probe(endpoint, tmp_path, client):
    from alphaapollo.task_service.conversations.context import DEFAULTS, ContextGuard, snapshot
    from alphaapollo.task_service.storage import read_json
    from alphaapollo.tool_execution.control import RunControl, StopRequested

    base, state = endpoint
    state["phase"] = "body"
    control = RunControl(timeout_s=10)

    def stop_after_dispatch():
        for _ in range(400):
            if state["calls"]:
                control.cancel()
                return
            time.sleep(0.005)

    stopper = threading.Thread(target=stop_after_dispatch)
    stopper.start()
    started = time.monotonic()
    try:
        with pytest.raises(StopRequested):
            if client == "metadata":
                server_properties(base + "/v1", 5, control)
            else:
                raw = compose_config_mapping(ROOT / "examples/basic/local_inference/workflow.yaml")
                options = raw["runtimes"]["solver"]["options"]["backend"]["options"]
                options.update(base_url=base + "/v1", timeout=5)
                plan = snapshot(tmp_path, [], {**DEFAULTS, "enabled": True}, [])
                guard = ContextGuard(tmp_path, plan, options, cancelled=lambda: control.cancelled)
                guard.prepare(
                    [{"role": "user", "content": "Synthetic goal"}],
                    [],
                    SimpleNamespace(max_tokens=128, temperature=0, top_p=1),
                    model=options["local_profile"]["served_model"],
                    provider_options={},
                )
        assert time.monotonic() - started < 1
        assert len(state["calls"]) == 1
        if client == "context":
            report = read_json(tmp_path, "context.json")
            assert report["requests"][0]["status"] == "rejected"
            assert "messages_sha256" not in report["requests"][0]
    finally:
        stopper.join(3)
    assert not stopper.is_alive()
