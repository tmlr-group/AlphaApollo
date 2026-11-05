"""Native trial deadlines reach real HTTP transport and resource cleanup."""

import json
import threading
import time
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from alphaapollo.applications.optimization.adapters.prompt import WorkflowPromptSampler
from alphaapollo.applications.optimization.adapters.workflow.deadline import trial_control
from alphaapollo.applications.optimization.adapters.workflow.runtime import (
    WorkflowArtifactAdapter,
    WorkflowEvidenceCollector,
)
from alphaapollo.tool_execution.control import RunControl
from alphaapollo.workflows.config import ResourceConfig, parse_run_config
from alphaapollo.workflows.records import WorkflowInput
from tests.integration.workflows.test_main import _run_mapping


@pytest.mark.parametrize("timeout", [0, -1, True, float("inf"), float("nan")])
def test_invalid_deadline_rejected(timeout):
    with pytest.raises(ValueError, match="finite and positive"):
        RunControl(timeout_s=timeout)


def test_unsupported_profile_fails_before_dispatch(tmp_path):
    config = parse_run_config(_run_mapping(tmp_path))
    config = replace(config, environment=ResourceConfig(type="default", options={}))
    with pytest.raises(ValueError, match="no deadline contract"):
        trial_control(config, 1)
    assert not config.output.directory.exists()


@pytest.mark.parametrize("operation", ["sample", "collect"])
def test_deadline_interrupts_stalled_http_and_closes_owned_pool(tmp_path, monkeypatch, operation):
    import openai

    entered = threading.Event()
    release = threading.Event()
    requests = []

    class Model(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            requests.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            entered.set()
            release.wait(2)
            self.close_connection = True

    server = ThreadingHTTPServer(("127.0.0.1", 0), Model)
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    closed = []
    original_close = openai.OpenAI.close

    def close(client):
        closed.append(client)
        original_close(client)

    monkeypatch.setattr(openai.OpenAI, "close", close)
    raw = _run_mapping(tmp_path)
    raw["runtimes"]["solver"]["options"]["backend"] = {
        "type": "openai_compatible",
        "options": {
            "base_url": f"http://127.0.0.1:{server.server_port}/v1",
            "api_key": "test",
            "timeout": 30,
            "max_retries": 3,
        },
    }
    config = parse_run_config(raw)
    inputs = [WorkflowInput("p", "public problem")]
    try:
        started = time.monotonic()
        with pytest.raises((TimeoutError, openai.APITimeoutError)):
            if operation == "sample":
                sampler = WorkflowPromptSampler(
                    config, role_id="solver", inputs=inputs, output_root=tmp_path / "search"
                )
                sampler.sample_with_timeout("seed", inputs[0].problem, timeout_s=0.3)
            else:
                adapter = WorkflowArtifactAdapter(config)
                collector = WorkflowEvidenceCollector(
                    adapter, config, inputs=inputs, output_root=tmp_path / "collect"
                )
                collector.collect(adapter.seed_version, "candidate", timeout_s=0.3)
        assert time.monotonic() - started < 1.5
        assert entered.is_set() and len(requests) == 1
        assert closed and all(client.is_closed() for client in closed)
    finally:
        release.set()
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
        assert not thread.is_alive()
