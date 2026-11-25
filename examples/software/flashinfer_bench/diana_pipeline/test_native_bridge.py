"""Real Diana bridge + installed Pi; scripted local model, no GPU/model service."""

import copy
import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from transport import prepare


def test_real_diana_pi_cap_and_context_policy(tmp_path):
    cli = os.environ.get("ALPHADIANA_PI_BIN")
    if not cli:
        pytest.skip("Set ALPHADIANA_PI_BIN to installed Pi 1.5.0")
    from alphadiana.harness._native.deploy import bridge
    if os.environ.get("FLASHINFER_PI_BRIDGE"):
        from types import SimpleNamespace
        bridge = SimpleNamespace(__file__=os.environ["FLASHINFER_PI_BRIDGE"])

    config = json.loads((Path(__file__).parent / "config.json").read_text())
    calls = []

    class Provider(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            sent = prepare(body, self.path, config["transport_sampling"])
            if self.path == "/tokenize":
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"count":123,"max_model_len":262144}')
                return
            calls.append(sent)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            delta = {
                "role": "assistant",
                "tool_calls": [
                    {
                        "index": 0,
                        "id": f"call-{len(calls)}",
                        "type": "function",
                        "function": {
                            "name": "write",
                            "arguments": json.dumps(
                                {"path": "main.py", "content": f"# native turn {len(calls)}"}
                            ),
                        },
                    }
                ],
            }
            for choices, usage in [
                ([{"index": 0, "delta": delta, "finish_reason": None}], None),
                ([{"index": 0, "delta": {}, "finish_reason": "tool_calls"}], None),
                ([], {"prompt_tokens": 123, "completion_tokens": 10, "total_tokens": 133}),
            ]:
                event = {
                    "id": "fixture",
                    "object": "chat.completion.chunk",
                    "created": 1,
                    "model": "qwen3.8-27b-fp8",
                    "choices": choices,
                }
                if usage:
                    event["usage"] = usage
                self.wfile.write(("data: " + json.dumps(event) + "\n\n").encode())
            self.wfile.write(b"data: [DONE]\n\n")

    server = ThreadingHTTPServer(("127.0.0.1", 0), Provider)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    pi = copy.deepcopy(config["pi"])
    pi.update(pi_bin=cli, api_base=f"http://127.0.0.1:{server.server_port}/v1", max_turns=2)
    request = {
        "harness": "pi",
        "work_dir": str(tmp_path),
        "problem": "Write main.py repeatedly.",
        "config": pi,
    }
    env = {
        **os.environ,
        "HOME": str(tmp_path / "home"),
        "PATH": "/opt/homebrew/bin:" + os.environ["PATH"],
    }
    try:
        result = subprocess.run(
            [sys.executable, bridge.__file__],
            input=json.dumps(request),
            capture_output=True,
            text=True,
            env=env,
            timeout=45,
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
    assert result.returncode == 0, result.stderr
    response = json.loads(result.stdout)
    assert len(calls) == 2
    assert response["response_json"]["turn_budget"]["completed_turns"] == 2
    assert (tmp_path / "main.py").read_text() == "# native turn 2"
    for sent in calls:
        assert sent.get("max_tokens", sent.get("max_completion_tokens")) == 131072 - 123
        assert sent["top_k"] == 20 and sent["reasoning_effort"] == "medium"
        assert sent["temperature"] == 1 and sent["top_p"] == 0.95 and sent["seed"] == 0
    assert len(response["response_json"]["runtime_budgets"]) == 2
