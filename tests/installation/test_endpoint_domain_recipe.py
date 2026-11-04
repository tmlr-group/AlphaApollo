"""Admission and real HTTP budget contracts for the server-only example recipe."""

from __future__ import annotations

import hashlib
import http.client
import http.server
import importlib.util
import json
import threading
from contextlib import contextmanager
from pathlib import Path

import pytest

SCRIPT = (
    Path(__file__).resolve().parents[2] / "examples/standalone_domains/check_endpoint_profile.py"
)
spec = importlib.util.spec_from_file_location("endpoint_domain_recipe", SCRIPT)
recipe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(recipe)


def admission():
    return {
        "status": "passed",
        "model_id": "Qwen/Qwen3.8-27B-FP8",
        "model_revision": "017b9c7af6b5689d5dd426a76e0bc077eb5ca20a",
        "base_url": "http://127.0.0.1:19641/v1",
        "model_alias": "admitted-qwen",
        "tensor_parallel_size": 2,
        "context_length": 8192,
        "max_concurrency": 1,
        "non_thinking": True,
        "gpu_uuids": [
            "GPU-3d4dff07-03fb-36e1-d48f-8bcaa7c065f2",
            "GPU-463cf004-ec82-bec3-f2ba-6ebc95c76ea3",
        ],
        "runtime_manifest_sha256": "1" * 64,
        "model_manifest_sha256": "2" * 64,
        "template_sha256": "3" * 64,
        "fp8_a100_execution_path": "test-only declared admission, not GPU evidence",
    }


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("status", "pending"),
        ("base_url", "http://remote.example/v1"),
        ("model_revision", "main"),
        ("model_id", "Qwen/Qwen3.8-27B"),
        ("gpu_uuids", ["unapproved-gpu"]),
        ("tensor_parallel_size", 1),
        ("context_length", 32768),
        ("max_concurrency", 2),
        ("non_thinking", False),
        ("runtime_manifest_sha256", "unknown"),
        ("fp8_a100_execution_path", ""),
    ],
)
def test_endpoint_recipe_refuses_unadmitted_profiles(tmp_path, key, value):
    payload = admission()
    payload[key] = value
    path = tmp_path / "admission.json"
    path.write_text(json.dumps(payload))
    with pytest.raises(AssertionError):
        recipe.validate_admission(path, hashlib.sha256(path.read_bytes()).hexdigest())


def test_endpoint_recipe_binds_the_exact_receipt(tmp_path):
    path = tmp_path / "admission.json"
    payload = admission()
    path.write_text(json.dumps(payload))
    assert recipe.validate_admission(path, recipe.digest(path)) == payload
    with pytest.raises(AssertionError, match="digest mismatch"):
        recipe.validate_admission(path, "f" * 64)


@contextmanager
def server(handler):
    owned = http.server.HTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=owned.serve_forever)
    thread.start()
    try:
        yield owned
    finally:
        owned.shutdown()
        owned.server_close()
        thread.join(5)
        assert not thread.is_alive()


def request(port, payload):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        connection.request(
            "POST",
            "/v1/chat/completions",
            json.dumps(payload),
            {"Content-Type": "application/json"},
        )
        response = connection.getresponse()
        body = response.read()
        return response.status, body
    finally:
        connection.close()


def test_endpoint_recipe_enforces_budget_before_forwarding_and_leaves_server_alive(tmp_path):
    forwarded = []

    class Endpoint(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            forwarded.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(200)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"{}")

    report = {"requests": []}
    payload = {
        "model": "admitted-qwen",
        "max_tokens": 256,
        "temperature": 0,
        "top_p": 1,
        "seed": 0,
        "messages": [{"role": "user", "content": "controlled protocol probe"}],
    }
    with server(Endpoint) as endpoint:
        gate = recipe.build_gate(
            report, tmp_path, "admitted-qwen", 2, lambda: None, endpoint.server_port
        )
        with server(gate) as proxy:
            for invalid in ({"max_tokens": 257}, {"model": "wrong"}, {"stream": True}):
                assert request(proxy.server_port, payload | invalid)[0] == 400
            assert forwarded == []
            assert request(proxy.server_port, payload) == (200, b"{}")
            assert request(proxy.server_port, payload) == (200, b"{}")
            assert request(proxy.server_port, payload)[0] == 429
            assert len(forwarded) == len(report["requests"]) == 2
            assert all(
                row["chat_template_kwargs"] == {"enable_thinking": False} for row in forwarded
            )
            assert (tmp_path / "response-0.json").read_bytes() == b"{}"
            assert (tmp_path / "response-1.json").read_bytes() == b"{}"
            assert "frozen request limit exceeded" in report["gate_errors"]
        # Closing our proxy must not stop the separately owned endpoint.
        assert request(endpoint.server_port, payload)[0] == 200


def test_endpoint_recipe_preserves_frozen_math_and_scene_inputs():
    old_spec = importlib.util.spec_from_file_location(
        "mac_domain_recipe", SCRIPT.with_name("check_profile.py")
    )
    old = importlib.util.module_from_spec(old_spec)
    old_spec.loader.exec_module(old)
    assert recipe.MATH_CODE == old.MATH_CODE
    assert recipe.SCENE_SHA == old.SCENE_SHA


def test_endpoint_recipe_requires_explicit_admitted_alternate_port(tmp_path):
    path = tmp_path / "alternate.json"
    payload = admission()
    endpoint = "http://127.0.0.1:19642/v1"
    payload["base_url"] = endpoint
    path.write_text(json.dumps(payload))
    with pytest.raises(AssertionError, match="unadmitted base_url"):
        recipe.validate_admission(path, recipe.digest(path))
    assert recipe.validate_admission(path, recipe.digest(path), endpoint) == payload
    with pytest.raises(AssertionError):
        recipe.validate_admission(path, recipe.digest(path), "http://127.0.0.1:19643/v1")
