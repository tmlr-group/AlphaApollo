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
        "schema": "alpha.original-fp8-runtime.v1",
        "service_live": True,
        "model": "alpha-qwen-original-fp8",
        "revision": "017b9c7af6b5689d5dd426a76e0bc077eb5ca20a",
        "api_base": "http://127.0.0.1:19641/v1",
        "tensor_parallel_size": 2,
        "context_window": 8192,
        "weight_quantization": "fp8",
        "activation_dtype": "bfloat16",
        "execution_path": "marlin-w8a16",
        "non_thinking": True,
        "gpu_uuids": [
            "GPU-3d4dff07-03fb-36e1-d48f-8bcaa7c065f2",
            "GPU-463cf004-ec82-bec3-f2ba-6ebc95c76ea3",
        ],
        "inference_lock_sha256": "1" * 64,
        "snapshot_inventory_sha256": "2" * 64,
        "runtime_versions": {"distributions": {"vllm": "0.19.1"}},
        "probes": {"fixture": True},
        "server_pid": 123,
        "server_start_ticks": 456,
    }


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("status", "pending"),
        ("api_base", "http://remote.example/v1"),
        ("revision", "main"),
        ("model", "Qwen/Qwen3.8-27B"),
        ("gpu_uuids", ["unapproved-gpu"]),
        ("tensor_parallel_size", 1),
        ("context_window", 32768),
        ("service_live", False),
        ("schema", "unknown"),
        ("weight_quantization", "bf16"),
        ("runtime_versions", {"vllm": "0.19.1"}),
        ("server_pid", True),
        ("probes", {}),
        ("non_thinking", False),
        ("inference_lock_sha256", "unknown"),
        ("execution_path", ""),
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
    payload["api_base"] = endpoint
    path.write_text(json.dumps(payload))
    with pytest.raises(AssertionError, match="unadmitted api_base"):
        recipe.validate_admission(path, recipe.digest(path))
    assert recipe.validate_admission(path, recipe.digest(path), endpoint) == payload
    with pytest.raises(AssertionError):
        recipe.validate_admission(path, recipe.digest(path), "http://127.0.0.1:19643/v1")


def test_proxy_absolute_deadline_closes_partial_headers_without_client_cooperation(tmp_path):
    import socket
    import time

    report = {"requests": []}
    accepted = threading.Event()
    gate = recipe.build_gate(
        report, tmp_path, "admitted-qwen", 2, lambda: None, 1, request_seconds=0.2
    )

    class Observed(gate):
        def setup(self):
            super().setup()
            accepted.set()

    with (
        server(Observed) as proxy,
        socket.create_connection(("127.0.0.1", proxy.server_port)) as client,
    ):
        client.sendall(b"POST /v1/chat/completions HTTP/1.1\r\n")
        assert accepted.wait(2)
        started = time.monotonic()
        stopped = threading.Event()
        shutdown = threading.Thread(target=lambda: (proxy.shutdown(), stopped.set()))
        shutdown.start()
        try:
            assert stopped.wait(2), "shutdown blocked on a client that never completed headers"
            assert time.monotonic() - started < 2
            client.settimeout(1)
            assert client.recv(1) == b""
        finally:
            gate.cancel()
            shutdown.join(2)
            assert not shutdown.is_alive()
    assert report["requests"] == []


@pytest.mark.parametrize("termination", ["cancel", "deadline"])
def test_proxy_cancel_interrupts_trickled_upstream_and_preserves_external_server(
    tmp_path, termination
):
    import time

    started = threading.Event()
    stopped = threading.Event()
    forwarded = []

    class Endpoint(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            forwarded.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(200)
            self.send_header("Content-Length", "10000")
            self.end_headers()
            started.set()
            try:
                while not stopped.wait(0.01):
                    self.wfile.write(b" ")
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass

    report = {"requests": []}
    payload = {
        "model": "admitted-qwen",
        "max_tokens": 256,
        "temperature": 0,
        "top_p": 1,
        "seed": 0,
        "messages": [],
    }
    with server(Endpoint) as endpoint:
        gate = recipe.build_gate(
            report,
            tmp_path,
            "admitted-qwen",
            2,
            lambda: None,
            endpoint.server_port,
            request_seconds=0.3 if termination == "deadline" else 30,
        )
        with server(gate) as proxy:
            errors = []

            def call():
                try:
                    request(proxy.server_port, payload)
                except (OSError, http.client.HTTPException) as error:
                    errors.append(type(error).__name__)

            client = threading.Thread(target=call)
            client.start()
            assert started.wait(2)
            before = time.monotonic()
            try:
                if termination == "cancel":
                    gate.cancel()
                client.join(2)
                assert not client.is_alive(), "absolute deadline did not interrupt trickled body"
                proxy.shutdown()
                assert not client.is_alive()
                assert time.monotonic() - before < 2
                assert errors, "cancelled transport unexpectedly completed"
            finally:
                stopped.set()
                gate.cancel()
                client.join(2)
        # Discovery is not implemented by this fixture, but the external server
        # still accepts and responds; the recipe did not stop its listener.
        connection = http.client.HTTPConnection("127.0.0.1", endpoint.server_port, timeout=2)
        try:
            connection.request("GET", "/")
            response = connection.getresponse()
            response.read()
            assert response.status == 501
        finally:
            connection.close()
    assert len(forwarded) == 1


def test_proxy_workflow_deadline_overrides_longer_request_timeout(tmp_path):
    import socket
    import time

    report = {"requests": []}
    gate = recipe.build_gate(
        report,
        tmp_path,
        "admitted-qwen",
        2,
        lambda: None,
        1,
        request_seconds=30,
        deadline=time.monotonic() + 0.2,
    )
    with (
        server(gate) as proxy,
        socket.create_connection(("127.0.0.1", proxy.server_port)) as client,
    ):
        client.sendall(b"POST /v1/chat/completions HTTP/1.1\r\n")
        client.settimeout(2)
        assert client.recv(1) == b""
    assert report["requests"] == []


@pytest.mark.parametrize("mode", ["redirect", "trickle", "oversize", "success"])
def test_discovery_worker_is_bounded_and_refuses_redirects(tmp_path, mode):
    import subprocess
    import time

    stop = threading.Event()
    calls = []

    class Endpoint(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            calls.append(self.path)
            if mode == "redirect":
                self.send_response(302)
                self.send_header("Location", "/different-endpoint")
                self.end_headers()
                return
            self.send_response(200)
            self.end_headers()
            try:
                if mode == "trickle":
                    while not stop.wait(0.01):
                        self.wfile.write(b" ")
                        self.wfile.flush()
                elif mode == "oversize":
                    self.wfile.write(b" " * (1024 * 1024 + 1))
                else:
                    self.wfile.write(b'{"data":[{"id":"admitted-qwen"}]}')
            except (BrokenPipeError, ConnectionResetError):
                pass

    with server(Endpoint) as endpoint:
        before = time.monotonic()
        try:
            if mode == "success":
                assert recipe.probe_endpoint(endpoint.server_port, tmp_path, timeout=2) == {
                    "data": [{"id": "admitted-qwen"}]
                }
            else:
                expected = (
                    subprocess.TimeoutExpired
                    if mode == "trickle"
                    else subprocess.CalledProcessError
                )
                with pytest.raises(expected):
                    recipe.probe_endpoint(endpoint.server_port, tmp_path, timeout=0.5)
                assert time.monotonic() - before < 2
        finally:
            stop.set()
    assert calls == ["/v1/models"], "discovery followed a redirect or retried"


def test_math_approval_exits_on_early_failure_without_a_proposal(tmp_path):
    import time

    from alphaapollo.task_service.control import TaskControl

    control = TaskControl(tmp_path, time.monotonic() + 180)
    errors = []
    thread = threading.Thread(
        target=recipe.approve_exact_program,
        args=(control, tmp_path, "sha256:" + "a" * 64, errors),
    )
    thread.start()
    # A failed model request must not leave the approval worker waiting until 180s.
    control.cancel()
    thread.join(1)
    assert not thread.is_alive()
    assert errors == []
    assert list(control.operations.iterdir()) == []


@pytest.mark.parametrize("state,ticks", [("S", 456), ("Z", 456), ("S", 789)])
def test_live_runtime_binds_pid_generation_and_rejects_zombies(tmp_path, state, ticks):
    process = tmp_path / "123"
    process.mkdir()
    fields = [state] + ["0"] * 18 + [str(ticks)]
    (process / "stat").write_text("123 (fixture process) " + " ".join(fields))
    if state == "S" and ticks == 456:
        recipe.check_live_runtime(admission(), tmp_path)
    else:
        with pytest.raises(AssertionError, match="service process changed"):
            recipe.check_live_runtime(admission(), tmp_path)


def test_bio_prompt_declares_raw_json_contract_without_inventing_tool_values(tmp_path):
    raw = recipe.chemistry_mapping(tmp_path, {"type": "fixture"}, {"type": "provided"})
    role = raw["workflow"]["roles"][0]
    assert role["tools"] == ["compound_profile"]
    prompt = role["system_prompt"]
    assert "one raw JSON object" in prompt
    assert '"formula", "molecular_weight", and "unknown_status"' in prompt
    assert "observed compound_profile result" in prompt
    assert "Do not include Markdown, code fences, or prose" in prompt
    assert "194.194" not in prompt and "C8H10N4O2" not in prompt


def test_robotics_prompt_explains_the_captured_goal_and_episode_distinction(tmp_path):
    fixture = json.loads(
        Path(__file__)
        .with_name("fixtures")
        .joinpath("robotics_endpoint_goal_tool.json")
        .read_text()
    )
    message = fixture["message"]
    assert message["role"] == "tool"
    payload = json.loads(
        message["content"].removeprefix("<tool_response>\n").removesuffix("\n</tool_response>")
    )
    assert isinstance(payload["stdout"], str)
    observation = json.loads(payload["stdout"])
    # This was already visible to the failed model run. The new profile explains
    # which field governs this task; it neither edits evidence nor supplies an answer.
    assert observation["task_goal"]["within_tolerance"] is True
    assert observation["terminated"] is False and observation["success"] is None
    assert observation["position_m"][0] != observation["task_goal"]["target_m"]

    runtime = {"type": "fixture", "options": {"max_turns": 4}}
    environment = {"type": "provided", "options": {"identity": {"max_tool_calls": 3}}}
    raw = recipe.robotics_mapping(tmp_path, runtime, environment)
    assert raw["runtimes"]["solver"] is runtime and raw["environment"] is environment
    role = raw["workflow"]["roles"][0]
    assert role["tools"] == ["mujoco_control"]
    prompt = role["system_prompt"]
    assert "stdout field is a JSON string" in prompt
    assert "task_goal.within_tolerance" in prompt
    assert "When it is true, do not call any tool again" in prompt
    assert "Do not wait for terminated=true or success=true" in prompt
    assert "latest observed position_m[0], not the requested target" in prompt
    assert str(observation["position_m"][0]) not in prompt
    assert "one raw JSON object" in prompt and "Do not claim benchmark success" in prompt


@pytest.mark.parametrize("fenced", [False, True])
@pytest.mark.parametrize(
    "final",
    [
        '{"formula":"C8H10N4O2","molecular_weight":194.194,"unknown_status":"missing_structure"}',
        '{"x":0.24987515015643164,"unit":"m"}',
    ],
)
def test_real_recipe_final_parser_keeps_strict_json_boundary(fenced, final):
    import ast

    # Execute the actual recipe's parse expression without starting its Linux workflow.
    main = next(
        node
        for node in ast.parse(SCRIPT.read_text()).body
        if isinstance(node, ast.FunctionDef) and node.name == "main"
    )
    assignments = [
        node
        for node in ast.walk(main)
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "answer" for target in node.targets)
    ]
    assert len(assignments) == 1
    expression = ast.Expression(assignments[0].value)
    if fenced:
        final = "```json\n" + final + "\n```"
        with pytest.raises(json.JSONDecodeError):
            eval(compile(expression, str(SCRIPT), "eval"), {"json": json, "final": final})
    else:
        value = eval(compile(expression, str(SCRIPT), "eval"), {"json": json, "final": final})
        assert value == json.loads(final)
