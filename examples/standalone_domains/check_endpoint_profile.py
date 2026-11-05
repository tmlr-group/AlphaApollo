"""One bounded Linux domain attempt against an admitted, caller-owned Qwen endpoint."""

import argparse
import hashlib
import http.client
import http.server
import importlib.abc
import importlib.metadata as md
import importlib.util
import json
import socket
import subprocess
import sys
import threading
import time
from dataclasses import asdict
from pathlib import Path

SCENE_SHA = "39ddc5dd8e5bd15bdc76856735c26b60f3ad83893d164aa015903f95a81a804d"
MATH_CODE = (
    "from fractions import Fraction; import json; x = Fracti"
    "on(7+2, 3); y = x-2; assert 2*x+y == 7 and x-y == 2; pr"
    "int(json.dumps({'x': str(x), 'y': str(y), 'residuals': "
    "['0', '0']}))"
)
FORBIDDEN = {"alphadiana", "alphahebe", "alphacore_cli", "alphacore_gui"}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def walk(value):
    if isinstance(value, dict):
        yield value
        for child in value.values():
            yield from walk(child)
    elif isinstance(value, list):
        for child in value:
            yield from walk(child)


def approve_exact_program(control, task, image_id, errors):
    """Wait only while this task is active; never keep cleanup alive for a proposal."""
    from alphaapollo.task_service.control import action_digest, operation_views
    from alphaapollo.task_service.storage import atomic_json

    try:
        while time.monotonic() < control.deadline:
            if control.cancelled:
                return
            pending = [r for r in operation_views(task) if r["state"] == "pending"]
            if pending:
                assert len(pending) == 1
                r = pending[0]
                proposal = r["proposal"]
                from alphaapollo.common.execution.sandbox.approved_python import LIMITS

                allowed = (
                    proposal.get("arguments") == {"code": MATH_CODE}
                    and proposal.get("image_id") == image_id
                    and proposal.get("scope") == LIMITS
                    and r["id"] == action_digest(proposal)
                )
                atomic_json(
                    control.operations / (r["id"] + ".decision.json"),
                    {"id": r["id"], "decision": "allow" if allowed else "deny"},
                )
                assert allowed, "Generated source did not match authorized exact program"
                return
            control.wait(0.01)
        raise TimeoutError("exact-program proposal absent")
    except BaseException as exc:
        errors.append(repr(exc))
        control.cancel()


def mapping(output, runtime, environment, tools):
    return {
        "version": 1,
        "workflow": {
            "version": 1,
            "name": "apollo-652-" + output.name,
            "roles": [
                {
                    "id": "solver",
                    "target": "solver",
                    "system_prompt": "Use the supplied tool evidence. Never invent a tool result.",
                    "tools": tools,
                }
            ],
            "steps": [{"id": "solve", "kind": "agent", "role": "solver", "output": True}],
            "entry_step": "solve",
            "transitions": [],
        },
        "dataset": {
            "path": str(output / "unused.jsonl"),
            "format": "jsonl",
            "input_key": "question",
            "id_key": "task_id",
        },
        "runtimes": {"solver": runtime},
        "verifiers": {},
        "environment": environment,
        "output": {"directory": str(output / "run"), "format": "jsonl"},
    }


def chemistry_mapping(output, runtime, environment):
    """State the existing raw-JSON acceptance contract before model generation."""
    raw = mapping(output, runtime, environment, ["compound_profile"])
    raw["workflow"]["roles"][0]["system_prompt"] = (
        "Use the supplied tool evidence. Never invent a tool result. "
        "Your final answer must be one raw JSON object with exactly the keys "
        '"formula", "molecular_weight", and "unknown_status". '
        "Copy their values from the observed compound_profile result. "
        "Do not include Markdown, code fences, or prose before or after the object."
    )
    return raw


def robotics_mapping(output, runtime, environment):
    """Explain the measured task predicate separately from simulator lifecycle."""
    raw = mapping(output, runtime, environment, ["mujoco_control"])
    raw["workflow"]["roles"][0]["system_prompt"] = (
        "Use the supplied tool evidence. Never invent a tool result. "
        "A mujoco_control tool message contains a JSON object inside <tool_response>; "
        "its stdout field is a JSON string containing the numeric observation. "
        "Read the latest observation's task_goal.within_tolerance before deciding "
        "whether another control is needed. When it is true, do not call any tool "
        "again: immediately return the final answer. When it is false, continue "
        "only within the remaining action and turn budgets. "
        "The simulator fields terminated, truncated and success describe the episode, "
        "not this caller's position goal. Do not wait for terminated=true or "
        "success=true; success=null and terminated=false do not negate "
        "task_goal.within_tolerance=true. "
        "Your final answer must be one raw JSON object with exactly the keys "
        '"x" and "unit": {"x": number, "unit": "m"}. '
        "Set x to the latest observed position_m[0], not the requested target. "
        "Do not use position_m as a final key, add keys, or include prose or Markdown. "
        "Do not claim benchmark success."
    )
    return raw


def validate_admission(path, expected_digest, endpoint="http://127.0.0.1:19641/v1"):
    """Consume a separately approved host/model receipt, not inferred compatibility."""
    import re

    assert endpoint in ("http://127.0.0.1:19641/v1", "http://127.0.0.1:19642/v1")
    assert digest(path) == expected_digest, "admission receipt digest mismatch"
    admission = json.loads(path.read_text())
    required = {
        "schema": "alpha.original-fp8-runtime.v1",
        "status": "passed",
        "service_live": True,
        "model": "alpha-qwen-original-fp8",
        "revision": "017b9c7af6b5689d5dd426a76e0bc077eb5ca20a",
        "api_base": endpoint,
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
    }
    for key, value in required.items():
        assert admission.get(key) == value, f"unadmitted {key}"
    for key in ("inference_lock_sha256", "snapshot_inventory_sha256"):
        assert re.fullmatch(r"[0-9a-f]{64}", admission.get(key, "")), f"missing {key}"
    assert admission.get("runtime_versions", {}).get("distributions", {}).get("vllm") == "0.19.1"
    assert admission.get("probes"), "actual protocol probe evidence is required"
    for key in ("server_pid", "server_start_ticks"):
        assert type(admission.get(key)) is int and admission[key] > 0, f"missing {key}"
    return admission


def check_live_runtime(admission, proc_root=Path("/proc")):
    """Bind a live receipt to the same process before and after the owned attempt."""
    pid, expected = admission["server_pid"], admission["server_start_ticks"]
    fields = (proc_root / str(pid) / "stat").read_text().rsplit(")", 1)[1].split()
    assert fields[0] != "Z" and int(fields[19]) == expected, "admitted service process changed"


def validate_request(request, alias, *, streaming=False, max_tokens=256):
    assert request.get("model") == alias, "unexpected model alias"
    assert request.get("stream", False) is streaming, "unexpected streaming mode"
    assert request.get("temperature") == 0 and request.get("top_p") == 1
    assert request.get("seed") == 0
    assert type(request.get("max_tokens")) is int and 0 < request["max_tokens"] <= max_tokens
    assert not any(
        key in request for key in ("max_completion_tokens", "max_output_tokens", "max_new_tokens")
    )
    assert type(request.get("n", 1)) is int and request.get("n", 1) == 1
    assert request.get("chat_template_kwargs", {"enable_thinking": False}) == {
        "enable_thinking": False
    }
    return request


def build_gate(
    report,
    output,
    alias,
    max_calls,
    save,
    port,
    *,
    request_seconds=30,
    deadline=None,
    streaming=False,
    max_tokens=256,
):
    """Bound and retain actual requests without owning the external model server."""

    active = set()
    lock = threading.Lock()
    cancelled = threading.Event()

    def disconnect(sock):
        try:
            sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        finally:
            sock.close()

    class Gate(http.server.BaseHTTPRequestHandler):
        @classmethod
        def cancel(cls):
            # Shutdown only sockets admitted by this proxy. New accepted sockets
            # fail closed even if they arrive between cancellation and shutdown.
            with lock:
                cancelled.set()
                sockets = tuple(active)
            for sock in sockets:
                disconnect(sock)

        def register(self, sock):
            with lock:
                if cancelled.is_set() or self.expired.is_set():
                    disconnect(sock)
                    raise TimeoutError("owned proxy request was cancelled")
                active.add(sock)
                self.owned_sockets.add(sock)

        def setup(self):
            super().setup()
            self.expired = threading.Event()
            self.owned_sockets = set()
            self.register(self.connection)
            remaining = request_seconds
            if deadline is not None:
                remaining = min(remaining, deadline - time.monotonic())
            self.absolute_deadline = time.monotonic() + max(0, remaining)
            self.connection.settimeout(max(0.001, remaining))
            self.timer = threading.Timer(max(0, remaining), self.expire)
            self.timer.start()

        def expire(self):
            with lock:
                self.expired.set()
                report.setdefault("gate_errors", []).append("absolute request deadline exceeded")
                sockets = tuple(self.owned_sockets)
            for sock in sockets:
                disconnect(sock)

        def handle(self):
            try:
                super().handle()
            except (OSError, ValueError):
                # The caller observes transport failure; the ledger must retain it
                # even if its generation adapter handles that failure internally.
                report.setdefault("gate_errors", []).append("owned proxy transport interrupted")

        def finish(self):
            self.timer.cancel()
            self.timer.join(1)
            try:
                super().finish()
            finally:
                with lock:
                    for sock in self.owned_sockets:
                        active.discard(sock)

        def log_message(self, *values):
            pass

        def do_POST(self):
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self.send_error(400)
                return
            if self.path != "/v1/chat/completions" or not 0 < length <= 1024 * 1024:
                self.send_error(400)
                return
            body = self.rfile.read(length)
            try:
                request = json.loads(body)
                validate_request(request, alias, streaming=streaming, max_tokens=max_tokens)
            except (AssertionError, ValueError, TypeError, AttributeError):
                report.setdefault("gate_errors", []).append("invalid model request")
                self.send_error(400, "request violates the frozen profile")
                return
            request["chat_template_kwargs"] = {"enable_thinking": False}
            body = json.dumps(request).encode()
            if len(report["requests"]) >= max_calls:
                report.setdefault("gate_errors", []).append("frozen request limit exceeded")
                self.send_error(429, "frozen request limit")
                return
            index = len(report["requests"])
            report["requests"].append(request)
            save()
            connection = http.client.HTTPConnection("127.0.0.1", port, timeout=request_seconds)
            upstream = None
            try:
                remaining = self.absolute_deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("owned proxy deadline expired before connect")
                upstream = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                self.register(upstream)
                upstream.settimeout(remaining)
                upstream.connect(("127.0.0.1", port))
                connection.sock = upstream
                connection.request("POST", self.path, body, {"Content-Type": "application/json"})
                response = connection.getresponse()
                if streaming:
                    if response.status != 200 or not response.getheader(
                        "Content-Type", ""
                    ).startswith("text/event-stream"):
                        raise ValueError("streaming endpoint must return HTTP 200 event-stream")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    total = 0
                    tail = b""
                    with (output / f"response-{index}.sse").open("wb") as evidence:
                        while True:
                            chunk = response.read1(16384)
                            if not chunk:
                                break
                            total += len(chunk)
                            tail = (tail + chunk)[-256:]
                            if total > 4 * 1024 * 1024:
                                raise ValueError("stream exceeds four MiB")
                            evidence.write(chunk)
                            evidence.flush()
                            self.wfile.write(chunk)
                            self.wfile.flush()
                    if not tail.rstrip().endswith(b"data: [DONE]"):
                        raise ValueError("stream ended without its terminal SSE frame")
                    report.setdefault("responses", []).append(
                        {
                            "index": index,
                            "bytes": total,
                            "sha256": digest(output / f"response-{index}.sse"),
                            "terminal": True,
                        }
                    )
                    save()
                else:
                    content = response.read(4 * 1024 * 1024 + 1)
                    assert len(content) <= 4 * 1024 * 1024
                    (output / f"response-{index}.json").write_bytes(content)
                    self.send_response(response.status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(content)))
                    self.end_headers()
                    self.wfile.write(content)
            finally:
                if upstream is not None:
                    with lock:
                        active.discard(upstream)
                        self.owned_sockets.discard(upstream)
                    upstream.close()
                connection.close()

    return Gate


def http_probe_worker(port, output):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        connection.request("GET", "/v1/models")
        response = connection.getresponse()
        if response.status != 200:
            raise ValueError("Model discovery must return HTTP 200 without redirects")
        raw = response.read(1024 * 1024 + 1)
        if len(raw) > 1024 * 1024:
            raise ValueError("Model discovery exceeds the one-MiB response limit")
        json.loads(raw)
        output.write_bytes(raw)
    finally:
        connection.close()


def probe_endpoint(port, output, timeout=10):
    """Reap a stdlib-only discovery child on an absolute wall deadline."""
    response = output / "models.json"
    with (output / "model-discovery.log").open("wb") as log:
        subprocess.run(
            [
                sys.executable,
                "-I",
                str(Path(__file__).resolve()),
                "--http-probe-worker",
                str(port),
                str(response),
            ],
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=log,
            timeout=timeout,
            check=True,
        )
    return json.loads(response.read_text())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("profile", choices=("math", "bio", "robotics"))
    for name in ("manifest", "wheelhouse", "core-tool", "output", "admission"):
        p.add_argument("--" + name, type=Path, required=True)
    for name in ("manifest-sha256", "core-tool-sha256", "admission-sha256"):
        p.add_argument("--" + name, required=True)
    p.add_argument(
        "--endpoint",
        default="http://127.0.0.1:19641/v1",
        choices=("http://127.0.0.1:19641/v1", "http://127.0.0.1:19642/v1"),
        help="Must match the separately authorized admission receipt; never selects a free port.",
    )
    p.add_argument("--python-image")
    p.add_argument("--scene", type=Path)
    args = p.parse_args()
    if sys.flags.optimize or not sys.flags.isolated:
        raise RuntimeError("Run this acceptance recipe with python -I and assertions enabled")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    report = {
        "status": "running",
        "profile": args.profile,
        "max_attempts": 1,
        "task_wall_timeout_s": 180,
        "scope": (
            "One installed standalone public domain recipe; no bench"
            "mark/optimization quality comparison"
        ),
        "requests": [],
        "commands": [],
        "helper_revision": 1,
        "server_ownership": "caller-owned, never stopped by this recipe",
    }
    proxy = proxy_thread = decision_thread = control = None
    failure = None
    decision_errors = []

    def save():
        (output / "report.json").write_text(json.dumps(report, indent=2, default=str) + "\n")

    def command(label, argv, **kw):
        cp = subprocess.run(list(map(str, argv)), capture_output=True, text=True, timeout=30, **kw)
        (output / (label + ".stdout")).write_text(cp.stdout)
        (output / (label + ".stderr")).write_text(cp.stderr)
        report["commands"].append(
            {"label": label, "argv": list(map(str, argv)), "returncode": cp.returncode}
        )
        return cp

    def installed(label):
        code = (
            "import importlib.util,sys\nassert sys.prefix != sys.base_prefix\n"
            + "".join(
                f"assert importlib.util.find_spec({name!r}) is None, {name!r}\n"
                for name in FORBIDDEN
            )
            + tool.INSTALLED_PROBE
        )
        cp = command(label, [sys.executable, "-I", "-c", code], input=json.dumps(expected))
        assert cp.returncode == 0, cp.stderr
        return json.loads(cp.stdout)

    before = None
    save()
    try:
        assert digest(args.manifest) == args.manifest_sha256
        assert digest(args.core_tool) == args.core_tool_sha256
        spec = importlib.util.spec_from_file_location("frozen_combination", args.core_tool)
        tool = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(tool)
        manifest, validation = tool.validate(
            args.manifest, args.wheelhouse, selected=("alphaapollo", "alphacore")
        )
        expected = {
            "packages": {
                name: {
                    **v,
                    "version": manifest["packages"][name]["version"],
                    "sha256": manifest["packages"][name]["sha256"],
                }
                for name, v in validation["packages"].items()
            }
        }
        before = installed("installed-before")
        report["installed_before"] = before
        report["manifest_sha256"] = args.manifest_sha256
        report["core_tool_sha256"] = args.core_tool_sha256
        report["ordinary_versions"] = {d.metadata["Name"]: d.version for d in md.distributions()}

        class Guard(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split(".")[0] in FORBIDDEN:
                    raise AssertionError("standalone optional import: " + fullname)

        sys.meta_path.insert(0, Guard())
        import alphacore

        import alphaapollo

        for module in (alphaapollo, alphacore):
            assert Path(module.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()), (
                module.__file__
            )
        from alphaapollo.common.execution.control import RunControl
        from alphaapollo.workflows.config import parse_run_config

        assert sys.platform == "linux", "server profile requires Linux"
        admission = validate_admission(args.admission, args.admission_sha256, args.endpoint)
        check_live_runtime(admission)
        alias = admission["model"]
        port = int(args.endpoint.split(":")[2].split("/")[0])
        image_id = args.python_image
        if args.profile == "math":
            import re

            assert image_id and re.fullmatch(r"sha256:[0-9a-f]{64}", image_id)
            image = command("sandbox-image", ["podman", "image", "inspect", image_id])
            assert image.returncode == 0, image.stderr
            assert json.loads(image.stdout)[0]["Id"].removeprefix("sha256:") == image_id[7:]
        max_calls = 4 if args.profile == "robotics" else 3
        report.update(
            admission=admission,
            admission_sha256=args.admission_sha256,
            max_model_calls=max_calls,
            max_output_tokens_per_call=256,
            endpoint=args.endpoint,
            max_attempts=1,
        )
        models = probe_endpoint(port, output)
        assert alias in {row["id"] for row in models["data"]}, "admitted model alias absent"

        workflow_deadline = time.monotonic() + 180
        Gate = build_gate(report, output, alias, max_calls, save, port, deadline=workflow_deadline)
        proxy = http.server.HTTPServer(("127.0.0.1", 0), Gate)
        proxy_thread = threading.Thread(target=proxy.serve_forever, daemon=True)
        proxy_thread.start()
        runtime = {
            "type": "alphaapollo",
            "options": {
                "backend": {
                    "type": "openai_compatible",
                    "options": {
                        "base_url": f"http://127.0.0.1:{proxy.server_port}/v1",
                        "api_key": "local-no-remote-credential",
                        "max_retries": 0,
                        "timeout": 30,
                        "max_concurrency": 1,
                        "stream": False,
                    },
                },
                "model": alias,
                "sampling": {"temperature": 0, "top_p": 1, "seed": 0, "max_tokens": 256},
                "max_turns": max_calls,
            },
        }
        control = RunControl(timeout_s=max(0.001, workflow_deadline - time.monotonic()))
        if args.profile == "bio":
            from alphaapollo.domains.bio import (
                ChemistryCatalog,
                CompoundRecord,
                chemistry_identity,
                run_chemistry,
            )

            catalog = ChemistryCatalog(
                revision="public-v1",
                records=[
                    CompoundRecord("ethanol", "CCO"),
                    CompoundRecord("propanol", "CCCO"),
                    CompoundRecord("caffeine", "Cn1c(=O)c2c(ncn2C)n(C)c1=O"),
                    CompoundRecord("unknown", None),
                ],
            )
            raw = chemistry_mapping(
                output,
                runtime,
                {
                    "type": "provided",
                    "options": {"identity": chemistry_identity(catalog, max_tool_calls=4)},
                },
            )
            instruction = (
                'Use compound_profile once with candidate_ids ["caffeine'
                '", "unknown"]. Then return only a JSON object with keys'
                " formula (observed caffeine formula), molecular_weight "
                "(observed caffeine number), and unknown_status (exact o"
                "bserved status). Do not guess descriptors."
            )

            def invoke(cfg):
                return run_chemistry(
                    cfg,
                    task_id="chemistry",
                    instruction=instruction,
                    catalog=catalog,
                    max_tool_calls=4,
                    control=control,
                )
        elif args.profile == "robotics":
            assert args.scene and digest(args.scene) == SCENE_SHA
            from alphacore.environments.robotics.mujoco import MujocoScene

            from alphaapollo.domains.robotics import PositionGoal, mujoco_identity, run_mujoco

            scene = MujocoScene(args.scene.read_text(), "slider", (0.0,), 100, 400)
            goal = PositionGoal("x", 0.25, 0.001)
            raw = robotics_mapping(
                output,
                runtime,
                {
                    "type": "provided",
                    "options": {"identity": mujoco_identity(scene, goal=goal, max_tool_calls=3)},
                },
            )
            instruction = (
                "The scene is a bounded position-controlled slider. Move"
                " the selected body to x=0.25 metres (tolerance 0.001). "
                "Each tool call advances 100 steps. Use mujoco_control c"
                "ontrols [0.25], observe position, and repeat that contr"
                "ol if needed. You have at most 3 tool calls. Once withi"
                'n tolerance, return only the final JSON object {"x": nu'
                'mber, "unit": "m"}; replace number with the actual late'
                'st observed position_m[0]. The exact required key is "x'
                '", not "position_m". Do not claim benchmark success.'
            )

            def invoke(cfg):
                return run_mujoco(
                    cfg,
                    task_id="robot",
                    instruction=instruction,
                    scene=scene,
                    goal=goal,
                    max_tool_calls=3,
                    control=control,
                )
        else:
            from alphaapollo.domains.math import solve_math
            from alphaapollo.task_service.control import TaskControl, operation_views

            fixture = output / "workspace"
            fixture.mkdir()
            content = b"Solve 2*x+y=7 and x-y=2."
            (fixture / "problem.txt").write_bytes(content)
            task = output / "task"
            task.mkdir()
            control = TaskControl(task, workflow_deadline)
            raw = mapping(
                output,
                runtime,
                {
                    "type": "local_python",
                    "options": {
                        "workspace_root": str(fixture),
                        "files": {"problem.txt": hashlib.sha256(content).hexdigest()},
                        "python_image": image_id,
                        "max_tool_calls": 1,
                    },
                },
                ["run_python"],
            )
            instruction = (
                (
                    "Solve 2*x+y=7 and x-y=2. Call run_python exactly once w"
                    "ith the following exact approved source (no markdown in"
                    "side the code argument). Do not alter the source. Then "
                    "return only JSON with x and y as numbers and residuals "
                    "as a two-number array from the observed result.\n```pyth"
                    "on\n"
                )
                + MATH_CODE
                + "```"
            )
            errors = decision_errors

            decision_thread = threading.Thread(
                target=approve_exact_program, args=(control, task, image_id, errors)
            )
            decision_thread.start()

            def invoke(cfg):
                return solve_math(cfg, task_id="math", problem=instruction, control=control)

        config = parse_run_config(raw, base_dir=output)
        (output / "recipe.json").write_text(json.dumps(raw, indent=2))
        (output / "instruction.txt").write_text(instruction)
        started = time.monotonic()
        result = invoke(config)
        report["task_seconds"] = time.monotonic() - started
        if decision_thread:
            decision_thread.join(5)
            assert not decision_thread.is_alive() and not errors, errors
        records = [
            json.loads(line)
            for line in (output / "run/trajectories.jsonl").read_text().splitlines()
        ]
        results = result.workflows if args.profile == "robotics" else result
        assert len(results) == 1 and results[0].status == "completed"
        from alphaapollo.reasoning.agents import AgentResult

        assert isinstance(results[0].output, AgentResult), type(results[0].output)
        report["workflow_status"] = results[0].status
        final = results[0].output.final_text
        report["final_text"] = final
        report["model_request_count"] = len(report["requests"])
        answer = json.loads(final)
        report["parsed_answer"] = answer
        tool_returns = [
            v
            for v in walk(records)
            if v.get("call_id") and v.get("tool_id") and "stdout" in v and "exit_code" in v
        ]
        report["tool_results"] = tool_returns
        assert 1 <= len(report["requests"]) <= max_calls and tool_returns
        if args.profile == "math":
            ops = operation_views(task)
            assert len(ops) == 1 and ops[0]["state"] == "completed"
            observed = json.loads(ops[0]["result"]["stdout"])
            assert observed == {"x": "3", "y": "1", "residuals": ["0", "0"]}
            assert ops[0]["result"]["container_removed"] is True
            assert answer == {"x": 3, "y": 1, "residuals": [0, 0]}
            report["operations"] = ops
        elif args.profile == "bio":
            payloads = [
                json.loads(v["stdout"])
                for v in tool_returns
                if v["tool_id"] == "compound_profile" and v["exit_code"] == 0
            ]
            assert payloads
            rows = {row["candidate_id"]: row for row in payloads[0]["rows"]}
            from rdkit import Chem
            from rdkit.Chem import Descriptors, rdMolDescriptors

            molecule = Chem.MolFromSmiles("Cn1c(=O)c2c(ncn2C)n(C)c1=O")
            expected_formula = rdMolDescriptors.CalcMolFormula(molecule)
            expected_weight = Descriptors.MolWt(molecule)
            assert rows["caffeine"]["molecular_formula"] == expected_formula
            assert abs(rows["caffeine"]["molecular_weight"] - expected_weight) <= 1e-8
            assert (
                rows["unknown"]["status"] == "missing_structure"
                and rows["unknown"]["molecular_weight"] is None
            )
            assert set(answer) == {"formula", "molecular_weight", "unknown_status"}
            assert (
                answer["formula"] == expected_formula
                and answer["unknown_status"] == "missing_structure"
            )
            assert (
                type(answer["molecular_weight"]) in (int, float)
                and abs(answer["molecular_weight"] - expected_weight) / expected_weight <= 1e-4
            )
        else:
            observed = [asdict(row) for row in result.observations]
            report["numeric_observations"] = observed
            report["goal_checks"] = [asdict(row) for row in result.goal_checks]
            assert (
                len(result.goal_checks) == len(observed) and result.goal_checks[-1].within_tolerance
            )
            assert (
                result.goal_checks[-1].target_m == 0.25
                and result.goal_checks[-1].tolerance_m == 0.001
            )
            assert all(row["success"] is None for row in observed)
            assert len(observed) - 1 <= 3 and observed[-1]["episode_steps_used"] <= 300
            assert 2 <= len(observed) <= 4 and abs(observed[-1]["position_m"][0] - 0.25) <= 0.001
            assert observed[-1]["episode_steps_used"] <= 400 and observed[-1]["success"] is None
            assert (
                set(answer) == {"x", "unit"}
                and answer["unit"] == "m"
                and type(answer["x"]) in (int, float)
            )
            assert abs(answer["x"] - observed[-1]["position_m"][0]) <= 0.001
        assert not report.get("gate_errors"), report.get("gate_errors")
        assert not control.cleanup_errors and not control.cleanup_unknown
        report["runtime_cleanup"] = {
            "errors": list(control.cleanup_errors),
            "unknown": list(control.cleanup_unknown),
        }
        assert report["task_seconds"] <= 180
        assert not FORBIDDEN.intersection(sys.modules)
        report["status"] = "passed"
    except BaseException as exc:
        report.update(status="failed", error_type=type(exc).__name__, error=str(exc))
        failure = exc
    finally:
        cleanup_errors = []

        def clean(label, operation):
            try:
                operation()
            except BaseException as error:
                cleanup_errors.append({"stage": label, "error": repr(error)})

        if control is not None:
            clean("cancel", control.cancel)
        if decision_thread is not None:
            clean("decision join", lambda: decision_thread.join(5))
            if decision_thread.is_alive():
                cleanup_errors.append({"stage": "decision", "error": "thread alive"})
        if proxy is not None:
            clean("proxy cancel sockets", Gate.cancel)
            clean("proxy shutdown", proxy.shutdown)
            clean("proxy close", proxy.server_close)
        if proxy_thread is not None:
            clean("proxy join", lambda: proxy_thread.join(5))
            if proxy_thread.is_alive():
                cleanup_errors.append({"stage": "proxy", "error": "thread alive"})
        report["caller_endpoint_not_stopped"] = True
        if proxy is not None:
            with socket.socket() as check:
                check.settimeout(1)
                report["owned_proxy_listener_closed"] = (
                    check.connect_ex(("127.0.0.1", proxy.server_port)) != 0
                )
            if not report["owned_proxy_listener_closed"]:
                cleanup_errors.append({"stage": "proxy", "error": "owned listener remains open"})
        if before is not None:

            def verify_after():
                assert digest(args.manifest) == args.manifest_sha256
                assert digest(args.core_tool) == args.core_tool_sha256
                report["installed_after"] = installed("installed-after")
                assert report["installed_after"] == before
                if "admission" in report:
                    assert (
                        validate_admission(args.admission, args.admission_sha256, args.endpoint)
                        == report["admission"]
                    )
                    check_live_runtime(report["admission"])
                    report["live_runtime_identity_unchanged"] = True

            clean("installed identity", verify_after)
        if cleanup_errors:
            report.update(status="failed", cleanup_errors=cleanup_errors)
        if report.get("gate_errors"):
            report["status"] = "failed"
        report["decision_errors"] = decision_errors
        report["helper_sha256"] = digest(__file__)
        save()
    print(json.dumps({"status": report["status"], "report": str(output / "report.json")}))
    if failure is not None:
        raise failure
    if report["status"] != "passed":
        raise RuntimeError("acceptance did not pass")


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--http-probe-worker":
        http_probe_worker(int(sys.argv[2]), Path(sys.argv[3]))
    else:
        main()
