"""Frozen real TaskService first-task and interruption/restart qualification.

Run with the installed Apollo/Core GUI environment. No runtime monkeypatches,
model substitutes, service-name adoption or automatic retry of failed tasks.
"""

from __future__ import annotations

import argparse
import hashlib
import http.cookiejar
import json
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from importlib.metadata import distributions
from pathlib import Path

import psutil
import yaml

TERMINAL = {"completed", "failed", "interrupted", "stopped"}


def digest(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def wait_until(predicate, deadline):
    while time.monotonic() < deadline:
        result = predicate()
        if result:
            return result
        time.sleep(0.02)
    raise TimeoutError("frozen qualification deadline expired")


class Client:
    def __init__(self, origin):
        self.origin = origin
        self.opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({}),
            urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()),
        )
        with self.opener.open(origin + "/", timeout=2) as response:
            response.read()

    def request(self, path, body=None):
        headers = {"Origin": self.origin, "X-Alpha-Request": "1"}
        data = None
        if body is not None:
            data = json.dumps(body).encode()
            headers["Content-Type"] = "application/json"
        request = urllib.request.Request(self.origin + path, data=data, headers=headers)
        with self.opener.open(request, timeout=5) as response:
            return json.load(response)


def freeze(args):
    import alphacore
    import alphacore_gui

    import alphaapollo

    args.output.mkdir(parents=True, exist_ok=False)
    protocol = json.loads(args.protocol.read_text())
    if protocol["budget"] != {
        "wall_seconds": 240,
        "model_requests": 6,
        "reserved_output_tokens": 768,
        "paid_cost": 0,
    }:
        raise ValueError("unexpected qualification budget")
    if digest(args.model) != "74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db":
        raise ValueError("model differs from official pinned Q4_K_M artifact")
    prior_result = None
    if args.prior_run:
        prior_result = json.loads((args.prior_run / "result.json").read_text())
        if prior_result["status"] != "failed" or not prior_result["recovery"].get("parent_id"):
            raise ValueError("supplement requires a preserved failed recovery stage")
        protocol["tasks"] = []
        protocol["budget"].update(wall_seconds=120, model_requests=1, reserved_output_tokens=256)
        protocol["continuation"] = (
            "Reconcile existing interrupted parent and request one linked new attempt; "
            "never redispatch the original four tasks"
        )
    raw = yaml.safe_load(args.recipe.read_text())
    backend = raw["runtimes"]["solver"]["options"]["backend"]["options"]
    backend.update(base_url="http://127.0.0.1:19221/v1", stream=True)
    local = backend["local_profile"]
    local["limits"].update(concurrency=1, inputs=1, total_output_tokens=256, experiment_s=60)
    raw["dataset"]["path"] = str(args.recipe.parent / "single.jsonl")
    profiles = []
    for name, cap in [("first", 64), ("recovery", 256)]:
        raw["runtimes"]["solver"]["options"]["sampling"]["max_tokens"] = cap
        recipe = args.output / f"{name}.yaml"
        recipe.write_text(yaml.safe_dump(raw, sort_keys=False))
        profiles.append(
            {
                "id": name,
                "name": name,
                "recipe": str(recipe),
                "artifact_path": str(args.model),
                "server_manifest": str(args.output / "server.json"),
            }
        )
    registry = {
        "version": 1,
        "projects": [
            {"id": "qualification", "name": "Frozen public tasks", "profiles": profiles, "runs": []}
        ],
    }
    save(args.output / "registry.json", registry)
    manifest = {
        "protocol": protocol,
        "files": {
            str(p): digest(p)
            for p in [
                Path(__file__).resolve(),
                args.protocol,
                args.model,
                args.server,
                args.output / "first.yaml",
                args.output / "recovery.yaml",
                args.output / "registry.json",
                args.recipe,
                *[p for p in args.server.parent.iterdir() if p.is_file()],
            ]
        },
        "runtime": {
            "executable": sys.executable,
            "python": sys.version,
            "origins": {m.__name__: m.__file__ for m in [alphaapollo, alphacore, alphacore_gui]},
            "packages": {d.metadata["Name"]: d.version for d in distributions()},
        },
        "server_argv": [
            str(args.server),
            "--model",
            str(args.model),
            "--alias",
            "qwen2.5-0.5b-instruct",
            "--host",
            "127.0.0.1",
            "--port",
            "19221",
            "--ctx-size",
            "2048",
            "--parallel",
            "1",
            "--n-gpu-layers",
            "0",
            "--threads",
            "2",
            "--predict",
            "256",
            "--seed",
            "0",
            "--timeout",
            "60",
            "--no-webui",
            "--offline",
        ],
        "recipe_source": str(args.recipe),
    }
    if args.prior_run:
        prior_path = args.prior_run / "result.json"
        manifest["prior_run"] = str(args.prior_run)
        manifest["files"][str(prior_path)] = digest(prior_path)
    save(args.output / "manifest.json", manifest)
    (args.output / "manifest.sha256").write_text(digest(args.output / "manifest.json") + "\n")


def run(args):
    root = args.output
    manifest_path = root / "manifest.json"
    if digest(manifest_path) != (root / "manifest.sha256").read_text().strip():
        raise ValueError("manifest changed after freeze")
    manifest = json.loads(manifest_path.read_text())
    for path, expected in manifest["files"].items():
        if digest(path) != expected:
            raise ValueError(f"frozen input changed: {path}")
    if (root / "result.json").exists():
        raise ValueError("immutable run already attempted")
    for port in (19220, 19221):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", port))
    started = time.monotonic()
    deadline = started + manifest["protocol"]["budget"]["wall_seconds"]
    result = {
        "manifest_sha256": digest(manifest_path),
        "tasks": [],
        "recovery": {},
        "processes": [],
        "status": "running",
    }
    save(root / "result.json", result)
    prior = Path(manifest["prior_run"]) if manifest.get("prior_run") else None
    prior_result = json.loads((prior / "result.json").read_text()) if prior else None
    state = (prior or root) / "tasks"
    children, logs, workers = [], [], []

    def launch(argv, name):
        log = (root / f"{name}.log").open("xb")
        logs.append(log)
        child = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT)
        children.append(child)
        result["processes"].append(
            {
                "name": name,
                "pid": child.pid,
                "create_time": psutil.Process(child.pid).create_time(),
                "argv": argv,
            }
        )
        return child

    def start_service(name):
        child = launch(
            [
                sys.executable,
                "-I",
                "-m",
                "alphacore_gui",
                "--registry",
                str(root / "registry.json"),
                "--state",
                str(state),
                "--port",
                "19220",
            ],
            name,
        )

        def connect():
            if child.poll() is not None:
                raise RuntimeError(f"{name} exited: {child.returncode}")
            try:
                return Client("http://127.0.0.1:19220")
            except OSError:
                return None

        return child, wait_until(connect, deadline)

    def task(client, ident):
        return client.request(f"/api/v1/tasks/{ident}")["task"]

    def settled(client, ident):
        # Match the production GUI refresh: inventory reconciles recovered leases.
        client.request("/api/v1/tasks")
        value = task(client, ident)
        return value if value["status"] in TERMINAL else None

    def submit(client, case, profile):
        if time.monotonic() >= deadline:
            raise TimeoutError("no submission after frozen deadline")
        created = client.request(
            "/api/v1/tasks",
            {
                "project_id": "qualification",
                "profile_id": profile,
                "prompt": case["prompt"],
                "idempotency_key": case["id"],
            },
        )["task"]
        for process in psutil.Process(gui.pid).children():
            if "alphaapollo.task_service.worker" in process.cmdline():
                workers.append(process)
                result["processes"].append(
                    {
                        "name": "worker",
                        "pid": process.pid,
                        "create_time": process.create_time(),
                        "parent_pid": gui.pid,
                    }
                )
        return created

    def wall_timeout(*_):
        raise TimeoutError("frozen outer wall budget exhausted")

    previous_alarm = signal.signal(signal.SIGALRM, wall_timeout)
    signal.setitimer(signal.ITIMER_REAL, max(0.001, deadline - time.monotonic()))
    try:
        version = subprocess.run(
            [manifest["server_argv"][0], "--version"],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
        server = launch(manifest["server_argv"], "model-server")
        save(
            root / "server.json",
            {
                "pid": server.pid,
                "argv": manifest["server_argv"],
                "backend_version": version.stdout + version.stderr,
                "serving": {
                    "parallel": 1,
                    "ctx_size": 2048,
                    "predict": 256,
                    "threads": 2,
                    "n_gpu_layers_requested": 0,
                },
            },
        )
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

        def health():
            if server.poll() is not None:
                raise RuntimeError("native model server exited")
            try:
                with opener.open("http://127.0.0.1:19221/health", timeout=1) as response:
                    return json.load(response).get("status") == "ok"
            except OSError:
                return False

        wait_until(health, deadline)
        gui, client = start_service("service-first")
        for case in manifest["protocol"]["tasks"]:
            t0 = time.monotonic()
            row = {"case_id": case["id"], "expected": case["expected"]}
            result["tasks"].append(row)
            try:
                created = submit(client, case, "first")
                row["task_id"] = created["id"]
                outcome = wait_until(lambda ident=created["id"]: settled(client, ident), deadline)
                row["status"] = outcome["status"]
                trajectory = state / created["id"] / "run" / "trajectories.jsonl"
                records = (
                    [json.loads(line) for line in trajectory.read_text().splitlines()]
                    if trajectory.exists()
                    else []
                )
                row["final_text"] = records[0]["final_text"] if len(records) == 1 else None
                row["correct"] = (
                    row["status"] == "completed" and row["final_text"].strip() == case["expected"]
                )
                row["usage"] = [
                    turn["generation_response"].get("usage", {})
                    for record in records
                    for turn in record["turns"]
                ]
            except Exception as error:
                row.update(status="failed", correct=False, error=repr(error))
            row["elapsed_s"] = time.monotonic() - t0
            save(root / "result.json", result)
        case = manifest["protocol"]["recovery"]
        recovery = result["recovery"]
        if prior_result:
            original = {"id": prior_result["recovery"]["parent_id"]}
            recovery.update(
                parent_id=original["id"],
                injection="preserved prior stage; no second crash or original-task dispatch",
            )
        else:
            original = submit(client, case, "recovery")
            recovery["parent_id"] = original["id"]
            progress = root / "tasks" / original["id"] / "progress.json"

            def receiving():
                if not progress.exists():
                    return False
                observed = json.loads(progress.read_text())
                return (
                    observed
                    if any(r["text"] and r["state"] == "receiving" for r in observed["requests"])
                    else False
                )

            recovery["before_crash_progress"] = wait_until(receiving, deadline)
            gui.send_signal(signal.SIGKILL)
            gui.wait(timeout=5)
            recovery["injection"] = "SIGKILL Popen-owned service while production stream receiving"
            gui, client = start_service("service-restarted")
        recovered = wait_until(lambda: settled(client, original["id"]), deadline)
        recovery["parent_status"] = recovered["status"]
        recovery["history_retained"] = all(
            task(client, row["task_id"])["status"] == row["status"]
            for row in (prior_result["tasks"] if prior_result else result["tasks"])
            if "task_id" in row
        )
        path = f"/api/v1/tasks/{original['id']}/restart"
        child = client.request(path, {"idempotency_key": "explicit-restart"})["task"]
        for process in psutil.Process(gui.pid).children():
            if "alphaapollo.task_service.worker" in process.cmdline():
                workers.append(process)
                result["processes"].append(
                    {
                        "name": "worker",
                        "pid": process.pid,
                        "create_time": process.create_time(),
                        "parent_pid": gui.pid,
                    }
                )
        repeated = client.request(path, {"idempotency_key": "explicit-restart"})
        outcome = wait_until(lambda: settled(client, child["id"]), deadline)
        recovery.update(
            child_id=child["id"],
            child_status=outcome["status"],
            duplicate_created=repeated["created"],
            duplicate_id=repeated["task"]["id"],
        )
        child_record = json.loads((state / child["id"] / "task.json").read_text())
        recovery["ancestry"] = child_record["ancestry"]
        recovery["passed"] = (
            recovered["status"] in {"interrupted", "stopped"}
            and recovery["history_retained"]
            and outcome["status"] == "completed"
            and not repeated["created"]
            and repeated["task"]["id"] == child["id"]
            and child_record["ancestry"] == {"kind": "new_attempt", "parent_id": original["id"]}
        )
        result["status"] = "completed"
    except Exception as error:
        result.update(status="failed", error=repr(error))
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_alarm)
        result["elapsed_s"] = time.monotonic() - started
        for child in reversed(children):
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait(timeout=5)
        result["cleanup_errors"] = []
        for process in workers:
            try:
                if process.is_running() and process.status() != psutil.STATUS_ZOMBIE:
                    process.terminate()
                    try:
                        process.wait(timeout=5)
                    except psutil.TimeoutExpired:
                        process.kill()
                        process.wait(timeout=5)
            except psutil.NoSuchProcess:
                pass
            except psutil.Error as error:
                result["cleanup_errors"].append(repr(error))
        result["workers_exited"] = all(not p.is_running() for p in workers)
        for log in logs:
            log.close()
        result["processes_exited"] = all(child.poll() is not None for child in children)
        log_path = root / "model-server.log"
        native_lines = log_path.read_text().splitlines() if log_path.exists() else []
        result["native_chat_http_log_lines"] = [
            line for line in native_lines if "POST /v1/chat/completions" in line
        ]
        result["native_generation_launches"] = [
            line for line in native_lines if "launch_slot_" in line and "processing task" in line
        ]
        result["correct_first_tasks"] = sum(row.get("correct", False) for row in result["tasks"])
        result["first_task_denominator"] = len(manifest["protocol"]["tasks"])
        save(root / "result.json", result)
    print(json.dumps(result, indent=2))
    return (
        0
        if (
            result["status"] == "completed"
            and result["recovery"].get("passed")
            and result["processes_exited"]
            and result["workers_exited"]
            and not result["cleanup_errors"]
            and len(result["native_generation_launches"])
            <= manifest["protocol"]["budget"]["model_requests"]
        )
        else 1
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["freeze", "run"])
    parser.add_argument("--prior-run", type=lambda value: Path(value).resolve())
    parser.add_argument("--output", type=lambda value: Path(value).resolve(), required=True)
    for name in ["protocol", "recipe", "model", "server"]:
        parser.add_argument(f"--{name}", type=lambda value: Path(value).resolve())
    options = parser.parse_args()
    if options.action == "freeze":
        freeze(options)
    else:
        raise SystemExit(run(options))
