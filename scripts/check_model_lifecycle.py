"""Opt-in real model lifecycle acceptance using a disposable operator registry.

Use unused loopback ports. Only processes started by this invocation are stopped.
This script can be copied outside the checkout to verify an installed wheel.
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
import uuid
from pathlib import Path

import alphaapollo
from alphaapollo.task_service.errors import RequestError
from alphaapollo.task_service.model_binding import port_open
from alphaapollo.task_service.service import TaskService
from alphaapollo.task_service.storage import atomic_json, read_json


def wait_for(observe, predicate, timeout, description):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = observe()
        if predicate(value):
            return value
        time.sleep(0.2)
    raise RuntimeError(f"Timed out waiting for {description}: {value}")


def rss_kib(pid):
    result = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True)
    return (
        int(result.stdout.strip())
        if result.returncode == 0 and result.stdout.strip().isdigit()
        else None
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(mode=0o700, parents=True, exist_ok=False)
    report = {
        "package_origin": str(Path(alphaapollo.__file__).resolve()),
        "python": sys.executable,
        "python_version": platform.python_version(),
        "models": [],
        "passed": False,
        "resource_scope": "Per-process RSS in KiB; not exact physical unified memory.",
    }
    started = time.monotonic()
    service = TaskService(args.registry, args.output / "tasks")
    try:
        for model_id, entry in service.models.entries.items():
            record = {"id": model_id, "runs": [], "passed": False}
            report["models"].append(record)
            profile = next(p for p in service.profiles.values() if p.get("model_id") == model_id)

            def observe(model_id=model_id):
                return next(m for m in service.model_inventory()["models"] if m["id"] == model_id)

            def state(name, timeout=100, observe=observe):
                return wait_for(observe, lambda item: item["state"] == name, timeout, name)

            def infer(prompt, profile=profile, model_id=model_id, record=record):
                before = time.monotonic()
                task, _ = service.submit(
                    {
                        "project_id": profile["project_id"],
                        "profile_id": profile["id"],
                        "prompt": prompt,
                        "idempotency_key": uuid.uuid4().hex,
                    }
                )
                try:
                    service.model_action(model_id, "unload", {})
                except RequestError as exc:
                    assert exc.code == "model_busy"
                else:
                    raise AssertionError("Unload was not blocked during an active task")
                task = wait_for(
                    lambda: service.view(task["id"]),
                    lambda row: row["status"] in {"completed", "failed", "interrupted", "stopped"},
                    190,
                    "real Apollo completion",
                )
                rows = [
                    json.loads(line)
                    for line in (service.directory(task["id"]) / "trajectories.jsonl")
                    .read_text()
                    .splitlines()
                ]
                record["runs"].append(
                    {
                        "task_id": task["id"],
                        "prompt": prompt,
                        "status": task["status"],
                        "elapsed_s": time.monotonic() - before,
                        "outputs": [row["final_text"] for row in rows],
                        "truncated": [row.get("output_truncated") for row in rows],
                        "model_service": read_json(service.state / task["id"], "request.json")[
                            "model_service"
                        ],
                    }
                )
                if (
                    task["status"] != "completed"
                    or not rows
                    or not all(row["final_text"].strip() for row in rows)
                ):
                    raise RuntimeError(
                        "Real Apollo response did not complete; inspect retained evidence."
                    )

            try:
                service.model_action(model_id, "settings", {"cache_mib": 128, "idle_seconds": 5})
                before = time.monotonic()
                service.model_action(model_id, "load", {})
                record["loaded"] = state("loaded")
                record["startup_s"] = time.monotonic() - before
                pid = entry["process"].pid
                record["loaded_rss_kib"] = rss_kib(pid)
                infer("What is 2 + 3? Reply with just the number.")
                record["sleeping"] = state("sleeping", 20)
                record["sleeping_rss_kib"] = rss_kib(pid)
                for _ in range(3):
                    time.sleep(0.3)
                    assert observe()["state"] == "sleeping"
                service.model_action(model_id, "load", {})
                state("loaded")
                assert entry["process"].pid == pid
                record["explicit_wake_same_pid"] = True
                state("sleeping", 20)
                infer("Reply with exactly: READY")
                service.model_action(model_id, "settings", {"cache_mib": 256, "idle_seconds": 0})
                record["reconfigured"] = state("loaded")
                assert entry["process"].pid != pid
                assert (
                    record["loaded"]["manifest_sha256"] != record["reconfigured"]["manifest_sha256"]
                )
                infer("Reply with exactly: LOCAL")
                service.model_action(model_id, "unload", {})
                state("unloaded")
                assert not port_open(entry["spec"]["port"])
                service.model_action(model_id, "load", {})
                assert (
                    state("loaded")["manifest_sha256"] == record["reconfigured"]["manifest_sha256"]
                )
                service.model_action(model_id, "unload", {})
                state("unloaded")
                record["passed"] = True
            except Exception as exc:
                record["failure"] = str(exc)
                raise
            finally:
                atomic_json(args.output / "summary.json", report)
        report["passed"] = bool(report["models"]) and all(row["passed"] for row in report["models"])
    finally:
        service.shutdown()
        report["elapsed_s"] = time.monotonic() - started
        report["owned_services_stopped"] = all(
            entry["process"] is None for entry in service.models.entries.values()
        )
        atomic_json(args.output / "summary.json", report)
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
