"""Bounded asynchronous SFT witness; no campaign or optimizer initialization.

This independent example submits a single immutable request. It never retries a
reserved directory, including when dispatch acknowledgement is lost. The Core
owner settles the worker process group; an abruptly killed supervisor leaves an
uncertain job which must be reconciled, never silently relaunched.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import uuid
from dataclasses import asdict
from pathlib import Path

import psutil
from alphacore.execution.owned_process import run_process_group
from alphacore.process import cleanup_processes, control_directory, register_process
from alphacore.storage import FileLease, LeaseBusyError, read_bytes, sync_directory

from alphaapollo.integrations.hebe.training_export import canonical, read_authorized_sft, sha256


def _write(directory, name, value):
    temporary = directory / (name + ".pending")
    with temporary.open("xb") as stream:
        stream.write(canonical(value))
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, directory / name)
    sync_directory(directory)


def _request(path):
    content = read_bytes(path.parent, path.name, limit=1024 * 1024)
    value = json.loads(content)
    if set(value) != {"export", "manifest_sha256", "training", "worker_sha256"}:
        raise ValueError("unsupported fixed request")
    if value["worker_sha256"] != sha256(Path(__file__).read_bytes()):
        raise ValueError("fixed worker changed")
    training = value["training"]
    if set(training) != {
        "checkpoint",
        "batch_path",
        "batch_sha256",
        "output_dir",
        "total_steps",
        "learning_rate",
        "max_sequence_length",
        "seed",
        "lora",
    }:
        raise ValueError("unsupported fixed training request")
    if any(
        training[key] != val or type(training[key]) is not type(val)
        for key, val in {
            "total_steps": 2,
            "max_sequence_length": 64,
            "learning_rate": 0.001,
            "seed": 23,
            "lora": None,
        }.items()
    ):
        raise ValueError("this fixed witness permits exactly two bounded training updates")
    manifest = read_authorized_sft(value["export"], manifest_sha256=value["manifest_sha256"])
    if (
        training["batch_sha256"] != manifest["batch_sha256"]
        or Path(training["batch_path"]) != Path(value["export"]) / "batch.json"
    ):
        raise ValueError("training request differs from the authorized export")
    from alphahebe.artifacts.model import ModelCheckpoint

    checkpoint = ModelCheckpoint.from_dict(training["checkpoint"])
    checkpoint.verify()
    if canonical(asdict(checkpoint.policy)) != canonical(manifest["policy"]):
        raise ValueError("training checkpoint differs from export")
    return content, value


def submit(request, directory):
    content, value = _request(request)
    if Path(value["training"]["output_dir"]) != directory / "training":
        raise ValueError("fixed training output must belong to this job")
    directory.mkdir(mode=0o700, parents=False, exist_ok=False)
    with (directory / "request.json").open("xb") as stream:
        stream.write(content)
        stream.flush()
        os.fsync(stream.fileno())
    (directory / "request.json").chmod(0o400)
    _write(directory, "reservation.json", {"request_sha256": sha256(content), "state": "reserved"})
    with (directory / "supervisor.log").open("xb") as log:
        child = subprocess.Popen(
            [sys.executable, "-I", str(Path(__file__).resolve()), "supervise", str(directory)],
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=log,
            start_new_session=True,
        )
    # Exit this submitter. The separate supervisor owns bounded work and receipts.
    return {"state": "submitted", "supervisor_pid": child.pid, "request_sha256": sha256(content)}


def _bound_request(directory):
    if control_directory(directory, create=False) is None:
        raise ValueError("job reservation is missing")
    content, value = _request(directory / "request.json")
    reservation = json.loads(read_bytes(directory, "reservation.json", limit=4096))
    if reservation["request_sha256"] != sha256(content):
        raise ValueError("reserved request changed")
    if Path(value["training"]["output_dir"]) != directory / "training":
        raise ValueError("reserved output changed")
    return content, value


def supervise(directory):
    with FileLease.acquire(directory / "owner.lock"):
        with (directory / "started.json").open("xb") as stream:
            stream.write(canonical({"supervisor_pid": os.getpid()}))
        state = {"state": "failed"}
        registry = None
        try:
            raw = read_bytes(directory, "request.json", limit=1024 * 1024)
            state["request_sha256"] = sha256(raw)
            content, _ = _bound_request(directory)
            registry = control_directory(directory / "processes", create=True)
            launch_id = uuid.uuid4().hex
            owner = psutil.Process()

            def record(pid):
                worker = psutil.Process(pid)
                register_process(registry, worker, schema="apollo.fixed-sft.v1")
                _write(
                    directory,
                    "worker.json",
                    {
                        "pid": pid,
                        "created": worker.create_time(),
                        "launch_id": launch_id,
                        "supervisor_pid": owner.pid,
                        "supervisor_created": owner.create_time(),
                    },
                )

            with (directory / "worker.log").open("xb") as log:
                result = run_process_group(
                    [
                        sys.executable,
                        "-I",
                        str(Path(__file__).resolve()),
                        "train",
                        str(directory),
                        "--launch-id",
                        launch_id,
                    ],
                    timeout=180,
                    cleanup_timeout=10,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    on_spawn=record,
                )
            if result.returncode:
                raise RuntimeError("fixed trainer returned a nonzero exit; inspect worker.log")
            receipt = read_bytes(directory, "trained.json", limit=4 * 1024 * 1024)
            state.update(state="succeeded", trained_sha256=sha256(receipt))
        except Exception as exc:
            state.update(state="failed", error=f"{type(exc).__name__}: {exc}")
        if registry is not None:
            try:
                state["cleanup"] = cleanup_processes(registry, schema="apollo.fixed-sft.v1")
            except Exception as exc:
                state.update(state="cleanup-failed", cleanup_error=f"{type(exc).__name__}: {exc}")
        _write(directory, "result.json", state)


def _claim_worker(directory, launch_id):
    if not isinstance(launch_id, str) or len(launch_id) != 32:
        raise ValueError("training requires the supervisor's one-shot launch identity")
    deadline = time.monotonic() + 5
    while not (directory / "worker.json").exists() and time.monotonic() < deadline:
        time.sleep(0.01)
    record = json.loads(read_bytes(directory, "worker.json", limit=4096))
    worker = psutil.Process()
    parent = worker.parent()
    if (
        parent is None
        or record["launch_id"] != launch_id
        or record["pid"] != worker.pid
        or record["created"] != worker.create_time()
        or record["supervisor_pid"] != parent.pid
        or record["supervisor_created"] != parent.create_time()
    ):
        raise ValueError("training process is not the supervisor's owned worker")
    try:
        with FileLease.acquire(directory / "owner.lock"):
            raise ValueError("training supervisor no longer owns the job")
    except LeaseBusyError:
        pass
    with (directory / "worker-claimed.json").open("xb") as stream:
        stream.write(canonical(record))
        stream.flush()
        os.fsync(stream.fileno())
    sync_directory(directory)


def train(directory, launch_id=None):
    _claim_worker(directory, launch_id)
    _, request = _bound_request(directory)
    from alphahebe.improvement_service.api import run_apple_metal_sft

    result = run_apple_metal_sft(request["training"])
    _write(directory, "trained.json", result)


def status(directory):
    content, _ = _bound_request(directory)
    result_path = directory / "result.json"
    if not result_path.exists():
        return {"state": "pending-or-uncertain", "request_sha256": sha256(content)}
    result = json.loads(read_bytes(directory, result_path.name, limit=4 * 1024 * 1024))
    if result["request_sha256"] != sha256(content):
        raise ValueError("job receipt request changed")
    if result["state"] == "succeeded":
        result_bytes = read_bytes(directory, "trained.json", limit=4 * 1024 * 1024)
        if sha256(result_bytes) != result["trained_sha256"]:
            raise ValueError("trained receipt changed")
        from alphahebe.artifacts.model import ModelCheckpoint

        ModelCheckpoint.from_dict(json.loads(result_bytes)["checkpoint"]).verify()
    return result


def recover(directory):
    with FileLease.acquire(directory / "owner.lock"):
        _bound_request(directory)
        cleanup = cleanup_processes(directory / "processes", schema="apollo.fixed-sft.v1")
        _write(directory, "recovered.json", {"state": "uncertain-no-replay", "cleanup": cleanup})
        return {"state": "uncertain-no-replay", "cleanup": cleanup}


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("operation", choices=["submit", "supervise", "train", "status", "recover"])
    parser.add_argument("directory", type=Path)
    parser.add_argument("--request", type=Path)
    parser.add_argument("--launch-id")
    args = parser.parse_args()
    directory = args.directory.resolve()
    if args.operation == "submit":
        if args.request is None:
            parser.error("submit requires --request")
        result = submit(args.request.resolve(), directory)
    elif args.operation == "train":
        result = train(directory, args.launch_id)
    else:
        result = globals()[args.operation](directory)
    if result is not None:
        print(json.dumps(result))


if __name__ == "__main__":
    main()
