"""Bounded task or fixed-state episode processes for diagnostic Direct evaluation.

Each child owns a simulator. Task jobs run an ordered rollout stream; LIBERO
episode jobs replay omitted resets and score only their assigned rollouts.
The parent owns the full manifest/plan and the final report.
Policy clients attach to one shared service. RoboDojo owns that service for the
run; other backends attach to an external OpenPI service. Model batching stays
in the serving layer.
"""

from __future__ import annotations

import asyncio
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Sequence
from contextlib import ExitStack
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, cast

from alphacore.execution.process_group import signal_process_group

from alphaapollo.domains.robotics.planning import EpisodeSpec
from alphaapollo.records.workflow.storage import _write_json
from alphaapollo.workflows.config import ConfigError, _jsonable
from alphaapollo.workflows.setup.robotics.config import RoboticsRunConfig
from alphaapollo.workflows.setup.robotics.jobs import (
    SHUFFLE_SEED,
    load_job,
    plan_jobs,
    resource_identity,
    uses_harness,
    validate_parallel_config,
)
from alphaapollo.workflows.setup.robotics.persistence import EpisodePersistence
from alphaapollo.workflows.setup.robotics.records import RoboticsRecord

if TYPE_CHECKING:
    from alphaapollo.workflows.setup.robotics.resources import RobotEvaluationResources


def _exited(process: subprocess.Popen) -> bool:
    # Keep the group leader waitable until its descendants are stopped. Popen.poll()
    # would reap it, making the canonical process-group helper unable to resolve
    # the group after a crash (for example, with a video encoder still running).
    return (
        process.returncode is not None
        or os.waitid(os.P_PID, process.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is not None
    )


def _reap_worker(process: subprocess.Popen) -> int:
    if process.returncode is None:
        signal_process_group(process, signal.SIGKILL)
    return process.wait()


def _stop_workers(processes: Sequence[subprocess.Popen], grace_s: float = 5.0) -> None:
    # SIGTERM interrupts the child's Python evaluator so its context managers
    # can close the simulator/client. Bound that grace period across all workers.
    for process in processes:
        if process.returncode is None:
            signal_process_group(process, signal.SIGTERM)
    deadline = time.monotonic() + grace_s
    try:
        while not all(_exited(process) for process in processes):
            if time.monotonic() >= deadline:
                break
            time.sleep(0.05)
    except KeyboardInterrupt:
        pass
    finally:
        # A second interrupt during graceful shutdown must not abandon children.
        for process in processes:
            if process.returncode is None:
                signal_process_group(process, signal.SIGKILL)
        for process in processes:
            process.wait()


def _job_ledger(config, jobs):
    unit = config.execution.parallel_unit
    entries = [
        {
            **(
                job.request_indices(config) if unit == "episode" else {"indices": list(job.indices)}
            ),
            "status": "PENDING",
            "log": f"workers/{unit}-{index}.log",
        }
        for index, job in enumerate(jobs)
    ]
    ledger = {
        "schema_version": 1 if unit == "task" else 2,
        "unit": unit,
        "status": "RUNNING",
        "max_processes": config.execution.concurrency,
        "tasks" if unit == "task" else "jobs": entries,
    }
    if config.execution.episode_assignment == "shuffled" and not uses_harness(config):
        ledger.update(schema_version=3, episode_assignment="shuffled", shuffle_seed=SHUFFLE_SEED)
    if uses_harness(config):
        ledger.update(schema_version=4, engine="vla_eval.Orchestrator")
    return ledger, entries


def _robodojo_service(config, root):
    from alphaapollo.domains.robotics.policy.serving.robodojo import SharedRoboDojoPolicyServer
    from alphaapollo.domains.robotics.runtime.backends.robodojo.session import (
        _wait_for_available_port,
    )
    from alphaapollo.workflows.setup.robotics.robodojo import validate_config

    worker, policy, _ = validate_config(config)
    ports = range(worker["port"], worker["port"] + config.execution.concurrency)
    for port in ports:
        _wait_for_available_port(port, 0)
    return SharedRoboDojoPolicyServer(policy, root / "shared_policy"), set(ports)


@dataclass
class _RunningJob:
    process: subprocess.Popen
    started: float
    port: int | None

    def poll_exit(self, entry, timeout, label) -> bool:
        elapsed = time.monotonic() - self.started
        if not _exited(self.process):
            if timeout is not None and elapsed > timeout:
                entry["status"] = "TIMED_OUT"
                raise TimeoutError(f"{label} timed out; see {entry['log']}")
            return False
        returncode = _reap_worker(self.process)
        entry.update(returncode=returncode, wall_seconds=time.monotonic() - self.started)
        if returncode:
            entry["status"] = "FAILED"
            raise RuntimeError(f"{label} exited with {returncode}; see {entry['log']}")
        return True


def _start_worker(request_path, log_path, payload, port):
    with request_path.open("x", encoding="utf-8") as request:
        os.chmod(request_path, 0o600)
        json.dump(payload, request, allow_nan=False)
    with log_path.open("wb") as log:
        process = subprocess.Popen(
            [sys.executable, "-m", __name__, str(request_path)],
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    return _RunningJob(process, time.monotonic(), port)


def _collect_job_results(job, entry, episodes, records, readback, native, check_cancelled):
    """A successful worker exit alone does not certify its assigned episodes."""
    for index in job.indices:
        check_cancelled()
        record = readback.load_cached(index, episodes[index])
        if record is None or (native and record.evaluation.validity == "SYSTEM_INVALID"):
            entry["status"] = "FAILED"
            raise RuntimeError(
                f"robotics job has missing/invalid Episode {index}; see {entry['log']}"
            )
        records[index] = replace(record, resumed=False)
    entry["status"] = "COMPLETE"


def evaluate_jobs(
    config: RoboticsRunConfig,
    episodes: Sequence[EpisodeSpec],
    storage: EpisodePersistence,
    resources: RobotEvaluationResources,
) -> list[RoboticsRecord]:
    """Execute disjoint jobs and verify every scheduled result before reporting."""
    stop_signal = None

    def request_stop(signum, frame):
        # Defer interruption until all newly spawned processes have an owner.
        nonlocal stop_signal
        stop_signal = signum

    def check_cancelled():
        if stop_signal is not None:
            raise KeyboardInterrupt(
                f"parallel evaluation received {signal.Signals(stop_signal).name}"
            )

    # Embedded callers on a background thread retain their host's signal policy.
    handle_signal = threading.current_thread() is threading.main_thread()
    if handle_signal:
        previous_handlers = {
            signum: signal.signal(signum, request_stop)
            for signum in (signal.SIGINT, signal.SIGTERM)
        }
    try:
        return _schedule_jobs(config, episodes, storage, resources, check_cancelled)
    finally:
        if handle_signal:
            for signum, previous_handler in previous_handlers.items():
                signal.signal(signum, previous_handler)


def _schedule_jobs(
    config: RoboticsRunConfig,
    episodes: Sequence[EpisodeSpec],
    storage: EpisodePersistence,
    resources: RobotEvaluationResources,
    check_cancelled: Callable[[], None],
) -> list[RoboticsRecord]:
    validate_parallel_config(config)
    if storage.resume:
        raise ConfigError("parallel robotics evaluation cannot resume")
    jobs = plan_jobs(config, episodes)
    unit = config.execution.parallel_unit
    timeout = config.execution.job_timeout_s
    if timeout is None and config.execution.concurrency > 1:
        raise ConfigError("parallel workers require a finite timeout")
    root = storage.root.resolve()
    worker_root = root / "workers"
    worker_root.mkdir()
    base_request = {
        "config": _jsonable(config),
        "root": str(root),
        "expected_resources": resource_identity(resources),
    }
    native = uses_harness(config)
    readback = replace(storage, resume=True)
    records: list[RoboticsRecord | None] = [None] * len(episodes)
    ledger, entries = _job_ledger(config, jobs)
    ledger_path = root / "parallel_execution.json"
    started = time.monotonic()
    active: dict[int, _RunningJob] = {}
    next_job = 0
    shared_policy = None
    free_ports: set[int] = set()
    _write_json(ledger_path, ledger)
    try:
        with ExitStack() as owned:
            check_cancelled()
            if config.environment.options["backend"]["type"] == "robodojo":
                shared_policy, free_ports = _robodojo_service(config, root)
                owned.callback(shared_policy.close)
                shared_policy.start()
                ledger["shared_policy"] = {
                    "server_id": shared_policy.server_id,
                    "port": shared_policy.options["port"],
                }
            owned.callback(lambda: _stop_workers([w.process for w in active.values()]))
            # Requests may contain provider configuration. Restrict their permissions
            # and remove them on both success and failure; keep only logs/evidence.
            requests = Path(
                owned.enter_context(tempfile.TemporaryDirectory(prefix=".parallel-", dir=root))
            )
            while next_job < len(jobs) or active:
                check_cancelled()
                if shared_policy is not None:
                    shared_policy.require_running()
                while next_job < len(jobs) and len(active) < config.execution.concurrency:
                    check_cancelled()
                    entry = entries[next_job]
                    payload = {
                        **base_request,
                        "job_index": next_job,
                        **jobs[next_job].request_indices(config),
                    }
                    port = None
                    if shared_policy is not None:
                        port = min(free_ports)
                        free_ports.remove(port)
                        payload["robodojo_worker"] = {
                            "port": port,
                            "server_id": shared_policy.server_id,
                        }
                        entry["worker_port"] = port
                    request_path = requests / f"{unit}-{next_job}.json"
                    active[next_job] = _start_worker(
                        request_path, root / entry["log"], payload, port
                    )
                    entry.update(status="RUNNING", pid=active[next_job].process.pid)
                    next_job += 1
                    _write_json(ledger_path, ledger)

                for job_index, worker in tuple(active.items()):
                    entry = entries[job_index]
                    if not worker.poll_exit(entry, timeout, f"robotics {unit} {job_index}"):
                        continue
                    _collect_job_results(
                        jobs[job_index], entry, episodes, records, readback, native, check_cancelled
                    )
                    del active[job_index]
                    if worker.port is not None:
                        free_ports.add(worker.port)
                    _write_json(ledger_path, ledger)
                if active:
                    time.sleep(0.05)
            if any(record is None for record in records):
                raise RuntimeError("parallel robotics evaluation did not account for every Episode")
            if shared_policy is not None:
                shared_policy.require_running()
            check_cancelled()
        ledger["status"] = "COMPLETE"
        return cast(list[RoboticsRecord], records)
    except BaseException as exc:
        ledger["status"] = (
            "CANCELLED"
            if isinstance(exc, (KeyboardInterrupt, asyncio.CancelledError))
            else "FAILED"
        )
        raise
    finally:
        for job_index in active:
            if entries[job_index]["status"] == "RUNNING":
                entries[job_index]["status"] = "CANCELLED"
        ledger["wall_seconds"] = time.monotonic() - started
        _write_json(ledger_path, ledger)


def _evaluate_job(job) -> None:
    """Run legacy evaluator and reset-replay diagnostics outside the native worker entry."""

    from alphaapollo.domains.robotics.planning import RoboticsEvaluator

    assignment = job.assignment
    indices = tuple(sorted((*assignment.indices, *assignment.reset_only_indices)))
    episodes = [job.episodes[index] for index in indices]
    with job.open_resources() as resources:
        RoboticsEvaluator(
            method=resources.evaluation_method,
            activate_backend=resources.activate_backend,
            load_cached=lambda index, spec: None,
            persist=lambda index, spec, result, elapsed: job.storage.persist(
                indices[index], spec, result, elapsed
            ),
            fatal_error=lambda: resources.fatal_error,
            invalid_episode_retries=0,
            numpy_seed=job.config.evaluation_profile.numpy_seed,
            finish_episode=resources.finish_episode,
        ).evaluate(
            episodes,
            reset_prefix=[job.episodes[index] for index in assignment.reset_prefix_indices],
            reset_only_indices=tuple(
                i for i, index in enumerate(indices) if index in assignment.reset_only_indices
            ),
        )


def _run_job(request_path: Path) -> None:
    def cancelled(signum, frame):
        raise KeyboardInterrupt("parallel job cancelled")

    signal.signal(signal.SIGTERM, cancelled)
    job = load_job(request_path)
    if uses_harness(job.config):
        from alphaapollo.workflows.setup.robotics.harness import run_worker

        run_worker(job)
        return
    _evaluate_job(job)


if __name__ == "__main__":
    _run_job(Path(sys.argv[1]))
