"""Admission, worker ownership, settlement and shutdown of one task."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import signal
import subprocess
import sys
import threading
import uuid

from alphacore.execution.process_group import signal_process_group

from alphaapollo.task_service.errors import RequestError as RequestError
from alphaapollo.task_service.storage import atomic_json, read_json
from alphaapollo.task_service.tasks.recovery import (
    execution_lease,
)
from alphaapollo.task_service.tasks.state import ACTIVE as ACTIVE
from alphaapollo.task_service.tasks.state import ID as ID
from alphaapollo.task_service.tasks.state import TERMINAL as TERMINAL
from alphaapollo.task_service.tasks.state import elapsed as elapsed
from alphaapollo.task_service.tasks.state import now as now
from alphaapollo.workflows.config import config_digest, parse_run_config
from alphaapollo.workflows.local import validate_local_workflow
from alphaapollo.workflows.setup.composition import validate_composition_config


class TaskLifecycle:
    def _reconcile(self):
        if self.worker is not None:
            return
        lease = execution_lease(self.state)
        if lease is None:
            return
        try:
            for job in self.jobs.values():
                if job["status"] not in ACTIVE:
                    continue
                folder = self.state / job["id"]
                try:
                    outcome = read_json(folder, "outcome.json")
                    valid = (
                        outcome.get("version") == 1
                        and job.get("attempt")
                        and outcome.get("attempt") == job["attempt"]
                        and outcome.get("id") == job["id"]
                        and type(outcome.get("exit_code")) is int
                    )
                except (OSError, ValueError, AttributeError):
                    valid = False
                if valid:
                    self._settle(job, outcome["exit_code"])
                    continue
                if self._completed(job):
                    self._transition(
                        job,
                        "completed",
                        {
                            "category": "recovered_completion",
                            "message": "Canonical completion was saved before service loss. "
                            "Worker cleanup receipt unavailable.",
                        },
                    )
                    continue
                never_started = (
                    job["status"] == "accepted"
                    and job.get("ownership_version") == 1
                    and not job.get("worker_pid")
                    and not (folder / "started.json").exists()
                )
                self._transition(
                    job,
                    "interrupted",
                    {
                        "category": "not_started" if never_started else "outcome_unknown",
                        "message": "Request never started; not replayed."
                        if never_started
                        else "Execution interrupted before a settled outcome. Saved evidence "
                        "remains available. No automatic replay; server-side outcome is unknown.",
                    },
                )
        finally:
            lease.close()

    def _transition(self, job, status, failure=None):
        allowed = {
            "accepted": TERMINAL | {"running", "stop_requested"},
            "running": TERMINAL | {"stop_requested"},
            "stop_requested": TERMINAL | {"stopping"},
            "stopping": TERMINAL,
        }
        if status not in allowed.get(job["status"], set()):
            raise RuntimeError("invalid task transition")
        stamp = now()
        candidate = copy.deepcopy(job)
        candidate.update(status=status, failure=failure)
        if status == "running":
            candidate["started_at"] = stamp
        elif status in TERMINAL:
            candidate["ended_at"] = stamp
        candidate["events"].append(
            {"seq": len(candidate["events"]) + 1, "state": status, "at": stamp}
        )
        atomic_json(self.state / job["id"] / "task.json", candidate)
        job.clear()
        job.update(candidate)

    def _storage_failed(self, job):
        self.closing = True
        job.update(
            status="interrupted",
            failure={
                "category": "persistence_failed",
                "message": "Task state could not be persisted. Admission stopped; "
                "repair local storage and restart. Model-side outcome is unknown.",
            },
        )

    @staticmethod
    def _stop_worker(process):
        if process is None or process.poll() is not None:
            return
        signal_process_group(process, signal.SIGTERM)
        try:
            process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            signal_process_group(process, signal.SIGKILL)
            process.wait(timeout=3)

    def submit(self, request, *, ancestry=None):
        fields = {"project_id", "profile_id", "prompt", "idempotency_key"}
        if not isinstance(request, dict) or set(request) != fields:
            raise RequestError(
                "invalid_request",
                "Required fields: project_id, profile_id, prompt, idempotency_key. "
                "Additional fields are rejected.",
            )
        if any(not isinstance(value, str) for value in request.values()):
            raise RequestError("invalid_request", "Submission fields must be strings.")
        if not request["prompt"].strip() or len(request["prompt"]) > 4000:
            raise RequestError(
                "invalid_prompt", "Enter 1–4,000 characters; this profile accepts one short input."
            )
        if not ID.fullmatch(request["idempotency_key"]):
            raise RequestError(
                "invalid_identity",
                "Use a 1–80 character alphanumeric, dash or underscore submission identity.",
            )
        content = {key: value for key, value in request.items() if key != "idempotency_key"}
        digest = hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()
        with self.lock:
            self._reconcile()
            for job in self.jobs.values():
                if job.get("idempotency_key") == request["idempotency_key"]:
                    if job["content_sha256"] != digest:
                        raise RequestError(
                            "identity_conflict",
                            "Submission identity was already used with different content.",
                            409,
                        )
                    if job.get("ancestry") != ancestry:
                        raise RequestError(
                            "identity_conflict",
                            "Submission identity belongs to a different attempt.",
                            409,
                        )
                    return self.view(job["id"]), False
            key = (request["project_id"], request["profile_id"])
            if key not in self.profiles:
                raise RequestError(
                    "unknown_profile", "Choose a registered project and local profile."
                )
            if self.closing or self.worker is not None:
                raise RequestError(
                    "busy",
                    "One task is already active or the service is stopping. "
                    "Keep your input and retry after it settles.",
                    409,
                )
            if self.legacy_quarantine:
                raise RequestError(
                    "legacy_ownership_unknown",
                    "Legacy workers have no execution lease. "
                    "Verify they have exited before using a fresh state directory; "
                    "retain this history.",
                    409,
                )
            lease = execution_lease(self.state)
            if lease is None:
                raise RequestError(
                    "worker_surviving",
                    "A prior owned worker is still exiting. Admission is blocked until its "
                    "execution lease closes; no duplicate work was launched.",
                    409,
                )
            lease.close()
            model_observation = None
            model_id = self.profiles[key].get("model_id")
            if model_id:
                try:
                    model_observation = self.models.admit(model_id)
                except ValueError as exc:
                    raise RequestError("model_not_ready", str(exc), 409) from exc
            task_id = uuid.uuid4().hex
            folder = self.state / task_id
            recipe = copy.deepcopy(self.profiles[key]["recipe"])
            recipe["output"]["directory"] = str(folder / "run")
            config = parse_run_config(recipe)
            validate_composition_config(config)
            validate_local_workflow(config, 1)
            # Keep the lease through spawn, including a service crash before
            # worker initialization. The child alone retains it after handoff.
            folder.mkdir(mode=0o700)
            attempt = uuid.uuid4().hex
            atomic_json(
                folder / "request.json",
                {
                    "recipe": recipe,
                    "prompt": request["prompt"],
                    "id": task_id,
                    "attempt": attempt,
                    **({"model_service": model_observation} if model_observation else {}),
                    **(
                        {"continuation": ancestry}
                        if ancestry and ancestry["kind"] == "resume"
                        else {}
                    ),
                    **(
                        {"conversation": ancestry}
                        if ancestry and ancestry["kind"] == "conversation"
                        else {}
                    ),
                },
            )
            job = {
                "version": 1,
                "ownership_version": 1,
                "attempt": attempt,
                "ancestry": ancestry,
                "id": task_id,
                **request,
                "content_sha256": digest,
                "config_digest": config_digest(config),
                "configuration_ref": "request.json",
                "canonical_directory": "run",
                "title": request["prompt"][:80],
                "created_at": now(),
                "started_at": None,
                "ended_at": None,
                "status": "accepted",
                "failure": None,
                "events": [{"seq": 1, "state": "accepted", "at": now()}],
            }
            atomic_json(folder / "task.json", job)
            self.jobs[task_id] = job
            env = {
                key: value
                for key, value in os.environ.items()
                if key not in {"PYTHONPATH", "PYTHONHOME"}
            }
            lease = execution_lease(self.state)
            if lease is None:
                self._transition(
                    job,
                    "interrupted",
                    {
                        "category": "worker_surviving",
                        "message": "An execution lease is held; this request was not launched.",
                    },
                )
                raise RequestError("worker_surviving", "Wait for the prior worker to exit.", 409)
            try:
                with (folder / "worker.log").open("wb") as log:
                    self.worker = subprocess.Popen(
                        [
                            sys.executable,
                            "-I",
                            "-m",
                            "alphaapollo.task_service.tasks.worker",
                            str(folder),
                            str(os.getpid()),
                            str(lease.fileno()),
                        ],
                        cwd=self.state,
                        env=env,
                        stdin=subprocess.DEVNULL,
                        stdout=log,
                        stderr=log,
                        start_new_session=True,
                        pass_fds=(lease.fileno(),),
                    )
                job["worker_pid"] = self.worker.pid
                self._transition(job, "running")
                self.monitor = threading.Thread(
                    target=self._watch, args=(job, self.worker), daemon=True
                )
                self.monitor.start()
            except (OSError, RuntimeError):
                self._stop_worker(self.worker)
                self.worker = None
                self.monitor = None
                try:
                    self._transition(
                        job,
                        "failed",
                        {
                            "category": "worker_start",
                            "message": "Worker could not be initialized; owned child was stopped. "
                            "Inspect local evidence. Model-side outcome may be unknown.",
                        },
                    )
                except OSError:
                    self._storage_failed(job)
            finally:
                lease.close()
            return self.view(task_id), True

    def _watch(self, job, process):
        code = process.wait()
        with self.lock:
            try:
                self._settle(job, code)
            except OSError:
                self._storage_failed(job)
            finally:
                self.worker = None

    def _settle(self, job, code):
        if job["status"] not in TERMINAL:
            if code == 0 and self._completed(job):
                self._transition(job, "completed")
            elif code == 130 and (self.state / job["id"] / "stopped.json").is_file():
                required = {
                    "client_dispatch": "confirmed_stopped",
                    "backend_outcome": "unknown",
                }
                try:
                    receipt = read_json(self.state / job["id"], "stopped.json")
                    if (
                        not isinstance(receipt, dict)
                        or receipt.get("owned_tool_cleanup") not in {"confirmed", "unknown"}
                        or any(receipt.get(key) != value for key, value in required.items())
                    ):
                        raise ValueError("invalid stop receipt")
                except (OSError, ValueError):
                    self._transition(
                        job,
                        "failed",
                        {
                            "category": "invalid_stop_receipt",
                            "message": "Stop receipt is invalid; cleanup and backend "
                            "outcome are unknown.",
                        },
                    )
                else:
                    self._transition(
                        job,
                        "stopped",
                        {
                            "category": "client_stopped",
                            **required,
                            "owned_tool_cleanup": receipt["owned_tool_cleanup"],
                            "message": "Client dispatch stopped. "
                            + (
                                "Native test descendant termination is unknown. "
                                if receipt["owned_tool_cleanup"] == "unknown"
                                else "Registered executors and active owned process groups closed. "
                            )
                            + "Model-server computation is not confirmed stopped.",
                        },
                    )
            else:
                try:
                    failure = read_json(self.state / job["id"], "failure.json")
                except (OSError, ValueError):
                    failure = {
                        "category": "worker_outcome",
                        "message": "Worker ended without complete usable evidence. "
                        "Model-side outcome may be unknown.",
                    }
                self._transition(job, "failed", failure)

    def _shutdown_worker(self):
        with self.lock:
            self.closing = True
            process = self.worker
            for job in self.jobs.values():
                if job["status"] in {"accepted", "running"}:
                    try:
                        self.stop(job["id"])
                    except OSError:
                        self._storage_failed(job)
                        # The worker handler only sets its cancellation event,
                        # so cleanup can still proceed when storage is broken.
                        if process is not None and process.poll() is None:
                            try:
                                process.terminate()
                            except ProcessLookupError:
                                pass
        if process is not None:
            try:
                # Tool cancellation polls at 20ms; the fixed command timeout is
                # at most 10s. Give its owner time to reap children before fallback.
                process.wait(timeout=12)
            except subprocess.TimeoutExpired:
                with self.lock:
                    for job in self.jobs.values():
                        if job["status"] in ACTIVE:
                            try:
                                self._transition(
                                    job,
                                    "interrupted",
                                    {
                                        "category": "shutdown",
                                        "message": "Owned worker stopped during shutdown; "
                                        "model-server computation is not confirmed stopped.",
                                    },
                                )
                            except OSError:
                                self._storage_failed(job)
                self._stop_worker(process)
