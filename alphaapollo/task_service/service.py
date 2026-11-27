"""One admitted task, canonical Apollo execution, and durable application state."""

from __future__ import annotations

import copy
import fcntl
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from alphacore.execution.process_group import signal_process_group

from alphaapollo.task_service.control import operation_views
from alphaapollo.task_service.display_data import pick, project_run, settings, tool_projection
from alphaapollo.task_service.errors import RequestError as RequestError
from alphaapollo.task_service.migrate import MARKER, PENDING, storage_description
from alphaapollo.task_service.model_binding import LIMITS, LocalModels
from alphaapollo.task_service.recovery import (
    execution_lease,
    read_checkpoint,
    supports_boundary,
    validate_resume,
)
from alphaapollo.task_service.storage import atomic_json, read_json
from alphaapollo.workflows.config import compose_config_mapping, config_digest, parse_run_config
from alphaapollo.workflows.local import validate_local_workflow
from alphaapollo.workflows.setup.composition import validate_composition_config

ID = re.compile(r"[a-zA-Z0-9_-]{1,80}\Z")
TERMINAL = {"completed", "failed", "interrupted", "stopped"}
ACTIVE = {"accepted", "running", "stop_requested", "stopping"}


def now():
    return datetime.now(timezone.utc).isoformat()


class TaskService:
    """Registry paths are operator input, never browser input. No task replay."""

    def __init__(self, registry: Path, state: Path):
        raw = json.loads(registry.read_text())
        if raw.get("version") != 1 or not raw.get("projects"):
            raise ValueError("registry version 1 with at least one project is required")
        self.state = state.resolve()
        self.state.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.lock_file = (self.state / ".service.lock").open("a")
        try:
            fcntl.flock(self.lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self.lock_file.close()
            raise ValueError("another workbench owns this state directory") from None
        self.lock = threading.RLock()
        self.jobs = {}
        self.projects = {}
        self.profiles = {}
        self.histories = {}
        self.worker = None
        self.monitor = None
        self.closing = False
        self.recovered_ids = set()
        self.legacy_quarantine = set()
        self.models = None
        try:
            if (self.state / MARKER).exists():
                destination = read_json(self.state, MARKER).get("destination")
                raise ValueError(f"This state was relocated to {destination}; use that directory.")
            if (self.state / PENDING).exists():
                raise ValueError(
                    "Migration is not finalized; rerun the same migration command first."
                )
            self.models = LocalModels(raw.get("models", []), self.state)
            for project in raw["projects"]:
                pid = project["id"]
                if not ID.fullmatch(pid) or pid in self.projects:
                    raise ValueError("project identifiers must be unique safe identifiers")
                self.projects[pid] = {"id": pid, "name": project["name"][:120]}
                for profile in project.get("profiles", []):
                    key = (pid, profile["id"])
                    if not ID.fullmatch(key[1]) or key in self.profiles:
                        raise ValueError("profile identifiers must be unique within each project")
                    source = Path(profile["recipe"]).resolve()
                    recipe = compose_config_mapping(source)
                    if recipe.get("environment", {}).get("type") in {
                        "local_readonly",
                        "local_scoped",
                    }:
                        manifest_path = Path(profile["workspace_manifest"]).resolve(strict=True)
                        manifest = read_json(manifest_path.parent, manifest_path.name)
                        if set(manifest) != {"root", "files"}:
                            raise ValueError("workspace manifest requires root and files")
                        recipe["environment"]["options"].update(
                            workspace_root=manifest["root"], files=manifest["files"]
                        )
                    config = parse_run_config(recipe, base_dir=source.parent)
                    if not isinstance(recipe["workflow"], dict):
                        raise ValueError("workbench local profiles require an inline workflow")
                    recipe["dataset"]["path"] = str(config.dataset.path)
                    runtime = recipe["runtimes"].get("solver", {}).get("options", {})
                    local = runtime.get("backend", {}).get("options", {}).get("local_profile")
                    if not local:
                        raise ValueError(
                            "workbench profiles must use the validated local inference path"
                        )
                    for field in (
                        ("artifact_path",)
                        if profile.get("model_id")
                        else ("artifact_path", "server_manifest")
                    ):
                        value = profile.get(field, local.get(field))
                        if not value or not Path(value).is_file():
                            raise ValueError(f"profile requires a verified {field} file")
                        local[field] = str(Path(value).resolve())
                    if profile.get("model_id"):
                        self.models.bind(profile["model_id"], recipe)
                    config = parse_run_config(recipe)
                    validate_composition_config(config)
                    validate_local_workflow(config, 1)
                    self.profiles[key] = {
                        "id": key[1],
                        "project_id": pid,
                        "name": profile["name"][:120],
                        "model_id": profile.get("model_id"),
                        "recipe": recipe,
                        "settings": settings(recipe),
                        "device_observation": pick(
                            read_json(
                                Path(local["server_manifest"]).parent,
                                Path(local["server_manifest"]).name,
                            ).get("observed_acceleration"),
                            ("device", "offloaded_layers", "source"),
                        ),
                    }
                    if profile.get("python") is not None:
                        from alphaapollo.task_service.capabilities import python_recipe

                        capability = profile["python"]
                        if not isinstance(capability, dict) or set(capability) != {
                            "profile_id",
                            "image",
                        }:
                            raise ValueError(
                                "python capability requires profile_id and immutable image"
                            )
                        code_id = capability["profile_id"]
                        code_key = (pid, code_id)
                        if (
                            not isinstance(code_id, str)
                            or not ID.fullmatch(code_id)
                            or code_key in self.profiles
                        ):
                            raise ValueError("Python profile identifier must be unique and safe")
                        code_recipe = python_recipe(recipe, capability["image"])
                        if profile.get("model_id"):
                            self.models.bind(profile["model_id"], code_recipe)
                        code_config = parse_run_config(code_recipe)
                        validate_composition_config(code_config)
                        validate_local_workflow(code_config, 1)
                        self.profiles[key]["python_profile_id"] = code_id
                        self.profiles[code_key] = {
                            **self.profiles[key],
                            "id": code_id,
                            "name": "Python · approval for each program",
                            "recipe": code_recipe,
                            "settings": settings(code_recipe),
                            "python_profile_id": None,
                        }
                for history in project.get("runs", []):
                    hid = "history-" + pid + "-" + history["id"]
                    if not ID.fullmatch(hid) or hid in self.histories:
                        raise ValueError("history identifiers must be unique safe identifiers")
                    self.histories[hid] = {
                        "id": hid,
                        "project_id": pid,
                        "profile_id": None,
                        "title": history.get("name", history["id"])[:120],
                        "directory": str(Path(history["directory"]).resolve()),
                        "artifacts": history.get("artifacts", {}),
                    }
            for path in sorted(self.state.glob("*/task.json")):
                try:
                    job = read_json(path.parent, "task.json")
                    if job["id"] != path.parent.name or not ID.fullmatch(job["id"]):
                        raise ValueError("invalid task identity")
                    # Visibility changes cannot make a legacy worker's unknown
                    # ownership safe. Quarantine before filtering project data.
                    if job.get("legacy_ownership_unknown") or (
                        job["status"] in ACTIVE and job.get("ownership_version") != 1
                    ):
                        job["legacy_ownership_unknown"] = True
                        self.legacy_quarantine.add(job["id"])
                    if job["project_id"] not in self.projects:
                        continue
                    if job["status"] not in TERMINAL | ACTIVE:
                        raise ValueError("invalid saved task status")
                    if (
                        not isinstance(job.get("events"), list)
                        or len(job["events"]) > 100
                        or any(
                            not isinstance(event, dict) or event.get("seq") != index + 1
                            for index, event in enumerate(job["events"])
                        )
                    ):
                        raise ValueError("invalid task events")
                    self.jobs[job["id"]] = job
                    self.recovered_ids.add(job["id"])
                except (OSError, ValueError, KeyError, TypeError):
                    # Preserve corrupt records and surface a bounded notice in inventory.
                    self.legacy_quarantine.add(path.parent.name)
                    self.jobs[path.parent.name] = {
                        "id": path.parent.name,
                        "project_id": next(iter(self.projects)),
                        "status": "interrupted",
                        "title": "Unreadable task record",
                        "failure": {
                            "category": "record_invalid",
                            "message": "Task metadata is malformed; files were preserved.",
                        },
                        "events": [],
                        "created_at": None,
                    }
            self._reconcile()
            from alphaapollo.task_service.conversations import Conversations

            self.conversations = Conversations(self)
            self.models.start_monitor()
        except Exception:
            if self.models is not None:
                self.models.shutdown()
            self.lock_file.close()
            raise

    def model_inventory(self):
        with self.lock:
            busy = self.closing or self.worker is not None or bool(self.legacy_quarantine)
            lease = execution_lease(self.state)
            busy = busy or lease is None
            if lease is not None:
                lease.close()
            return {
                "models": self.models.inventory(),
                "busy": busy,
                "limits": LIMITS,
                "storage": storage_description(self.state),
            }

    def model_action(self, model_id, action, body):
        with self.lock:
            self._reconcile()
            if self.model_inventory()["busy"]:
                raise RequestError(
                    "model_busy",
                    "Wait for the active task and its cleanup before changing models.",
                    409,
                )
            try:
                result = self.models.action(model_id, action, body)
            except ValueError as exc:
                raise RequestError("model_action", str(exc), 409) from exc
            for profile in self.profiles.values():
                if profile.get("model_id") == model_id:
                    profile["settings"] = settings(profile["recipe"])
            return result

    def directory(self, task_id):
        return self.state / task_id / "run"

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

    def _completed(self, job):
        view = project_run(self.directory(job["id"]))
        return (
            isinstance(job.get("config_digest"), str)
            and bool(job["config_digest"])
            and view["complete"]
            and len(view["outputs"]) == 1
            and view["outputs"][0].get("text")
            and view["outputs"][0]["input_id"] == job["id"]
            and view["identity"].get("config_digest") == job.get("config_digest")
        )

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
                            "alphaapollo.task_service.worker",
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

    def stop(self, task_id):
        with self.lock:
            if task_id not in self.jobs:
                raise RequestError("unknown_task", "Only a current task can be stopped.", 404)
            job = self.jobs[task_id]
            if job["status"] in TERMINAL or job["status"] in {"stop_requested", "stopping"}:
                return self.view(task_id)
            atomic_json(self.state / task_id / "stop.json", {"requested_at": now(), "id": task_id})
            self._transition(job, "stop_requested")
            return self.view(task_id)

    def decide(self, task_id, decision):
        if (
            not isinstance(decision, dict)
            or set(decision) != {"id", "decision"}
            or decision["decision"] not in {"allow", "deny"}
        ):
            raise RequestError(
                "invalid_decision", "Supply only operation id and allow/deny decision."
            )
        if not isinstance(decision["id"], str) or not re.fullmatch("[a-f0-9]{64}", decision["id"]):
            raise RequestError("invalid_decision", "Choose an existing operation identity.")
        with self.lock:
            job = self.jobs.get(task_id)
            if job is None or job["status"] != "running" or task_id in self.recovered_ids:
                raise RequestError(
                    "not_approvable", "Task is not running; approval cannot enable dispatch.", 409
                )
            folder = self.state / task_id / "operations"
            try:
                proposal = read_json(folder, decision["id"] + ".json")
            except FileNotFoundError:
                raise RequestError(
                    "unknown_operation", "No such proposal belongs to this task.", 404
                ) from None
            target = folder / (decision["id"] + ".decision.json")
            if target.exists():
                if read_json(folder, target.name) != decision:
                    raise RequestError(
                        "decision_conflict", "The earlier decision cannot be replaced.", 409
                    )
            elif proposal["state"] != "pending":
                raise RequestError(
                    "stale_decision", "Proposal is no longer awaiting approval.", 409
                )
            else:
                atomic_json(target, decision)
            return self.view(task_id)

    def inventory(self):
        with self.lock:
            self._reconcile()
            return [self.view(key, detail=False) for key in (*self.histories, *reversed(self.jobs))]

    def view(self, task_id, detail=True):
        with self.lock:
            if task_id in self.histories:
                history = self.histories[task_id]
                evidence = project_run(Path(history["directory"]))
                item = {k: history.get(k) for k in ("id", "project_id", "profile_id", "title")}
                item.update(
                    status="completed" if evidence["complete"] else "interrupted",
                    historical=True,
                    events=[],
                    created_at=None,
                )
            elif task_id in self.jobs:
                job = self.jobs[task_id]
                if (
                    job["status"] == "stop_requested"
                    and (self.state / task_id / "stopping.json").exists()
                ):
                    self._transition(job, "stopping")
                item = {
                    key: job.get(key)
                    for key in (
                        "id",
                        "project_id",
                        "profile_id",
                        "title",
                        "prompt",
                        "status",
                        "created_at",
                        "started_at",
                        "ended_at",
                        "failure",
                        "events",
                        "config_digest",
                        "ancestry",
                    )
                }
                evidence = project_run(self.directory(task_id)) if detail else {}
                if item.get("ancestry"):
                    item["ancestry"] = {
                        k: v for k, v in item["ancestry"].items() if k not in {"binding", "context"}
                    }
                if task_id in self.recovered_ids and job["status"] in ACTIVE:
                    item["failure"] = {
                        "category": "worker_surviving",
                        "message": "A prior worker still holds the execution lease. "
                        "Waiting for its exit; "
                        "new dispatch and approvals are blocked. Server-side outcome is unknown.",
                    }
            else:
                raise RequestError("unknown_task", "Task not found in configured projects.", 404)
            if detail:
                item["evidence"] = evidence
                from alphaapollo.task_service.progress import progress_view

                item["progress"] = (
                    progress_view(self.state / task_id) if task_id in self.jobs else None
                )
                item["artifacts"] = ["answer", "trajectory", "configuration", "provenance"]
                if task_id in self.jobs and (self.state / task_id / "context.json").exists():
                    item["artifacts"].append("context")
                item["operations"] = (
                    operation_views(
                        self.state / task_id,
                        item["status"] in TERMINAL or task_id in self.recovered_ids,
                    )
                    if task_id in self.jobs
                    else []
                )
                if item["operations"]:
                    item["artifacts"].append("operations")
                if task_id in self.jobs:
                    item["recovery"] = self.recovery(task_id)
                    if item["recovery"].get("checkpoint_sha256"):
                        item["artifacts"].append("read-boundary")
                item["artifacts"] += list(self.histories.get(task_id, {}).get("artifacts", {}))
            return copy.deepcopy(item)

    def recovery(self, task_id):
        job = self.jobs[task_id]
        folder = self.state / task_id
        result = {
            "available": False,
            "reason": "No supported committed read boundary.",
            "checkpoint_sha256": None,
            "new_attempt": job["status"] in TERMINAL,
        }
        if (job.get("ancestry") or {}).get("kind") == "conversation":
            result.update(
                new_attempt=False,
                reason="Use conversation Follow-up or Branch to preserve committed history.",
            )
            return result
        if any((folder / "operations").glob("*.json")):
            result.update(
                reason="Reconciliation required: scoped operations may have effects. "
                "Their receipts are preserved; this workflow cannot be resumed "
                "or retried automatically.",
                new_attempt=False,
            )
            return result
        if job["status"] not in {"interrupted", "stopped", "failed"}:
            result["reason"] = (
                "Completed continuation: one fresh answer generation, no new tools. "
                "The parent retains its saved read and earlier outcome."
                if job["status"] == "completed"
                and (job.get("ancestry") or {}).get("kind") == "resume"
                else "This task completed; no continuation is needed. A new attempt starts fresh."
                if job["status"] == "completed"
                else "Continuation is offered only after the prior worker settles."
            )
            return result
        try:
            record = read_checkpoint(folder)
            result.update(
                available=True,
                checkpoint_sha256=record["sha256"],
                reason="Resume makes one fresh answer generation from the confirmed first read, "
                "with no new tools. Identities and workspace are revalidated on request. "
                "Parent usage is not charged to this attempt.",
            )
            result["saved_tools"] = tool_projection(
                record["turn"]["generation_response"], record["turn"]["environment_transition"]
            )
        except (OSError, ValueError, KeyError, TypeError):
            pass
        return result

    def continue_task(self, task_id, request, *, resume):
        fields = {"idempotency_key", "checkpoint_sha256"} if resume else {"idempotency_key"}
        if not isinstance(request, dict) or set(request) != fields:
            raise RequestError(
                "invalid_continuation",
                "Supply an attempt idempotency key and, for Resume, "
                "the displayed checkpoint digest.",
            )
        with self.lock:
            self._reconcile()
            job = self.jobs.get(task_id)
            if job is None or job["status"] not in TERMINAL:
                raise RequestError(
                    "not_settled", "Wait for the prior worker to settle before continuing.", 409
                )
            folder = self.state / task_id
            if (job.get("ancestry") or {}).get("kind") == "conversation":
                raise RequestError(
                    "conversation_attempt",
                    "Use conversation Follow-up or Branch to preserve history.",
                    409,
                )
            if any((folder / "operations").glob("*.json")):
                raise RequestError(
                    "reconciliation_required",
                    "Scoped operation evidence requires reconciliation; no replay is supported.",
                    409,
                )
            profile = self.profiles.get((job.get("project_id"), job.get("profile_id")))
            if profile is None:
                raise RequestError(
                    "profile_missing", "The prior profile is no longer registered.", 409
                )
            ancestry = {"parent_id": task_id, "kind": "resume" if resume else "new_attempt"}
            # Stable choice identity survives a lost HTTP acknowledgement.
            if resume:
                try:
                    record = validate_resume(folder, profile["recipe"], job["prompt"])
                    if (
                        job["status"] == "completed"
                        or record["sha256"] != request["checkpoint_sha256"]
                    ):
                        raise ValueError("The selected boundary is no longer eligible.")
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    raise RequestError("unsafe_resume", str(exc), 409) from None
                ancestry["checkpoint_sha256"] = record["sha256"]
                ancestry["policy"] = "one_answer_no_tools"
            return self.submit(
                {
                    "project_id": job["project_id"],
                    "profile_id": job["profile_id"],
                    "prompt": job["prompt"],
                    "idempotency_key": request["idempotency_key"],
                },
                ancestry=ancestry,
            )

    def pause_read(self, task_id):
        with self.lock:
            job = self.jobs.get(task_id)
            if job is None or job["status"] != "running":
                raise RequestError(
                    "not_running", "Only a running read-only task can pause at its first read.", 409
                )
            recipe = self.profiles[(job["project_id"], job["profile_id"])]["recipe"]
            if not supports_boundary(recipe) or job.get("ancestry"):
                raise RequestError(
                    "unsupported_boundary", "This task has no supported first-read pause."
                )
            atomic_json(self.state / task_id / "pause-read.json", {"requested_at": now()})
            if (self.state / task_id / "read-boundary.json").exists():
                return self.stop(task_id)
            return self.view(task_id)

    def shutdown(self):
        try:
            self._shutdown_worker()
        finally:
            try:
                if self.models is not None:
                    self.models.shutdown()
            finally:
                try:
                    if self.monitor is not None:
                        self.monitor.join(timeout=3)
                finally:
                    self.lock_file.close()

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


def elapsed(task):
    start = task.get("started_at")
    if not start:
        return None
    end = (
        datetime.fromisoformat(task["ended_at"]).timestamp()
        if task.get("ended_at")
        else time.time()
    )
    return max(0, end - datetime.fromisoformat(start).timestamp())
