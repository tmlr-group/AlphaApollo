"""One admitted task, canonical Apollo execution, and durable application state."""

from __future__ import annotations

import copy
import fcntl
import hashlib
import json
import os
import re
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from alphaapollo.workflows.config import compose_config_mapping, config_digest, parse_run_config
from alphaapollo.workflows.local import validate_local_workflow
from alphaapollo.workflows.resources import validate_composition_config

from .projection import pick, project_run, settings
from .storage import atomic_json, read_json

ID = re.compile(r"[a-zA-Z0-9_-]{1,80}\Z")
TERMINAL = {"completed", "failed", "interrupted"}


class RequestError(Exception):
    def __init__(self, code, message, status=400):
        super().__init__(message)
        self.code, self.status = code, status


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
        try:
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
                    if recipe.get("environment", {}).get("type") == "local_readonly":
                        manifest_path = Path(profile["workspace_manifest"])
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
                    for field in ("artifact_path", "server_manifest"):
                        value = profile.get(field, local.get(field))
                        if not value or not Path(value).is_file():
                            raise ValueError(f"profile requires a verified {field} file")
                        local[field] = str(Path(value).resolve())
                    config = parse_run_config(recipe)
                    validate_composition_config(config)
                    validate_local_workflow(config, 1)
                    self.profiles[key] = {
                        "id": key[1],
                        "project_id": pid,
                        "name": profile["name"][:120],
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
                    if job["project_id"] not in self.projects:
                        continue
                    if job["status"] not in TERMINAL | {"accepted", "running"}:
                        raise ValueError("invalid saved task status")
                    self.jobs[job["id"]] = job
                    if job["status"] not in TERMINAL:
                        self._transition(
                            job,
                            "interrupted",
                            {
                                "category": "outcome_unknown",
                                "message": "Service stopped before a settled outcome. "
                                "Not replayed; model-side completion is unknown.",
                            },
                        )
                except (OSError, ValueError, KeyError, TypeError):
                    # Preserve corrupt records and surface a bounded notice in inventory.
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
        except Exception:
            self.lock_file.close()
            raise

    def directory(self, task_id):
        return self.state / task_id / "run"

    def _transition(self, job, status, failure=None):
        allowed = {"accepted": {"running", "failed", "interrupted"}, "running": TERMINAL}
        if status not in allowed.get(job["status"], set()):
            raise RuntimeError("invalid task transition")
        stamp = now()
        candidate = copy.deepcopy(job)
        candidate.update(status=status, failure=failure)
        candidate["started_at" if status == "running" else "ended_at"] = stamp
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
        process.terminate()
        try:
            process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=3)

    def submit(self, request):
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
            for job in self.jobs.values():
                if job.get("idempotency_key") == request["idempotency_key"]:
                    if job["content_sha256"] != digest:
                        raise RequestError(
                            "identity_conflict",
                            "Submission identity was already used with different content.",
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
            task_id = uuid.uuid4().hex
            folder = self.state / task_id
            recipe = copy.deepcopy(self.profiles[key]["recipe"])
            recipe["output"]["directory"] = str(folder / "run")
            config = parse_run_config(recipe)
            validate_composition_config(config)
            validate_local_workflow(config, 1)
            folder.mkdir(mode=0o700)
            atomic_json(
                folder / "request.json",
                {"recipe": recipe, "prompt": request["prompt"], "id": task_id},
            )
            job = {
                "version": 1,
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
            try:
                with (folder / "worker.log").open("wb") as log:
                    self.worker = subprocess.Popen(
                        [
                            sys.executable,
                            "-I",
                            "-m",
                            "alphaapollo.workbench.worker",
                            str(folder),
                            str(os.getpid()),
                        ],
                        cwd=self.state,
                        env=env,
                        stdin=subprocess.DEVNULL,
                        stdout=log,
                        stderr=log,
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
            view = project_run(self.directory(job["id"]))
            if (
                code == 0
                and view["complete"]
                and len(view["outputs"]) == 1
                and view["outputs"][0].get("text")
                and view["outputs"][0]["input_id"] == job["id"]
                and view["identity"].get("config_digest") == job["config_digest"]
            ):
                self._transition(job, "completed")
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

    def inventory(self):
        with self.lock:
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
                    )
                }
                evidence = project_run(self.directory(task_id)) if detail else {}
            else:
                raise RequestError("unknown_task", "Task not found in configured projects.", 404)
            if detail:
                item["evidence"] = evidence
                from .progress import progress_view

                item["progress"] = (
                    progress_view(self.state / task_id) if task_id in self.jobs else None
                )
                item["artifacts"] = ["answer", "trajectory", "configuration", "provenance"]
                item["artifacts"] += list(self.histories.get(task_id, {}).get("artifacts", {}))
            return copy.deepcopy(item)

    def shutdown(self):
        with self.lock:
            self.closing = True
            process = self.worker
        if process is not None:
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                with self.lock:
                    for job in self.jobs.values():
                        if job["status"] == "running":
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
        if self.monitor is not None:
            self.monitor.join(timeout=3)
        self.lock_file.close()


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
