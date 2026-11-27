"""One admitted task, canonical Apollo execution, and durable application state."""

from __future__ import annotations

import copy
import fcntl
import json
import threading
from pathlib import Path

from alphaapollo.task_service.display_data import pick, settings
from alphaapollo.task_service.errors import RequestError as RequestError
from alphaapollo.task_service.migrate import MARKER, PENDING, storage_description
from alphaapollo.task_service.model_binding import LIMITS, LocalModels
from alphaapollo.task_service.storage import read_json
from alphaapollo.task_service.tasks.actions import TaskActions
from alphaapollo.task_service.tasks.control import operation_views
from alphaapollo.task_service.tasks.lifecycle import TaskLifecycle
from alphaapollo.task_service.tasks.projections import project_run
from alphaapollo.task_service.tasks.recovery import (
    execution_lease,
)
from alphaapollo.task_service.tasks.state import ACTIVE as ACTIVE
from alphaapollo.task_service.tasks.state import ID as ID
from alphaapollo.task_service.tasks.state import TERMINAL as TERMINAL
from alphaapollo.task_service.tasks.state import elapsed as elapsed
from alphaapollo.task_service.tasks.state import now as now
from alphaapollo.workflows.config import compose_config_mapping, parse_run_config
from alphaapollo.workflows.local import validate_local_workflow
from alphaapollo.workflows.setup.composition import validate_composition_config


class TaskService(TaskLifecycle, TaskActions):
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
                        from alphaapollo.task_service.tasks.capabilities import python_recipe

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
                from alphaapollo.task_service.tasks.progress import progress_view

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
