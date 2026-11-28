"""Registered task profiles and saved task admission state."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from alphaapollo.task_service.display_data import pick
from alphaapollo.task_service.models.views import settings
from alphaapollo.task_service.storage import read_json
from alphaapollo.task_service.tasks.state import ACTIVE, ID, TERMINAL
from alphaapollo.workflows.config import compose_config_mapping, parse_run_config
from alphaapollo.workflows.local import validate_local_workflow
from alphaapollo.workflows.setup.composition import validate_composition_config


def register_profiles(self, raw):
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
                raise ValueError("workbench profiles must use the validated local inference path")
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
                    raise ValueError("python capability requires profile_id and immutable image")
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


def restore_tasks(self):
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
            if job.get("ancestry") is not None and not isinstance(job["ancestry"], dict):
                raise ValueError("invalid saved task ancestry")
            for field in ("created_at", "started_at", "ended_at"):
                if job.get(field) is not None:
                    datetime.fromisoformat(job[field]).timestamp()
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
