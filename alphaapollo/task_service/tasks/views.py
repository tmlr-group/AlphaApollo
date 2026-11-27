"""Task inventory, evidence projection and completion read-back."""

from __future__ import annotations

import copy
from pathlib import Path

from alphaapollo.task_service.errors import RequestError as RequestError
from alphaapollo.task_service.tasks.control import operation_views
from alphaapollo.task_service.tasks.projections import project_run
from alphaapollo.task_service.tasks.state import ACTIVE as ACTIVE
from alphaapollo.task_service.tasks.state import ID as ID
from alphaapollo.task_service.tasks.state import TERMINAL as TERMINAL
from alphaapollo.task_service.tasks.state import elapsed as elapsed
from alphaapollo.task_service.tasks.state import now as now


class TaskViews:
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
