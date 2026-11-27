"""Explicit stop, approvals and safe continuation actions."""

from __future__ import annotations

import re

from alphaapollo.task_service.errors import RequestError as RequestError
from alphaapollo.task_service.storage import atomic_json, read_json
from alphaapollo.task_service.tasks.projections import tool_projection
from alphaapollo.task_service.tasks.recovery import (
    read_checkpoint,
    supports_boundary,
    validate_resume,
)
from alphaapollo.task_service.tasks.state import ACTIVE as ACTIVE
from alphaapollo.task_service.tasks.state import ID as ID
from alphaapollo.task_service.tasks.state import TERMINAL as TERMINAL
from alphaapollo.task_service.tasks.state import elapsed as elapsed
from alphaapollo.task_service.tasks.state import now as now


class TaskActions:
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
