"""Explicit pending input admission, steering and execution."""

from alphaapollo.task_service.conversations.context import snapshot
from alphaapollo.task_service.conversations.history import (
    bound_history,
    completed_history,
    validate_history,
)
from alphaapollo.task_service.errors import RequestError
from alphaapollo.task_service.tasks.recovery import binding, digest
from alphaapollo.task_service.tasks.state import ACTIVE, ID, now


class ConversationInputs:
    def queue(self, record, body):
        if (
            not isinstance(body["id"], str)
            or not ID.fullmatch(body["id"])
            or not isinstance(body["prompt"], str)
            or not body["prompt"].strip()
            or len(body["prompt"]) > 4000
            or not isinstance(body["mode"], str)
            or body["mode"] not in {"followup", "answer", "steer"}
        ):
            raise RequestError(
                "input_invalid",
                "Use a short input, safe identity and followup, answer or steer mode.",
            )
        prior = next((i for i in record["inputs"] if i["id"] == body["id"]), None)
        if prior:
            if any(prior[k] != body[k] for k in body):
                raise RequestError(
                    "identity_conflict", "Input identity already used with different content.", 409
                )
            if (
                body["mode"] == "steer"
                and body["head"]
                and self.service.jobs[body["head"]]["status"] in ACTIVE
                and prior["state"] != "removed"
            ):
                self.validate_steering(record, body)
                self.service.stop(body["head"])
            return
        ids = self.tasks(record)
        head = ids[-1] if ids else None
        if body["mode"] == "answer" and not head:
            raise RequestError(
                "history_required", "Complete an answer before answering from its history."
            )
        if body["head"] != head:
            raise RequestError(
                "stale_conversation",
                "Conversation advanced; review its latest task before submitting.",
                409,
            )
        if len(record["inputs"]) >= 32 or any(
            i["state"] == "queued" for i in self.view(record)["inputs"]
        ):
            raise RequestError(
                "pending_limit",
                "Remove or apply the existing pending input; maximum 32 inputs per conversation.",
                409,
            )
        if body["mode"] == "steer" and (
            not head or self.service.jobs[head]["status"] not in ACTIVE
        ):
            raise RequestError(
                "steering_boundary",
                "Steering requires this conversation's active task; otherwise use Follow-up.",
                409,
            )
        if body["mode"] == "steer":
            self.validate_steering(record, body)
        source_sha = None
        if head and self.service.jobs[head]["status"] == "completed":
            try:
                source_sha = completed_history(self.service.state / head)["sha256"]
            except (ValueError, OSError) as exc:
                raise RequestError("history_refused", str(exc), 409) from exc
        if record["parent"] and head == record["parent"]["task_id"]:
            if source_sha != record["parent"]["sha256"]:
                raise RequestError(
                    "history_refused", "Branch boundary changed; reuse refused.", 409
                )
        record["inputs"].append(
            {**body, "state": "queued", "created_at": now(), "source_sha256": source_sha}
        )
        self.save(record)  # Durable user intent before Stop; a crash never launches it.
        if body["mode"] == "steer":
            self.service.stop(head)

    def validate_steering(self, record, body):
        """Refuse a known oversized continuation before interrupting work."""
        combined = (
            self.service.jobs[body["head"]]["prompt"]
            + "\n\nAdditional user instruction for this new attempt: "
            + body["prompt"]
        )
        if len(combined) > 4000:
            raise RequestError(
                "input_limit",
                "Goal plus steering exceeds 4,000 characters; shorten the instruction before Stop.",
            )
        source = next(
            (
                t
                for t in reversed(self.tasks(record))
                if self.service.jobs[t]["status"] == "completed"
            ),
            None,
        )
        try:
            messages = completed_history(self.service.state / source)["messages"] if source else []
            if self.context_settings(record)["enabled"]:
                raise ValueError(
                    "For bounded context, Stop explicitly, then branch from the last "
                    "completed answer or start a new conversation."
                )
            bound_history(messages, combined)
        except (ValueError, OSError) as exc:
            raise RequestError("input_limit", str(exc), 409) from exc

    def apply(self, record, item):
        ids = self.tasks(record)
        head = ids[-1] if ids else None
        if head != item["head"]:
            raise RequestError(
                "stale_conversation",
                "Pending input's boundary changed; remove it and submit again.",
                409,
            )
        if head and self.service.jobs[head]["status"] in ACTIVE:
            raise RequestError(
                "wait_for_boundary",
                "Wait for the active task to settle, then explicitly Apply.",
                409,
            )
        source = None
        prompt = item["prompt"]
        if head and item["mode"] == "steer" and self.service.jobs[head]["status"] == "stopped":
            prompt = (
                self.service.jobs[head]["prompt"]
                + "\n\nAdditional user instruction for this new attempt: "
                + prompt
            )
        if head:
            if self.service.jobs[head]["status"] != "completed" and any(
                (self.service.state / head / "operations").glob("*.json")
            ):
                raise RequestError(
                    "reconciliation_required",
                    "Operation receipts forbid reusing this attempt.",
                    409,
                )
            candidate = head
            if item["mode"] == "steer":
                if self.service.jobs[head]["status"] not in {"completed", "stopped"}:
                    raise RequestError(
                        "reconciliation_required",
                        "Stop outcome is unresolved; input remains held.",
                        409,
                    )
                candidate = next(
                    (t for t in reversed(ids) if self.service.jobs[t]["status"] == "completed"),
                    None,
                )
            if candidate:
                try:
                    history = completed_history(self.service.state / candidate)
                    if candidate == head and item.get("source_sha256") not in {
                        None,
                        history["sha256"],
                    }:
                        raise ValueError("Selected committed history changed; reuse refused.")
                    source = {k: history[k] for k in ("task_id", "sha256")}
                    if item.get("source") is not None and item["source"] != source:
                        raise ValueError("Applied history boundary changed; reuse refused.")
                    transition = record.get("python_transition")
                    if transition and transition["source"] != source:
                        transition = None
                    setup = record.get("setup_transition")
                    if setup and setup["source"] != source:
                        setup = None
                    validated = validate_history(
                        self.service.state,
                        source,
                        self.profile(record),
                        transition,
                        setup_transition=setup,
                    )
                    if not self.context_settings(record)["enabled"]:
                        bound_history(validated, prompt)
                except (ValueError, OSError) as exc:
                    raise RequestError("history_refused", str(exc), 409) from exc
        try:
            identity = binding(self.profile(record), "")
            bound_history([], prompt)
        except (ValueError, OSError) as exc:
            raise RequestError("identity_refused", str(exc), 409) from exc
        ancestry = {
            "kind": "conversation",
            "conversation_id": record["id"],
            "message_id": item["id"],
            "parent_id": head,
            "mode": item["mode"],
            "source": source,
            "binding": identity,
            "limits": {"fresh_turns": 1, "additional_tools": 0}
            if item["mode"] == "answer"
            else None,
        }
        if source and record.get("python_transition", {}).get("source") == source:
            ancestry["python_transition"] = record["python_transition"]
        if source and record.get("setup_transition", {}).get("source") == source:
            ancestry["setup_transition"] = record["setup_transition"]
        configured = self.context_settings(record)
        if configured["enabled"]:
            try:
                notes = self.notes.selected(record["project_id"], configured["memory_ids"])
                ancestry["context"] = snapshot(
                    self.service.state,
                    ids,
                    configured,
                    notes,
                    pins=([record["parent"]] if record.get("parent") else [])
                    + (
                        [
                            {
                                **ancestry["setup_transition"]["source"],
                                "request_sha256": ancestry["setup_transition"][
                                    "source_request_sha256"
                                ],
                            }
                        ]
                        if ancestry.get("setup_transition")
                        else []
                    ),
                )
            except (ValueError, OSError) as exc:
                raise RequestError("context_invalid", str(exc), 409) from exc
        item["source"] = source
        self.save(record)
        # submit persists this ancestry before spawn. A lost acknowledgement is
        # resolved from the task, never by launching a second attempt.
        self.service.submit(
            {
                "project_id": record["project_id"],
                "profile_id": record["profile_id"],
                "prompt": prompt,
                "idempotency_key": "message-" + digest([record["id"], item["id"]]),
            },
            ancestry=ancestry,
        )
        return self.view(record)
