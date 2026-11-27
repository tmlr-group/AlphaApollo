"""Conversation indexes over canonical runs; pending input never dispatches on read.

Branches reuse completed answers with settled read-only or approved Python
evidence. They share the registered filesystem and revalidate its manifest.
"""

import copy

from alphaapollo.task_service.conversations.history import (
    completed_history,
)
from alphaapollo.task_service.conversations.index import ConversationIndex
from alphaapollo.task_service.conversations.inputs import ConversationInputs
from alphaapollo.task_service.conversations.notes import ProjectNotes
from alphaapollo.task_service.errors import RequestError
from alphaapollo.task_service.storage import read_json
from alphaapollo.task_service.tasks.recovery import binding
from alphaapollo.task_service.tasks.state import ACTIVE, ID, now


class Conversations(ConversationIndex, ConversationInputs):
    def __init__(self, service):
        self.service = service
        self.root = service.state / ".conversations"
        self.root.mkdir(mode=0o700, exist_ok=True)
        self.notes = ProjectNotes(service.state)

    def mutate(self, identity, action, body):
        with self.service.lock:
            self.service._reconcile()
            record = self.read(identity)
            if not isinstance(body, dict):
                raise RequestError("conversation_request", "Expected a JSON object.")
            if action == "rename" and set(body) == {"title"}:
                self.title(body["title"])
                record["title"] = body["title"]
            elif action in {"context", "save-memory", "remove-memory"}:
                try:
                    if action == "context":
                        candidate = {**record, "context": body}
                        configured = self.context_settings(candidate)
                        if not configured["enabled"] and any(
                            self.service.jobs[t].get("ancestry", {}).get("context")
                            for t in self.tasks(record)
                        ):
                            raise ValueError(
                                "This history contains bounded context. Start a new conversation "
                                "to turn it off without reusing injected notes."
                            )
                        self.notes.selected(record["project_id"], configured["memory_ids"])
                        record["context"] = configured
                    elif action == "save-memory" and set(body) == {"content"}:
                        self.notes.save(record["project_id"], record["id"], body["content"])
                    elif action == "remove-memory" and set(body) == {"id"}:
                        self.notes.remove(record["project_id"], body["id"])
                        configured = self.context_settings(record)
                        configured["memory_ids"] = [
                            k for k in configured["memory_ids"] if k != body["id"]
                        ]
                        record["context"] = configured
                    else:
                        raise ValueError("Unsupported memory fields")
                except (ValueError, OSError) as exc:
                    raise RequestError("context_invalid", str(exc), 409) from exc
            elif action == "branch" and set(body) == {"id", "task_id", "title"}:
                return self.branch(record, body)
            elif action == "enable-python" and set(body) == {"profile_id", "head"}:
                return self.enable_python(record, body)
            elif action == "use-current-setup" and set(body) == {"head"}:
                return self.use_current_setup(record, body)
            elif action == "input" and set(body) == {"id", "prompt", "mode", "head"}:
                self.queue(record, body)
            elif action in {"remove", "apply"} and set(body) == {"id"}:
                item = next((i for i in record["inputs"] if i["id"] == body["id"]), None)
                if item is None:
                    raise RequestError("unknown_input", "Pending input not found.", 404)
                projected = next(i for i in self.view(record)["inputs"] if i["id"] == item["id"])
                if projected["state"] == "applied":
                    if action == "remove":
                        raise RequestError(
                            "already_applied",
                            "Input has already started; use Stop on its task.",
                            409,
                        )
                    return self.view(record)
                if item["state"] == "removed":
                    raise RequestError("input_removed", "Removed input cannot be applied.", 409)
                if action == "remove":
                    item["state"] = "removed"
                else:
                    return self.apply(record, item)
            else:
                raise RequestError("conversation_request", "Unsupported action or fields.")
            self.save(record)
            return self.view(record)

    def branch(self, record, body):
        ids = self.tasks(record)
        if body["task_id"] not in ids:
            raise RequestError("branch_boundary", "Select a completed answer in this conversation.")
        if any(self.service.jobs[t]["status"] in ACTIVE for t in ids):
            raise RequestError(
                "branch_active",
                "Wait for this conversation's active task to settle before branching.",
                409,
            )
        try:
            boundary = completed_history(self.service.state / body["task_id"])
        except (ValueError, OSError) as exc:
            raise RequestError("branch_boundary", str(exc), 409) from exc
        child = {
            "id": body["id"],
            "title": body["title"],
            "project_id": record["project_id"],
            "profile_id": record["profile_id"],
        }
        self.title(child["title"])
        if not isinstance(child["id"], str) or not ID.fullmatch(child["id"]):
            raise RequestError("conversation_identity", "Use a safe branch identity.")
        parent = {
            "conversation_id": record["id"],
            "task_id": body["task_id"],
            "sha256": boundary["sha256"],
        }
        path = self.root / (child["id"] + ".json")
        if path.exists():
            existing = self.read(child["id"])
            if existing["parent"] != parent:
                raise RequestError("identity_conflict", "Branch identity already used.", 409)
            return self.view(existing)
        self.admit_creation()
        child.update(
            version=1,
            created_at=now(),
            parent=parent,
            ancestors=ids[: ids.index(body["task_id"]) + 1],
            inputs=[],
            context=copy.deepcopy(self.context_settings(record)),
        )
        if self.profile(record)["environment"]["type"] == "local_python":
            source = {k: boundary[k] for k in ("task_id", "sha256")}
            stored = read_json(self.service.state / source["task_id"], "request.json")
            if stored["recipe"]["environment"]["type"] == "local_readonly":
                from alphaapollo.task_service.tasks.capabilities import make_transition

                try:
                    if record.get("python_transition", {}).get("to_binding") != binding(
                        self.profile(record), ""
                    ):
                        raise ValueError(
                            "Python capability identity changed; "
                            "branching cannot authorize migration."
                        )
                    child["python_transition"] = make_transition(
                        self.service.state, source, self.profile(record)
                    )
                except (ValueError, OSError) as exc:
                    raise RequestError("branch_boundary", str(exc), 409) from exc
        self.save(child)
        return self.view(child)

    def use_current_setup(self, record, body):
        from alphaapollo.task_service.conversations.transitions import make_setup

        ids = self.tasks(record)
        head = ids[-1] if ids else None
        if (
            not head
            or body["head"] != head
            or any(self.service.jobs[t]["status"] in ACTIVE for t in ids)
        ):
            raise RequestError(
                "setup_boundary", "Choose the latest completed answer after the chat settles.", 409
            )
        if any(item["state"] == "queued" for item in self.view(record)["inputs"]):
            raise RequestError(
                "setup_pending",
                "Remove the held input before accepting the current setup; "
                "your draft is preserved in the composer.",
                409,
            )
        try:
            history = completed_history(self.service.state / head)
            source = {key: history[key] for key in ("task_id", "sha256")}
            if record.get("python_transition", {}).get("source") == source:
                raise ValueError(
                    "A pending Python permission transition requires its original setup; "
                    "start a new Python chat after an upgrade."
                )
            record["setup_transition"] = make_setup(
                self.service.state, source, self.profile(record)
            )
        except (ValueError, OSError) as exc:
            raise RequestError("setup_refused", str(exc), 409) from exc
        self.save(record)
        return self.view(record)

    def enable_python(self, record, body):
        """Enabling exposes a tool; it never authorizes or dispatches a program."""
        from alphaapollo.task_service.tasks.capabilities import (
            make_transition,
            normalized,
            python_recipe,
        )

        ids = self.tasks(record)
        head = ids[-1] if ids else None
        if body["head"] != head or any(self.service.jobs[t]["status"] in ACTIVE for t in ids):
            raise RequestError(
                "capability_boundary",
                "Wait for completion and review the latest chat before enabling Python.",
                409,
            )
        if any(i["state"] == "queued" for i in self.view(record)["inputs"]):
            raise RequestError(
                "capability_pending",
                "Remove or send the pending message before changing capabilities.",
                409,
            )
        if record["profile_id"] == body["profile_id"] and record.get("python_enabled_at"):
            return self.view(record)
        original = self.service.profiles[(record["project_id"], record["profile_id"])]
        if original.get("python_profile_id") != body["profile_id"]:
            raise RequestError(
                "capability_profile", "Choose this chat's registered Python capability."
            )
        target = self.service.profiles[(record["project_id"], body["profile_id"])]["recipe"]
        try:
            if normalized(
                python_recipe(original["recipe"], target["environment"]["options"]["python_image"])
            ) != normalized(target):
                raise ValueError(
                    "Registered Python capability differs from this chat configuration."
                )
            if head:
                boundary = completed_history(self.service.state / head)
                source = {k: boundary[k] for k in ("task_id", "sha256")}
                record["python_transition"] = make_transition(self.service.state, source, target)
            record["profile_id"] = body["profile_id"]
            record["python_enabled_at"] = now()
        except (ValueError, OSError, KeyError) as exc:
            raise RequestError("capability_refused", str(exc), 409) from exc
        self.save(record)
        return self.view(record)
