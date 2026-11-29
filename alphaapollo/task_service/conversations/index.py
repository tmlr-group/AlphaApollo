"""Conversation identities, state, references and authorized inventory."""

import copy

from alphaapollo.task_service.conversations.context import DEFAULTS, settings
from alphaapollo.task_service.conversations.views import context_projection
from alphaapollo.task_service.errors import RequestError
from alphaapollo.task_service.storage import atomic_json, read_json
from alphaapollo.task_service.tasks.recovery import supports_conversation
from alphaapollo.task_service.tasks.state import ID, now


class ConversationIndex:
    def context_settings(self, record):
        recipe = self.profile(record)
        maximum = recipe["runtimes"]["solver"]["options"]["backend"]["options"]["local_profile"][
            "context_tokens"
        ]
        return settings(record.get("context", {**DEFAULTS, "budget_tokens": maximum}), maximum)

    def read(self, identity):
        if not isinstance(identity, str) or not ID.fullmatch(identity):
            raise RequestError("conversation_identity", "Choose a registered conversation.")
        try:
            record = read_json(self.root, identity + ".json")
            if (
                record["version"] != 1
                or record["id"] != identity
                or not isinstance(record["title"], str)
                or (record["parent"] is not None and not isinstance(record["parent"], dict))
                or not isinstance(record["inputs"], list)
                or len(record["inputs"]) > 32
                or not isinstance(record["ancestors"], list)
                or any(not ID.fullmatch(t) for t in record["ancestors"])
                or any(t not in self.service.jobs for t in record["ancestors"])
                or any(
                    not isinstance(i, dict)
                    or not isinstance(i.get("id"), str)
                    or not ID.fullmatch(i["id"])
                    or i.get("state") not in {"queued", "removed"}
                    or i.get("mode") not in {"followup", "answer", "steer"}
                    or not isinstance(i.get("prompt"), str)
                    for i in record["inputs"]
                )
            ):
                raise ValueError("Invalid conversation record")
            self.profile(record)
            return record
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise RequestError(
                "conversation_invalid",
                "Conversation unavailable or malformed; evidence preserved.",
                409,
            ) from exc

    def save(self, record):
        atomic_json(self.root / (record["id"] + ".json"), record)

    def profile(self, record):
        profile = self.service.profiles.get((record["project_id"], record["profile_id"]))
        if not profile or not supports_conversation(profile["recipe"]):
            raise RequestError(
                "conversation_profile",
                "Conversations require a registered single-solver read or approved Python profile.",
            )
        return profile["recipe"]

    def tasks(self, record):
        # Recover a lost apply acknowledgement from the task's durable ancestry.
        linked = {
            j.get("ancestry", {}).get("message_id"): j["id"]
            for j in self.service.jobs.values()
            if j.get("ancestry") and j["ancestry"].get("conversation_id") == record["id"]
        }
        return [
            *record["ancestors"],
            *[linked[i["id"]] for i in record["inputs"] if i["id"] in linked],
        ]

    def view(self, record):
        value = copy.deepcopy(record)
        ids = self.tasks(record)
        value["tasks"] = [self.service.view(t) for t in ids]
        for item in value["inputs"]:
            matching = next(
                (
                    t
                    for t in value["tasks"]
                    if (t.get("ancestry") or {}).get("message_id") == item["id"]
                    and (t.get("ancestry") or {}).get("conversation_id") == record["id"]
                ),
                None,
            )
            if matching:
                item.update(state="applied", task_id=matching["id"])
        value["workspace_notice"] = (
            "Shared registered workspace; no filesystem snapshot. "
            "Files and permissions revalidated on Apply."
        )
        value["context"] = self.context_settings(record)
        try:
            value["project_notes"] = self.notes.selected(
                record["project_id"], list(self.notes.read(record["project_id"]))
            )
            value["memory_error"] = None
        except (ValueError, OSError) as exc:
            value["project_notes"] = []
            value["memory_error"] = str(exc)
        value["context_report"] = None
        if ids and (self.service.state / ids[-1] / "context.json").exists():
            try:
                value["context_report"] = context_projection(
                    read_json(self.service.state / ids[-1], "context.json")
                )
            except (OSError, ValueError):
                value["memory_error"] = (
                    "Context report unavailable; inspect the preserved task evidence."
                )
        return value

    def inventory(self):
        values, notices = [], []
        with self.service.lock:
            paths = sorted(self.root.glob("*.json"))
            if len(paths) > 100:
                notices.append(
                    "Conversation inventory exceeds 100 records; only the first 100 are listed. "
                    "Additional records remain preserved and readable by their existing IDs."
                )
            for path in paths[:100]:
                try:
                    record = self.read(path.stem)
                    values.append(
                        {
                            **{
                                k: record[k]
                                for k in ("id", "title", "project_id", "profile_id", "parent")
                            },
                            "created_at": record.get("created_at"),
                        }
                    )
                except RequestError as exc:
                    notices.append(str(exc))
        return {"conversations": values, "notices": notices}

    def admit_creation(self):
        if sum(1 for _ in self.root.glob("*.json")) >= 100:
            raise RequestError(
                "conversation_capacity",
                "This service state contains 100 conversations. Reuse an existing conversation "
                "or start a separate state directory; existing records are preserved.",
                409,
            )

    def create(self, body):
        if not isinstance(body, dict) or set(body) != {"id", "title", "project_id", "profile_id"}:
            raise RequestError(
                "conversation_request", "Supply id, title, project_id and profile_id."
            )
        if any(not isinstance(v, str) for v in body.values()) or not ID.fullmatch(body["id"]):
            raise RequestError(
                "conversation_request", "Conversation fields must be strings with a safe identity."
            )
        self.title(body["title"])
        self.profile(body)
        with self.service.lock:
            target = self.root / (body["id"] + ".json")
            if target.exists():
                record = self.read(body["id"])
                if any(record[k] != v for k, v in body.items()):
                    raise RequestError(
                        "identity_conflict", "Conversation identity already used.", 409
                    )
            else:
                self.admit_creation()
                record = {
                    "version": 1,
                    **body,
                    "created_at": now(),
                    "parent": None,
                    "ancestors": [],
                    "inputs": [],
                }
                self.save(record)
            return self.view(record)

    @staticmethod
    def title(value):
        if not isinstance(value, str) or not value.strip() or len(value) > 120:
            raise RequestError(
                "conversation_title", "Enter a conversation name of 1–120 characters."
            )
