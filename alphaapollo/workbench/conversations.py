"""Conversation indexes over canonical runs; pending input never dispatches on read.

The only supported branch boundary is a completed read-only answer. Branches
share the registered filesystem and revalidate its manifest before every run.
"""

import copy
import json
from types import SimpleNamespace

from alphaapollo.workflows._resources.environment import _generation_response_message
from alphaapollo.workflows.config import config_digest, parse_run_config

from .recovery import binding, digest, supports_boundary
from .service import ACTIVE, ID, RequestError, now
from .storage import atomic_json, read_json, read_records


def completed_history(folder):
    """Read exact model context, never the lossy GUI display projection."""
    try:
        task = read_json(folder, "task.json")
        stored = read_json(folder, "request.json")
        rows = read_records(folder / "run", "trajectories.jsonl")
        if task["status"] != "completed" or len(rows) != 1:
            raise ValueError("Choose a completed answer boundary.")
        result = rows[0]
        turn = result["turns"][-1]
        response = turn["generation_response"]
        request = turn["generation_request"]
        transition = turn["environment_transition"]
        step = stored["recipe"]["workflow"]["steps"][0]["id"]
        expected = f"{folder.name}:branch-0:{step}:iteration-1"
        if (
            result.get("agent_trajectory_schema_version") != 1
            or result["task_id"] != expected
            or result.get("output_truncated") is not False
            or task["config_digest"] != config_digest(parse_run_config(stored["recipe"]))
            or request["request_id"] != f"{expected}:{turn['index']}"
            or response["request_id"] != request["request_id"]
            or response["group_id"] != request["group_id"]
            or response["sample_id"] != request["sample_id"]
            or result["final_text"] != response["content"]
            or response["tool_calls"]
            or response.get("finish_reason") != "stop"
            or not response.get("content")
            or transition["done"] is not True
            or transition["response_format_valid"] is not True
            or transition["env_action_valid"] is not True
            or result["termination_reason"] != "final"
            or any((folder / "operations").glob("*.json"))
        ):
            raise ValueError("Boundary is incomplete or requires operation reconciliation.")
        messages = request["messages"] + [_generation_response_message(SimpleNamespace(**response))]
        if not messages or any(
            not isinstance(m, dict) or m.get("role") not in {"system", "user", "assistant", "tool"}
            for m in messages
        ):
            raise ValueError("Canonical conversation messages are malformed.")
        return {"task_id": folder.name, "sha256": digest(result), "messages": messages}
    except (KeyError, IndexError, TypeError, AttributeError, RecursionError, UnicodeError) as exc:
        raise ValueError(
            "Canonical conversation evidence is malformed; preserved unchanged."
        ) from exc


def validate_history(state, source, recipe):
    record = completed_history(state / source["task_id"])
    old = read_json(state / source["task_id"], "request.json")
    if record["sha256"] != source["sha256"]:
        raise ValueError("Committed history changed; follow-up refused.")
    if old.get("conversation", {}).get("binding") != binding(recipe, ""):
        raise ValueError(
            "Application, profile, model or workspace changed; start a new conversation."
        )
    return record["messages"]


def bound_history(messages, prompt):
    # A storage/input bound, not a tokenizer estimate. Backend context limits
    # still apply. Task 25 owns selection/summarization; never silently trim.
    candidate = [*messages, {"role": "user", "content": prompt}]
    if len(candidate) > 16 or len(json.dumps(candidate, ensure_ascii=False).encode()) > 6000:
        raise ValueError(
            "Conversation exceeds 16 messages or 6,000 UTF-8 bytes; start a new conversation."
        )


class Conversations:
    def __init__(self, service):
        self.service = service
        self.root = service.state / ".conversations"
        self.root.mkdir(mode=0o700, exist_ok=True)

    def read(self, identity):
        if not isinstance(identity, str) or not ID.fullmatch(identity):
            raise RequestError("conversation_identity", "Choose a registered conversation.")
        try:
            record = read_json(self.root, identity + ".json")
            if (
                record["version"] != 1
                or record["id"] != identity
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
        if not profile or not supports_boundary(profile["recipe"]):
            raise RequestError(
                "conversation_profile",
                "Conversations require the registered single-solver read-only profile.",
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
        return value

    def inventory(self):
        values, notices = [], []
        with self.service.lock:
            for path in sorted(self.root.glob("*.json"))[:100]:
                try:
                    record = self.read(path.stem)
                    values.append(
                        {
                            k: record[k]
                            for k in ("id", "title", "project_id", "profile_id", "parent")
                        }
                    )
                except RequestError as exc:
                    notices.append(str(exc))
        return {"conversations": values, "notices": notices}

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

    def mutate(self, identity, action, body):
        with self.service.lock:
            self.service._reconcile()
            record = self.read(identity)
            if not isinstance(body, dict):
                raise RequestError("conversation_request", "Expected a JSON object.")
            if action == "rename" and set(body) == {"title"}:
                self.title(body["title"])
                record["title"] = body["title"]
            elif action == "branch" and set(body) == {"id", "task_id", "title"}:
                return self.branch(record, body)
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
            bound_history(messages, combined)
        except (ValueError, OSError) as exc:
            raise RequestError("input_limit", str(exc), 409) from exc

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
        child.update(
            version=1,
            created_at=now(),
            parent=parent,
            ancestors=ids[: ids.index(body["task_id"]) + 1],
            inputs=[],
        )
        self.save(child)
        return self.view(child)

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
            if any((self.service.state / head / "operations").glob("*.json")):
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
                    validate_history(self.service.state, source, self.profile(record))
                    bound_history(history["messages"], prompt)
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
