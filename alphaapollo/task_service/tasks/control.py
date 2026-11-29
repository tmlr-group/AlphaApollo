"""Task-bound stop and action decisions; model/HTTP inputs cannot create grants.

Receipts complement canonical tool transitions. A started action without a settled
receipt is uncertain and must never be replayed automatically.
"""

import hashlib
import json
import time

from alphaapollo.task_service.storage import atomic_json, read_json
from alphaapollo.tool_execution.control import RunControl


def action_digest(proposal):
    return hashlib.sha256(
        json.dumps(proposal, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


class TaskControl(RunControl):
    def __init__(self, folder, deadline):
        super().__init__()
        self.folder, self.deadline = folder, deadline
        self.operations = folder / "operations"
        self.operations.mkdir(mode=0o700, exist_ok=True)
        self.boundary_binding = None
        self.resume = None
        self.history = None
        self.answer_from_history = False
        self.context = None

    def prepare_messages(self, messages, tools, sampling, **options):
        self.check()
        return (
            self.context.prepare(messages, tools, sampling, **options) if self.context else messages
        )

    def history_messages(self):
        return self.history

    def history_answer_only(self):
        return self.answer_from_history

    def continuation_messages(self):
        return self.resume["messages"] if self.resume else None

    def validate_action(self, action):
        super().validate_action(action)
        if self.resume or self.answer_from_history:
            from alphaapollo.tool_execution.environments.default.projection import normalize

            if normalize(action) is not None:
                raise ValueError("Answer continuation permits no new tool action; nothing executed")

    def commit_turn(self, turn, messages):
        if (
            self.boundary_binding is None
            or turn.index != 0
            or self.resume
            or not (self.folder / "pause-read.json").exists()
        ):
            return
        from alphaapollo.reasoning.agents.evidence import _agent_turn_record, json_value
        from alphaapollo.task_service.tasks.recovery import digest

        canonical = _agent_turn_record(turn)
        calls = canonical["generation_response"]["tool_calls"]
        result = canonical["environment_transition"]["metadata"].get("tool_response", {})
        if (
            len(calls) != 1
            or calls[0]["function"]["name"] != "read"
            or result.get("tool_id") != "read"
            or result.get("call_id") != calls[0]["id"]
            or result.get("exit_code") != 0
        ):
            return
        record = {
            "version": 1,
            "task_id": self.folder.name,
            "policy": "one_answer_no_tools",
            "binding": self.boundary_binding,
            "turn": canonical,
            "messages": json_value(messages),
            "consumed_turns": 1,
            "remaining_generation_limit": 1,
            "additional_tool_limit": 0,
            "dispatch_stopped_at_boundary": True,
        }
        if (self.folder / "read-boundary.json").exists():
            raise ValueError("Committed read boundary already exists; refusing replacement")
        atomic_json(self.folder / "read-boundary.json", {**record, "sha256": digest(record)})
        self.cancel()
        self.check()

    @property
    def cancelled(self):
        if (self.folder / "stop.json").exists():
            if not super().cancelled:
                self.cancel()
                atomic_json(self.folder / "stopping.json", {"dispatch_disabled": True})
        return super().cancelled

    def propose(self, proposal):
        self.check()
        digest = action_digest(proposal)
        record = {"version": 1, "id": digest, "proposal": proposal, "state": "pending"}
        target = self.operations / (digest + ".json")
        if target.exists():
            raise ValueError("operation identity already exists; automatic replay is forbidden")
        atomic_json(target, record)
        while time.monotonic() < self.deadline:
            if self.cancelled:
                self.receipt(digest, "denied", reason="Stopped before approval.")
                self.check()
            try:
                decision = read_json(self.operations, digest + ".decision.json")
            except FileNotFoundError:
                self.wait(0.05)
                continue
            if decision != {"id": digest, "decision": "allow"}:
                self.receipt(digest, "denied", reason="Action denied; nothing executed.")
                return None
            self.receipt(digest, "approved")
            return digest
        self.receipt(digest, "denied", reason="Approval deadline expired; nothing executed.")
        return None

    def receipt(self, identity, state, **result):
        record = read_json(self.operations, identity + ".json")
        record.update(state=state, result=result)
        atomic_json(self.operations / (identity + ".json"), record)


def operation_views(folder, terminal=False):
    records = []
    for path in sorted((folder / "operations").glob("*.json")):
        if path.name.endswith(".decision.json"):
            continue
        if len(records) >= 3:
            break
        try:
            record = read_json(path.parent, path.name)
            if (
                not isinstance(record, dict)
                or not isinstance(record.get("proposal"), dict)
                or not isinstance(record.get("state"), str)
            ):
                raise ValueError("invalid operation receipt")
        except (OSError, ValueError):
            records.append(
                {
                    "id": path.stem,
                    "state": "uncertain",
                    "proposal": {"tool": "Unavailable"},
                    "notice": "Operation receipt is unreadable; reconciliation required. "
                    "Original file preserved.",
                }
            )
            continue
        if terminal and record["state"] in {"started", "approved", "pending"}:
            record.update(
                state="uncertain", notice="No settled receipt; do not replay this action."
            )
        records.append(record)
    return records
