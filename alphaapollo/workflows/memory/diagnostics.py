"""Read the existing memory journal without settling or recovering any writes."""

from __future__ import annotations

import json
from pathlib import Path

_STATUSES = {
    "recall": {"context_returned", "empty_context", "failed"},
    "stage": {"staged"},
    "settle": {
        "not_staged",
        "rejected",
        "projection_skipped",
        "write_completed",
        "write_unconfirmed",
    },
}


def read_robotics_memory_diagnostics(path: Path, *, run_id: str, episode_ids: list[str]) -> dict:
    episodes = {identity: {"status": "unavailable", "events": []} for identity in episode_ids}
    result = {
        "scope": "logical_episode",
        "status": "unavailable",
        "episodes": episodes,
        "rejections": [],
        "retrieval_hits": None,
    }
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError):
        return result
    intents, committed, sequences = set(), set(), set()
    last_sequence = 0
    for index, line in enumerate(lines, 1):
        try:
            event = json.loads(line)
            if not isinstance(event, dict):
                raise ValueError("invalid_event")
            if event.get("run_id") != run_id:
                raise ValueError("run_identity_mismatch")
            sequence = event.get("sequence")
            if (
                event.get("version") != 1
                or type(sequence) is not int
                or sequence <= last_sequence
                or sequence in sequences
            ):
                raise ValueError("invalid_sequence")
            sequences.add(sequence)
            last_sequence = sequence
            kind, entry_id = event.get("kind"), event.get("entry_id")
            if kind in {"write_intent", "write_committed"}:
                if not isinstance(entry_id, str) or not entry_id:
                    raise ValueError("invalid_entry_id")
                (intents if kind == "write_intent" else committed).add(entry_id)
            if kind != "robotics_episode_memory":
                continue
            episode_id = event.get("episode_id")
            if episode_id not in episodes or event.get("status") not in _STATUSES.get(
                event.get("operation"), set()
            ):
                raise ValueError("invalid_diagnostic")
            if event["status"] == "write_completed" and (
                entry_id not in intents or entry_id not in committed
            ):
                raise ValueError("unconfirmed_commit_reference")
            episodes[episode_id]["events"].append(
                {
                    key: event.get(key)
                    for key in (
                        "sequence",
                        "operation",
                        "status",
                        "entry_id",
                        "error_type",
                        "task_key",
                        "execution",
                    )
                }
            )
            episodes[episode_id]["status"] = "partial"
        except (ValueError, TypeError):
            result["rejections"].append({"line": index, "code": "invalid_journal_event"})
    if any(row["events"] for row in episodes.values()):
        result["status"] = "partial"
    return result
