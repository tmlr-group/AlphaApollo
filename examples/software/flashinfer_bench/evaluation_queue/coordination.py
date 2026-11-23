"""Opt-in coordination for explicitly named FlashInfer evaluation queues."""

import json
from pathlib import Path


def load(path, root, reason):
    if not path:
        return None
    config = json.loads(Path(path).read_text())
    directory = Path(config["directory"])
    if not directory.is_absolute():
        raise ValueError("Absolute owned coordination directory required")
    members = config["members"]
    if not members or len({m["queue"] for m in members}) != len(members):
        raise ValueError("Distinct member queues required")
    if len({m["reason"] for m in members}) != len(members):
        raise ValueError("Distinct reasons required")
    for member in members:
        if not Path(member["queue"]).is_absolute() or not member["reason"].strip():
            raise ValueError("Explicit member path and reason required")
    if not any(
        Path(m["queue"]).resolve() == Path(root).resolve() and m["reason"] == reason
        for m in members
    ):
        raise ValueError("Worker does not belong to this coordination group")
    return config
