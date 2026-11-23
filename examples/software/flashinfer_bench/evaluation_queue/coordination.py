"""Opt-in coordination for explicitly named FlashInfer evaluation queues."""

import fcntl
import json
from contextlib import contextmanager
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
        if type(member.get("priority", 0)) is not int:
            raise ValueError("Queue priority must be an integer")
        if not Path(member["queue"]).is_absolute() or not member["reason"].strip():
            raise ValueError("Explicit member path and reason required")
    if not any(
        Path(m["queue"]).resolve() == Path(root).resolve() and m["reason"] == reason
        for m in members
    ):
        raise ValueError("Worker does not belong to this coordination group")
    return config


@contextmanager
def guard(config, name):
    if config is None:
        yield True
        return
    directory = Path(config["directory"])
    directory.mkdir(parents=True, exist_ok=True)
    if "/" in name or name in (".", ".."):
        raise ValueError("Invalid lock name")
    with (directory / name).open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
            return
        try:
            yield True
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def waiting_higher_priority(config, root):
    if config is None:
        return 0
    from gpu_ownership import identity

    me = next(m for m in config["members"] if Path(m["queue"]).resolve() == Path(root).resolve())
    waiting = 0
    for member in config["members"]:
        if member.get("priority", 0) <= me.get("priority", 0):
            continue
        queue = Path(member["queue"])
        if not (queue / "inbox").is_dir():
            raise RuntimeError("Priority queue inventory unavailable")
        if not any(
            not (queue / "outbox" / p.name).exists() for p in (queue / "inbox").glob("*.json")
        ):
            continue
        try:
            active = json.loads((queue / "state.json").read_text()).get("active") or {}
            proc = active.get("process")
        except (FileNotFoundError, ValueError):
            proc = None
        if not proc or identity(proc["pid"]) != proc:
            waiting += 1
    return waiting


def select_available(available, waiting):
    return sorted(available, key=lambda g: g["index"])[waiting:]
