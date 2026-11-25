"""Host PID identity and race-safe ownership checks; no signals or mutations."""

from pathlib import Path


def identity(pid, root=Path("/proc")):
    p = root / str(pid)
    try:
        stat = (p / "stat").read_text().rsplit(")", 1)[1].split()
        return {"pid": pid, "ppid": int(stat[1]), "start": stat[19], "uid": p.stat().st_uid}
    except FileNotFoundError:
        return None


def classify(pid, ancestor, root=Path("/proc")):
    first = identity(pid, root)
    if first is None:
        return "gone", None
    cursor = first
    seen = set()
    while cursor is not None and cursor["pid"] not in seen:
        if cursor["pid"] == ancestor:
            return "owned", first
        if cursor["pid"] <= 1:
            break
        seen.add(cursor["pid"])
        cursor = identity(cursor["ppid"], root)
    last = identity(pid, root)
    if last is None or last["start"] != first["start"]:
        return "gone", None
    if cursor is None:
        return "unknown", first
    return "foreign", first


class Confirmation:
    def __init__(self):
        self.previous = set()

    def observe(self, rows):
        current = {(r["pid"], r["start"]) for r in rows}
        confirmed = [r for r in rows if (r["pid"], r["start"]) in self.previous]
        self.previous = current
        return confirmed
