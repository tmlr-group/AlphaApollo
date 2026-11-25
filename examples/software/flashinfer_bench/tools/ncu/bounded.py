"""Linux process-tree RSS guard; reactive, not a kernel-enforced memory ceiling."""

import sys
from pathlib import Path as _Path

sys.path.insert(0, str(_Path(__file__).resolve().parents[3]))

import os
import signal
import subprocess
import time
from pathlib import Path


def processes():
    rows = {}
    for path in Path("/proc").glob("[0-9]*/stat"):
        try:
            fields = path.read_text().rsplit(")", 1)[1].split()
            rows[int(path.parent.name)] = {
                "parent": int(fields[1]),
                "group": int(fields[2]),
                "start": int(fields[19]),
                "rss": int(fields[21]) * os.sysconf("SC_PAGE_SIZE"),
            }
        except (OSError, ValueError, IndexError):
            continue
    return rows


def descendants(pid, rows, known):
    owned = {p for p, start in known.items() if rows.get(p, {}).get("start") == start}
    owned.add(pid)
    while True:
        more = {p for p, r in rows.items() if r["parent"] in owned or r["group"] == pid}
        if more <= owned:
            break
        owned.update(more)
    return {p: rows[p]["start"] for p in owned if p in rows}


def run(argv, log, *, memory_bytes, timeout_seconds, check=None):
    if memory_bytes <= 0 or (timeout_seconds is not None and timeout_seconds <= 0):
        raise ValueError("Positive memory and positive-or-null wall-clock limit required")
    child = subprocess.Popen(argv, stdout=log, stderr=log, start_new_session=True)
    started, peak, failure, known = time.monotonic(), 0, None, {}
    try:
        while child.poll() is None:
            rows = processes()
            known = descendants(child.pid, rows, known)
            peak = max(peak, sum(rows[p]["rss"] for p in known))
            if peak > memory_bytes:
                failure = "runtime_oom_na"
            elif timeout_seconds is not None and time.monotonic() - started > timeout_seconds:
                failure = "runtime_timeout_na"
            elif check is not None and not check():
                failure = "lease_lost_na"
            if failure:
                break
            time.sleep(0.25)
    finally:
        # Nested Pi/NCU subprocesses may create new sessions. Kill verified
        # descendants too, not just the leader's process group; never old PIDs.
        rows = processes()
        known = descendants(child.pid, rows, known)
        for pid, start in reversed(list(known.items())):
            if processes().get(pid, {}).get("start") != start:
                continue
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        child.wait()
    return {
        "status": failure or ("complete" if child.returncode == 0 else "execution_error"),
        "exit_code": child.returncode,
        "peak_rss_bytes": peak,
        "memory_limit_bytes": memory_bytes,
        "memory_enforcement": "reactive_process_tree",
        "seconds": time.monotonic() - started,
    }
