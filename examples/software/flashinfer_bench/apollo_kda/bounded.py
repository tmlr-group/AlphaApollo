"""Linux process-tree RSS guard; reactive, not a kernel-enforced memory ceiling."""

import os
import signal
import subprocess
import time
from pathlib import Path


def tree_rss(pid):
    records = []
    for path in Path("/proc").glob("[0-9]*/stat"):
        try:
            fields = path.read_text().rsplit(")", 1)[1].split()
            records.append((int(path.parent.name), int(fields[1]), int(fields[2]), int(fields[21])))
        except (OSError, ValueError, IndexError):
            continue
    owned = {pid}
    while True:
        more = {p for p, parent, group, _ in records if parent in owned or group == pid}
        if more <= owned:
            break
        owned.update(more)
    return sum(rss for p, _, _, rss in records if p in owned) * os.sysconf("SC_PAGE_SIZE")


def run(argv, log, *, memory_bytes, timeout_seconds, check=None):
    if memory_bytes <= 0 or timeout_seconds <= 0:
        raise ValueError("Explicit positive limits required")
    child = subprocess.Popen(argv, stdout=log, stderr=log, start_new_session=True)
    started, peak, failure = time.monotonic(), 0, None
    try:
        while child.poll() is None:
            peak = max(peak, tree_rss(child.pid))
            if peak > memory_bytes:
                failure = "runtime_oom_na"
            elif time.monotonic() - started > timeout_seconds:
                failure = "runtime_timeout_na"
            elif check is not None and not check():
                failure = "lease_lost_na"
            if failure:
                break
            time.sleep(0.25)
    finally:
        # Clean up only this invocation's dedicated process group, including
        # children that survived a normally exiting leader.
        try:
            os.killpg(child.pid, signal.SIGKILL)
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
