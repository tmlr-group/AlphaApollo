"""Durable one-candidate-per-worker routing; worker inboxes are the claim ledger.

Use independent worker roots and a shared outbox/reference-cache. Never point a
worker at ingress. A single flock-protected router copies immutable submissions;
completed/blocked results stay in the shared outbox and are never resampled.
"""

import argparse
import fcntl
import json
import time
from pathlib import Path

from queue_state import atomic, digest


def route_once(ingress, workers, outbox):
    ingress, outbox = Path(ingress), Path(outbox)
    workers = [Path(w) for w in workers]
    # Validate all claims before making a new assignment. Files remain after
    # completion, so a router restart cannot replay or reassign an old candidate.
    claimed = {}
    pending = set()
    busy_tasks = set()
    for worker in workers:
        for path in (worker / "inbox").glob("*.json"):
            payload = json.loads(path.read_text())
            if digest(payload) != path.stem:
                raise RuntimeError("Corrupt worker claim: " + str(path))
            if path.name in claimed:
                raise RuntimeError("Duplicate worker claim: " + path.name)
            claimed[path.name] = worker
            if not (outbox / path.name).exists():
                pending.add(worker)
                if payload.get("task_id"):
                    busy_tasks.add(payload["task_id"])
    available = [w for w in workers if w not in pending]
    assignments = []
    for path in sorted(ingress.glob("*.json"), key=lambda p: (p.stat().st_mtime_ns, p.name)):
        if path.name in claimed or (outbox / path.name).exists():
            continue
        if not available:
            break
        payload = json.loads(path.read_text())
        if digest(payload) != path.stem:
            raise RuntimeError("Corrupt ingress candidate: " + path.name)
        if payload.get("task_id") in busy_tasks:
            continue
        worker = available.pop(0)
        if payload.get("task_id"):
            busy_tasks.add(payload["task_id"])
        # This atomic file IS the claim: no separate journal-write crash window.
        atomic(worker / "inbox" / path.name, payload)
        assignments.append({"job": path.stem, "worker": str(worker)})
    return assignments


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ingress", type=Path, required=True)
    parser.add_argument("--outbox", type=Path, required=True)
    parser.add_argument("--workers", type=Path, nargs="+", required=True)
    args = parser.parse_args()
    ingress = args.ingress.resolve()
    workers = [w.resolve() for w in args.workers]
    if len(set(workers)) != len(workers) or any(
        (w / "inbox").resolve() == ingress for w in workers
    ):
        raise ValueError("Worker inboxes must be distinct from each other and ingress")
    if len({(w / "inbox").resolve() for w in workers}) != len(workers):
        raise ValueError("Worker inbox aliases must be distinct")
    for worker in workers:
        if (worker / "outbox").resolve() != args.outbox.resolve():
            raise ValueError("Workers must share the same result outbox")
    with (ingress / ".router.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            assignments = route_once(ingress, workers, args.outbox)
            atomic(
                ingress / ".router" / "status.json",
                {"time": time.time(), "assignments": assignments},
            )
            if assignments:
                print(json.dumps({"time": time.time(), "assignments": assignments}), flush=True)
            time.sleep(3)


if __name__ == "__main__":
    main()
