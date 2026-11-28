"""Atomic pipeline evidence publication and stable payload digests."""

import hashlib
import json
import math
import os
import time
import uuid
from pathlib import Path


def atomic(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    with tmp.open("x") as f:
        json.dump(data, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    directory = os.open(str(path.parent), os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def digest(data):
    return hashlib.sha256(
        json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def validate_queue_timeout(timeout_s):
    """`queue_timeout_s` is null (wait indefinitely) or a finite positive number."""
    if timeout_s is None:
        return None
    try:
        # Integers beyond the float range overflow; they are not valid timeouts.
        seconds = float(timeout_s) if type(timeout_s) in (int, float) else math.nan
    except OverflowError:
        seconds = math.inf
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("queue_timeout_s must be a finite positive number or null")
    return timeout_s


def wait_for_answer(path, timeout_s=None, poll_s=3.0):
    """Wait for an evaluator answer; with `queue_timeout_s`, fail instead of hanging."""
    validate_queue_timeout(timeout_s)
    deadline = None if timeout_s is None else time.monotonic() + timeout_s
    path = Path(path)
    while not path.exists():
        remaining = None if deadline is None else deadline - time.monotonic()
        if remaining is not None and remaining <= 0:
            raise TimeoutError(
                f"No evaluator answer within {timeout_s} s; the request stays queued: {path.name}"
            )
        time.sleep(poll_s if remaining is None else min(poll_s, remaining))
