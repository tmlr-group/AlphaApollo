"""Task identities, lifecycle states and measured duration."""

from __future__ import annotations

import re
import time
from datetime import datetime, timezone

from alphaapollo.task_service.errors import RequestError as RequestError

ID = re.compile(r"[a-zA-Z0-9_-]{1,80}\Z")


TERMINAL = {"completed", "failed", "interrupted", "stopped"}


ACTIVE = {"accepted", "running", "stop_requested", "stopping"}


def now():
    return datetime.now(timezone.utc).isoformat()


def elapsed(task):
    start = task.get("started_at")
    if not start:
        return None
    end = (
        datetime.fromisoformat(task["ended_at"]).timestamp()
        if task.get("ended_at")
        else time.time()
    )
    return max(0, end - datetime.fromisoformat(start).timestamp())
