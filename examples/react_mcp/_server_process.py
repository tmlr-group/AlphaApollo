"""Tie a POSIX child process group to its owner, including abrupt owner death.

The caller owns this supervisor's session. Its command inherits the group and
stdio; the same supervisor owns MCP servers and batch runners without relying
on the parent being able to execute cleanup.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import threading
from collections.abc import Sequence
from pathlib import Path


def supervised_command(command: Sequence[str]) -> list[str]:
    """Wrap a command whose caller will launch it in a new POSIX session."""
    if os.name != "posix":
        return list(command)
    return [sys.executable, str(Path(__file__)), str(os.getpid()), *command]


def main() -> None:
    parent_pid = int(sys.argv[1])
    command = sys.argv[2:]
    group = os.getpgrp()
    if group != os.getpid():
        raise RuntimeError("process supervisor must own its process group")
    if os.getppid() != parent_pid:
        return  # The owner died before the supervisor could start.

    def watch_parent() -> None:
        # Parent identity is observed directly, so PID recycling cannot make a
        # different process the owner. No platform-specific process scan is used.
        while os.getppid() == parent_pid:
            threading.Event().wait(0.1)
        os.killpg(group, signal.SIGKILL)

    threading.Thread(target=watch_parent, daemon=True).start()
    try:
        subprocess.Popen(command).wait()
    finally:
        # The supervisor is part of the owned group. Killing the whole group on
        # command exit also stops workers that outlive their direct parent.
        # Callers retain their result files/protocol, not the supervisor's status.
        os.killpg(group, signal.SIGKILL)


if __name__ == "__main__":
    main()
