"""Tie a POSIX MCP process group to its runner, including abrupt runner death.

The public SDK transport owns this supervisor's session. The configured server
inherits its group and stdio; a watchdog can therefore stop synchronous tools and
their children even when the runner cannot execute transport cleanup.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import threading


def main() -> None:
    parent_pid = int(sys.argv[1])
    command = sys.argv[2:]
    group = os.getpgrp()
    if group != os.getpid():
        raise RuntimeError("MCP supervisor must own its process group")
    if os.getppid() != parent_pid:
        return  # The runner died before the supervisor could start.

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
        # server exit also stops workers that outlive their direct server parent;
        # the SDK does not consume the server's exit status as a tool result.
        os.killpg(group, signal.SIGKILL)


if __name__ == "__main__":
    main()
