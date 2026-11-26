"""Own a service group until it exits or its controller closes the liveness pipe."""

import json
import os
import select
import signal
import subprocess
import sys

from alphacore.execution import owned_process


def _report(**fields):
    try:
        print(json.dumps(fields), flush=True)
    except BrokenPipeError:
        # The controller may have died. The control pipe still drives cleanup.
        pass


def main():
    controller = int(sys.argv[1])
    stopping = False

    def request_stop(_signum, _frame):
        nonlocal stopping
        stopping = True

    def cancelled():
        # The controller never writes. Detect its death even if a forked sibling
        # inherited a copy of the controller's end of the pipe.
        return (
            stopping or os.getppid() != controller or bool(select.select([sys.stdin], [], [], 0)[0])
        )

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    try:
        with os.fdopen(int(sys.argv[2]), "wb") as alive:
            result = owned_process.run_process_group(
                sys.argv[4:],
                on_spawn=lambda pid: _report(pid=pid),
                on_exit=alive.close,
                cancelled=cancelled,
                terminate_group=True,
                terminate_grace=float(sys.argv[3]),
                cleanup_timeout=5,
                stdin=subprocess.DEVNULL,
                stdout=sys.stderr,
                stderr=subprocess.STDOUT,
            )
    except InterruptedError:
        _report(stopped=True)
    except Exception as exc:
        _report(
            error=getattr(exc, "strerror", None) or str(exc),
            errno=getattr(exc, "errno", None),
            filename=getattr(exc, "filename", None),
            cleanup_unconfirmed=isinstance(exc, owned_process.ProcessGroupCleanupError),
        )
        return 1
    else:
        _report(returncode=result.returncode)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
