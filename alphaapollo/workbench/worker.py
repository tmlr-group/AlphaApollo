"""Private child-process entry point: invokes the existing production runner."""

import os
import signal
import sys
import threading
import time
from pathlib import Path

from alphaapollo.common.execution.control import StopRequested
from alphaapollo.common.generation.local import diagnose_exception
from alphaapollo.workflows import WorkflowInput, run_workflow
from alphaapollo.workflows.config import parse_run_config

from .control import TaskControl
from .progress import ProgressJournal
from .storage import atomic_json, read_json


def main():
    folder = Path(sys.argv[1])
    parent = int(sys.argv[2])
    request = read_json(folder, "request.json")
    backend = request["recipe"]["runtimes"]["solver"]["options"]["backend"]["options"]
    profile = backend["local_profile"]
    deadline = time.monotonic() + profile["limits"]["experiment_s"]
    control = TaskControl(folder, deadline)
    signal.signal(signal.SIGTERM, lambda *_: control.cancel())

    def watch_parent():
        while os.getppid() == parent:
            time.sleep(0.5)
        # Do not leave an orphan dispatching after an ungraceful service death.
        # Disconnecting this client does not confirm server-side cancellation.
        control.cancel()
        # Give owned tools (10s maximum) and the bounded HTTP read (60s) time to
        # unwind. Forced exit is uncertain, never a confirmed cleanup receipt.
        time.sleep(65)
        os._exit(130)

    threading.Thread(target=watch_parent, daemon=True).start()
    try:
        profile["dispatch_deadline"] = deadline
        control.check()
        run_workflow(
            parse_run_config(request["recipe"]),
            inputs=[WorkflowInput(request["id"], request["prompt"])],
            event_observer=ProgressJournal(folder) if backend.get("stream") else None,
            execution_control=control,
        )
    except Exception as exc:
        atomic_json(folder / "failure.json", diagnose_exception(exc))
        if not (isinstance(exc, StopRequested) or control.cancelled) or control.cleanup_errors:
            return 1
        atomic_json(
            folder / "stopped.json",
            {
                "client_dispatch": "confirmed_stopped",
                "owned_tool_cleanup": "confirmed",
                "backend_outcome": "unknown",
                "message": "Client dispatch stopped and owned tools closed. "
                "Model-server computation is not confirmed stopped.",
            },
        )
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
