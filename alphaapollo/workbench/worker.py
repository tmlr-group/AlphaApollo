"""Private child-process entry point: invokes the existing production runner."""

import os
import sys
import threading
import time
from pathlib import Path

from alphaapollo.common.generation.local import diagnose_exception
from alphaapollo.workflows import WorkflowInput, run_workflow
from alphaapollo.workflows.config import parse_run_config

from .progress import ProgressJournal
from .storage import atomic_json, read_json


def main():
    folder = Path(sys.argv[1])
    parent = int(sys.argv[2])

    def watch_parent():
        while os.getppid() == parent:
            time.sleep(0.5)
        # Do not leave an orphan dispatching after an ungraceful service death.
        # Disconnecting this client does not confirm server-side cancellation.
        os._exit(130)

    threading.Thread(target=watch_parent, daemon=True).start()
    try:
        request = read_json(folder, "request.json")
        backend = request["recipe"]["runtimes"]["solver"]["options"]["backend"]["options"]
        profile = backend["local_profile"]
        profile["dispatch_deadline"] = time.monotonic() + profile["limits"]["experiment_s"]
        run_workflow(
            parse_run_config(request["recipe"]),
            inputs=[WorkflowInput(request["id"], request["prompt"])],
            event_observer=ProgressJournal(folder) if backend.get("stream") else None,
        )
    except Exception as exc:
        atomic_json(folder / "failure.json", diagnose_exception(exc))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
