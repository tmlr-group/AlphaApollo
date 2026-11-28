"""Private child-process entry point: invokes the existing production runner."""

import os
import signal
import sys
import threading
import time
from pathlib import Path

from alphaapollo.reasoning.agents.model.local import diagnose_exception
from alphaapollo.task_service.storage import atomic_json, read_json
from alphaapollo.task_service.tasks.control import TaskControl
from alphaapollo.task_service.tasks.progress import ProgressJournal
from alphaapollo.task_service.tasks.recovery import binding, supports_boundary, validate_resume
from alphaapollo.tool_execution.control import StopRequested
from alphaapollo.workflows import WorkflowInput, run_workflow
from alphaapollo.workflows.config import parse_run_config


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
        atomic_json(
            folder / "started.json",
            {"id": request["id"], "attempt": request.get("attempt"), "pid": os.getpid()},
        )
        if supports_boundary(request["recipe"]):
            control.boundary_binding = binding(request["recipe"], request["prompt"])
        if request.get("continuation"):
            ancestry = request["continuation"]
            checkpoint = validate_resume(
                folder.parent / ancestry["parent_id"], request["recipe"], request["prompt"]
            )
            if checkpoint["sha256"] != ancestry["checkpoint_sha256"]:
                raise ValueError("Parent boundary changed after admission")
            control.resume = checkpoint
        conversation = request.get("conversation")
        if conversation:
            from alphaapollo.task_service.conversations.history import (
                bound_history,
                validate_history,
            )

            if conversation["binding"] != binding(request["recipe"], ""):
                raise ValueError("Conversation identity changed after admission")
            if conversation.get("python_transition"):
                from alphaapollo.task_service.tasks.capabilities import validate_transition

                validate_transition(
                    folder.parent,
                    conversation["python_transition"],
                    conversation["source"],
                    request["recipe"],
                )
            if conversation.get("setup_transition"):
                from alphaapollo.task_service.conversations.transitions import validate_setup

                validate_setup(
                    folder.parent,
                    conversation["setup_transition"],
                    conversation["source"],
                    request["recipe"],
                )
            if conversation.get("context"):
                from alphaapollo.task_service.conversations.context import (
                    ContextGuard,
                    validate_snapshot,
                )

                validate_snapshot(folder.parent, conversation["context"])
                control.context = ContextGuard(
                    folder, conversation["context"], backend, cancelled=lambda: control.cancelled
                )
            elif conversation["source"]:
                control.history = validate_history(
                    folder.parent,
                    conversation["source"],
                    request["recipe"],
                    conversation.get("python_transition"),
                    setup_transition=conversation.get("setup_transition"),
                )
            control.answer_from_history = conversation["mode"] == "answer"
            if not control.context:
                bound_history(control.history or [], request["prompt"])
        profile["dispatch_deadline"] = deadline
        control.check()
        run_workflow(
            parse_run_config(request["recipe"]),
            inputs=[
                WorkflowInput(
                    request["id"],
                    request["prompt"],
                    metadata={
                        "workbench_continuation": {
                            **request["continuation"],
                            "max_fresh_turns": 1,
                            "additional_tools": 0,
                        }
                    }
                    if request.get("continuation")
                    else {
                        "workbench_conversation": {
                            k: v for k, v in conversation.items() if k not in {"binding", "context"}
                        }
                    }
                    if conversation
                    else {},
                )
            ],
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
                "owned_tool_cleanup": "unknown" if control.cleanup_unknown else "confirmed",
                "backend_outcome": "unknown",
                "message": "Client dispatch stopped. "
                + (
                    "Native test descendant termination is unknown. "
                    if control.cleanup_unknown
                    else "Registered executors and active owned process groups closed. "
                )
                + "Model-server computation is not confirmed stopped.",
            },
        )
        return 130
    return 0


def run_owned():
    # The inherited descriptor is retained through cleanup and process exit.
    # Never unlock it here: the parent and child share the open-file description.
    lease_fd = int(sys.argv[3]) if len(sys.argv) > 3 else None
    if lease_fd is not None:
        os.fstat(lease_fd)
    code = main()
    folder = Path(sys.argv[1])
    request = read_json(folder, "request.json")
    atomic_json(
        folder / "outcome.json",
        {"version": 1, "id": request["id"], "attempt": request.get("attempt"), "exit_code": code},
    )
    return code


if __name__ == "__main__":
    raise SystemExit(run_owned())
