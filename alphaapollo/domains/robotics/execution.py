"""Versioned Direct VLA batch execution for external evaluation consumers."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path

from alphacore.execution import owned_process

DIRECT_VLA_API_VERSION = 1


class DirectVLABatchError(RuntimeError):
    """The batch raised; finalized per-episode outcomes stay readable.

    ``batch`` carries the same projection as a successful result, with the
    batch and every episode that did not finalize explicitly marked
    ``completed: false``, so consumers can keep verified completed outcomes
    even when the batch itself fails.
    """

    def __init__(self, message: str, batch: dict) -> None:
        super().__init__(message)
        self.batch = batch


def _read_partial_batch(destination: Path) -> dict:
    """Read the partial outcomes a failed batch process durably wrote."""

    path = destination / "batch.json"
    try:
        partial = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        partial = None
    if isinstance(partial, dict) and isinstance(partial.get("episodes"), dict):
        return partial
    return {"api_version": DIRECT_VLA_API_VERSION, "completed": False, "episodes": {}}


def execute_batch(
    config_path: str | Path,
    *,
    episodes: Sequence[dict],
    output_dir: Path,
    concurrency: int = 1,
    timeout_s: float = 3600,
    python_executable: str = sys.executable,
    cancelled: Callable[[], bool] | None = None,
) -> dict:
    """Execute one immutable batch in an owned process and retain all evidence.

    The caller owns benchmark selection and scoring. The recipe binds the
    simulator, protocol and model. Its schedule must match the requested batch.
    Cancellation and timeouts settle the owned worker before returning.
    """
    if getattr(owned_process, "PROCESS_GROUP_API_VERSION", 1) < 2:
        raise RuntimeError("Direct VLA requires Core process-group API version 2")
    if type(concurrency) is not int or concurrency < 1:
        raise ValueError("concurrency must be a positive integer")
    if not episodes:
        raise ValueError("episodes must be nonempty")
    destination = Path(output_dir).resolve()
    destination.mkdir(parents=True, exist_ok=False)
    request = destination / "request.json"
    request.write_text(
        json.dumps(
            {
                "config_path": str(Path(config_path).resolve()),
                "episodes": list(episodes),
                "concurrency": concurrency,
            },
            allow_nan=False,
        ),
        encoding="utf-8",
    )
    started = time.monotonic()
    with (destination / "worker.log").open("wb") as log:
        try:
            completed = owned_process.run_process_group(
                [python_executable, "-m", __name__, str(request)],
                cwd=destination,
                env=dict(os.environ),
                timeout=timeout_s,
                terminate_grace=10,
                cleanup_timeout=10,
                cancelled=cancelled,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        except Exception as error:
            raise DirectVLABatchError(
                f"Direct VLA batch failed: {type(error).__name__}: {error}",
                _read_partial_batch(destination),
            ) from error
    if completed.returncode != 0:
        raise DirectVLABatchError(
            f"Direct VLA batch worker exited with {completed.returncode}",
            _read_partial_batch(destination),
        )
    result = json.loads((destination / "batch.json").read_text(encoding="utf-8"))
    result["end_to_end_seconds"] = time.monotonic() - started
    if result.get("completed") is not True:
        raise DirectVLABatchError("Direct VLA batch reported incomplete episodes", result)
    (destination / "batch.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def _execute(request: dict, directory: Path) -> dict:
    # The published worker path lives here. Only that worker delegates
    # orchestration to the workflow layer; importing the API remains cheap.
    from alphaapollo.workflows.setup.robotics.direct_vla_batch import execute_request

    return execute_request(request, directory)


def run_batch_process(request_path: Path) -> None:
    """Run one owned Direct VLA batch process from its request file.

    Core cancels or times out the batch by signalling this leader process. The
    default SIGTERM disposition would skip Python cleanup and orphan the managed
    model, which lives in its own session. Convert termination signals into an
    exception so the owned policy service and its workers settle before exit.
    """

    received: list[int] = []

    def interrupted(signum, _frame):
        received.append(signum)
        raise KeyboardInterrupt(f"Direct VLA batch received {signal.Signals(signum).name}")

    signal.signal(signal.SIGTERM, interrupted)
    try:
        result = _execute(json.loads(request_path.read_text(encoding="utf-8")), request_path.parent)
    except KeyboardInterrupt:
        # Cancellation stops the batch without finalizing further evidence; the
        # already finalized episode evidence stays readable on disk for resume.
        raise SystemExit(128 + (received[0] if received else signal.SIGINT)) from None
    except DirectVLABatchError as error:
        # Keep the finalized partial outcomes durable for the owning caller.
        (request_path.parent / "batch.json").write_text(
            json.dumps(error.batch, indent=2), encoding="utf-8"
        )
        raise SystemExit(1) from error
    (request_path.parent / "batch.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    # Use the canonical module so both worker layers use the same exception class.
    from alphaapollo.domains.robotics.execution import run_batch_process

    run_batch_process(Path(sys.argv[1]).resolve())
