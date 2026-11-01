"""Binary file transport through an existing container's fixed argv command."""

from __future__ import annotations

import signal
import subprocess
import tempfile
from collections.abc import Sequence
from contextlib import ExitStack
from pathlib import Path

from alphaapollo.common.execution.process_group import signal_process_group
from alphaapollo.common.execution.sandbox._podman.runner import PODMAN, WORKSPACE, PodmanResult


def exec_file_argv(
    name: str,
    argv: Sequence[str],
    *,
    stdin_path: str | None = None,
    stdout_path: str | None = None,
    timeout_seconds: float | None,
) -> PodmanResult:
    """Stream binary bytes without a shell, text decoding or unbounded capture RAM."""
    if not name or not argv or (stdin_path is None) == (stdout_path is None):
        raise ValueError("file transfer needs a container, fixed argv and one file direction")
    command = [PODMAN, "exec", "--interactive", "--workdir", WORKSPACE, name, *argv]
    with ExitStack() as stack:
        source = (
            stack.enter_context(Path(stdin_path).open("rb")) if stdin_path else subprocess.DEVNULL
        )
        destination = (
            stack.enter_context(Path(stdout_path).open("wb")) if stdout_path else subprocess.DEVNULL
        )
        errors = stack.enter_context(tempfile.TemporaryFile())
        process = subprocess.Popen(
            command,
            stdin=source,
            stdout=destination,
            stderr=errors,
            start_new_session=True,
        )
        timed_out = False
        try:
            code = process.wait(timeout=timeout_seconds)
        except subprocess.TimeoutExpired:
            timed_out = True
            signal_process_group(process, signal.SIGKILL)
            process.wait()
            code = 124
        except BaseException:
            signal_process_group(process, signal.SIGKILL)
            process.wait()
            raise
        # Transfer errors contain paths and may include input details. The backend
        # reports a fixed error; bytes are validated by the scientific sandbox.
        return PodmanResult(
            stdout="",
            stderr="file transfer failed" if code else "",
            exit_code=code,
            timed_out=timed_out,
        )
