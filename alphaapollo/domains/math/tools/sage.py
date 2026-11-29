"""Optional model-callable SageMath execution tool."""

from __future__ import annotations

import math
import os
import shutil
import signal
import subprocess
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from alphacore.execution.output import OutputAccumulator, format_truncated_output
from alphacore.execution.process_group import signal_process_group

from alphaapollo.tool_execution.tools.base import (
    ExecutionContext,
    ToolRequest,
    ToolResponse,
    ToolSpec,
)

SAGE_EXECUTE_TOOL_ID = "sage_execute"

SAGE_EXECUTE_SPEC = ToolSpec(
    tool_id=SAGE_EXECUTE_TOOL_ID,
    description=(
        "Use for exact algebra, combinatorics, and number-theory calculations that need "
        "SageMath. Requires the sage executable or ALPHAAPOLLO_SAGE_COMMAND. Each call starts "
        "a fresh Sage process in the external Agent workspace; variables reset while files "
        "persist, and those files are not visible to python_execute. Read stdout, stderr, and "
        "exit_code as execution evidence; exit 0 is not acceptance by the Verifier. Example: "
        'code="R.<x> = PolynomialRing(QQ); print((x^4-1).factor())".'
    ),
    parameters={
        "type": "object",
        "properties": {
            "code": {
                "type": "string",
                "description": (
                    "Complete SageMath source for one fresh process in the external Agent "
                    "workspace; print values needed by subsequent reasoning"
                ),
            },
            "timeout": {
                "type": "number",
                "exclusiveMinimum": 0,
                "description": (
                    "Optional version-probe plus execution timeout; may only shorten the "
                    "system limit"
                ),
            },
        },
        "required": ["code"],
        "additionalProperties": False,
    },
    source="SageMath command-line runtime",
    adaptations=(
        "Optional open-source runtime; the base AlphaApollo installation does not require it.",
    ),
)

_DEFAULT_TIMEOUT_S = 120.0
_VERSION_TIMEOUT_S = 30.0
_MAX_CODE_BYTES = 256 * 1024
_DRAIN_TIMEOUT_S = 5.0
_READ_CHUNK_BYTES = 64 * 1024


@dataclass(frozen=True, slots=True)
class _ProcessResult:
    stdout: str
    stderr: str
    returncode: int
    timed_out: bool


class SageExecuteTool:
    """Run model-authored SageMath code in a bounded child process."""

    def __init__(
        self,
        *,
        sage_command: str | Path = "sage",
        working_directory: Path | None = None,
        environment: Mapping[str, str] | None = None,
        default_timeout_s: float = _DEFAULT_TIMEOUT_S,
    ) -> None:
        self._command = str(sage_command)
        self._working_directory = (
            None if working_directory is None else Path(working_directory).resolve()
        )
        if self._working_directory is not None and not self._working_directory.is_dir():
            raise ValueError("SageMath working_directory must be an existing directory")
        self._environment = None if environment is None else dict(environment)
        self._default_timeout_s = _positive_timeout(default_timeout_s, "default_timeout_s")
        self._closed = False
        self._active_process: subprocess.Popen[bytes] | None = None
        self._state_lock = threading.Lock()
        self.revision: str | None = None

    def execute(self, request: ToolRequest, context: ExecutionContext) -> ToolResponse:
        """Execute one schema-shaped request through the SageMath CLI."""

        if not isinstance(request, ToolRequest):
            raise TypeError("SageExecuteTool.execute expects ToolRequest")
        if not isinstance(context, ExecutionContext):
            raise TypeError("SageExecuteTool.execute expects ExecutionContext")
        if request.tool_id != SAGE_EXECUTE_TOOL_ID:
            return _response(
                request,
                stderr="SageMath executor received another tool id",
                exit_code=2,
            )
        problem = _arguments_problem(request.arguments)
        if problem is not None:
            return _response(request, stderr=problem, exit_code=2)
        if self._closed:
            return _response(request, stderr="SageMath executor is closed", exit_code=1)

        requested_timeout = request.arguments.get("timeout")
        effective_timeout = context.effective_timeout_s(requested_timeout)
        if effective_timeout is None:
            effective_timeout = self._default_timeout_s
        deadline = time.monotonic() + effective_timeout
        try:
            self._ensure_revision(deadline=deadline)
            completed = self._run_process(
                [self._command, "-c", request.arguments["code"]],
                deadline=deadline,
            )
        except FileNotFoundError:
            return _response(
                request,
                stderr=f"SageMath executable not found: {self._command}",
                exit_code=127,
            )
        except PermissionError as exc:
            if _command_is_missing_on_path(
                self._command, self._environment, self._working_directory
            ):
                return _response(
                    request,
                    stderr=f"SageMath executable not found: {self._command}",
                    exit_code=127,
                )
            return _response(request, stderr=f"SageMath failed to start: {exc}", exit_code=1)
        except TimeoutError as exc:
            return _response(
                request,
                stderr=str(exc),
                exit_code=124,
            )
        except OSError as exc:
            return _response(request, stderr=f"SageMath failed to start: {exc}", exit_code=1)
        if completed.timed_out:
            diagnostic = "\n".join(
                part
                for part in (
                    completed.stderr.strip(),
                    f"SageMath execution exceeded {effective_timeout:g} seconds",
                )
                if part
            )
            return _response(
                request,
                stdout=completed.stdout,
                stderr=diagnostic,
                exit_code=124,
            )
        return _response(
            request,
            stdout=completed.stdout,
            stderr=completed.stderr,
            exit_code=completed.returncode,
        )

    def _ensure_revision(self, *, deadline: float) -> None:
        if self.revision is not None:
            return
        probe_deadline = min(deadline, time.monotonic() + _VERSION_TIMEOUT_S)
        completed = self._run_process(
            [self._command, "--version"],
            deadline=probe_deadline,
        )
        if completed.timed_out:
            raise TimeoutError("SageMath version probe consumed the tool-call timeout")
        if completed.returncode != 0:
            message = completed.stderr.strip() or completed.stdout.strip()
            raise OSError(message or "SageMath version probe failed")
        revision = completed.stdout.strip() or completed.stderr.strip()
        if not revision:
            raise OSError("SageMath version probe returned no version")
        self.revision = revision

    def _run_process(self, argv: list[str], *, deadline: float) -> _ProcessResult:
        stdout = OutputAccumulator(temp_file_prefix="apollo-sage-stdout-")
        stderr = OutputAccumulator(temp_file_prefix="apollo-sage-stderr-")
        try:
            process = subprocess.Popen(
                argv,
                cwd=self._working_directory,
                env=self._environment,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                start_new_session=True,
            )
        except BaseException:
            stdout.discard()
            stderr.discard()
            raise
        with self._state_lock:
            if self._closed:
                signal_process_group(process, signal.SIGKILL)
                stdout.discard()
                stderr.discard()
                raise RuntimeError("SageMath executor is closed")
            self._active_process = process
        readers = (
            threading.Thread(
                target=_drain_pipe,
                args=(process.stdout, stdout),
                name="alphaapollo-sage-stdout",
            ),
            threading.Thread(
                target=_drain_pipe,
                args=(process.stderr, stderr),
                name="alphaapollo-sage-stderr",
            ),
        )
        for reader in readers:
            reader.start()
        timed_out = False
        try:
            try:
                process.wait(timeout=_remaining(deadline, "SageMath execution"))
            except subprocess.TimeoutExpired:
                timed_out = True
                signal_process_group(process, signal.SIGKILL)
                process.wait(timeout=_DRAIN_TIMEOUT_S)
            for reader in readers:
                reader.join(_DRAIN_TIMEOUT_S)
            if any(reader.is_alive() for reader in readers):
                signal_process_group(process, signal.SIGKILL)
                raise RuntimeError("SageMath output pipes did not close after process teardown")
            return _ProcessResult(
                stdout=_render(stdout, "SageMath stdout"),
                stderr=_render(stderr, "SageMath stderr"),
                returncode=process.returncode,
                timed_out=timed_out,
            )
        finally:
            if process.poll() is None:
                signal_process_group(process, signal.SIGKILL)
            with self._state_lock:
                if self._active_process is process:
                    self._active_process = None
            stdout.discard()
            stderr.discard()

    def close(self) -> None:
        with self._state_lock:
            self._closed = True
            process = self._active_process
        if process is not None:
            signal_process_group(process, signal.SIGKILL)


def _command_is_missing_on_path(
    command: str,
    environment: Mapping[str, str] | None,
    working_directory: Path | None,
) -> bool:
    """Return True when PATH lookup hit an unreadable directory for a missing bare command."""
    if os.path.dirname(command):
        return False
    exec_path = os.get_exec_path(environment)
    if shutil.which(command, path=os.pathsep.join(exec_path)) is not None:
        return False
    fallback_dir = "." if working_directory is None else str(working_directory)
    return not any(
        os.path.exists(os.path.join(entry or fallback_dir, command)) for entry in exec_path
    )


def _arguments_problem(arguments: dict[str, Any]) -> str | None:
    unknown = sorted(set(arguments) - {"code", "timeout"})
    if unknown:
        return f"SageMath arguments contain unknown fields: {unknown}"
    code = arguments.get("code")
    if not isinstance(code, str) or not code.strip():
        return "SageMath code must be a non-empty string"
    if len(code.encode("utf-8")) > _MAX_CODE_BYTES:
        return f"SageMath code exceeds the {_MAX_CODE_BYTES}-byte limit"
    timeout = arguments.get("timeout")
    if timeout is not None:
        try:
            _positive_timeout(timeout, "timeout")
        except (TypeError, ValueError) as exc:
            return str(exc)
    return None


def _response(
    request: ToolRequest,
    *,
    stdout: str = "",
    stderr: str = "",
    exit_code: int,
) -> ToolResponse:
    return ToolResponse(
        call_id=request.call_id,
        tool_id=request.tool_id,
        stdout=stdout,
        stderr=stderr,
        exit_code=exit_code,
    )


def _drain_pipe(pipe: Any, accumulator: OutputAccumulator) -> None:
    if pipe is None:
        return
    while chunk := pipe.read(_READ_CHUNK_BYTES):
        accumulator.append(chunk)


def _render(accumulator: OutputAccumulator, stream: str) -> str:
    snapshot = accumulator.finish()
    try:
        result = snapshot.truncation
        return format_truncated_output(stream, result, None) if result.truncated else result.content
    finally:
        accumulator.discard()


def _remaining(deadline: float, phase: str) -> float:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError(f"{phase} consumed the tool-call timeout")
    return remaining


def _positive_timeout(value: object, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ValueError(f"{name} must be a finite positive number")
    return float(value)


__all__ = ["SAGE_EXECUTE_SPEC", "SAGE_EXECUTE_TOOL_ID", "SageExecuteTool"]
