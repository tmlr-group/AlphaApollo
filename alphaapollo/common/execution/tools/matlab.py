"""Optional model-callable MATLAB Engine tool.

The public surface is deliberately generic: task examples may place MATLAB
functions in their Agent workspace, while this module owns only Engine
lifecycle, bounded evaluation, output capture, and explicit failures.
"""

from __future__ import annotations

import io
import math
import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from alphaapollo.common.execution.output import OutputAccumulator, format_truncated_output
from alphaapollo.common.execution.tools.base import (
    ExecutionContext,
    ToolRequest,
    ToolResponse,
    ToolSpec,
)

MATLAB_EXECUTE_TOOL_ID = "matlab_execute"

MATLAB_EXECUTE_SPEC = ToolSpec(
    tool_id=MATLAB_EXECUTE_TOOL_ID,
    description=(
        "Run MATLAB source in one lazy, serialized, persistent Engine session in the "
        "external Agent "
        "workspace. MATLAB variables and workspace files persist across calls in this Agent "
        "session; those files are not visible to python_execute's separate sandbox. Read "
        "stdout, stderr, and exit_code for bounded execution evidence or explicit startup, "
        "license, evaluation, and timeout failures. Exit 0 means MATLAB ran the source, not "
        "that the Verifier accepted its mathematical result. Example: "
        'code="disp(det([1 2; 3 4]))".'
    ),
    parameters={
        "type": "object",
        "properties": {
            "code": {
                "type": "string",
                "description": (
                    "MATLAB source evaluated in the persistent Engine and external Agent "
                    "workspace; definitions may be reused by later MATLAB calls"
                ),
            },
            "timeout": {
                "type": "number",
                "exclusiveMinimum": 0,
                "description": (
                    "Optional end-to-end startup/evaluation timeout; may only shorten the "
                    "system limit"
                ),
            },
        },
        "required": ["code"],
        "additionalProperties": False,
    },
    source="MathWorks MATLAB Engine for Python",
    adaptations=(
        "Optional proprietary runtime; the base AlphaApollo installation does not import it.",
    ),
)

_DEFAULT_STARTUP_TIMEOUT_S = 120.0
_DEFAULT_EVALUATION_TIMEOUT_S = 120.0
_MAX_CODE_BYTES = 256 * 1024


class _BoundedTextSink(io.StringIO):
    """MATLAB-compatible text stream that keeps output out of the StringIO buffer."""

    def __init__(self, stream: str) -> None:
        super().__init__()
        self._stream = stream
        self._accumulator = OutputAccumulator(temp_file_prefix="apollo-matlab-output-")
        self._lock = threading.Lock()
        self._rendered: str | None = None

    def write(self, value: str) -> int:
        if not isinstance(value, str):
            raise TypeError("MATLAB output stream expects text")
        with self._lock:
            if self._rendered is not None:
                raise RuntimeError("MATLAB output arrived after capture finished")
            self._accumulator.append(value.encode("utf-8"))
        return len(value)

    def flush(self) -> None:
        return None

    def getvalue(self) -> str:
        """Expose the bounded rendering without materializing an unbounded parent buffer."""

        return self.render()

    def render(self) -> str:
        with self._lock:
            if self._rendered is not None:
                return self._rendered
            snapshot = self._accumulator.finish()
            result = snapshot.truncation
            self._rendered = (
                format_truncated_output(self._stream, result, None)
                if result.truncated
                else result.content
            )
            self._accumulator.discard()
            return self._rendered


class MatlabExecuteTool:
    """Own one lazy serialized MATLAB Engine and execute model-authored code."""

    def __init__(
        self,
        *,
        engine: Any | None = None,
        engine_factory: Callable[[float], Any] | None = None,
        working_directory: Path | None = None,
        startup_paths: Sequence[Path] = (),
        startup_timeout_s: float = _DEFAULT_STARTUP_TIMEOUT_S,
        default_timeout_s: float = _DEFAULT_EVALUATION_TIMEOUT_S,
    ) -> None:
        self._startup_timeout_s = _positive_timeout(startup_timeout_s, "startup_timeout_s")
        self._default_timeout_s = _positive_timeout(default_timeout_s, "default_timeout_s")
        self._working_directory = (
            None if working_directory is None else Path(working_directory).resolve()
        )
        if self._working_directory is not None and not self._working_directory.is_dir():
            raise ValueError("MATLAB working_directory must be an existing directory")
        self._startup_paths = tuple(Path(path).resolve() for path in startup_paths)
        missing = [str(path) for path in self._startup_paths if not path.is_dir()]
        if missing:
            raise ValueError(f"MATLAB startup paths must be directories: {missing}")
        self._engine = engine
        self._engine_factory = engine_factory or _start_engine
        self._configured = False
        self._closed = False
        self._lock = threading.Lock()
        self.revision: str | None = None

    def execute(self, request: ToolRequest, context: ExecutionContext) -> ToolResponse:
        """Evaluate one schema-shaped request and return a bounded canonical response."""

        if not isinstance(request, ToolRequest):
            raise TypeError("MatlabExecuteTool.execute expects ToolRequest")
        if not isinstance(context, ExecutionContext):
            raise TypeError("MatlabExecuteTool.execute expects ExecutionContext")
        if request.tool_id != MATLAB_EXECUTE_TOOL_ID:
            return _response(
                request,
                stderr="MATLAB executor received another tool id",
                exit_code=2,
            )
        problem = _arguments_problem(request.arguments)
        if problem is not None:
            return _response(request, stderr=problem, exit_code=2)
        if self._closed:
            return _response(request, stderr="MATLAB Engine executor is closed", exit_code=1)

        code = request.arguments["code"]
        requested_timeout = request.arguments.get("timeout")
        effective_timeout = context.effective_timeout_s(requested_timeout)
        if effective_timeout is None:
            effective_timeout = self._default_timeout_s
        deadline = time.monotonic() + effective_timeout
        stdout = _BoundedTextSink("MATLAB stdout")
        stderr = _BoundedTextSink("MATLAB stderr")
        try:
            with self._lock:
                self._ensure_engine(deadline=deadline)
                future = self._engine.eval(
                    code,
                    nargout=0,
                    stdout=stdout,
                    stderr=stderr,
                    background=True,
                )
                try:
                    _await_future(future, deadline=deadline, phase="MATLAB execution")
                except TimeoutError:
                    self._invalidate_engine()
                    raise
        except Exception as exc:  # MATLAB vendor exceptions do not share one stable base class
            diagnostic = stderr.render().strip()
            message = f"{type(exc).__name__}: {exc}"
            if diagnostic:
                message = f"{diagnostic}\n{message}"
            exit_code = 124 if isinstance(exc, TimeoutError) else 1
            return _response(request, stdout=stdout.render(), stderr=message, exit_code=exit_code)
        return _response(
            request,
            stdout=stdout.render(),
            stderr=stderr.render(),
            exit_code=0,
        )

    def _ensure_engine(self, *, deadline: float) -> None:
        if self._configured:
            return
        if self._engine is None:
            startup_timeout = min(
                _remaining(deadline, "MATLAB Engine startup"), self._startup_timeout_s
            )
            self._engine = self._engine_factory(startup_timeout)
        try:
            if self._working_directory is not None:
                _await_future(
                    self._engine.cd(str(self._working_directory), nargout=0, background=True),
                    deadline=deadline,
                    phase="MATLAB working-directory setup",
                )
            for path in self._startup_paths:
                _await_future(
                    self._engine.addpath(str(path), nargout=0, background=True),
                    deadline=deadline,
                    phase="MATLAB path setup",
                )
            revision = _await_future(
                self._engine.version(nargout=1, background=True),
                deadline=deadline,
                phase="MATLAB version probe",
            )
            if not isinstance(revision, str) or not revision.strip():
                raise RuntimeError("MATLAB Engine returned no version")
            self.revision = revision.strip()
            self._configured = True
        except Exception:
            self._invalidate_engine()
            raise

    def _invalidate_engine(self) -> None:
        engine, self._engine = self._engine, None
        self._configured = False
        self.revision = None
        if engine is not None:
            engine.quit()

    def close(self) -> None:
        if self._closed:
            return
        with self._lock:
            self._invalidate_engine()
            self._closed = True


def _arguments_problem(arguments: dict[str, Any]) -> str | None:
    unknown = sorted(set(arguments) - {"code", "timeout"})
    if unknown:
        return f"MATLAB arguments contain unknown fields: {unknown}"
    code = arguments.get("code")
    if not isinstance(code, str) or not code.strip():
        return "MATLAB code must be a non-empty string"
    if len(code.encode("utf-8")) > _MAX_CODE_BYTES:
        return f"MATLAB code exceeds the {_MAX_CODE_BYTES}-byte limit"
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


def _positive_timeout(value: object, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ValueError(f"{name} must be a finite positive number")
    return float(value)


def _start_engine(timeout_s: float) -> Any:
    try:
        import matlab.engine  # type: ignore[import-not-found]
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "MATLAB Engine for Python is not installed; install the package matching "
            "the local MATLAB release"
        ) from exc
    try:
        return _await_future(
            matlab.engine.start_matlab("-nodesktop", background=True),
            deadline=time.monotonic() + timeout_s,
            phase="MATLAB Engine startup",
        )
    except Exception as exc:
        if isinstance(exc, TimeoutError):
            raise TimeoutError(f"MATLAB Engine startup exceeded {timeout_s:g} seconds") from exc
        raise RuntimeError(f"MATLAB Engine failed to start: {exc}") from exc


def _await_future(future: Any, *, deadline: float, phase: str) -> Any:
    try:
        return future.result(timeout=_remaining(deadline, phase))
    except Exception as exc:
        if exc.__class__.__name__ != "TimeoutError":
            raise
        future.cancel()
        raise TimeoutError(f"{phase} exceeded the tool-call timeout") from exc


def _remaining(deadline: float, phase: str) -> float:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError(f"{phase} exceeded the tool-call timeout")
    return remaining


__all__ = ["MATLAB_EXECUTE_SPEC", "MATLAB_EXECUTE_TOOL_ID", "MatlabExecuteTool"]
