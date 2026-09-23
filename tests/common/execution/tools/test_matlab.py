"""Generic MATLAB tool contract and lifecycle tests."""

from __future__ import annotations

import io
import time
from pathlib import Path
from typing import Any

from alphaapollo.common.execution import ExecutionContext, ToolRequest
from alphaapollo.common.execution.tools import ToolCatalog, ToolError
from alphaapollo.common.execution.tools.matlab import (
    MATLAB_EXECUTE_SPEC,
    MATLAB_EXECUTE_TOOL_ID,
    MatlabExecuteTool,
    _BoundedTextSink,
)


class _Future:
    def __init__(
        self,
        value: Any = None,
        *,
        error: Exception | None = None,
        delay_s: float = 0.0,
    ) -> None:
        self.value = value
        self.error = error
        self.delay_s = delay_s
        self.cancelled = False
        self.timeout: float | None = None

    def result(self, *, timeout: float) -> Any:
        self.timeout = timeout
        if self.delay_s > timeout:
            time.sleep(timeout)
            raise TimeoutError("late")
        time.sleep(self.delay_s)
        if self.error is not None:
            raise self.error
        return self.value

    def cancel(self) -> None:
        self.cancelled = True


class _Engine:
    def __init__(self) -> None:
        self.cwd: str | None = None
        self.paths: list[str] = []
        self.codes: list[str] = []
        self.closed = False
        self.future = _Future()
        self.setup_delay_s = 0.0
        self.output = "answer = 42\n"

    def cd(self, path: str, *, nargout: int, background: bool) -> _Future:
        assert nargout == 0 and background is True
        self.cwd = path
        return _Future(delay_s=self.setup_delay_s)

    def addpath(self, path: str, *, nargout: int, background: bool) -> _Future:
        assert nargout == 0 and background is True
        self.paths.append(path)
        return _Future(delay_s=self.setup_delay_s)

    def version(self, *, nargout: int, background: bool) -> _Future:
        assert nargout == 1 and background is True
        return _Future("26.1-test", delay_s=self.setup_delay_s)

    def eval(
        self,
        code: str,
        *,
        nargout: int,
        stdout: Any,
        stderr: Any,
        background: bool,
    ) -> _Future:
        assert nargout == 0 and background is True
        del stderr
        self.codes.append(code)
        stdout.write(self.output)
        return self.future

    def quit(self) -> None:
        self.closed = True


def _request(**arguments: Any) -> ToolRequest:
    return ToolRequest(
        call_id="matlab-call",
        tool_id=MATLAB_EXECUTE_TOOL_ID,
        arguments=arguments,
    )


def test_matlab_spec_is_generic_model_visible_and_strict() -> None:
    assert MATLAB_EXECUTE_SPEC.tool_id == "matlab_execute"
    schema = MATLAB_EXECUTE_SPEC.to_openai_tool()["function"]["parameters"]
    assert schema["required"] == ["code"]
    assert schema["additionalProperties"] is False

    catalog = ToolCatalog((MATLAB_EXECUTE_SPEC,))
    assert catalog.resolve(_request(code="disp(42)")) is MATLAB_EXECUTE_SPEC
    invalid = catalog.resolve(_request(code="disp(42)", invented=True))
    assert isinstance(invalid, ToolError)
    assert invalid.code == "invalid_arguments"


def test_matlab_output_sink_satisfies_the_vendor_stringio_contract() -> None:
    sink = _BoundedTextSink("MATLAB stdout")

    assert isinstance(sink, io.StringIO)
    sink.write("answer = 42\n")
    assert sink.getvalue() == "answer = 42\n"


def test_matlab_execute_uses_one_persistent_engine_and_task_workspace(tmp_path: Path) -> None:
    engine = _Engine()
    resources = tmp_path / "matlab"
    resources.mkdir()
    tool = MatlabExecuteTool(
        engine=engine,
        working_directory=tmp_path,
        startup_paths=(resources,),
    )
    context = ExecutionContext(session_id="matlab-test", timeout_s=10.0)

    first = tool.execute(_request(code="disp(42)", timeout=4.0), context)
    second = tool.execute(_request(code="disp(43)"), context)

    assert first.exit_code == second.exit_code == 0
    assert first.stdout == "answer = 42\n"
    assert engine.cwd == str(tmp_path.resolve())
    assert engine.paths == [str(resources.resolve())]
    assert engine.codes == ["disp(42)", "disp(43)"]
    assert tool.revision == "26.1-test"
    assert first.tool_id == "matlab_execute"

    tool.close()
    tool.close()
    assert engine.closed is True


def test_matlab_execute_bounds_output_and_rejects_invalid_requests() -> None:
    engine = _Engine()
    engine.output = "x" * (60 * 1024)
    tool = MatlabExecuteTool(engine=engine)
    context = ExecutionContext(session_id="matlab-test")

    invalid = tool.execute(_request(code=""), context)
    bounded = tool.execute(_request(code="disp('large')"), context)

    assert invalid.exit_code == 2
    assert "non-empty" in invalid.stderr
    assert bounded.exit_code == 0
    assert len(bounded.stdout.encode("utf-8")) < 52 * 1024
    assert "truncated" in bounded.stdout


def test_matlab_timeout_cancels_and_invalidates_the_engine() -> None:
    engine = _Engine()
    engine.future = _Future(error=TimeoutError("late"))
    tool = MatlabExecuteTool(engine=engine)

    response = tool.execute(
        _request(code="pause(10)", timeout=0.1),
        ExecutionContext(session_id="matlab-test", timeout_s=2.0),
    )

    assert response.exit_code == 124
    assert "exceeded" in response.stderr
    assert engine.future.cancelled is True
    assert engine.closed is True
    assert tool.revision is None


def test_matlab_uses_one_deadline_across_setup_phases(tmp_path: Path) -> None:
    engine = _Engine()
    engine.setup_delay_s = 0.04
    resources = tmp_path / "matlab"
    resources.mkdir()
    tool = MatlabExecuteTool(
        engine=engine,
        working_directory=tmp_path,
        startup_paths=(resources,),
    )

    started = time.monotonic()
    response = tool.execute(
        _request(code="disp(1)", timeout=0.09),
        ExecutionContext(session_id="matlab-test", timeout_s=1.0),
    )

    assert response.exit_code == 124
    assert time.monotonic() - started < 0.16
    assert engine.closed is True


def test_matlab_startup_and_license_failures_are_explicit() -> None:
    def unavailable(_timeout_s: float) -> Any:
        raise RuntimeError("License Error: Licensing shutdown")

    tool = MatlabExecuteTool(engine_factory=unavailable)
    response = tool.execute(
        _request(code="disp(1)"),
        ExecutionContext(session_id="matlab-test", timeout_s=5.0),
    )

    assert response.exit_code == 1
    assert "License Error: Licensing shutdown" in response.stderr
