"""Generic SageMath tool contract and owned-process tests."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from alphaapollo.domains.math.tools.sage import (
    SAGE_EXECUTE_SPEC,
    SAGE_EXECUTE_TOOL_ID,
    SageExecuteTool,
)
from alphaapollo.tool_execution import ExecutionContext, ToolRequest
from alphaapollo.tool_execution.tools import ToolCatalog, ToolError


def _request(**arguments: Any) -> ToolRequest:
    return ToolRequest(
        call_id="sage-call",
        tool_id=SAGE_EXECUTE_TOOL_ID,
        arguments=arguments,
    )


def test_sage_spec_is_generic_model_visible_and_strict() -> None:
    assert SAGE_EXECUTE_SPEC.tool_id == "sage_execute"
    schema = SAGE_EXECUTE_SPEC.to_openai_tool()["function"]["parameters"]
    assert schema["required"] == ["code"]
    assert schema["additionalProperties"] is False

    catalog = ToolCatalog((SAGE_EXECUTE_SPEC,))
    assert catalog.resolve(_request(code="print(42)")) is SAGE_EXECUTE_SPEC
    invalid = catalog.resolve(_request(code="print(42)", invented=True))
    assert isinstance(invalid, ToolError)
    assert invalid.code == "invalid_arguments"


def test_sage_execute_probes_version_and_runs_in_task_workspace(tmp_path: Path) -> None:
    tool = SageExecuteTool(sage_command=sys.executable, working_directory=tmp_path)
    context = ExecutionContext(session_id="sage-test", timeout_s=10.0)

    first = tool.execute(_request(code="import os; print(os.getcwd())", timeout=4.0), context)
    second = tool.execute(_request(code="print(43)"), context)

    assert first.exit_code == second.exit_code == 0
    assert first.stdout.strip() == str(tmp_path.resolve())
    assert second.stdout == "43\n"
    assert tool.revision is not None and tool.revision.startswith("Python")

    tool.close()
    closed = tool.execute(_request(code="print(44)"), context)
    assert closed.exit_code == 1


def test_sage_execute_reports_unavailable_timeout_and_bounds_output() -> None:
    context = ExecutionContext(session_id="sage-test", timeout_s=2.0)

    unavailable = SageExecuteTool(sage_command="missing-sage-alphaapollo").execute(
        _request(code="print(1)"), context
    )
    assert unavailable.exit_code == 127
    assert "not found" in unavailable.stderr

    timed_out = SageExecuteTool(sage_command=sys.executable).execute(
        _request(
            code="import time; print('partial', flush=True); time.sleep(10)",
            timeout=0.1,
        ),
        context,
    )
    assert timed_out.exit_code == 124
    assert timed_out.stdout == "partial\n"
    assert "exceeded" in timed_out.stderr

    bounded = SageExecuteTool(sage_command=sys.executable).execute(
        _request(code="print('x' * (5 * 1024 * 1024))"),
        context,
    )
    assert bounded.exit_code == 0
    assert len(bounded.stdout.encode("utf-8")) < 52 * 1024
    assert "truncated" in bounded.stdout


@pytest.mark.skipif(os.name == "nt", reason="POSIX process-group ownership")
def test_sage_timeout_kills_spawned_descendants(tmp_path: Path) -> None:
    child_pid = tmp_path / "child.pid"
    code = (
        "import pathlib, subprocess, sys, time; "
        "child=subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
        f"pathlib.Path({str(child_pid)!r}).write_text(str(child.pid)); "
        "time.sleep(60)"
    )

    response = SageExecuteTool(sage_command=sys.executable, working_directory=tmp_path).execute(
        _request(code=code, timeout=0.5),
        ExecutionContext(session_id="sage-tree-test", timeout_s=2.0),
    )

    assert response.exit_code == 124
    pid = int(child_pid.read_text())
    deadline = time.monotonic() + 2.0
    while _process_exists(pid) and time.monotonic() < deadline:
        time.sleep(0.02)
    assert not _process_exists(pid)


@pytest.mark.skipif(os.name == "nt", reason="POSIX executable fixture")
def test_sage_uses_one_deadline_for_version_and_execution(tmp_path: Path) -> None:
    executable = tmp_path / "slow-sage"
    executable.write_text(
        "#!/bin/sh\n"
        "sleep 0.06\n"
        'if [ "$1" = "--version" ]; then echo \'SageMath 10.test\'; exit 0; fi\n'
        "sleep 0.06\n",
        encoding="utf-8",
    )
    executable.chmod(0o755)
    tool = SageExecuteTool(sage_command=executable)

    started = time.monotonic()
    response = tool.execute(
        _request(code="print(1)", timeout=0.1),
        ExecutionContext(session_id="sage-deadline-test", timeout_s=1.0),
    )

    assert response.exit_code == 124
    assert time.monotonic() - started < 0.17


@pytest.mark.skipif(os.name == "nt", reason="POSIX permissions")
def test_sage_execute_unreadable_path_dir_still_reports_not_found(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        pytest.skip("root bypasses directory mode 000 permission checks")
    blocked = tmp_path / "blocked-bin"
    blocked.mkdir()
    blocked.chmod(0o000)
    non_exec_dir = tmp_path / "readable-bin"
    non_exec_dir.mkdir()
    non_exec = non_exec_dir / "non-exec-sage"
    non_exec.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    non_exec.chmod(0o644)
    context = ExecutionContext(session_id="sage-path-test", timeout_s=2.0)
    try:
        monkeypatch.setenv(
            "PATH",
            os.pathsep.join([str(blocked), str(non_exec_dir), os.environ.get("PATH", "")]),
        )
        missing = SageExecuteTool(sage_command="missing-sage-alphaapollo").execute(
            _request(code="print(1)"), context
        )
        assert missing.exit_code == 127
        assert "not found" in missing.stderr

        denied_explicit = SageExecuteTool(sage_command=non_exec).execute(
            _request(code="print(1)"), context
        )
        assert denied_explicit.exit_code == 1
        assert "failed to start" in denied_explicit.stderr

        denied_on_path = SageExecuteTool(sage_command="non-exec-sage").execute(
            _request(code="print(1)"), context
        )
        assert denied_on_path.exit_code == 1
        assert "failed to start" in denied_on_path.stderr
    finally:
        blocked.chmod(0o700)


def _process_exists(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True
