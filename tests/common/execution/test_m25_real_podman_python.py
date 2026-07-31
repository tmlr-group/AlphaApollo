"""Real-container effect sample for the M2.5 v2 Python compatibility adapter.

Set ``ALPHAAPOLLO_RUN_REAL_PODMAN=1`` on a dedicated rootless-Podman host.
Ordinary CI skips this opt-in evidence test.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess

import pytest

from alphaapollo.common.execution import ToolRequest, ToolResponse
from alphaapollo.common.execution.sandbox.manager import SandboxManager
from alphaapollo.common.execution.sandbox.profiles import PODMAN_DEFAULT
from alphaapollo.common.execution.tools import (
    PythonCompatibilityTool,
    format_tool_response,
)


def _podman(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["podman", *args],
        check=False,
        capture_output=True,
        text=True,
    )


def _require_rootless_podman() -> None:
    if os.environ.get("ALPHAAPOLLO_RUN_REAL_PODMAN") != "1":
        pytest.skip("set ALPHAAPOLLO_RUN_REAL_PODMAN=1 on a dedicated rootless-Podman host")
    if shutil.which("podman") is None:
        pytest.skip("Podman is not installed")
    info = _podman("info", "--format", "{{.Host.Security.Rootless}}")
    if info.returncode != 0:
        pytest.skip(f"Podman is unavailable: {info.stderr.strip()}")
    if info.stdout.strip().lower() != "true":
        pytest.skip("this integration test requires rootless Podman")


def _apollo_containers() -> set[str]:
    result = _podman(
        "ps",
        "-a",
        "--filter",
        "name=apollo_pod_",
        "--format",
        "{{.Names}}",
    )
    assert result.returncode == 0, result.stderr
    return {name for name in result.stdout.splitlines() if name}


def test_real_python_code_to_tool_response_round_trip() -> None:
    """Show tagged-source behavior through a real isolated Python container."""
    _require_rootless_podman()
    containers_before = _apollo_containers()
    request = ToolRequest(
        call_id="m25-python-effect",
        tool_id="python",
        arguments={"code": "answer = sqrt(81) + 33"},
        source="python_code",
    )
    backend = SandboxManager().acquire(
        "podman",
        profile=PODMAN_DEFAULT,
        network=False,
        tool_id=request.tool_id,
    )
    try:
        record = PythonCompatibilityTool().execute(backend, request)
    finally:
        backend.release()

    response = ToolResponse(
        call_id=request.call_id,
        tool_id=request.tool_id,
        stdout=record.stdout,
        stderr=record.stderr,
        exit_code=record.exit_code,
        artifacts=tuple(record.artifacts),
    )
    observation = format_tool_response(response)
    payload = json.loads(
        observation.removeprefix("<tool_response>\n").removesuffix("\n</tool_response>")
    )

    print("\nM2.5 model action: <python_code>answer = sqrt(81) + 33</python_code>")
    print("M2.5 sandbox record:", record.model_dump_json())
    print("M2.5 model observation:", observation)

    assert record.tool_id == "python"
    assert record.exit_code == 0
    assert record.stdout == "42.0\n"
    assert record.stderr == ""
    assert payload == {
        "ok": True,
        "call_id": "m25-python-effect",
        "tool_id": "python",
        "stdout": "42.0\n",
        "stderr": "",
        "exit_code": 0,
        "artifacts": [],
    }
    assert _apollo_containers() == containers_before
