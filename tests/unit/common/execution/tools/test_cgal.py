"""Model-callable CGAL adapter contract and process-boundary tests."""

from __future__ import annotations

import hashlib
import json
import os
import signal
import subprocess
from pathlib import Path
from unittest.mock import Mock

import pytest

from alphaapollo.domains.math.tools import cgal
from alphaapollo.domains.math.tools.cgal import (
    CGAL_SURFACE_REMESH_TOOL_ID,
    CgalSurfaceRemeshTool,
    receipt_path_for,
)
from alphaapollo.tool_execution.tools import ExecutionContext, ToolRequest


def _request(**updates: object) -> ToolRequest:
    arguments: dict[str, object] = {
        "input_mesh": "incumbent.ply",
        "output_mesh": "candidate.ply",
        "face_budget": 50_000,
        "focus": "quality",
        "batch_faces": 300,
        "target_edge_scale": 0.82,
        "placement_policy": "bounded_normal_change",
    }
    arguments.update(updates)
    return ToolRequest(
        call_id="cgal-call-1",
        tool_id=CGAL_SURFACE_REMESH_TOOL_ID,
        arguments=arguments,
        source="test",
    )


def _install_fake_podman(tmp_path: Path, monkeypatch, *, sleep_s: float = 0.0) -> None:
    binary = tmp_path / "bin" / "podman"
    binary.parent.mkdir()
    binary.write_text(
        f"""#!/usr/bin/env python3
import json
import pathlib
import sys
import time

if len(sys.argv) > 1 and sys.argv[1] == "rm":
    raise SystemExit(0)
request = json.load(sys.stdin)
time.sleep({sleep_s!r})
volume = sys.argv[sys.argv.index("--volume") + 1]
workspace = pathlib.Path(volume.split(":/work", 1)[0])
output = workspace / request["output_path"].removeprefix("/work/")
output.write_bytes(b"agent-generated-cgal-mesh")
print(json.dumps({{
    "status": "COMPLETED",
    "engine_version": "CGAL 6.1.1",
    "metrics": {{"faces": request["face_budget"], "bad_triangles": 7}},
    "hotspots": [],
    "donors": [],
}}))
""",
        encoding="utf-8",
    )
    binary.chmod(0o755)
    monkeypatch.setenv("PATH", f"{binary.parent}{os.pathsep}{os.environ['PATH']}")


def test_cgal_tool_writes_digest_bound_candidate_and_receipt(
    tmp_path: Path,
    monkeypatch,
) -> None:
    _install_fake_podman(tmp_path, monkeypatch)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    incumbent = workspace / "incumbent.ply"
    incumbent.write_bytes(b"trusted-incumbent")
    tool = CgalSurfaceRemeshTool(working_directory=workspace)

    response = tool.execute(
        _request(),
        ExecutionContext(session_id="session", timeout_s=5),
    )

    assert response.exit_code == 0
    candidate = workspace / "candidate.ply"
    digest = hashlib.sha256(candidate.read_bytes()).hexdigest()
    receipt = json.loads(receipt_path_for(candidate).read_text(encoding="utf-8"))
    assert receipt["tool_id"] == CGAL_SURFACE_REMESH_TOOL_ID
    assert receipt["output_sha256"] == digest
    assert receipt["controls"]["batch_faces"] == 300
    assert json.loads(response.stdout)["output_sha256"] == digest


def test_cgal_tool_rejects_workspace_escape_before_starting_podman(
    tmp_path: Path,
    monkeypatch,
) -> None:
    _install_fake_podman(tmp_path, monkeypatch)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "incumbent.ply").write_bytes(b"mesh")
    tool = CgalSurfaceRemeshTool(working_directory=workspace)

    response = tool.execute(
        _request(output_mesh="../candidate.ply"),
        ExecutionContext(session_id="session", timeout_s=5),
    )

    assert response.exit_code == 2
    assert "inside the workspace" in response.stderr
    assert not (tmp_path / "candidate.ply").exists()


def test_cgal_tool_timeout_removes_partial_outputs(tmp_path: Path, monkeypatch) -> None:
    _install_fake_podman(tmp_path, monkeypatch, sleep_s=1.0)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "incumbent.ply").write_bytes(b"mesh")
    tool = CgalSurfaceRemeshTool(working_directory=workspace)

    response = tool.execute(
        _request(timeout=0.05),
        ExecutionContext(session_id="session", timeout_s=5),
    )

    assert response.exit_code == 124
    assert "exceeded" in response.stderr
    assert not (workspace / "candidate.ply").exists()
    assert not receipt_path_for(workspace / "candidate.ply").exists()


@pytest.mark.parametrize("failure", ["partial-write", "replace"])
def test_cgal_receipt_publication_failure_removes_partial_candidate(
    tmp_path: Path, monkeypatch, failure
) -> None:
    _install_fake_podman(tmp_path, monkeypatch)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    incumbent = workspace / "incumbent.ply"
    incumbent.write_bytes(b"incumbent mesh")
    candidate = workspace / "candidate.ply"
    receipt = receipt_path_for(candidate)
    other_staging = receipt.with_suffix(f"{receipt.suffix}.part")
    other_staging.write_bytes(b"another attempt's staging evidence")
    original_write = Path.write_text
    original_replace = Path.replace

    def write(path, text, *args, **kwargs):
        if failure == "partial-write" and path.suffix == ".part" and path != other_staging:
            original_write(path, text[:5], *args, **kwargs)
            raise OSError("injected receipt write failure")
        return original_write(path, text, *args, **kwargs)

    def replace(path, target):
        if failure == "replace" and path.suffix == ".part" and path != other_staging:
            raise OSError("injected receipt replacement failure")
        return original_replace(path, target)

    monkeypatch.setattr(Path, "write_text", write)
    monkeypatch.setattr(Path, "replace", replace)
    response = CgalSurfaceRemeshTool(working_directory=workspace).execute(
        _request(), ExecutionContext(session_id="session", timeout_s=5)
    )

    assert response.exit_code == 1
    assert "injected receipt" in response.stderr
    assert incumbent.read_bytes() == b"incumbent mesh"
    assert other_staging.read_bytes() == b"another attempt's staging evidence"
    assert set(workspace.iterdir()) == {incumbent, other_staging}


@pytest.mark.parametrize(
    ("cleanup_error", "reap_error"),
    [
        pytest.param(subprocess.TimeoutExpired("podman rm", 30), None, id="removal-times-out"),
        pytest.param(OSError("cannot start container removal"), None, id="removal-cannot-start"),
        pytest.param(None, subprocess.TimeoutExpired("podman run", 5), id="child-reap-times-out"),
    ],
)
def test_cgal_timeout_survives_cleanup_failure(
    tmp_path: Path, monkeypatch, caplog, cleanup_error, reap_error
) -> None:
    incumbent = tmp_path / "incumbent.ply"
    incumbent.write_bytes(b"mesh")
    candidate = tmp_path / "candidate.ply"
    receipt = receipt_path_for(candidate)
    tool = CgalSurfaceRemeshTool(working_directory=tmp_path)
    child = Mock(spec=subprocess.Popen)

    def write_partial_outputs_then_timeout(_request, *, timeout):
        candidate.write_bytes(b"partial mesh")
        receipt.write_bytes(b"partial receipt")
        raise subprocess.TimeoutExpired("podman run", timeout)

    child.communicate.side_effect = write_partial_outputs_then_timeout
    child.wait.side_effect = reap_error
    remove = Mock(side_effect=cleanup_error)
    stop = Mock()
    monkeypatch.setattr(cgal.shutil, "which", lambda _name: "/fixture/podman")
    monkeypatch.setattr(cgal.subprocess, "Popen", Mock(return_value=child))
    monkeypatch.setattr(cgal.subprocess, "run", remove)
    monkeypatch.setattr(cgal, "signal_process_group", stop)

    response = tool.execute(
        _request(timeout=0.05),
        ExecutionContext(session_id="session", timeout_s=5),
    )

    assert response.exit_code == 124
    assert response.stderr == "CGAL tool exceeded 0.05s"
    stop.assert_called_once_with(child, signal.SIGKILL)
    remove.assert_called_once()
    assert remove.call_args.args[0][:3] == ("podman", "rm", "--force")
    child.wait.assert_called_once_with(timeout=5)
    assert ("remove timed-out CGAL container" if cleanup_error else "reap CGAL") in caplog.text
    assert not candidate.exists()
    assert not receipt.exists()
    assert incumbent.read_bytes() == b"mesh"
