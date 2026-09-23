"""Model-callable CGAL adapter contract and process-boundary tests."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from alphaapollo.common.execution.tools import ExecutionContext, ToolRequest
from alphaapollo.common.execution.tools.cgal import (
    CGAL_SURFACE_REMESH_TOOL_ID,
    CgalSurfaceRemeshTool,
    receipt_path_for,
)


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
