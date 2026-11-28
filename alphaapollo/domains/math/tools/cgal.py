# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Optional model-callable CGAL surface-remeshing tool.

The public surface is task-neutral: a caller selects one workspace mesh, one
workspace output, and bounded remeshing controls.  The tool owns Podman process
lifecycle, path confinement, output limits, and a digest-bound receipt.  A task
Verifier remains responsible for independently scoring the produced mesh.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import shutil
import signal
import subprocess
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, BinaryIO

from alphacore.execution.process_group import signal_process_group

from alphaapollo.tool_execution.tools.base import (
    ExecutionContext,
    ToolRequest,
    ToolResponse,
    ToolSpec,
)

logger = logging.getLogger(__name__)

CGAL_SURFACE_REMESH_TOOL_ID = "cgal_surface_remesh"
DEFAULT_CGAL_IMAGE = "alphaapollo-cgal-remesh:6.1.1"

CGAL_SURFACE_REMESH_SPEC = ToolSpec(
    tool_id=CGAL_SURFACE_REMESH_TOOL_ID,
    description=(
        "Use only to simplify or locally remesh an existing .ply/.off surface mesh in the "
        "external Agent workspace. Requires rootless Podman and the prebuilt "
        "alphaapollo-cgal-remesh:6.1.1 image. Each call starts a networkless container; outputs "
        "persist in the Agent workspace but are not visible to python_execute. "
        "Stdout returns a digest-bound receipt "
        "and preview metrics; only the Verifier scores or accepts the mesh. Example: remesh "
        "incumbent.ply to a fresh candidate-r1.ply so the champion is preserved."
    ),
    parameters={
        "type": "object",
        "properties": {
            "input_mesh": {
                "type": "string",
                "description": (
                    "Existing .ply or .off path relative to the external Agent workspace"
                ),
            },
            "output_mesh": {
                "type": "string",
                "description": (
                    "Distinct workspace-relative .ply or .off output. Any existing output and "
                    "adjacent receipt are replaced, so use a fresh name to preserve a champion"
                ),
            },
            "face_budget": {
                "type": "integer",
                "minimum": 100,
                "maximum": 1_000_000,
                "description": (
                    "Target output face count for simplification and remeshing; the Verifier "
                    "must independently check the exact final count"
                ),
            },
            "focus": {
                "type": "string",
                "enum": ["quality", "head", "front", "silhouette", "max_error"],
                "description": (
                    "Coordinate/quality-based region: quality selects faces below 18 degrees; "
                    "head the upper 32% of z; front the lower 35% of y; silhouette the outer "
                    "18% of x; max_error the upper 55% of z (a heuristic, not a measured "
                    "maximum-error locator)"
                ),
            },
            "batch_faces": {
                "type": "integer",
                "minimum": 100,
                "maximum": 4_000,
                "description": (
                    "Maximum selected faces for local remeshing/projection; not the output "
                    "face count or a bound on every mesh operation"
                ),
            },
            "target_edge_scale": {
                "type": "number",
                "minimum": 0.45,
                "maximum": 0.95,
                "description": (
                    "Multiplier on current average edge length; smaller values request finer "
                    "local edges"
                ),
            },
            "placement_policy": {
                "type": "string",
                "enum": ["lindstrom_turk", "bounded_normal_change"],
                "description": (
                    "Simplification placement rule; bounded_normal_change additionally limits "
                    "normal changes"
                ),
            },
            "timeout": {
                "type": "number",
                "exclusiveMinimum": 0,
                "description": "Optional timeout in seconds; it may only shorten the system limit",
            },
        },
        "required": [
            "input_mesh",
            "output_mesh",
            "face_budget",
            "focus",
            "batch_faces",
            "target_edge_scale",
            "placement_policy",
        ],
        "additionalProperties": False,
    },
    source="CGAL 6.1.1 isolated executable",
    adaptations=("Runs a separately built GPL executable through a bounded JSON/Podman boundary.",),
)

_DEFAULT_TIMEOUT_S = 600.0
_PROCESS_REAP_TIMEOUT_S = 5.0
_MAX_MESH_BYTES = 512 * 1024 * 1024
_MAX_PROCESS_OUTPUT_BYTES = 64 * 1024
_MESH_SUFFIXES = frozenset({".off", ".ply"})
_FOCUS_VALUES = frozenset({"quality", "head", "front", "silhouette", "max_error"})
_PLACEMENT_POLICIES = frozenset({"lindstrom_turk", "bounded_normal_change"})


class CgalSurfaceRemeshTool:
    """Execute one isolated CGAL remesh against files in an Agent workspace."""

    def __init__(
        self,
        *,
        working_directory: Path,
        image: str = DEFAULT_CGAL_IMAGE,
        default_timeout_s: float = _DEFAULT_TIMEOUT_S,
    ) -> None:
        self._workspace = Path(working_directory).resolve()
        if not self._workspace.is_dir():
            raise ValueError("CGAL working_directory must be an existing directory")
        if not isinstance(image, str) or not image.strip():
            raise ValueError("CGAL image must be a non-empty string")
        self._image = image.strip()
        self._default_timeout_s = _positive_number(default_timeout_s, "default_timeout_s")

    def execute(self, request: ToolRequest, context: ExecutionContext) -> ToolResponse:
        """Validate, execute, and return one digest-bound remeshing preview."""

        if request.tool_id != CGAL_SURFACE_REMESH_TOOL_ID:
            return _response(request, stderr="CGAL executor received another tool id", exit_code=2)
        problem = _arguments_problem(request.arguments)
        if problem is not None:
            return _response(request, stderr=problem, exit_code=2)
        try:
            input_path = self._input_path(request.arguments["input_mesh"])
            output_path = self._output_path(request.arguments["output_mesh"])
        except (OSError, ValueError) as exc:
            return _response(request, stderr=str(exc), exit_code=2)
        if input_path == output_path:
            return _response(
                request,
                stderr="CGAL output_mesh must differ from input_mesh",
                exit_code=2,
            )
        receipt_path = receipt_path_for(output_path)
        output_path.unlink(missing_ok=True)
        receipt_path.unlink(missing_ok=True)
        timeout = context.effective_timeout_s(request.arguments.get("timeout"))
        if timeout is None:
            timeout = self._default_timeout_s
        protocol = {
            "action": "rebalance",
            "reference_path": self._tool_path(input_path),
            "input_path": self._tool_path(input_path),
            "output_path": self._tool_path(output_path),
            "face_budget": request.arguments["face_budget"],
            "focus": request.arguments["focus"],
            "batch_faces": request.arguments["batch_faces"],
            "target_edge_scale": request.arguments["target_edge_scale"],
            "placement_policy": request.arguments["placement_policy"],
        }
        try:
            result = self._run(protocol, timeout_s=timeout)
            if not output_path.is_file():
                raise RuntimeError("CGAL reported success without writing output_mesh")
            if output_path.stat().st_size > _MAX_MESH_BYTES:
                raise RuntimeError(f"CGAL output mesh exceeds {_MAX_MESH_BYTES} bytes")
            digest = _sha256(output_path)
            receipt = {
                "schema_version": 1,
                "tool_id": CGAL_SURFACE_REMESH_TOOL_ID,
                "engine_version": result.get("engine_version"),
                "input_mesh": request.arguments["input_mesh"],
                "input_sha256": _sha256(input_path),
                "output_mesh": request.arguments["output_mesh"],
                "output_sha256": digest,
                "controls": {
                    name: request.arguments[name]
                    for name in (
                        "face_budget",
                        "focus",
                        "batch_faces",
                        "target_edge_scale",
                        "placement_policy",
                    )
                },
                "preview_metrics": result.get("metrics"),
            }
            _write_json(receipt_path, receipt)
            result["output_mesh"] = request.arguments["output_mesh"]
            result["output_sha256"] = digest
            result["receipt"] = str(receipt_path.relative_to(self._workspace))
            return _response(request, stdout=json.dumps(result, sort_keys=True), exit_code=0)
        except TimeoutError as exc:
            output_path.unlink(missing_ok=True)
            receipt_path.unlink(missing_ok=True)
            return _response(request, stderr=str(exc), exit_code=124)
        except (OSError, RuntimeError, ValueError) as exc:
            output_path.unlink(missing_ok=True)
            receipt_path.unlink(missing_ok=True)
            return _response(request, stderr=str(exc), exit_code=1)

    def _run(self, protocol: dict[str, Any], *, timeout_s: float) -> dict[str, Any]:
        if shutil.which("podman") is None:
            raise RuntimeError("podman is required for cgal_surface_remesh")
        name = f"alphaapollo-cgal-agent-{uuid.uuid4().hex[:12]}"
        argv = (
            "podman",
            "run",
            "--rm",
            "--name",
            name,
            "--interactive",
            "--network=none",
            "--read-only",
            "--security-opt=no-new-privileges",
            "--pids-limit=64",
            "--userns=keep-id",
            "--user",
            f"{os.getuid()}:{os.getgid()}",
            "--volume",
            f"{self._workspace}:/work:Z",
            self._image,
        )
        started = time.monotonic()
        with tempfile.TemporaryFile() as stdout, tempfile.TemporaryFile() as stderr:
            process = subprocess.Popen(  # noqa: S603 - fixed argv, no shell
                argv,
                stdin=subprocess.PIPE,
                stdout=stdout,
                stderr=stderr,
                text=True,
                start_new_session=True,
            )
            try:
                process.communicate(json.dumps(protocol), timeout=timeout_s)
            except subprocess.TimeoutExpired as exc:
                signal_process_group(process, signal.SIGKILL)
                try:
                    self._remove_container(name)
                except (OSError, subprocess.TimeoutExpired):
                    logger.warning(
                        "Could not remove timed-out CGAL container %s", name, exc_info=True
                    )
                try:
                    process.wait(timeout=_PROCESS_REAP_TIMEOUT_S)
                except (OSError, subprocess.TimeoutExpired):
                    logger.warning(
                        "Could not reap CGAL child for container %s", name, exc_info=True
                    )
                raise TimeoutError(f"CGAL tool exceeded {timeout_s:g}s") from exc
            if process.returncode != 0:
                diagnostic = _read_bounded(stderr) or _read_bounded(stdout)
                raise RuntimeError(
                    f"CGAL tool exited with code {process.returncode}: "
                    f"{diagnostic or 'no diagnostic output'}"
                )
            raw = _read_bounded(stdout, reject_oversize=True)
        if time.monotonic() - started > timeout_s + 1.0:
            raise TimeoutError(f"CGAL tool exceeded {timeout_s:g}s")
        try:
            result = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise RuntimeError("CGAL tool returned malformed JSON") from exc
        if not isinstance(result, dict) or result.get("status") != "COMPLETED":
            raise RuntimeError("CGAL tool did not return one completed result")
        return result

    @staticmethod
    def _remove_container(name: str) -> None:
        subprocess.run(  # noqa: S603 - fixed cleanup command
            ("podman", "rm", "--force", name),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
            timeout=30,
        )

    def _input_path(self, value: object) -> Path:
        path = self._workspace_path(value, "input_mesh")
        if not path.is_file():
            raise ValueError("CGAL input_mesh must be an existing file")
        if path.suffix.lower() not in _MESH_SUFFIXES:
            raise ValueError("CGAL input_mesh must use .ply or .off")
        if path.stat().st_size > _MAX_MESH_BYTES:
            raise ValueError(f"CGAL input_mesh exceeds {_MAX_MESH_BYTES} bytes")
        return path

    def _output_path(self, value: object) -> Path:
        path = self._workspace_path(value, "output_mesh", require_existing=False)
        if path.suffix.lower() not in _MESH_SUFFIXES:
            raise ValueError("CGAL output_mesh must use .ply or .off")
        if not path.parent.is_dir():
            raise ValueError("CGAL output_mesh parent directory must already exist")
        return path

    def _workspace_path(
        self,
        value: object,
        name: str,
        *,
        require_existing: bool = True,
    ) -> Path:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"CGAL {name} must be a non-empty relative path")
        relative = Path(value)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"CGAL {name} must stay inside the workspace")
        path = (self._workspace / relative).resolve(strict=require_existing)
        if path != self._workspace and self._workspace not in path.parents:
            raise ValueError(f"CGAL {name} escapes the workspace")
        return path

    def _tool_path(self, path: Path) -> str:
        return f"/work/{path.relative_to(self._workspace).as_posix()}"


def receipt_path_for(output_mesh: Path) -> Path:
    """Return the adjacent receipt written for one generated mesh."""

    return output_mesh.with_name(f"{output_mesh.name}.cgal.json")


def _arguments_problem(arguments: dict[str, Any]) -> str | None:
    required = {
        "input_mesh",
        "output_mesh",
        "face_budget",
        "focus",
        "batch_faces",
        "target_edge_scale",
        "placement_policy",
    }
    unknown = sorted(set(arguments) - required - {"timeout"})
    missing = sorted(required - set(arguments))
    if unknown:
        return f"CGAL arguments contain unknown fields: {unknown}"
    if missing:
        return f"CGAL arguments are missing required fields: {missing}"
    for name in ("input_mesh", "output_mesh"):
        if not isinstance(arguments[name], str) or not arguments[name].strip():
            return f"CGAL {name} must be a non-empty string"
    face_budget = arguments["face_budget"]
    if (
        isinstance(face_budget, bool)
        or not isinstance(face_budget, int)
        or not 100 <= face_budget <= 1_000_000
    ):
        return "CGAL face_budget must be an integer from 100 to 1000000"
    batch_faces = arguments["batch_faces"]
    if (
        isinstance(batch_faces, bool)
        or not isinstance(batch_faces, int)
        or not 100 <= batch_faces <= 4_000
    ):
        return "CGAL batch_faces must be an integer from 100 to 4000"
    scale = arguments["target_edge_scale"]
    if (
        isinstance(scale, bool)
        or not isinstance(scale, (int, float))
        or not math.isfinite(scale)
        or not 0.45 <= scale <= 0.95
    ):
        return "CGAL target_edge_scale must be finite and from 0.45 to 0.95"
    if arguments["focus"] not in _FOCUS_VALUES:
        return f"CGAL focus must be one of {sorted(_FOCUS_VALUES)}"
    if arguments["placement_policy"] not in _PLACEMENT_POLICIES:
        return f"CGAL placement_policy must be one of {sorted(_PLACEMENT_POLICIES)}"
    timeout = arguments.get("timeout")
    if timeout is not None:
        try:
            _positive_number(timeout, "timeout")
        except (TypeError, ValueError) as exc:
            return str(exc)
    return None


def _positive_number(value: object, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ValueError(f"{name} must be a finite positive number")
    return float(value)


def _read_bounded(stream: BinaryIO, *, reject_oversize: bool = False) -> str:
    stream.seek(0, os.SEEK_END)
    size = stream.tell()
    if reject_oversize and size > _MAX_PROCESS_OUTPUT_BYTES:
        raise RuntimeError(f"CGAL process output exceeds {_MAX_PROCESS_OUTPUT_BYTES} bytes")
    stream.seek(max(0, size - _MAX_PROCESS_OUTPUT_BYTES))
    return stream.read(_MAX_PROCESS_OUTPUT_BYTES).decode("utf-8", errors="replace").strip()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, payload: object) -> None:
    temporary = path.with_name(f".cgal-receipt-{uuid.uuid4().hex}.part")
    try:
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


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


__all__ = [
    "CGAL_SURFACE_REMESH_SPEC",
    "CGAL_SURFACE_REMESH_TOOL_ID",
    "CgalSurfaceRemeshTool",
    "DEFAULT_CGAL_IMAGE",
    "receipt_path_for",
]
