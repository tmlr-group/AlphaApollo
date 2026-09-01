"""Bounded subprocess owner for the isolated CGAL executable."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

DEFAULT_IMAGE = "alphaapollo-cgal-remesh:6.1.1"
DEFAULT_TIMEOUT_SECONDS = 600.0
_MAX_DIAGNOSTIC_CHARS = 2000


class CgalProcessError(RuntimeError):
    """A CGAL invocation failed before producing a trustworthy snapshot."""


class CgalToolRunner:
    """Map opaque snapshot ids to files and invoke CGAL without exposing host paths."""

    def __init__(
        self,
        workspace: Path,
        *,
        reference_mesh: Path,
        command: Sequence[str] | None = None,
        image: str = DEFAULT_IMAGE,
        timeout_s: float = DEFAULT_TIMEOUT_SECONDS,
        face_budget: int = 50_000,
    ) -> None:
        self.workspace = workspace.resolve()
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.reference_mesh = reference_mesh.resolve()
        if not self.reference_mesh.is_file():
            raise FileNotFoundError(f"CGAL reference mesh is missing: {self.reference_mesh}")
        if self.workspace not in self.reference_mesh.parents:
            raise ValueError("reference_mesh must be inside the CGAL workspace")
        if timeout_s <= 0:
            raise ValueError("timeout_s must be positive")
        if face_budget < 100:
            raise ValueError("face_budget must be at least 100")
        self.timeout_s = float(timeout_s)
        self.face_budget = face_budget
        self._command = tuple(command) if command is not None else None
        self._image = image
        self._snapshots: dict[str, Path] = {}
        self._next_snapshot = 1

    def invoke(self, request: Mapping[str, Any]) -> dict[str, Any]:
        action = str(request["action"])
        current = self._resolve_input(request.get("snapshot_id"), action=action)
        output = current
        if action in {"initialize", "rebalance"}:
            output = self.workspace / f"candidate-{self._next_snapshot:02d}.ply"
        protocol = {
            "action": action,
            "reference_path": self._tool_path(self.reference_mesh),
            "input_path": None if current is None else self._tool_path(current),
            "output_path": None if output is None else self._tool_path(output),
            "face_budget": self.face_budget,
            "focus": _token_kind(request.get("focus_token")),
            "batch_faces": request.get("batch_faces", 0),
            "target_edge_scale": request.get("target_edge_scale", 0.75),
            "placement_policy": request.get("placement_policy", "lindstrom_turk"),
        }
        if action in {"initialize", "rebalance"}:
            output.unlink(missing_ok=True)
        try:
            result = self._run(protocol)
        except Exception:
            if action in {"initialize", "rebalance"}:
                output.unlink(missing_ok=True)
            raise
        if action in {"initialize", "rebalance"}:
            if not output.is_file():
                raise CgalProcessError("CGAL reported success without writing its candidate mesh")
            snapshot_id = f"mesh-{self._next_snapshot:02d}"
            self._next_snapshot += 1
            self._snapshots[snapshot_id] = output
        else:
            snapshot_id = str(request["snapshot_id"])
        digest = _sha256(self._snapshots[snapshot_id])
        if result.get("snapshot_sha256") not in (None, digest):
            raise CgalProcessError("CGAL result digest does not match the written snapshot")
        result["snapshot_id"] = snapshot_id
        result["snapshot_sha256"] = digest
        _bind_feedback_tokens(result, digest)
        return result

    def import_candidate(self, source: Path) -> dict[str, Any]:
        """Copy an Agent-produced mesh into trusted storage and score it independently."""

        source = Path(source).resolve()
        if not source.is_file():
            raise FileNotFoundError(f"CGAL candidate mesh is missing: {source}")
        output = self.workspace / f"candidate-{self._next_snapshot:02d}.ply"
        output.unlink(missing_ok=True)
        shutil.copy2(source, output)
        protocol = {
            "action": "verify",
            "reference_path": self._tool_path(self.reference_mesh),
            "input_path": self._tool_path(output),
            "output_path": self._tool_path(output),
            "face_budget": self.face_budget,
            "focus": None,
            "batch_faces": 0,
            "target_edge_scale": 0.75,
            "placement_policy": "bounded_normal_change",
        }
        try:
            result = self._run(protocol)
        except Exception:
            output.unlink(missing_ok=True)
            raise
        snapshot_id = f"mesh-{self._next_snapshot:02d}"
        self._next_snapshot += 1
        self._snapshots[snapshot_id] = output
        digest = _sha256(output)
        if result.get("snapshot_sha256") not in (None, digest):
            self.discard(snapshot_id)
            raise CgalProcessError("CGAL result digest does not match the imported candidate")
        result["snapshot_id"] = snapshot_id
        result["snapshot_sha256"] = digest
        _bind_feedback_tokens(result, digest)
        return result

    def snapshot_path(self, snapshot_id: str) -> Path:
        try:
            return self._snapshots[snapshot_id]
        except KeyError as exc:
            raise ValueError(f"unknown CGAL snapshot_id: {snapshot_id!r}") from exc

    def discard(self, snapshot_id: str) -> None:
        path = self._snapshots.pop(snapshot_id, None)
        if path is not None:
            path.unlink(missing_ok=True)

    def _resolve_input(self, snapshot_id: object, *, action: str) -> Path | None:
        if action == "initialize":
            if snapshot_id is not None:
                raise ValueError("initialize cannot consume a snapshot")
            return None
        if not isinstance(snapshot_id, str):
            raise ValueError(f"{action} requires snapshot_id")
        return self.snapshot_path(snapshot_id)

    def _run(self, protocol: dict[str, Any]) -> dict[str, Any]:
        name = f"alphaapollo-cgal-{uuid.uuid4().hex[:12]}"
        argv = list(self._command or self._podman_command(name))
        try:
            completed = subprocess.run(
                argv,
                input=json.dumps(protocol),
                text=True,
                capture_output=True,
                timeout=self.timeout_s,
                check=False,
                start_new_session=True,
            )
        except subprocess.TimeoutExpired as exc:
            if self._command is None:
                subprocess.run(
                    ["podman", "rm", "--force", name],
                    capture_output=True,
                    text=True,
                    check=False,
                )
            raise CgalProcessError(f"CGAL tool exceeded {self.timeout_s:g}s") from exc
        except OSError as exc:
            raise CgalProcessError(f"CGAL tool could not start: {exc}") from exc
        if completed.returncode != 0:
            diagnostic = _bounded(completed.stderr or completed.stdout)
            raise CgalProcessError(
                f"CGAL tool exited with code {completed.returncode}: {diagnostic}"
            )
        try:
            result = json.loads(completed.stdout)
        except json.JSONDecodeError as exc:
            raise CgalProcessError("CGAL tool returned malformed JSON") from exc
        if not isinstance(result, dict):
            raise CgalProcessError("CGAL tool returned a non-object JSON value")
        return result

    def _podman_command(self, name: str) -> tuple[str, ...]:
        if shutil.which("podman") is None:
            raise CgalProcessError("podman is required when no CGAL command is supplied")
        return (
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
            f"{self.workspace}:/work:Z",
            self._image,
        )

    def _tool_path(self, path: Path) -> str:
        if self._command is not None:
            return str(path)
        return f"/work/{path.relative_to(self.workspace).as_posix()}"


def _token_kind(value: object) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or ":" not in value:
        raise ValueError("CGAL feedback token is malformed")
    return value.split(":", 1)[0]


def _bind_feedback_tokens(result: dict[str, Any], digest: str) -> None:
    suffix = digest[:16]
    for key in ("hotspots", "donors"):
        raw = result.get(key, [])
        if not isinstance(raw, list):
            raise CgalProcessError(f"CGAL result {key} must be an array")
        for item in raw:
            if not isinstance(item, dict) or item.get("kind") not in {
                "quality",
                "head",
                "front",
                "silhouette",
                "max_error",
                "flat",
            }:
                raise CgalProcessError(f"CGAL result contains an invalid {key} entry")
            item["token"] = f"{item['kind']}:{suffix}"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _bounded(value: str) -> str:
    clean = value.strip() or "no diagnostic output"
    if len(clean) <= _MAX_DIAGNOSTIC_CHARS:
        return clean
    return f"{clean[:900]}\n...[truncated]...\n{clean[-900:]}"


__all__ = [
    "DEFAULT_IMAGE",
    "DEFAULT_TIMEOUT_SECONDS",
    "CgalProcessError",
    "CgalToolRunner",
]
