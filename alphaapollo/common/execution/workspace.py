# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Execution workspace leases, artifacts, snapshots, exports, and verifier staging.

The stable module is ordered by lifecycle: content-addressed artifacts,
workspace ownership, snapshots, host exports, then disposable verifier staging.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import pathlib
import shutil
import subprocess
import tarfile
import tempfile
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Protocol, runtime_checkable

from alphaapollo.common.artifacts.schemas import Artifact, ArtifactRef, ProvenanceRef
from alphaapollo.common.execution.backends.base import VERIFIER_DEFAULT, SandboxProfile

_SHA256_HEX_LENGTH = 64
_HEX_CHARS = frozenset("0123456789abcdef")


def _fsync_directory(directory: Path) -> None:
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    descriptor = os.open(directory, flags)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _validate_sha256_digest(digest: str | None) -> str:
    if not isinstance(digest, str):
        raise ValueError("ArtifactRef hash must be a sha256 hex string")
    if len(digest) != _SHA256_HEX_LENGTH or any(ch not in _HEX_CHARS for ch in digest):
        raise ValueError("ArtifactRef hash must be a lowercase 64-character sha256 hex digest")
    return digest


# Content-addressed artifacts ------------------------------------------------
class ArtifactStore:
    """Local write-once store at ``root/<digest[:2]>/<digest>``."""

    def __init__(self, root: Path) -> None:
        self._root = Path(root)
        self._root.mkdir(parents=True, exist_ok=True)
        self._root.chmod(0o700)

    @property
    def root(self) -> Path:
        return self._root

    def _path_for(self, digest: str) -> Path:
        return self._root / digest[:2] / digest

    def put(
        self,
        content: bytes,
        *,
        type_: str,
        created_by: str,
        provenance: ProvenanceRef | None = None,
        contamination_flags: list[str] | None = None,
    ) -> Artifact:
        if not isinstance(content, bytes):
            raise TypeError("ArtifactStore.put expects bytes")
        if not type_.strip():
            raise ValueError("artifact type must be non-empty")
        if not created_by.strip():
            raise ValueError("created_by must be non-empty")

        digest = hashlib.sha256(content).hexdigest()
        path = self._path_for(digest)
        shard_existed = path.parent.exists()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.parent.chmod(0o700)
        if not shard_existed:
            _fsync_directory(self._root)
        if not path.exists():
            with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
                temporary_path = Path(tmp.name)
                tmp.write(content)
                tmp.flush()
                os.fsync(tmp.fileno())
            try:
                if not path.exists():
                    os.replace(temporary_path, path)
                    _fsync_directory(path.parent)
            finally:
                temporary_path.unlink(missing_ok=True)

        path.chmod(0o600)
        stored = path.read_bytes()
        actual = hashlib.sha256(stored).hexdigest()
        if actual != digest:
            raise ValueError(
                f"artifact content hash mismatch for {digest}; refusing false-success put"
            )

        return Artifact(
            id=digest,
            type=type_,
            content_ref=f"{digest[:2]}/{digest}",
            hash=digest,
            provenance=provenance,
            contamination_flags=sorted(set(contamination_flags or [])),
            created_by=created_by,
        )

    def put_file(
        self,
        source: Path,
        *,
        type_: str,
        created_by: str,
        provenance: ProvenanceRef | None = None,
        contamination_flags: list[str] | None = None,
    ) -> Artifact:
        """Store a file without loading its full content into memory."""
        source = Path(source)
        if not source.is_file():
            raise ValueError("ArtifactStore.put_file source must be a file")
        if not type_.strip():
            raise ValueError("artifact type must be non-empty")
        if not created_by.strip():
            raise ValueError("created_by must be non-empty")

        digest_builder = hashlib.sha256()
        with source.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest_builder.update(chunk)
        digest = digest_builder.hexdigest()
        path = self._path_for(digest)
        shard_existed = path.parent.exists()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.parent.chmod(0o700)
        if not shard_existed:
            _fsync_directory(self._root)
        if not path.exists():
            with (
                source.open("rb") as input_handle,
                NamedTemporaryFile(
                    dir=path.parent,
                    delete=False,
                ) as tmp,
            ):
                temporary_path = Path(tmp.name)
                shutil.copyfileobj(input_handle, tmp, length=1024 * 1024)
                tmp.flush()
                os.fsync(tmp.fileno())
            try:
                if not path.exists():
                    os.replace(temporary_path, path)
                    _fsync_directory(path.parent)
            finally:
                temporary_path.unlink(missing_ok=True)

        path.chmod(0o600)
        actual_builder = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                actual_builder.update(chunk)
        if actual_builder.hexdigest() != digest:
            raise ValueError(
                f"artifact content hash mismatch for {digest}; refusing false-success put_file"
            )

        return Artifact(
            id=digest,
            type=type_,
            content_ref=f"{digest[:2]}/{digest}",
            hash=digest,
            provenance=provenance,
            contamination_flags=sorted(set(contamination_flags or [])),
            created_by=created_by,
        )

    def ref(self, artifact: Artifact) -> ArtifactRef:
        digest = _validate_sha256_digest(artifact.hash)
        if artifact.id != digest:
            raise ValueError("Artifact id and hash must match")
        return ArtifactRef(
            id=artifact.id,
            location=artifact.content_ref,
            hash=digest,
            type=artifact.type,
            created_by=artifact.created_by,
            provenance=artifact.provenance,
            contamination_flags=list(artifact.contamination_flags),
        )

    def get(self, ref: ArtifactRef) -> bytes:
        digest = _validate_sha256_digest(ref.hash)
        if ref.id != digest:
            raise ValueError("ArtifactRef id and hash must match")
        path = self._path_for(digest)
        if not path.is_file():
            raise ValueError(f"artifact content is missing for {digest}")
        path.chmod(0o600)
        content = path.read_bytes()
        actual = hashlib.sha256(content).hexdigest()
        if actual != digest:
            raise ValueError(f"artifact content hash mismatch for {digest}")
        return content


# Workspace ownership --------------------------------------------------------
class WorkspaceLease:
    """Opaque workspace reference plus an idempotent release callback."""

    def __init__(self, ref: str, release: Callable[[], None]) -> None:
        if not isinstance(ref, str) or not ref.strip():
            raise ValueError("workspace lease ref must be non-empty")
        if not callable(release):
            raise TypeError("workspace lease release must be callable")
        self._ref = ref
        self._release = release
        self._released = False

    @property
    def ref(self) -> str:
        return self._ref

    @property
    def released(self) -> bool:
        return self._released

    def close(self) -> None:
        if self._released:
            return
        self._release()
        self._released = True


@runtime_checkable
class WorkspaceProvider(Protocol):
    """Acquire a distinct workspace lease for one Environment session."""

    def acquire(
        self,
        *,
        session_id: str,
        actor: str,
        branch_id: str,
    ) -> WorkspaceLease: ...


logger = logging.getLogger(__name__)


# Snapshots ------------------------------------------------------------------
class SnapshotError(Exception):
    """Raised when a workspace snapshot/restore operation fails (fail-loud)."""


class WorkspaceSnapshotter:
    """Snapshot/restore a workspace directory by tar/copy (local) or git (Docker).

    The tar/copy path keeps an in-memory (or on-disk, under ``store_root``) tar of
    the workspace keyed by a deterministic content hash; ``restore`` wipes the live
    tree and re-extracts the stored tar so deletions and mutations are both undone.
    """

    def __init__(self, store_root: str | pathlib.Path | None = None) -> None:
        """Args:
        store_root: optional directory to persist snapshot tarballs. When
            omitted, snapshots are held in memory (keyed by their content ref) —
            adequate for in-process round-trips and unit tests.
        """
        self._mem_store: dict[str, bytes] = {}
        self._store_root: pathlib.Path | None = (
            pathlib.Path(store_root) if store_root is not None else None
        )
        if self._store_root is not None:
            self._store_root.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # tar/copy path (local-subprocess workspaces)
    # ------------------------------------------------------------------
    def snapshot(self, workspace: str | pathlib.Path) -> str:
        """Snapshot ``workspace`` (a host directory) → a deterministic ref string.

        The ref is ``sha256`` over canonical, timestamp-free tar bytes, so an
        identical tree always produces an identical ref.
        """
        root = pathlib.Path(workspace)
        if not root.is_dir():
            raise SnapshotError(f"workspace {root} is not a directory")

        tar_bytes = self._make_canonical_tar(root)
        ref = hashlib.sha256(tar_bytes).hexdigest()
        self._persist(ref, tar_bytes)
        logger.debug("Snapshotted %s -> %s", root, ref)
        return ref

    def restore(self, workspace: str | pathlib.Path, ref: str) -> None:
        """Restore ``workspace`` to the state captured by ``ref``.

        Wipes the current contents of ``workspace`` and re-extracts the stored
        snapshot tar — undoing both mutations and deletions.
        """
        root = pathlib.Path(workspace)
        tar_bytes = self._load(ref)
        if tar_bytes is None:
            raise SnapshotError(f"unknown snapshot ref {ref!r}")

        root.mkdir(parents=True, exist_ok=True)
        # Clear the live tree (children only — keep the workspace dir itself).
        for child in root.iterdir():
            if child.is_dir() and not child.is_symlink():
                self._rmtree(child)
            else:
                child.unlink()

        with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:") as tar:
            # filter="data" (PEP 706) rejects path-escaping members on 3.12+; our
            # tar is self-produced and canonical, so this is purely defensive.
            tar.extractall(root, filter="data")  # noqa: S202
        logger.debug("Restored %s from %s", root, ref)

    # ------------------------------------------------------------------
    # git path (Docker workspaces) — reuses the CLISandboxEnv reset idiom
    # ------------------------------------------------------------------
    def snapshot_git(self, workspace: str | pathlib.Path) -> str:
        """Snapshot a git workspace → the current ``HEAD`` commit SHA (the ref).

        Mirrors the ``CLISandboxEnv`` git idiom; the returned SHA is what restore
        resets to. Uncommitted changes are NOT captured by the ref itself — the
        ref is the committed baseline, exactly like ``git reset --hard HEAD``.
        """
        root = pathlib.Path(workspace)
        try:
            out = subprocess.run(  # noqa: S603,S607 — fixed git argv, trusted host repo
                ["git", "rev-parse", "HEAD"],
                cwd=root,
                capture_output=True,
                text=True,
                check=True,
            )
        except (subprocess.CalledProcessError, OSError) as exc:
            raise SnapshotError(f"git snapshot failed for {root}: {exc}") from exc
        return out.stdout.strip()

    def restore_git(self, workspace: str | pathlib.Path, ref: str) -> None:
        """Restore a git workspace to ``ref`` via ``git reset --hard && git clean -fd``."""
        root = pathlib.Path(workspace)
        try:
            subprocess.run(  # noqa: S603,S607 — fixed git argv, trusted host repo
                ["git", "reset", "--hard", ref],
                cwd=root,
                capture_output=True,
                text=True,
                check=True,
            )
            subprocess.run(  # noqa: S603,S607
                ["git", "clean", "-fd"],
                cwd=root,
                capture_output=True,
                text=True,
                check=True,
            )
        except (subprocess.CalledProcessError, OSError) as exc:
            raise SnapshotError(f"git restore failed for {root}: {exc}") from exc

    # ------------------------------------------------------------------
    # internal helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _make_canonical_tar(root: pathlib.Path) -> bytes:
        """Build a deterministic, timestamp-free tar of ``root``'s contents.

        Members are added in sorted relative-path order with mtime/uid/gid zeroed
        so the byte output (and therefore its sha256 ref) is reproducible.
        """
        buffer = io.BytesIO()
        files = sorted(
            (p for p in root.rglob("*")),
            key=lambda p: p.relative_to(root).as_posix(),
        )
        with tarfile.open(fileobj=buffer, mode="w:") as tar:
            for path in files:
                arcname = path.relative_to(root).as_posix()
                info = tar.gettarinfo(str(path), arcname=arcname)
                # Zero out non-content metadata for determinism.
                info.mtime = 0
                info.uid = 0
                info.gid = 0
                info.uname = ""
                info.gname = ""
                if info.isreg():
                    with path.open("rb") as handle:
                        tar.addfile(info, handle)
                else:
                    tar.addfile(info)
        return buffer.getvalue()

    @classmethod
    def _rmtree(cls, path: pathlib.Path) -> None:
        """Recursively remove a directory subtree (children of the workspace)."""
        for child in path.iterdir():
            if child.is_dir() and not child.is_symlink():
                cls._rmtree(child)
            else:
                child.unlink()
        path.rmdir()

    def _persist(self, ref: str, tar_bytes: bytes) -> None:
        """Store snapshot bytes in memory and (if configured) on disk."""
        self._mem_store[ref] = tar_bytes
        if self._store_root is not None:
            (self._store_root / (f"{ref}.tar")).write_bytes(tar_bytes)

    def _load(self, ref: str) -> bytes | None:
        """Load snapshot bytes from memory or the on-disk store."""
        if ref in self._mem_store:
            return self._mem_store[ref]
        if self._store_root is not None:
            path = self._store_root / (f"{ref}.tar")
            if path.exists():
                return path.read_bytes()
        return None


#: Env var overriding the host runs root.
RUNS_DIR_ENV = "ALPHAAPOLLO_RUNS_DIR"
#: Env var overriding the retention cap (int; empty/unset -> default).
RUNS_MAX_ENV = "ALPHAAPOLLO_RUNS_MAX"
_DEFAULT_MAX_RUNS = 50
_DEFAULT_CONTAINER_WORKSPACE = "/workspace"


# Host exports ---------------------------------------------------------------
class WorkspaceExportError(Exception):
    """Raised when a workspace export fails (fail-loud, never a partial export)."""


@dataclass(frozen=True)
class ExportResult:
    """The outcome of one export.

    The full debug bundle for one solve: the copied workspace, the trajectory log
    (if a store was given), the result-package-referenced artifacts (if a store +
    package were given), and the metadata file. ``traj_path`` / ``artifact_hashes``
    are empty when those inputs were not supplied.
    """

    path: pathlib.Path  # the run dir: runs/<session>/<problem>/<branch>
    workspace_path: pathlib.Path  # the copied-out workspace tree
    snapshot_ref: str  # deterministic sha256 tar ref of the exported tree
    export_json_path: pathlib.Path  # the written metadata file
    traj_path: pathlib.Path | None = None  # copied trajectory jsonl, if any
    artifact_hashes: tuple[str, ...] = ()  # content hashes of copied artifacts


def _default_runs_root() -> pathlib.Path:
    """Resolve the runs root: env override, else ``<cwd>/alphaapollo/eval/runs``."""
    env = os.environ.get(RUNS_DIR_ENV)
    if env:
        return pathlib.Path(env)
    return pathlib.Path.cwd() / "alphaapollo" / "eval" / "runs"


def _default_max_runs() -> int | None:
    """Resolve the retention cap from the env, else the module default."""
    raw = os.environ.get(RUNS_MAX_ENV)
    if raw is None or not raw.strip():
        return _DEFAULT_MAX_RUNS
    try:
        value = int(raw)
    except ValueError:
        raise WorkspaceExportError(f"{RUNS_MAX_ENV} must be an integer, got {raw!r}") from None
    return None if value <= 0 else value


def _safe_segment(name: str, *, field: str) -> str:
    """Validate an id used as a single path segment (no traversal / separators)."""
    if not name or not isinstance(name, str) or not name.strip():
        raise WorkspaceExportError(f"{field} must be a non-empty string")
    if "/" in name or "\\" in name or name in (".", ".."):
        raise WorkspaceExportError(f"{field} must be a single path segment, got {name!r}")
    return name


class WorkspaceExporter:
    """Copy a finished sandbox workspace to the host runs directory and record it.

    ``backend`` need only expose ``copy_out(container_path, host_dest) -> None``
    (``PodmanBackend`` / ``DockerBackend`` do). ``snapshotter`` (optional) supplies
    the deterministic tar ref; a default in-memory one is used when omitted.
    """

    def __init__(
        self,
        *,
        runs_root: str | pathlib.Path | None = None,
        max_runs: int | None = -1,
        snapshotter: Any | None = None,
    ) -> None:
        self._runs_root = pathlib.Path(runs_root) if runs_root is not None else _default_runs_root()
        # Sentinel -1 == "not passed" -> fall back to the env/default; an explicit
        # None means "keep everything", an explicit int is the cap.
        self._max_runs = _default_max_runs() if max_runs == -1 else max_runs
        if self._max_runs is not None and (
            isinstance(self._max_runs, bool)
            or not isinstance(self._max_runs, int)
            or self._max_runs <= 0
        ):
            raise WorkspaceExportError("max_runs must be a positive int or None")
        self._snapshotter = snapshotter or WorkspaceSnapshotter()
        self._seq = 0

    @property
    def runs_root(self) -> pathlib.Path:
        """The host directory under which run exports are written."""
        return self._runs_root

    def export(
        self,
        backend: Any,
        *,
        session_id: str,
        problem_id: str,
        branch_id: str,
        container_workspace: str = _DEFAULT_CONTAINER_WORKSPACE,
        metadata: dict[str, Any] | None = None,
        trajectory_store: Any | None = None,
        artifact_store: Any | None = None,
        solution_package: Any | None = None,
    ) -> ExportResult:
        """Export the full debug bundle for one solve into the runs dir.

        Layout::

            runs/<session>/<problem>/<branch>/
                workspace/        # copied out of the container (always)
                traj.jsonl        # trajectory log       (if trajectory_store given)
                artifacts/<hash>  # result-package-referenced evidence
                                  #                      (if artifact_store+package given)
                export.json       # metadata + result summary

        Only ``backend`` + the ids are required; ``trajectory_store`` /
        ``artifact_store`` / ``solution_package`` are optional — each present input
        adds its slice to the bundle, each absent one is skipped. The workspace copy
        fails loud (no partial export left behind); trajectory/artifact copies that
        fail are recorded in ``export.json`` under ``export_warnings`` rather than
        aborting the whole bundle (a missing artifact must not lose the trajectory).
        """
        session = _safe_segment(session_id, field="session_id")
        problem = _safe_segment(problem_id, field="problem_id")
        branch = _safe_segment(branch_id, field="branch_id")

        run_dir = self._runs_root / session / problem / branch
        parent_dir = run_dir.parent
        parent_dir.mkdir(parents=True, exist_ok=True)
        # Build the complete bundle beside the final path.  A failed copy,
        # snapshot, or metadata write therefore leaves the previous valid export
        # untouched instead of deleting it first.
        staging_dir = parent_dir / f".{branch}.exporting-{uuid.uuid4().hex}"
        staging_dir.mkdir()
        workspace_dir = staging_dir / "workspace"
        try:
            # (1) Persistence — copy the tree OUT of the container.
            try:
                backend.copy_out(container_workspace, str(workspace_dir))
            except Exception as exc:
                raise WorkspaceExportError(
                    f"copy_out({container_workspace!r}) failed for "
                    f"{session}/{problem}/{branch}: {exc}"
                ) from exc
            if not workspace_dir.is_dir():
                raise WorkspaceExportError(
                    f"copy_out produced no workspace directory at {workspace_dir}"
                )

            # (4) Snapshot format — deterministic tar ref over the exported tree.
            snapshot_ref = self._snapshotter.snapshot(workspace_dir)
            warnings: list[str] = []

            # (2) Trajectory — copy the append-only jsonl log (replay/debug core).
            traj_path: pathlib.Path | None = None
            if trajectory_store is not None:
                traj_path = self._copy_trajectory(trajectory_store, staging_dir, warnings)

            # (3) Artifacts — copy only the result-package-referenced content-
            # addressed evidence, never the whole store.
            artifact_hashes: tuple[str, ...] = ()
            package_summary: dict[str, Any] | None = None
            if solution_package is not None:
                package_summary = self._summarize_package(solution_package)
            if artifact_store is not None and solution_package is not None:
                artifact_hashes = self._copy_artifacts(
                    artifact_store, solution_package, staging_dir, warnings
                )

            # (3) Layout — record metadata alongside the copied tree.
            self._seq += 1
            export_payload = {
                "session_id": session,
                "problem_id": problem,
                "branch_id": branch,
                "container_workspace": container_workspace,
                "snapshot_ref": snapshot_ref,
                "exported_at": self._seq,
                "trajectory": traj_path.name if traj_path else None,
                "artifact_hashes": list(artifact_hashes),
                "solution_package": package_summary,
                "export_warnings": warnings,
                "metadata": metadata or {},
            }
            export_json = staging_dir / "export.json"
            export_json.write_text(
                json.dumps(export_payload, indent=2, ensure_ascii=False, sort_keys=True),
                encoding="utf-8",
            )

            self._replace_run_dir(staging_dir, run_dir)
        except Exception:
            shutil.rmtree(staging_dir, ignore_errors=True)
            raise

        workspace_dir = run_dir / "workspace"
        export_json = run_dir / "export.json"
        traj_path = run_dir / traj_path.name if traj_path is not None else None
        logger.debug("exported workspace -> %s (snapshot=%s)", run_dir, snapshot_ref)

        # (5/6) Retention — evict oldest run dirs beyond the cap (best-effort).
        self._enforce_retention()

        return ExportResult(
            path=run_dir,
            workspace_path=workspace_dir,
            snapshot_ref=snapshot_ref,
            export_json_path=export_json,
            traj_path=traj_path,
            artifact_hashes=artifact_hashes,
        )

    @staticmethod
    def _replace_run_dir(staging_dir: pathlib.Path, run_dir: pathlib.Path) -> None:
        """Atomically publish a complete staging bundle, preserving old data on error."""
        backup_dir = run_dir.parent / f".{run_dir.name}.previous-{uuid.uuid4().hex}"
        had_old = run_dir.exists() or run_dir.is_symlink()
        try:
            if had_old:
                os.replace(run_dir, backup_dir)
            os.replace(staging_dir, run_dir)
        except Exception:
            if not run_dir.exists() and backup_dir.exists():
                os.replace(backup_dir, run_dir)
            raise
        finally:
            if backup_dir.exists() or backup_dir.is_symlink():
                if backup_dir.is_dir() and not backup_dir.is_symlink():
                    shutil.rmtree(backup_dir, ignore_errors=True)
                else:
                    backup_dir.unlink(missing_ok=True)

    # ------------------------------------------------------------------
    # debug-bundle slices (trajectory + artifacts + package summary)
    # ------------------------------------------------------------------
    @staticmethod
    def _copy_trajectory(
        trajectory_store: Any, run_dir: pathlib.Path, warnings: list[str]
    ) -> pathlib.Path | None:
        """Copy the trajectory jsonl into the run dir; warn (not fail) on error.

        Prefer the store's live ``jsonl_path`` when available. Durable trajectory
        references may contain a location relative to their owning store, so treating
        that value as process-cwd-relative can silently omit the log. A missing or
        unreadable log is recorded as a warning so the rest of the bundle still lands.
        """
        try:
            location = getattr(trajectory_store, "jsonl_path", None)
            if location is None:
                location = trajectory_store.trajectory_ref().location
            if location is None:
                warnings.append("trajectory log location is unavailable")
                return None
            src = pathlib.Path(location)
            if not src.is_file():
                warnings.append(f"trajectory log not found at {src}")
                return None
            dest = run_dir / "traj.jsonl"
            shutil.copyfile(src, dest)
            return dest
        except Exception as exc:  # noqa: BLE001 — best-effort slice
            warnings.append(f"trajectory export failed: {exc}")
            return None

    @staticmethod
    def _package_artifact_refs(solution_package: Any) -> list[Any]:
        """Collect every ArtifactRef reachable from a result package (deduped)."""
        refs: list[Any] = []
        seen: set[str] = set()

        def _add(ref: Any) -> None:
            h = getattr(ref, "hash", None)
            if h and h not in seen:
                seen.add(h)
                refs.append(ref)

        # Single-ref fields + list fields on a duck-typed result package.
        for attr in ("code", "formal_proof", "experiment"):
            ref = getattr(solution_package, attr, None)
            if ref is not None:
                _add(ref)
        for attr in ("artifacts", "executable_evidence"):
            for ref in getattr(solution_package, attr, None) or ():
                _add(ref)
        return refs

    def _copy_artifacts(
        self,
        artifact_store: Any,
        solution_package: Any,
        run_dir: pathlib.Path,
        warnings: list[str],
    ) -> tuple[str, ...]:
        """Copy result-package artifacts into ``run_dir/artifacts/<hash>``.

        Only the package-referenced content-addressed evidence is copied (never the
        whole store). A ref that cannot be fetched is warned, not fatal.
        """
        refs = self._package_artifact_refs(solution_package)
        if not refs:
            return ()
        art_dir = run_dir / "artifacts"
        art_dir.mkdir(parents=True, exist_ok=True)
        copied: list[str] = []
        for ref in refs:
            digest = getattr(ref, "hash", None)
            if not digest:
                continue
            try:
                content = artifact_store.get(ref)
                (art_dir / digest).write_bytes(content)
                copied.append(digest)
            except Exception as exc:  # noqa: BLE001 — best-effort per-artifact
                warnings.append(f"artifact {digest[:12]}… export failed: {exc}")
        return tuple(copied)

    @staticmethod
    def _summarize_package(solution_package: Any) -> dict[str, Any]:
        """Machine-readable result summary: what the solve concluded.

        Pulls the debug-relevant scalar fields off the result package; missing
        fields degrade to None so this works on partial/duck-typed packages too.
        """

        def _g(name: str) -> Any:
            return getattr(solution_package, name, None)

        verifier_results = _g("verifier_results") or []
        return {
            "final_answer": _g("final_answer"),
            "trust_level": _g("trust_level"),
            "confidence": _g("confidence"),
            "reasoning_summary": _g("reasoning_summary"),
            "verifier_count": len(verifier_results),
        }

    def _enforce_retention(self) -> None:
        """Keep at most ``max_runs`` leaf run dirs; evict oldest by mtime.

        A "run" is a ``<session>/<problem>/<branch>`` leaf (one export). Eviction is
        best-effort — a removal error is logged, never raised (never breaks a solve).
        """
        if self._max_runs is None:
            return
        runs = self._all_run_dirs()
        excess = len(runs) - self._max_runs
        if excess <= 0:
            return
        # Oldest first. Primary key is fs mtime (correct across time / restarts);
        # ``exported_at`` from export.json breaks same-mtime-tick ties so rapid
        # exports still evict in creation order.
        runs.sort(key=self._recency_key)
        for stale in runs[:excess]:
            try:
                shutil.rmtree(stale, ignore_errors=True)
                logger.debug("retention: evicted %s", stale)
            except OSError as exc:  # pragma: no cover — best-effort
                logger.warning("retention: failed to evict %s: %s", stale, exc)

    @staticmethod
    def _recency_key(run_dir: pathlib.Path) -> tuple[float, int]:
        """(mtime, exported_at) recency key; missing/unreadable export.json -> 0."""
        try:
            mtime = run_dir.stat().st_mtime
        except OSError:  # pragma: no cover — defensive
            mtime = 0.0
        seq = 0
        export_json = run_dir / "export.json"
        try:
            seq = int(json.loads(export_json.read_text(encoding="utf-8")).get("exported_at", 0))
        except (OSError, ValueError, TypeError):
            seq = 0
        return (mtime, seq)

    def _all_run_dirs(self) -> list[pathlib.Path]:
        """Return every leaf run dir: ``runs/<session>/<problem>/<branch>``."""
        if not self._runs_root.is_dir():
            return []
        leaves: list[pathlib.Path] = []
        for session in self._runs_root.iterdir():
            if not session.is_dir():
                continue
            for problem in session.iterdir():
                if not problem.is_dir():
                    continue
                for branch in problem.iterdir():
                    if branch.is_dir():
                        leaves.append(branch)
        return leaves


# Disposable verifier staging -----------------------------------------------
class VerifierWorkspaceError(Exception):
    """Raised on an invalid verifier-workspace operation (fail-loud)."""


class VerifierWorkspace:
    """A disposable, isolated host directory for one verification run.

    Each instance owns a fresh ``mkdtemp`` root (isolation); ``materialize`` writes
    the files-to-verify into it; ``cleanup`` (also the ``with`` exit) removes the
    directory. Snapshot/restore delegate to an optional injected snapshotter.
    """

    def __init__(
        self,
        *,
        profile: SandboxProfile = VERIFIER_DEFAULT,
        snapshotter: Any | None = None,
        root: str | pathlib.Path | None = None,
    ) -> None:
        self._profile = profile
        self._snapshotter = snapshotter
        self._cleaned = False
        if root is not None:
            self._root = pathlib.Path(root)
            self._root.mkdir(parents=True, exist_ok=True)
            self._owns_root = False  # caller-provided root: do not mkdtemp
        else:
            self._root = pathlib.Path(tempfile.mkdtemp(prefix="apollo_verify_"))
            self._owns_root = True
        logger.debug("VerifierWorkspace created at %s (profile=%s)", self._root, profile.name)

    @property
    def path(self) -> pathlib.Path:
        """The isolated workspace directory the verifier runs in."""
        self._ensure_live()
        return self._root

    @property
    def profile(self) -> SandboxProfile:
        """The (strict) profile this verifier workspace runs under."""
        return self._profile

    # ------------------------------------------------------------------
    # materialize files to verify
    # ------------------------------------------------------------------
    def materialize(self, files: dict[str, str]) -> None:
        """Write ``{relative_path: content}`` into the isolated workspace.

        Relative paths are resolved under the workspace root; a path escaping the
        root (``..`` / absolute) is rejected (defensive — the verifier workspace is
        a closed box). Parent directories are created as needed.
        """
        self._ensure_live()
        for rel, content in files.items():
            if not rel or not isinstance(rel, str):
                raise VerifierWorkspaceError(f"invalid file name {rel!r}")
            target = (self._root / rel).resolve()
            root_resolved = self._root.resolve()
            if root_resolved != target and root_resolved not in target.parents:
                raise VerifierWorkspaceError(
                    f"refusing to write outside the verifier workspace: {rel!r}"
                )
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
        logger.debug("materialized %d file(s) into %s", len(files), self._root)

    # ------------------------------------------------------------------
    # snapshot / restore (delegated)
    # ------------------------------------------------------------------
    def snapshot(self) -> str:
        """Snapshot the workspace → a ref. Requires an injected snapshotter."""
        self._ensure_live()
        self._require_snapshotter()
        return self._snapshotter.snapshot(self._root)

    def restore(self, ref: str) -> None:
        """Restore the workspace to ``ref``. Requires an injected snapshotter."""
        self._ensure_live()
        self._require_snapshotter()
        self._snapshotter.restore(self._root, ref)

    # ------------------------------------------------------------------
    # teardown + context manager
    # ------------------------------------------------------------------
    def cleanup(self) -> None:
        """Remove the workspace directory. Idempotent; best-effort (never raises)."""
        if self._cleaned:
            return
        self._cleaned = True
        if self._owns_root:
            shutil.rmtree(self._root, ignore_errors=True)
            logger.debug("VerifierWorkspace cleaned %s", self._root)

    def __enter__(self) -> VerifierWorkspace:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.cleanup()

    # ------------------------------------------------------------------
    # internal guards
    # ------------------------------------------------------------------
    def _ensure_live(self) -> None:
        if self._cleaned:
            raise VerifierWorkspaceError("verifier workspace has been cleaned up")

    def _require_snapshotter(self) -> None:
        if self._snapshotter is None:
            raise VerifierWorkspaceError(
                "snapshot/restore requires the workspace to be constructed with a snapshotter"
            )
