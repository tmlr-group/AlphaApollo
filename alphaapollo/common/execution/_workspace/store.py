# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Content-addressed artifact storage for execution outputs."""

from __future__ import annotations

import hashlib
import os
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile

from alphaapollo.common.artifacts.schemas import Artifact, ArtifactRef, ProvenanceRef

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


def _validate_put_metadata(type_: str, created_by: str) -> None:
    if not type_.strip():
        raise ValueError("artifact type must be non-empty")
    if not created_by.strip():
        raise ValueError("created_by must be non-empty")


def _artifact_for(
    digest: str,
    *,
    type_: str,
    created_by: str,
    provenance: ProvenanceRef | None,
    contamination_flags: list[str] | None,
) -> Artifact:
    return Artifact(
        id=digest,
        type=type_,
        content_ref=f"{digest[:2]}/{digest}",
        hash=digest,
        provenance=provenance,
        contamination_flags=sorted(set(contamination_flags or [])),
        created_by=created_by,
    )


def _ref_for(artifact: Artifact) -> ArtifactRef:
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
        _validate_put_metadata(type_, created_by)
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

        return _artifact_for(
            digest,
            type_=type_,
            created_by=created_by,
            provenance=provenance,
            contamination_flags=contamination_flags,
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
            raise ValueError(f"ArtifactStore.put_file source must be a file: {source}")
        _validate_put_metadata(type_, created_by)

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

        return _artifact_for(
            digest,
            type_=type_,
            created_by=created_by,
            provenance=provenance,
            contamination_flags=contamination_flags,
        )

    def ref(self, artifact: Artifact) -> ArtifactRef:
        return _ref_for(artifact)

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

    def verify(self, ref: ArtifactRef) -> None:
        """Verify an artifact in bounded memory without returning its content."""

        digest = _validate_sha256_digest(ref.hash)
        if ref.id != digest:
            raise ValueError("ArtifactRef id and hash must match")
        path = self._path_for(digest)
        if not path.is_file():
            raise ValueError(f"artifact content is missing for {digest}")
        actual_builder = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                actual_builder.update(chunk)
        if actual_builder.hexdigest() != digest:
            raise ValueError(f"artifact content hash mismatch for {digest}")


# Ephemeral, in-process variant ----------------------------------------------
class InMemoryArtifactStore(ArtifactStore):
    """Content-addressed artifact storage kept in process memory.

    Exposes the same content-addressed put/put_file/ref/get/verify interface as
    :class:`ArtifactStore` for callers whose artifacts never outlive the run —
    for example a robotics evaluation episode that publishes per-step
    observations and consumes them through the model adapter immediately.
    Avoiding the disk removes both the per-step write/read I/O and the
    scratch-directory lifecycle a file-backed store forces on such callers.
    Two interface guarantees are weaker than the file-backed variant:
    ``put_file`` loads its source fully into memory, and ``verify`` only checks
    presence, because stored bytes cannot drift from their digest.

    Subclasses :class:`ArtifactStore` so existing type checks accept it; every
    data method is overridden to work from the in-memory mapping. ``_contents``
    must map sha256(content) to exactly those bytes — ``put`` overrides that
    store transformed bytes under the inherited digest would silently break
    ``get``/``verify``, which trust the key. put/get/verify may be called from
    multiple threads: the mapping is mutated only through atomic dict
    operations on immutable values.

    The caller owns the lifetime and the memory bound: retained bytes equal the
    sum of unique content stored, with no eviction — a long robotics episode
    accumulates roughly 1 GiB per thousand simulator steps at three 256px PNG
    observations per step, so this store is for short-lived per-run stores only.
    Dropping the store drops every artifact; anything that must survive the
    process (exports, trajectories, evidence) needs a file-backed
    ``ArtifactStore``.
    """

    def __init__(self) -> None:
        self._contents: dict[str, bytes] = {}

    @property
    def root(self) -> Path:
        raise AttributeError(
            "InMemoryArtifactStore keeps artifacts in process memory and has no "
            "root; use a file-backed ArtifactStore for on-disk paths"
        )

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
        _validate_put_metadata(type_, created_by)
        digest = hashlib.sha256(content).hexdigest()
        self._contents.setdefault(digest, content)
        return _artifact_for(
            digest,
            type_=type_,
            created_by=created_by,
            provenance=provenance,
            contamination_flags=contamination_flags,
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
        """Store a file's content; the source is loaded fully into memory.

        The file-backed variant's bounded-memory guarantee does not apply here
        because the content itself lives in the mapping.
        """

        source = Path(source)
        if not source.is_file():
            raise ValueError(f"ArtifactStore.put_file source must be a file: {source}")
        _validate_put_metadata(type_, created_by)
        return self.put(
            source.read_bytes(),
            type_=type_,
            created_by=created_by,
            provenance=provenance,
            contamination_flags=contamination_flags,
        )

    def ref(self, artifact: Artifact) -> ArtifactRef:
        return _ref_for(artifact)

    def get(self, ref: ArtifactRef) -> bytes:
        digest = _validate_sha256_digest(ref.hash)
        if ref.id != digest:
            raise ValueError("ArtifactRef id and hash must match")
        # No re-hash here, unlike the file store: entries are keyed by the
        # sha256 of the bytes they hold and bytes are immutable, so content can
        # never drift from its digest after put().
        content = self._contents.get(digest)
        if content is None:
            raise ValueError(f"artifact content is missing for {digest}")
        return content

    def verify(self, ref: ArtifactRef) -> None:
        self.get(ref)
