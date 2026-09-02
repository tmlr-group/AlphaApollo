# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Verify an operator-provided, reviewed MCP-only Codex release.

The manifest is identity data, not a way to discover files. Every artifact is
named by one basename, opened relative to a caller-declared release directory,
hashed through that descriptor, and kept open. Bubblewrap later duplicates the
same verified descriptor; no launch step resolves the artifact pathname again.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import platform
import re
import stat
import sys
import tempfile
import threading
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

from alphaapollo.reasoning.runtime.external.launchers.bubblewrap import PinnedRuntimeAsset

__all__ = [
    "CodexReleaseError",
    "VerifiedCodexArtifact",
    "VerifiedCodexRelease",
    "verify_codex_release",
]

_SCHEMA_VERSION = 2
_UPSTREAM_REPOSITORY = "https://github.com/openai/codex"
_ALPHAAPOLLO_REPOSITORY = "https://github.com/tmlr-group/AlphaApollo"
_STATICX_REPOSITORY = "https://github.com/JonathonReinhart/staticx"
_STATICX_VERSION = "0.14.2"
_STATICX_REVISION = "3da03dd6e2166ed862b82e44c3bd0dc98b5ceee5"
_STATICX_SOURCE_SHA256 = "d2cd98ac4df176b00a2d8add0e4685b7b1b37941e7f69eaa9c4ee18ee5efac04"
_STATICX_PATCH_IDENTITY = "alphaapollo-staticx-sealed-fd-v1"
_STATICX_PATCH_SCOPE = "sealed-inherited-fd"
_STATICX_PATCH_PATH = (
    "docs/reasoning/releases/codex/0.151.0/entrypoints/"
    "alphaapollo-staticx-0.14.2-sealed-fd-v1.patch"
)
_STATICX_PATCH_SHA256 = "9b2f7bd271168f898f8ba91aed140b8f31740f2a304c1ad51afb03bab6efe124"
_ARTIFACT_ROLES = ("codex", "relay", "supervisor")
_ENTRYPOINT_SOURCE_PATHS = {
    "relay": ("docs/reasoning/releases/codex/0.151.0/entrypoints/alphaapollo_release_relay.py"),
    "supervisor": (
        "docs/reasoning/releases/codex/0.151.0/entrypoints/alphaapollo_codex_supervisor.py"
    ),
    "launcher": ("docs/reasoning/releases/codex/0.151.0/entrypoints/static_bundle_launcher.c"),
}
_TOP_LEVEL_KEYS = frozenset(
    {
        "schemaVersion",
        "upstream",
        "patch",
        "entrypoint",
        "platform",
        "artifacts",
        "expected",
    }
)
_UPSTREAM_KEYS = frozenset({"repository", "version", "revision", "sourceSha256"})
_PATCH_KEYS = frozenset({"identity", "scope", "sha256"})
_ENTRYPOINT_KEYS = frozenset({"alphaapollo", "sources", "staticx"})
_ENTRYPOINT_ALPHAAPOLLO_KEYS = frozenset({"repository", "revision"})
_ENTRYPOINT_SOURCE_KEYS = frozenset({"path", "sha256"})
_ENTRYPOINT_STATICX_PATCH_KEYS = frozenset({"identity", "scope", "path", "sha256"})
_ENTRYPOINT_STATICX_KEYS = frozenset(
    {
        "repository",
        "version",
        "revision",
        "sourceSha256",
        "patch",
        "patchedWheelSha256",
    }
)
_PLATFORM_KEYS = frozenset({"os", "architecture", "libc"})
_ARTIFACT_KEYS = frozenset({"basename", "sha256", "mode", "sandboxPath"})
_EXPECTED_KEYS = frozenset({"version", "userAgent"})
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_REVISION = re.compile(r"[0-9a-f]{40}\Z")
_IDENTITY = re.compile(r"[0-9A-Za-z][0-9A-Za-z._+-]{0,127}\Z")
_BASENAME = re.compile(r"[0-9A-Za-z][0-9A-Za-z._+-]{0,127}\Z")
_MODE = re.compile(r"0[0-7]{3}\Z")
_VERSION = re.compile(r"[0-9A-Za-z][0-9A-Za-z._+-]{0,127}\Z")
_SUPPORTED_ARCHITECTURES = frozenset({"aarch64", "x86_64"})
_SUPPORTED_LIBCS = frozenset({"glibc", "musl"})
_MAX_MANIFEST_BYTES = 1024 * 1024
_READ_CHUNK_BYTES = 1024 * 1024


class CodexReleaseError(RuntimeError):
    """The selected release could not prove the reviewed runtime identity."""


@dataclass(frozen=True, slots=True)
class _FileIdentity:
    device: int
    inode: int
    mode: int
    links: int
    uid: int
    gid: int
    size: int
    modified_ns: int
    changed_ns: int


class _OwnedFd:
    """Own one descriptor with an idempotent, thread-safe close operation."""

    def __init__(self, fd: int) -> None:
        self._fd = fd
        self._lock = threading.Lock()

    @property
    def fd(self) -> int:
        with self._lock:
            if self._fd < 0:
                raise RuntimeError("verified Codex artifact is closed")
            return self._fd

    def close(self) -> None:
        with self._lock:
            fd, self._fd = self._fd, -1
        if fd >= 0:
            with contextlib.suppress(OSError):
                os.close(fd)

    def __del__(self) -> None:  # pragma: no cover - defensive leak guard
        self.close()


@dataclass(frozen=True, slots=True)
class _UpstreamManifest:
    repository: str
    version: str
    revision: str
    source_sha256: str


@dataclass(frozen=True, slots=True)
class _PatchManifest:
    identity: str
    sha256: str


@dataclass(frozen=True, slots=True)
class _EntrypointSourceManifest:
    path: str
    sha256: str


@dataclass(frozen=True, slots=True)
class _StaticxManifest:
    repository: str
    version: str
    revision: str
    source_sha256: str
    patch_identity: str
    patch_path: str
    patch_sha256: str
    patched_wheel_sha256: str


@dataclass(frozen=True, slots=True)
class _EntrypointManifest:
    alphaapollo_repository: str
    alphaapollo_revision: str
    relay_source: _EntrypointSourceManifest
    supervisor_source: _EntrypointSourceManifest
    launcher_source: _EntrypointSourceManifest
    staticx: _StaticxManifest


@dataclass(frozen=True, slots=True)
class _PlatformManifest:
    os: str
    architecture: str
    libc: str


@dataclass(frozen=True, slots=True)
class _ArtifactManifest:
    basename: str
    sha256: str
    mode: str
    sandbox_path: PurePosixPath


@dataclass(frozen=True, slots=True)
class _ExpectedManifest:
    version: str
    user_agent: str


@dataclass(frozen=True, slots=True)
class _CodexReleaseManifest:
    upstream: _UpstreamManifest
    patch: _PatchManifest
    entrypoint: _EntrypointManifest
    platform: _PlatformManifest
    artifacts: Mapping[str, _ArtifactManifest]
    expected: _ExpectedManifest


@dataclass(frozen=True, slots=True)
class VerifiedCodexArtifact:
    """One manifest-matched executable whose verified descriptor remains open."""

    role: str
    basename: str
    sha256: str
    mode: str
    sandbox_path: PurePosixPath
    _source_path: Path = field(repr=False, compare=False)
    _source_inode: tuple[int, int] = field(repr=False, compare=False)
    _fd_owner: _OwnedFd = field(repr=False, compare=False)
    _runtime_asset: PinnedRuntimeAsset = field(repr=False, compare=False)

    @property
    def fd(self) -> int:
        """Return the caller-owned verified descriptor while this artifact is open."""

        return self._fd_owner.fd

    @property
    def source_path(self) -> Path:
        """Return the original host spelling used only for argv projection."""

        return self._source_path

    @property
    def runtime_asset(self) -> PinnedRuntimeAsset:
        """Return the non-owning Bubblewrap projection for this verified descriptor."""

        _ = self._fd_owner.fd
        return self._runtime_asset

    def close(self) -> None:
        """Idempotently close this artifact's verified descriptor."""

        self._fd_owner.close()


@dataclass(frozen=True, slots=True)
class VerifiedCodexRelease:
    """A complete reviewed Codex runtime and its still-open artifact capabilities."""

    manifest_sha256: str
    upstream_repository: str
    upstream_version: str
    upstream_revision: str
    upstream_source_sha256: str
    patch_identity: str
    patch_sha256: str
    _entrypoint: _EntrypointManifest = field(repr=False, compare=False)
    platform_os: str
    platform_architecture: str
    platform_libc: str
    expected_version: str
    expected_user_agent: str
    codex_artifact: VerifiedCodexArtifact
    relay_artifact: VerifiedCodexArtifact
    supervisor_artifact: VerifiedCodexArtifact

    @property
    def artifacts(self) -> tuple[VerifiedCodexArtifact, ...]:
        """Return the three artifacts in stable launch-manifest order."""

        return (self.codex_artifact, self.relay_artifact, self.supervisor_artifact)

    @property
    def runtime_assets(self) -> tuple[PinnedRuntimeAsset, ...]:
        """Return all verified artifacts ready for one Bubblewrap runner."""

        return tuple(artifact.runtime_asset for artifact in self.artifacts)

    @property
    def entrypoint_metadata(self) -> dict[str, Any]:
        """Return the closed entrypoint source and StaticX build provenance."""

        entrypoint = self._entrypoint
        sources = {
            role: {
                "path": source.path,
                "sha256": source.sha256,
            }
            for role, source in (
                ("relay", entrypoint.relay_source),
                ("supervisor", entrypoint.supervisor_source),
                ("launcher", entrypoint.launcher_source),
            )
        }
        staticx = entrypoint.staticx
        return {
            "alphaapollo": {
                "repository": entrypoint.alphaapollo_repository,
                "revision": entrypoint.alphaapollo_revision,
            },
            "sources": sources,
            "staticx": {
                "repository": staticx.repository,
                "version": staticx.version,
                "revision": staticx.revision,
                "sourceSha256": staticx.source_sha256,
                "patch": {
                    "identity": staticx.patch_identity,
                    "scope": _STATICX_PATCH_SCOPE,
                    "path": staticx.patch_path,
                    "sha256": staticx.patch_sha256,
                },
                "patchedWheelSha256": staticx.patched_wheel_sha256,
            },
        }

    @property
    def entrypoint_identity(self) -> dict[str, Any]:
        """Return location-free entrypoint evidence for persisted run identity."""

        entrypoint = self._entrypoint
        staticx = entrypoint.staticx
        return {
            "alphaapollo_revision": entrypoint.alphaapollo_revision,
            "source_sha256": {
                "relay": entrypoint.relay_source.sha256,
                "supervisor": entrypoint.supervisor_source.sha256,
                "launcher": entrypoint.launcher_source.sha256,
            },
            "staticx": {
                "version": staticx.version,
                "revision": staticx.revision,
                "source_sha256": staticx.source_sha256,
                "patch_identity": staticx.patch_identity,
                "patch_sha256": staticx.patch_sha256,
                "patched_wheel_sha256": staticx.patched_wheel_sha256,
            },
        }

    @property
    def metadata(self) -> dict[str, Any]:
        """Return auditable identity metadata without host paths or descriptors."""

        artifacts = {
            artifact.role: {
                "basename": artifact.basename,
                "sha256": artifact.sha256,
                "mode": artifact.mode,
                "sandboxPath": str(artifact.sandbox_path),
            }
            for artifact in self.artifacts
        }
        return {
            "schemaVersion": _SCHEMA_VERSION,
            "manifestSha256": self.manifest_sha256,
            "upstream": {
                "repository": self.upstream_repository,
                "version": self.upstream_version,
                "revision": self.upstream_revision,
                "sourceSha256": self.upstream_source_sha256,
            },
            "patch": {
                "identity": self.patch_identity,
                "scope": "mcp-only",
                "sha256": self.patch_sha256,
            },
            "entrypoint": self.entrypoint_metadata,
            "platform": {
                "os": self.platform_os,
                "architecture": self.platform_architecture,
                "libc": self.platform_libc,
            },
            "artifacts": artifacts,
            "expected": {
                "version": self.expected_version,
                "userAgent": self.expected_user_agent,
            },
            "verification": {
                "closedManifest": True,
                "artifactSha256": True,
                "artifactMode": True,
                "immutableArtifactSnapshot": True,
                "entrypointProvenanceSchema": True,
                "platform": True,
                "pinnedFileDescriptors": True,
            },
        }

    def close(self) -> None:
        """Idempotently close every verified artifact descriptor."""

        for artifact in self.artifacts:
            artifact.close()

    def __enter__(self) -> VerifiedCodexRelease:
        return self

    def __exit__(self, _exc_type: object, _exc: object, _traceback: object) -> bool:
        self.close()
        return False


def verify_codex_release(
    manifest_path: Path,
    *,
    release_root: Path,
) -> VerifiedCodexRelease:
    """Verify a closed release manifest and keep its exact executable files open."""

    manifest_directory_fd = -1
    release_directory_fd = -1
    opened_artifacts: list[VerifiedCodexArtifact] = []
    try:
        manifest_directory_fd, manifest_basename = _open_parent_directory(
            manifest_path,
            where="Codex release manifest",
        )
        manifest_fd = _open_relative_file(
            manifest_directory_fd,
            manifest_basename,
            where="Codex release manifest",
        )
        try:
            manifest_bytes = _read_stable_file(
                manifest_fd,
                max_bytes=_MAX_MANIFEST_BYTES,
                where="Codex release manifest",
            )
        finally:
            os.close(manifest_fd)
        manifest = _parse_manifest(manifest_bytes)
        _verify_platform(manifest.platform)

        release_directory_fd, normalized_root = _open_directory(
            release_root,
            where="Codex release root",
        )
        identities: set[tuple[int, int]] = set()
        for role in _ARTIFACT_ROLES:
            declaration = manifest.artifacts[role]
            artifact = _verify_artifact(
                release_directory_fd,
                normalized_root,
                role=role,
                declaration=declaration,
            )
            identity_key = artifact._source_inode
            if identity_key in identities:
                artifact.close()
                raise CodexReleaseError("Codex release artifacts must be distinct files")
            identities.add(identity_key)
            opened_artifacts.append(artifact)

        by_role = {artifact.role: artifact for artifact in opened_artifacts}
        return VerifiedCodexRelease(
            manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(),
            upstream_repository=manifest.upstream.repository,
            upstream_version=manifest.upstream.version,
            upstream_revision=manifest.upstream.revision,
            upstream_source_sha256=manifest.upstream.source_sha256,
            patch_identity=manifest.patch.identity,
            patch_sha256=manifest.patch.sha256,
            _entrypoint=manifest.entrypoint,
            platform_os=manifest.platform.os,
            platform_architecture=manifest.platform.architecture,
            platform_libc=manifest.platform.libc,
            expected_version=manifest.expected.version,
            expected_user_agent=manifest.expected.user_agent,
            codex_artifact=by_role["codex"],
            relay_artifact=by_role["relay"],
            supervisor_artifact=by_role["supervisor"],
        )
    except BaseException:
        for artifact in opened_artifacts:
            artifact.close()
        raise
    finally:
        if manifest_directory_fd >= 0:
            with contextlib.suppress(OSError):
                os.close(manifest_directory_fd)
        if release_directory_fd >= 0:
            with contextlib.suppress(OSError):
                os.close(release_directory_fd)


def _parse_manifest(payload: bytes) -> _CodexReleaseManifest:
    try:
        text = payload.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise CodexReleaseError("Codex release manifest must be UTF-8 JSON") from exc
    try:
        raw = json.loads(text, object_pairs_hook=_unique_object)
    except (json.JSONDecodeError, _DuplicateKeyError) as exc:
        raise CodexReleaseError(f"Codex release manifest is invalid JSON: {exc}") from exc
    document = _mapping(raw, where="Codex release manifest")
    _require_keys(document, _TOP_LEVEL_KEYS, where="Codex release manifest")
    if document["schemaVersion"] != _SCHEMA_VERSION or isinstance(document["schemaVersion"], bool):
        raise CodexReleaseError(f"Codex release manifest schemaVersion must be {_SCHEMA_VERSION}")

    upstream_raw = _closed_mapping(
        document["upstream"],
        _UPSTREAM_KEYS,
        where="Codex release manifest upstream",
    )
    repository = _string(upstream_raw["repository"], where="upstream.repository")
    if repository != _UPSTREAM_REPOSITORY:
        raise CodexReleaseError(
            f"upstream.repository must be the official {_UPSTREAM_REPOSITORY} repository"
        )
    upstream = _UpstreamManifest(
        repository=repository,
        version=_matching_string(
            upstream_raw["version"],
            _VERSION,
            where="upstream.version",
        ),
        revision=_matching_string(
            upstream_raw["revision"],
            _REVISION,
            where="upstream.revision",
        ),
        source_sha256=_matching_string(
            upstream_raw["sourceSha256"],
            _SHA256,
            where="upstream.sourceSha256",
        ),
    )

    patch_raw = _closed_mapping(
        document["patch"],
        _PATCH_KEYS,
        where="Codex release manifest patch",
    )
    scope = _string(patch_raw["scope"], where="patch.scope")
    if scope != "mcp-only":
        raise CodexReleaseError("patch.scope must be 'mcp-only'")
    patch = _PatchManifest(
        identity=_matching_string(
            patch_raw["identity"],
            _IDENTITY,
            where="patch.identity",
        ),
        sha256=_matching_string(
            patch_raw["sha256"],
            _SHA256,
            where="patch.sha256",
        ),
    )

    entrypoint = _parse_entrypoint(document["entrypoint"])

    platform_raw = _closed_mapping(
        document["platform"],
        _PLATFORM_KEYS,
        where="Codex release manifest platform",
    )
    platform_manifest = _PlatformManifest(
        os=_string(platform_raw["os"], where="platform.os"),
        architecture=_string(
            platform_raw["architecture"],
            where="platform.architecture",
        ),
        libc=_string(platform_raw["libc"], where="platform.libc"),
    )
    if platform_manifest.os != "linux":
        raise CodexReleaseError("platform.os must be 'linux'")
    if platform_manifest.architecture not in _SUPPORTED_ARCHITECTURES:
        raise CodexReleaseError(
            f"platform.architecture must be one of {sorted(_SUPPORTED_ARCHITECTURES)}"
        )
    if platform_manifest.libc not in _SUPPORTED_LIBCS:
        raise CodexReleaseError(f"platform.libc must be one of {sorted(_SUPPORTED_LIBCS)}")

    artifacts_raw = _closed_mapping(
        document["artifacts"],
        frozenset(_ARTIFACT_ROLES),
        where="Codex release manifest artifacts",
    )
    artifacts = {role: _parse_artifact(artifacts_raw[role], role=role) for role in _ARTIFACT_ROLES}
    _validate_artifact_declarations(artifacts)

    expected_raw = _closed_mapping(
        document["expected"],
        _EXPECTED_KEYS,
        where="Codex release manifest expected",
    )
    expected = _ExpectedManifest(
        version=_printable_string(
            expected_raw["version"],
            where="expected.version",
        ),
        user_agent=_printable_string(
            expected_raw["userAgent"],
            where="expected.userAgent",
        ),
    )
    if expected.version != upstream.version:
        raise CodexReleaseError("expected.version must exactly match the reviewed upstream.version")
    return _CodexReleaseManifest(
        upstream=upstream,
        patch=patch,
        entrypoint=entrypoint,
        platform=platform_manifest,
        artifacts=artifacts,
        expected=expected,
    )


def _parse_entrypoint(value: Any) -> _EntrypointManifest:
    document = _closed_mapping(
        value,
        _ENTRYPOINT_KEYS,
        where="Codex release manifest entrypoint",
    )
    alphaapollo_raw = _closed_mapping(
        document["alphaapollo"],
        _ENTRYPOINT_ALPHAAPOLLO_KEYS,
        where="Codex release manifest entrypoint.alphaapollo",
    )
    alphaapollo_repository = _string(
        alphaapollo_raw["repository"],
        where="entrypoint.alphaapollo.repository",
    )
    if alphaapollo_repository != _ALPHAAPOLLO_REPOSITORY:
        raise CodexReleaseError(
            "entrypoint.alphaapollo.repository must be the official AlphaApollo repository"
        )

    sources_raw = _closed_mapping(
        document["sources"],
        frozenset(_ENTRYPOINT_SOURCE_PATHS),
        where="Codex release manifest entrypoint.sources",
    )
    sources = {
        role: _parse_entrypoint_source(sources_raw[role], role=role)
        for role in _ENTRYPOINT_SOURCE_PATHS
    }

    staticx_raw = _closed_mapping(
        document["staticx"],
        _ENTRYPOINT_STATICX_KEYS,
        where="Codex release manifest entrypoint.staticx",
    )
    staticx_repository = _string(
        staticx_raw["repository"],
        where="entrypoint.staticx.repository",
    )
    if staticx_repository != _STATICX_REPOSITORY:
        raise CodexReleaseError(
            "entrypoint.staticx.repository must be the official StaticX repository"
        )
    staticx_version = _matching_string(
        staticx_raw["version"],
        _VERSION,
        where="entrypoint.staticx.version",
    )
    if staticx_version != _STATICX_VERSION:
        raise CodexReleaseError(f"entrypoint.staticx.version must be {_STATICX_VERSION}")
    staticx_revision = _matching_string(
        staticx_raw["revision"],
        _REVISION,
        where="entrypoint.staticx.revision",
    )
    if staticx_revision != _STATICX_REVISION:
        raise CodexReleaseError("entrypoint.staticx.revision is not the reviewed revision")
    staticx_source_sha256 = _matching_string(
        staticx_raw["sourceSha256"],
        _SHA256,
        where="entrypoint.staticx.sourceSha256",
    )
    if staticx_source_sha256 != _STATICX_SOURCE_SHA256:
        raise CodexReleaseError("entrypoint.staticx.sourceSha256 is not the reviewed source")
    staticx_patch_raw = _closed_mapping(
        staticx_raw["patch"],
        _ENTRYPOINT_STATICX_PATCH_KEYS,
        where="Codex release manifest entrypoint.staticx.patch",
    )
    staticx_patch_identity = _matching_string(
        staticx_patch_raw["identity"],
        _IDENTITY,
        where="entrypoint.staticx.patch.identity",
    )
    if staticx_patch_identity != _STATICX_PATCH_IDENTITY:
        raise CodexReleaseError(
            f"entrypoint.staticx.patch.identity must be {_STATICX_PATCH_IDENTITY}"
        )
    staticx_patch_scope = _string(
        staticx_patch_raw["scope"],
        where="entrypoint.staticx.patch.scope",
    )
    if staticx_patch_scope != _STATICX_PATCH_SCOPE:
        raise CodexReleaseError(f"entrypoint.staticx.patch.scope must be {_STATICX_PATCH_SCOPE!r}")
    staticx_patch_path = _string(
        staticx_patch_raw["path"],
        where="entrypoint.staticx.patch.path",
    )
    if staticx_patch_path != _STATICX_PATCH_PATH:
        raise CodexReleaseError(
            "entrypoint.staticx.patch.path must be the canonical reviewed patch path"
        )
    staticx_patch_sha256 = _matching_string(
        staticx_patch_raw["sha256"],
        _SHA256,
        where="entrypoint.staticx.patch.sha256",
    )
    if staticx_patch_sha256 != _STATICX_PATCH_SHA256:
        raise CodexReleaseError("entrypoint.staticx.patch.sha256 is not the reviewed patch")
    staticx = _StaticxManifest(
        repository=staticx_repository,
        version=staticx_version,
        revision=staticx_revision,
        source_sha256=staticx_source_sha256,
        patch_identity=staticx_patch_identity,
        patch_path=staticx_patch_path,
        patch_sha256=staticx_patch_sha256,
        patched_wheel_sha256=_matching_string(
            staticx_raw["patchedWheelSha256"],
            _SHA256,
            where="entrypoint.staticx.patchedWheelSha256",
        ),
    )
    return _EntrypointManifest(
        alphaapollo_repository=alphaapollo_repository,
        alphaapollo_revision=_matching_string(
            alphaapollo_raw["revision"],
            _REVISION,
            where="entrypoint.alphaapollo.revision",
        ),
        relay_source=sources["relay"],
        supervisor_source=sources["supervisor"],
        launcher_source=sources["launcher"],
        staticx=staticx,
    )


def _parse_entrypoint_source(value: Any, *, role: str) -> _EntrypointSourceManifest:
    document = _closed_mapping(
        value,
        _ENTRYPOINT_SOURCE_KEYS,
        where=f"Codex release manifest entrypoint.sources.{role}",
    )
    path = _string(document["path"], where=f"entrypoint.sources.{role}.path")
    expected_path = _ENTRYPOINT_SOURCE_PATHS[role]
    if path != expected_path:
        raise CodexReleaseError(
            f"entrypoint.sources.{role}.path must be the canonical reviewed source path"
        )
    return _EntrypointSourceManifest(
        path=path,
        sha256=_matching_string(
            document["sha256"],
            _SHA256,
            where=f"entrypoint.sources.{role}.sha256",
        ),
    )


def _parse_artifact(value: Any, *, role: str) -> _ArtifactManifest:
    document = _closed_mapping(
        value,
        _ARTIFACT_KEYS,
        where=f"Codex release manifest artifacts.{role}",
    )
    basename = _matching_string(
        document["basename"],
        _BASENAME,
        where=f"artifacts.{role}.basename",
    )
    if basename in {".", ".."}:
        raise CodexReleaseError(f"artifacts.{role}.basename must name one file")
    mode = _matching_string(
        document["mode"],
        _MODE,
        where=f"artifacts.{role}.mode",
    )
    mode_value = int(mode, 8)
    if not mode_value & 0o111:
        raise CodexReleaseError(f"artifacts.{role}.mode must be executable")
    if mode_value & 0o022:
        raise CodexReleaseError(f"artifacts.{role}.mode must not be group/world writable")
    sandbox_path = _sandbox_path(
        document["sandboxPath"],
        where=f"artifacts.{role}.sandboxPath",
    )
    return _ArtifactManifest(
        basename=basename,
        sha256=_matching_string(
            document["sha256"],
            _SHA256,
            where=f"artifacts.{role}.sha256",
        ),
        mode=mode,
        sandbox_path=sandbox_path,
    )


def _validate_artifact_declarations(
    artifacts: Mapping[str, _ArtifactManifest],
) -> None:
    basenames = [artifacts[role].basename for role in _ARTIFACT_ROLES]
    if len(set(basenames)) != len(basenames):
        raise CodexReleaseError("Codex release artifact basenames must be unique")
    paths = [artifacts[role].sandbox_path for role in _ARTIFACT_ROLES]
    for index, path in enumerate(paths):
        for other in paths[index + 1 :]:
            if path.is_relative_to(other) or other.is_relative_to(path):
                raise CodexReleaseError(
                    "Codex release artifact sandboxPath values must not overlap"
                )


def _verify_artifact(
    release_directory_fd: int,
    release_root: Path,
    *,
    role: str,
    declaration: _ArtifactManifest,
) -> VerifiedCodexArtifact:
    source_fd = _open_relative_file(
        release_directory_fd,
        declaration.basename,
        where=f"Codex {role} artifact",
    )
    owner: _OwnedFd | None = None
    try:
        before = _file_identity(os.fstat(source_fd))
        if not stat.S_ISREG(before.mode):
            raise CodexReleaseError(f"Codex {role} artifact must be a regular file")
        observed_mode = stat.S_IMODE(before.mode)
        expected_mode = int(declaration.mode, 8)
        if before.mode & (stat.S_ISUID | stat.S_ISGID):
            raise CodexReleaseError(f"Codex {role} artifact must not be setuid or setgid")
        if observed_mode != expected_mode:
            raise CodexReleaseError(
                f"Codex {role} artifact mode mismatch: "
                f"expected {declaration.mode}, found {observed_mode:#06o}"
            )
        if not observed_mode & 0o111:
            raise CodexReleaseError(f"Codex {role} artifact must be executable")
        if before.size <= 0:
            raise CodexReleaseError(f"Codex {role} artifact must not be empty")
        snapshot_fd = _immutable_artifact_snapshot(
            source_fd,
            size=before.size,
            mode=observed_mode,
            expected_sha256=declaration.sha256,
            where=f"Codex {role} artifact",
        )
        owner = _OwnedFd(snapshot_fd)
        after = _file_identity(os.fstat(source_fd))
        if after != before:
            raise CodexReleaseError(f"Codex {role} artifact changed while it was verified")
        source_path = release_root / declaration.basename
        runtime_asset = PinnedRuntimeAsset(
            source_path=source_path,
            sandbox_path=declaration.sandbox_path,
            fd=snapshot_fd,
        )
        return VerifiedCodexArtifact(
            role=role,
            basename=declaration.basename,
            sha256=declaration.sha256,
            mode=declaration.mode,
            sandbox_path=declaration.sandbox_path,
            _source_path=source_path,
            _source_inode=(before.device, before.inode),
            _fd_owner=owner,
            _runtime_asset=runtime_asset,
        )
    except BaseException:
        if owner is not None:
            owner.close()
        raise
    finally:
        with contextlib.suppress(OSError):
            os.close(source_fd)


def _immutable_artifact_snapshot(
    source_fd: int,
    *,
    size: int,
    mode: int,
    expected_sha256: str,
    where: str,
) -> int:
    """Copy verified bytes into an inode that cannot change before launch."""

    if sys.platform.startswith("linux"):
        snapshot_fd = _new_sealable_memfd(where=where)
        try:
            actual_sha256 = _copy_artifact_bytes(
                source_fd,
                snapshot_fd,
                size=size,
                where=where,
            )
            if actual_sha256 != expected_sha256:
                raise CodexReleaseError(f"{where} SHA-256 mismatch")
            os.fchmod(snapshot_fd, mode & ~0o222)
            _seal_memfd(snapshot_fd, where=where)
            if _sha256_fd(snapshot_fd) != expected_sha256:
                raise CodexReleaseError(f"{where} immutable snapshot SHA-256 mismatch")
            return snapshot_fd
        except BaseException:
            with contextlib.suppress(OSError):
                os.close(snapshot_fd)
            raise

    # The release is rejected on non-Linux hosts before production reaches
    # this path. Keep unit tests portable with an unlinked inode for which the
    # only surviving capability is read-only.
    return _unlinked_read_only_snapshot(
        source_fd,
        size=size,
        mode=mode,
        expected_sha256=expected_sha256,
        where=where,
    )


def _new_sealable_memfd(*, where: str) -> int:
    create = getattr(os, "memfd_create", None)
    if not callable(create):
        raise CodexReleaseError(f"{where} requires Linux memfd sealing")
    flags = getattr(os, "MFD_CLOEXEC", 0x0001) | getattr(
        os,
        "MFD_ALLOW_SEALING",
        0x0002,
    )
    flags |= getattr(os, "MFD_EXEC", 0)
    try:
        return create("alphaapollo-reviewed-codex", flags)
    except OSError as exc:
        raise CodexReleaseError(f"{where} immutable memfd could not be created") from exc


def _seal_memfd(fd: int, *, where: str) -> None:
    try:
        import fcntl

        add_seals = fcntl.F_ADD_SEALS
        get_seals = fcntl.F_GET_SEALS
        seals = fcntl.F_SEAL_SEAL | fcntl.F_SEAL_SHRINK | fcntl.F_SEAL_GROW | fcntl.F_SEAL_WRITE
        fcntl.fcntl(fd, add_seals, seals)
        observed = fcntl.fcntl(fd, get_seals)
    except (AttributeError, OSError) as exc:
        raise CodexReleaseError(f"{where} immutable memfd could not be sealed") from exc
    if observed & seals != seals:
        raise CodexReleaseError(f"{where} immutable memfd seals are incomplete")


def _unlinked_read_only_snapshot(
    source_fd: int,
    *,
    size: int,
    mode: int,
    expected_sha256: str,
    where: str,
) -> int:
    directory = Path(tempfile.mkdtemp(prefix="alphaapollo-reviewed-codex-"))
    path = directory / "artifact"
    writable_fd = -1
    read_only_fd = -1
    try:
        writable_fd = os.open(
            path,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC | os.O_NOFOLLOW,
            0o600,
        )
        actual_sha256 = _copy_artifact_bytes(
            source_fd,
            writable_fd,
            size=size,
            where=where,
        )
        if actual_sha256 != expected_sha256:
            raise CodexReleaseError(f"{where} SHA-256 mismatch")
        os.fchmod(writable_fd, mode & ~0o222)
        os.fsync(writable_fd)
        read_only_fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW)
        if _descriptor_inode(writable_fd) != _descriptor_inode(read_only_fd):
            raise CodexReleaseError(f"{where} portable snapshot changed while reopened")
        path.unlink()
        os.close(writable_fd)
        writable_fd = -1
        if _sha256_fd(read_only_fd) != expected_sha256:
            raise CodexReleaseError(f"{where} portable snapshot SHA-256 mismatch")
        result, read_only_fd = read_only_fd, -1
        return result
    except OSError as exc:
        raise CodexReleaseError(f"{where} portable immutable snapshot failed") from exc
    finally:
        for descriptor in (writable_fd, read_only_fd):
            if descriptor >= 0:
                with contextlib.suppress(OSError):
                    os.close(descriptor)
        with contextlib.suppress(OSError):
            path.unlink()
        with contextlib.suppress(OSError):
            directory.rmdir()


def _copy_artifact_bytes(
    source_fd: int,
    target_fd: int,
    *,
    size: int,
    where: str,
) -> str:
    os.lseek(source_fd, 0, os.SEEK_SET)
    digest = hashlib.sha256()
    remaining = size
    while remaining:
        chunk = os.read(source_fd, min(_READ_CHUNK_BYTES, remaining))
        if not chunk:
            raise CodexReleaseError(f"{where} was truncated while copied")
        digest.update(chunk)
        view = memoryview(chunk)
        while view:
            written = os.write(target_fd, view)
            if written <= 0:
                raise CodexReleaseError(f"{where} immutable snapshot write made no progress")
            view = view[written:]
        remaining -= len(chunk)
    if os.read(source_fd, 1):
        raise CodexReleaseError(f"{where} grew while copied")
    os.lseek(target_fd, 0, os.SEEK_SET)
    return digest.hexdigest()


def _verify_platform(expected: _PlatformManifest) -> None:
    actual_os = platform.system().lower()
    if actual_os != expected.os:
        raise CodexReleaseError(
            "Codex release platform mismatch: "
            f"expected os={expected.os}, found {actual_os or 'unknown'}"
        )
    actual_architecture = _normalize_architecture(platform.machine())
    if actual_architecture != expected.architecture:
        raise CodexReleaseError(
            "Codex release platform mismatch: "
            f"expected architecture={expected.architecture}, "
            f"found {actual_architecture or 'unknown'}"
        )
    actual_libc = _normalize_libc(platform.libc_ver()[0])
    if actual_libc != expected.libc:
        raise CodexReleaseError(
            "Codex release platform mismatch: "
            f"expected libc={expected.libc}, found {actual_libc or 'unknown'}"
        )


def _normalize_architecture(value: str) -> str:
    normalized = value.strip().lower()
    return {"amd64": "x86_64", "arm64": "aarch64"}.get(
        normalized,
        normalized,
    )


def _normalize_libc(value: str) -> str:
    normalized = value.strip().lower()
    return {"gnu libc": "glibc", "libc": "glibc"}.get(
        normalized,
        normalized,
    )


def _open_parent_directory(
    path: Path,
    *,
    where: str,
) -> tuple[int, str]:
    normalized = _absolute_path(path, where=where)
    if normalized.name in {"", ".", ".."}:
        raise CodexReleaseError(f"{where} must name one file")
    directory_fd, _directory = _open_directory(
        normalized.parent,
        where=f"{where} parent",
    )
    return directory_fd, normalized.name


def _open_directory(path: Path, *, where: str) -> tuple[int, Path]:
    normalized = _absolute_path(path, where=where)
    if normalized == Path(normalized.anchor):
        raise ValueError(f"{where} must not be the filesystem root")
    flags = os.O_RDONLY | os.O_CLOEXEC | os.O_DIRECTORY | os.O_NOFOLLOW
    try:
        current = os.open(normalized.anchor, flags)
    except OSError as exc:
        raise CodexReleaseError(f"{where} root directory could not be opened") from exc
    try:
        for component in normalized.parts[1:]:
            try:
                child = os.open(component, flags, dir_fd=current)
            except OSError as exc:
                raise CodexReleaseError(
                    f"{where} must contain only existing non-symlink directories"
                ) from exc
            os.close(current)
            current = child
        return current, normalized
    except BaseException:
        with contextlib.suppress(OSError):
            os.close(current)
        raise


def _absolute_path(value: Path, *, where: str) -> Path:
    if not isinstance(value, Path):
        raise TypeError(f"{where} must be a Path")
    encoded = os.fspath(value)
    if "\0" in encoded:
        raise ValueError(f"{where} must not contain null bytes")
    if not value.is_absolute() or value.anchor != "/":
        raise ValueError(f"{where} must be an absolute path")
    if any(part in {".", ".."} for part in value.parts):
        raise ValueError(f"{where} must be a normalized path")
    return value


def _open_relative_file(
    directory_fd: int,
    basename: str,
    *,
    where: str,
) -> int:
    if not _BASENAME.fullmatch(basename) or basename in {".", ".."}:
        raise CodexReleaseError(f"{where} must use a safe basename")
    flags = os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK
    try:
        return os.open(basename, flags, dir_fd=directory_fd)
    except OSError as exc:
        raise CodexReleaseError(f"{where} could not be opened without following symlinks") from exc


def _read_stable_file(
    fd: int,
    *,
    max_bytes: int,
    where: str,
) -> bytes:
    before = _file_identity(os.fstat(fd))
    if not stat.S_ISREG(before.mode):
        raise CodexReleaseError(f"{where} must be a regular file")
    if before.size > max_bytes:
        raise CodexReleaseError(f"{where} exceeds the {max_bytes}-byte limit")
    os.lseek(fd, 0, os.SEEK_SET)
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = os.read(
            fd,
            min(_READ_CHUNK_BYTES, max_bytes + 1 - total),
        )
        if not chunk:
            break
        chunks.append(chunk)
        total += len(chunk)
        if total > max_bytes:
            raise CodexReleaseError(f"{where} exceeds the {max_bytes}-byte limit")
    after = _file_identity(os.fstat(fd))
    if after != before:
        raise CodexReleaseError(f"{where} changed while it was read")
    return b"".join(chunks)


def _sha256_fd(fd: int) -> str:
    digest = hashlib.sha256()
    os.lseek(fd, 0, os.SEEK_SET)
    while True:
        chunk = os.read(fd, _READ_CHUNK_BYTES)
        if not chunk:
            os.lseek(fd, 0, os.SEEK_SET)
            return digest.hexdigest()
        digest.update(chunk)


def _file_identity(value: os.stat_result) -> _FileIdentity:
    return _FileIdentity(
        device=value.st_dev,
        inode=value.st_ino,
        mode=value.st_mode,
        links=value.st_nlink,
        uid=value.st_uid,
        gid=value.st_gid,
        size=value.st_size,
        modified_ns=value.st_mtime_ns,
        changed_ns=value.st_ctime_ns,
    )


def _descriptor_inode(fd: int) -> tuple[int, int]:
    value = os.fstat(fd)
    return value.st_dev, value.st_ino


def _sandbox_path(value: Any, *, where: str) -> PurePosixPath:
    encoded = _string(value, where=where)
    if "\0" in encoded or any(part in {"", ".", ".."} for part in encoded.split("/")[1:]):
        raise CodexReleaseError(f"{where} must be a normalized absolute path")
    path = PurePosixPath(encoded)
    if not path.is_absolute() or path.anchor != "/" or path == PurePosixPath("/"):
        raise CodexReleaseError(f"{where} must be a normalized absolute path")
    if not path.is_relative_to(PurePosixPath("/runtime")):
        raise CodexReleaseError(f"{where} must be below /runtime")
    return path


def _closed_mapping(
    value: Any,
    keys: frozenset[str],
    *,
    where: str,
) -> Mapping[str, Any]:
    document = _mapping(value, where=where)
    _require_keys(document, keys, where=where)
    return document


def _mapping(value: Any, *, where: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise CodexReleaseError(f"{where} must be an object")
    if any(not isinstance(key, str) for key in value):
        raise CodexReleaseError(f"{where} keys must be strings")
    return value


def _require_keys(
    value: Mapping[str, Any],
    keys: frozenset[str],
    *,
    where: str,
) -> None:
    missing = sorted(keys - set(value))
    unknown = sorted(set(value) - keys)
    if missing:
        raise CodexReleaseError(f"{where} is missing required keys: {missing}")
    if unknown:
        raise CodexReleaseError(f"{where} has unknown keys: {unknown}")


def _string(value: Any, *, where: str) -> str:
    if not isinstance(value, str) or not value:
        raise CodexReleaseError(f"{where} must be a non-empty string")
    return value


def _matching_string(
    value: Any,
    pattern: re.Pattern[str],
    *,
    where: str,
) -> str:
    encoded = _string(value, where=where)
    if pattern.fullmatch(encoded) is None:
        raise CodexReleaseError(f"{where} has an invalid format")
    return encoded


def _printable_string(value: Any, *, where: str) -> str:
    encoded = _string(value, where=where)
    if len(encoded) > 512 or any(
        ord(character) < 0x20 or ord(character) == 0x7F for character in encoded
    ):
        raise CodexReleaseError(f"{where} must be a bounded printable string")
    return encoded


class _DuplicateKeyError(ValueError):
    pass


def _unique_object(items: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in items:
        if key in result:
            raise _DuplicateKeyError(f"duplicate key {key!r}")
        result[key] = value
    return result
