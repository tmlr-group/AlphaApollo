# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Security contracts for reviewed native Codex release identity."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import pytest

from alphaapollo.reasoning.runtime.external.agents._codex import release as release_module
from alphaapollo.reasoning.runtime.external.agents._codex.release import (
    CodexReleaseError,
    verify_codex_release,
)

_REVISION = "1" * 40
_SOURCE_SHA256 = "2" * 64
_PATCH_SHA256 = "3" * 64
_ALPHAAPOLLO_REVISION = "4" * 40
_RELAY_SOURCE_SHA256 = "5" * 64
_SUPERVISOR_SOURCE_SHA256 = "6" * 64
_LAUNCHER_SOURCE_SHA256 = "7" * 64
_STATICX_PATCH_SHA256 = "9b2f7bd271168f898f8ba91aed140b8f31740f2a304c1ad51afb03bab6efe124"
_STATICX_WHEEL_SHA256 = "9" * 64
_STATICX_REVISION = "3da03dd6e2166ed862b82e44c3bd0dc98b5ceee5"
_STATICX_SOURCE_SHA256 = "d2cd98ac4df176b00a2d8add0e4685b7b1b37941e7f69eaa9c4ee18ee5efac04"


def _host_is_linux_x86_64_glibc(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(release_module.platform, "system", lambda: "Linux")
    monkeypatch.setattr(release_module.platform, "machine", lambda: "AMD64")
    monkeypatch.setattr(
        release_module.platform,
        "libc_ver",
        lambda: ("GNU libc", "2.35"),
    )


def _write_release(
    tmp_path: Path,
) -> tuple[Path, Path, dict[str, Any], dict[str, bytes]]:
    manifest_directory = tmp_path / "review"
    manifest_directory.mkdir()
    release_root = tmp_path / "release"
    release_root.mkdir()
    content = {
        "codex": b"reviewed mcp-only codex executable\n",
        "relay": b"reviewed http-to-uds relay\n",
        "supervisor": b"reviewed release supervisor\n",
    }
    artifacts: dict[str, dict[str, str]] = {}
    for role, payload in content.items():
        basename = f"alphaapollo-{role}"
        artifact = release_root / basename
        artifact.write_bytes(payload)
        artifact.chmod(0o755)
        artifacts[role] = {
            "basename": basename,
            "sha256": hashlib.sha256(payload).hexdigest(),
            "mode": "0755",
            "sandboxPath": f"/runtime/bin/{role}",
        }
    manifest = {
        "schemaVersion": 2,
        "upstream": {
            "repository": "https://github.com/openai/codex",
            "version": "0.151.0-alpha.7.2",
            "revision": _REVISION,
            "sourceSha256": _SOURCE_SHA256,
        },
        "patch": {
            "identity": "alphaapollo-mcp-only-v1",
            "scope": "mcp-only",
            "sha256": _PATCH_SHA256,
        },
        "entrypoint": {
            "alphaapollo": {
                "repository": "https://github.com/tmlr-group/AlphaApollo",
                "revision": _ALPHAAPOLLO_REVISION,
            },
            "sources": {
                "relay": {
                    "path": (
                        "docs/reasoning/releases/codex/0.151.0/entrypoints/"
                        "alphaapollo_release_relay.py"
                    ),
                    "sha256": _RELAY_SOURCE_SHA256,
                },
                "supervisor": {
                    "path": (
                        "docs/reasoning/releases/codex/0.151.0/entrypoints/"
                        "alphaapollo_codex_supervisor.py"
                    ),
                    "sha256": _SUPERVISOR_SOURCE_SHA256,
                },
                "launcher": {
                    "path": (
                        "docs/reasoning/releases/codex/0.151.0/entrypoints/static_bundle_launcher.c"
                    ),
                    "sha256": _LAUNCHER_SOURCE_SHA256,
                },
            },
            "staticx": {
                "repository": "https://github.com/JonathonReinhart/staticx",
                "version": "0.14.2",
                "revision": _STATICX_REVISION,
                "sourceSha256": _STATICX_SOURCE_SHA256,
                "patch": {
                    "identity": "alphaapollo-staticx-sealed-fd-v1",
                    "scope": "sealed-inherited-fd",
                    "path": (
                        "docs/reasoning/releases/codex/0.151.0/entrypoints/"
                        "alphaapollo-staticx-0.14.2-sealed-fd-v1.patch"
                    ),
                    "sha256": _STATICX_PATCH_SHA256,
                },
                "patchedWheelSha256": _STATICX_WHEEL_SHA256,
            },
        },
        "platform": {
            "os": "linux",
            "architecture": "x86_64",
            "libc": "glibc",
        },
        "artifacts": artifacts,
        "expected": {
            "version": "0.151.0-alpha.7.2",
            "userAgent": "codex_cli_rs/0.151.0-alpha.7.2",
        },
    }
    manifest_path = manifest_directory / "codex-release.json"
    _write_manifest(manifest_path, manifest)
    return manifest_path, release_root, manifest, content


def _write_manifest(path: Path, document: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(document, sort_keys=True, separators=(",", ":")),
        encoding="utf-8",
    )


def test_verified_release_keeps_exact_artifacts_open_and_metadata_path_free(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _host_is_linux_x86_64_glibc(monkeypatch)
    manifest_path, release_root, manifest, content = _write_release(tmp_path)

    release = verify_codex_release(
        manifest_path,
        release_root=release_root,
    )

    assert release.upstream_repository == "https://github.com/openai/codex"
    assert release.upstream_version == "0.151.0-alpha.7.2"
    assert release.upstream_revision == _REVISION
    assert release.patch_identity == "alphaapollo-mcp-only-v1"
    assert release.entrypoint_identity == {
        "alphaapollo_revision": _ALPHAAPOLLO_REVISION,
        "source_sha256": {
            "relay": _RELAY_SOURCE_SHA256,
            "supervisor": _SUPERVISOR_SOURCE_SHA256,
            "launcher": _LAUNCHER_SOURCE_SHA256,
        },
        "staticx": {
            "version": "0.14.2",
            "revision": _STATICX_REVISION,
            "source_sha256": _STATICX_SOURCE_SHA256,
            "patch_identity": "alphaapollo-staticx-sealed-fd-v1",
            "patch_sha256": _STATICX_PATCH_SHA256,
            "patched_wheel_sha256": _STATICX_WHEEL_SHA256,
        },
    }
    assert release.expected_version == "0.151.0-alpha.7.2"
    assert release.expected_user_agent == "codex_cli_rs/0.151.0-alpha.7.2"
    assert [artifact.role for artifact in release.artifacts] == [
        "codex",
        "relay",
        "supervisor",
    ]
    for artifact in release.artifacts:
        assert os.pread(artifact.fd, 4096, 0) == content[artifact.role]
        assert artifact.basename == manifest["artifacts"][artifact.role]["basename"]
        assert str(artifact.sandbox_path) == f"/runtime/bin/{artifact.role}"
        duplicate = artifact.runtime_asset.duplicate_fd()
        try:
            assert os.pread(duplicate, 4096, 0) == content[artifact.role]
        finally:
            os.close(duplicate)

    metadata = release.metadata
    encoded_metadata = json.dumps(metadata, sort_keys=True)
    assert str(tmp_path) not in encoded_metadata
    assert "source_path" not in encoded_metadata
    assert '"fd"' not in encoded_metadata
    assert metadata["verification"] == {
        "closedManifest": True,
        "artifactSha256": True,
        "artifactMode": True,
        "immutableArtifactSnapshot": True,
        "entrypointProvenanceSchema": True,
        "platform": True,
        "pinnedFileDescriptors": True,
    }
    assert metadata["entrypoint"] == manifest["entrypoint"]
    assert metadata["artifacts"]["codex"]["sandboxPath"] == "/runtime/bin/codex"
    expected_manifest_bytes = manifest_path.read_bytes()
    assert release.manifest_sha256 == hashlib.sha256(expected_manifest_bytes).hexdigest()

    descriptors = [artifact.fd for artifact in release.artifacts]
    release.close()
    release.close()
    for descriptor in descriptors:
        with pytest.raises(OSError):
            os.fstat(descriptor)
    with pytest.raises(RuntimeError, match="closed"):
        _ = release.codex_artifact.fd
    with pytest.raises(RuntimeError, match="closed"):
        _ = release.runtime_assets


@pytest.mark.parametrize(
    ("section", "mutation", "message"),
    [
        (None, lambda value: value.update({"extra": True}), "unknown keys"),
        (
            "upstream",
            lambda value: value.pop("revision"),
            "missing required keys",
        ),
        (
            "patch",
            lambda value: value.update({"notes": "not closed"}),
            "unknown keys",
        ),
        (
            "entrypoint",
            lambda value: value.update({"builder": "unreviewed"}),
            "unknown keys",
        ),
        (
            "staticx",
            lambda value: value.pop("patchedWheelSha256"),
            "missing required keys",
        ),
        (
            "staticx_patch",
            lambda value: value.update({"notes": "not closed"}),
            "unknown keys",
        ),
        (
            "relay_source",
            lambda value: value.update({"hostPath": "/tmp/untrusted"}),
            "unknown keys",
        ),
        (
            "platform",
            lambda value: value.pop("libc"),
            "missing required keys",
        ),
        (
            "expected",
            lambda value: value.update({"profile": "strict"}),
            "unknown keys",
        ),
        (
            "codex",
            lambda value: value.update({"hostPath": "/tmp/untrusted"}),
            "unknown keys",
        ),
    ],
)
def test_manifest_rejects_unknown_and_missing_keys_at_every_level(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    section: str | None,
    mutation: Any,
    message: str,
) -> None:
    _host_is_linux_x86_64_glibc(monkeypatch)
    manifest_path, release_root, manifest, _content = _write_release(tmp_path)
    target = manifest
    if section in {"upstream", "patch", "entrypoint", "platform", "expected"}:
        target = manifest[section]
    elif section == "staticx":
        target = manifest["entrypoint"]["staticx"]
    elif section == "staticx_patch":
        target = manifest["entrypoint"]["staticx"]["patch"]
    elif section == "relay_source":
        target = manifest["entrypoint"]["sources"]["relay"]
    elif section == "codex":
        target = manifest["artifacts"]["codex"]
    mutation(target)
    _write_manifest(manifest_path, manifest)

    with pytest.raises(CodexReleaseError, match=message):
        verify_codex_release(manifest_path, release_root=release_root)


def test_manifest_v1_is_rejected_because_it_omits_entrypoint_provenance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _host_is_linux_x86_64_glibc(monkeypatch)
    manifest_path, release_root, manifest, _content = _write_release(tmp_path)
    manifest["schemaVersion"] = 1
    _write_manifest(manifest_path, manifest)

    with pytest.raises(CodexReleaseError, match="schemaVersion must be 2"):
        verify_codex_release(manifest_path, release_root=release_root)


@pytest.mark.parametrize(
    ("section", "field", "value", "message"),
    [
        (
            "alphaapollo",
            "repository",
            "https://example.invalid/alphaapollo",
            "official AlphaApollo",
        ),
        (
            "relay_source",
            "path",
            "docs/unreviewed-relay.py",
            "canonical reviewed source path",
        ),
        ("staticx", "repository", "https://example.invalid/staticx", "official StaticX"),
        ("staticx", "version", "0.14.3", "version must be 0.14.2"),
        ("staticx", "revision", "a" * 40, "not the reviewed revision"),
        ("staticx", "sourceSha256", "b" * 64, "not the reviewed source"),
        (
            "staticx_patch",
            "identity",
            "unreviewed-staticx-patch",
            "patch.identity must be alphaapollo-staticx-sealed-fd-v1",
        ),
        ("staticx_patch", "scope", "arbitrary", "scope must be 'sealed-inherited-fd'"),
        (
            "staticx_patch",
            "path",
            "docs/unreviewed-staticx.patch",
            "canonical reviewed patch path",
        ),
        ("staticx_patch", "sha256", "8" * 64, "not the reviewed patch"),
    ],
)
def test_entrypoint_provenance_is_canonical(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    section: str,
    field: str,
    value: str,
    message: str,
) -> None:
    _host_is_linux_x86_64_glibc(monkeypatch)
    manifest_path, release_root, manifest, _content = _write_release(tmp_path)
    targets = {
        "alphaapollo": manifest["entrypoint"]["alphaapollo"],
        "relay_source": manifest["entrypoint"]["sources"]["relay"],
        "staticx": manifest["entrypoint"]["staticx"],
        "staticx_patch": manifest["entrypoint"]["staticx"]["patch"],
    }
    targets[section][field] = value
    _write_manifest(manifest_path, manifest)

    with pytest.raises(CodexReleaseError, match=message):
        verify_codex_release(manifest_path, release_root=release_root)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("repository", "https://example.invalid/codex", "official"),
        ("revision", "a" * 39, "revision.*invalid format"),
        ("sourceSha256", "A" * 64, "sourceSha256.*invalid format"),
    ],
)
def test_upstream_identity_is_exact_and_canonical(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    field: str,
    value: str,
    message: str,
) -> None:
    _host_is_linux_x86_64_glibc(monkeypatch)
    manifest_path, release_root, manifest, _content = _write_release(tmp_path)
    manifest["upstream"][field] = value
    _write_manifest(manifest_path, manifest)

    with pytest.raises(CodexReleaseError, match=message):
        verify_codex_release(manifest_path, release_root=release_root)


def test_expected_cli_version_must_match_reviewed_upstream_version(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _host_is_linux_x86_64_glibc(monkeypatch)
    manifest_path, release_root, manifest, _content = _write_release(tmp_path)
    manifest["expected"]["version"] = "0.152.0"
    _write_manifest(manifest_path, manifest)

    with pytest.raises(CodexReleaseError, match="expected.version"):
        verify_codex_release(manifest_path, release_root=release_root)


def test_artifact_sandbox_paths_are_absolute_runtime_paths_and_do_not_overlap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _host_is_linux_x86_64_glibc(monkeypatch)
    manifest_path, release_root, manifest, _content = _write_release(tmp_path)
    manifest["artifacts"]["relay"]["sandboxPath"] = "/workspace/relay"
    _write_manifest(manifest_path, manifest)
    with pytest.raises(CodexReleaseError, match="must be below /runtime"):
        verify_codex_release(manifest_path, release_root=release_root)

    manifest["artifacts"]["relay"]["sandboxPath"] = "/runtime/bin/codex/relay"
    _write_manifest(manifest_path, manifest)
    with pytest.raises(CodexReleaseError, match="must not overlap"):
        verify_codex_release(manifest_path, release_root=release_root)


def test_manifest_rejects_duplicate_json_keys(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _host_is_linux_x86_64_glibc(monkeypatch)
    manifest_path, release_root, _manifest, _content = _write_release(tmp_path)
    manifest_path.write_text(
        '{"schemaVersion":1,"schemaVersion":1}',
        encoding="utf-8",
    )

    with pytest.raises(CodexReleaseError, match="duplicate key"):
        verify_codex_release(manifest_path, release_root=release_root)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("os", "darwin", "platform.os"),
        ("architecture", "i686", "platform.architecture"),
        ("libc", "uclibc", "platform.libc"),
    ],
)
def test_manifest_supports_only_declared_linux_platforms(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    field: str,
    value: str,
    message: str,
) -> None:
    _host_is_linux_x86_64_glibc(monkeypatch)
    manifest_path, release_root, manifest, _content = _write_release(tmp_path)
    manifest["platform"][field] = value
    _write_manifest(manifest_path, manifest)

    with pytest.raises(CodexReleaseError, match=message):
        verify_codex_release(manifest_path, release_root=release_root)


@pytest.mark.parametrize(
    ("system", "machine", "libc", "message"),
    [
        ("Darwin", "x86_64", "glibc", "expected os=linux"),
        ("Linux", "aarch64", "glibc", "expected architecture=x86_64"),
        ("Linux", "x86_64", "musl", "expected libc=glibc"),
    ],
)
def test_release_must_match_the_running_platform(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    system: str,
    machine: str,
    libc: str,
    message: str,
) -> None:
    manifest_path, release_root, _manifest, _content = _write_release(tmp_path)
    monkeypatch.setattr(release_module.platform, "system", lambda: system)
    monkeypatch.setattr(release_module.platform, "machine", lambda: machine)
    monkeypatch.setattr(release_module.platform, "libc_ver", lambda: (libc, "1"))

    with pytest.raises(CodexReleaseError, match=message):
        verify_codex_release(manifest_path, release_root=release_root)


def test_artifact_hash_and_exact_mode_are_enforced(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _host_is_linux_x86_64_glibc(monkeypatch)
    manifest_path, release_root, manifest, _content = _write_release(tmp_path)
    codex_path = release_root / manifest["artifacts"]["codex"]["basename"]
    codex_path.write_bytes(b"unreviewed replacement")
    codex_path.chmod(0o755)

    with pytest.raises(CodexReleaseError, match="SHA-256 mismatch"):
        verify_codex_release(manifest_path, release_root=release_root)

    codex_path.write_bytes(b"reviewed mcp-only codex executable\n")
    codex_path.chmod(0o700)
    with pytest.raises(CodexReleaseError, match="mode mismatch"):
        verify_codex_release(manifest_path, release_root=release_root)


def test_verified_artifact_uses_an_immutable_snapshot_not_the_source_inode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _host_is_linux_x86_64_glibc(monkeypatch)
    manifest_path, release_root, manifest, content = _write_release(tmp_path)
    release = verify_codex_release(manifest_path, release_root=release_root)
    codex_path = release_root / manifest["artifacts"]["codex"]["basename"]
    original_stat = codex_path.stat()
    replacement = b"x" * len(content["codex"])
    codex_path.write_bytes(replacement)
    os.utime(
        codex_path,
        ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns),
    )

    try:
        assert codex_path.read_bytes() == replacement
        assert os.pread(release.codex_artifact.fd, 4096, 0) == content["codex"]
        duplicate = release.codex_artifact.runtime_asset.duplicate_fd()
        try:
            assert os.pread(duplicate, 4096, 0) == content["codex"]
        finally:
            os.close(duplicate)
        with pytest.raises(OSError):
            os.write(release.codex_artifact.fd, b"evil")
    finally:
        release.close()


def test_artifacts_must_be_regular_executable_non_writable_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _host_is_linux_x86_64_glibc(monkeypatch)
    manifest_path, release_root, manifest, _content = _write_release(tmp_path)
    manifest["artifacts"]["codex"]["mode"] = "0644"
    _write_manifest(manifest_path, manifest)
    with pytest.raises(CodexReleaseError, match="mode must be executable"):
        verify_codex_release(manifest_path, release_root=release_root)

    manifest["artifacts"]["codex"]["mode"] = "0775"
    _write_manifest(manifest_path, manifest)
    with pytest.raises(CodexReleaseError, match="group/world writable"):
        verify_codex_release(manifest_path, release_root=release_root)

    manifest["artifacts"]["codex"]["mode"] = "4755"
    _write_manifest(manifest_path, manifest)
    with pytest.raises(CodexReleaseError, match="mode.*invalid format"):
        verify_codex_release(manifest_path, release_root=release_root)


def test_artifacts_reject_special_files_without_blocking_on_open(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _host_is_linux_x86_64_glibc(monkeypatch)
    manifest_path, release_root, manifest, _content = _write_release(tmp_path)
    codex_path = release_root / manifest["artifacts"]["codex"]["basename"]
    codex_path.unlink()
    os.mkfifo(codex_path)
    with pytest.raises(CodexReleaseError, match="must be a regular file"):
        verify_codex_release(manifest_path, release_root=release_root)


def test_artifact_and_directory_symlinks_are_never_followed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _host_is_linux_x86_64_glibc(monkeypatch)
    manifest_path, release_root, manifest, content = _write_release(tmp_path)
    codex_path = release_root / manifest["artifacts"]["codex"]["basename"]
    original = release_root / "real-codex"
    codex_path.rename(original)
    codex_path.symlink_to(original)
    with pytest.raises(CodexReleaseError, match="without following symlinks"):
        verify_codex_release(manifest_path, release_root=release_root)

    other_root = tmp_path / "other-release"
    other_root.mkdir()
    for role, payload in content.items():
        name = manifest["artifacts"][role]["basename"]
        path = other_root / name
        path.write_bytes(payload)
        path.chmod(0o755)
    linked_root = tmp_path / "linked-release"
    linked_root.symlink_to(other_root, target_is_directory=True)
    with pytest.raises(CodexReleaseError, match="non-symlink directories"):
        verify_codex_release(manifest_path, release_root=linked_root)


def test_release_rejects_two_roles_backed_by_the_same_source_inode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _host_is_linux_x86_64_glibc(monkeypatch)
    manifest_path, release_root, manifest, _content = _write_release(tmp_path)
    codex_path = release_root / manifest["artifacts"]["codex"]["basename"]
    relay_path = release_root / manifest["artifacts"]["relay"]["basename"]
    relay_path.unlink()
    os.link(codex_path, relay_path)
    manifest["artifacts"]["relay"]["sha256"] = manifest["artifacts"]["codex"]["sha256"]
    _write_manifest(manifest_path, manifest)

    with pytest.raises(CodexReleaseError, match="distinct files"):
        verify_codex_release(manifest_path, release_root=release_root)


def test_artifact_change_during_hash_fails_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _host_is_linux_x86_64_glibc(monkeypatch)
    manifest_path, release_root, _manifest, _content = _write_release(tmp_path)
    original_copy = release_module._copy_artifact_bytes
    changed = False

    def mutate_after_copy(
        source_fd: int,
        target_fd: int,
        *,
        size: int,
        where: str,
    ) -> str:
        nonlocal changed
        digest = original_copy(
            source_fd,
            target_fd,
            size=size,
            where=where,
        )
        if not changed:
            changed = True
            os.fchmod(source_fd, 0o700)
        return digest

    monkeypatch.setattr(release_module, "_copy_artifact_bytes", mutate_after_copy)
    with pytest.raises(CodexReleaseError, match="changed while it was verified"):
        verify_codex_release(manifest_path, release_root=release_root)


def test_manifest_and_release_root_must_be_explicit_absolute_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _host_is_linux_x86_64_glibc(monkeypatch)
    manifest_path, release_root, _manifest, _content = _write_release(tmp_path)

    with pytest.raises(ValueError, match="manifest must be an absolute path"):
        verify_codex_release(Path("manifest.json"), release_root=release_root)
    with pytest.raises(ValueError, match="root must be an absolute path"):
        verify_codex_release(manifest_path, release_root=Path("release"))


def test_failed_verification_closes_artifacts_already_opened(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _host_is_linux_x86_64_glibc(monkeypatch)
    manifest_path, release_root, manifest, _content = _write_release(tmp_path)
    manifest["artifacts"]["relay"]["sha256"] = "f" * 64
    _write_manifest(manifest_path, manifest)
    closed: list[int] = []
    original_close = release_module._OwnedFd.close

    def record_close(owner: Any) -> None:
        try:
            closed.append(owner.fd)
        except RuntimeError:
            pass
        original_close(owner)

    monkeypatch.setattr(release_module._OwnedFd, "close", record_close)
    with pytest.raises(CodexReleaseError, match="relay artifact SHA-256 mismatch"):
        verify_codex_release(manifest_path, release_root=release_root)

    assert closed
    for descriptor in closed:
        with pytest.raises(OSError):
            os.fstat(descriptor)
