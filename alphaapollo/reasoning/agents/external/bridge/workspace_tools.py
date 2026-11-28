# Copyright 2026 TMLR Group
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Bind a Pi task workspace to the direct tool sandbox."""

from __future__ import annotations

import os
import re
import stat
from collections.abc import Sequence
from pathlib import Path

from alphacore.execution.sandbox.podman import PodmanBackend, PodmanResult, Runner, default_runner

from alphaapollo.tool_execution.sandbox.base import SandboxProfile

_PINNED_IMAGE = re.compile(r"(?:sha256:|[A-Za-z0-9][A-Za-z0-9._:/-]*@sha256:)[0-9a-f]{64}")
_TMP_BYTES = 256 * 1024 * 1024


def validate_workspace_tool_image(image: object) -> str:
    if not isinstance(image, str) or _PINNED_IMAGE.fullmatch(image) is None:
        raise ValueError("workspace_tool_image must be a SHA-256 image ID or digest-pinned image")
    return image


class WorkspaceToolSandbox:
    """Acquire a Podman backend with only the caller-owned task directory writable."""

    def __init__(self, workspace: Path, image: str) -> None:
        self.image = validate_workspace_tool_image(image)
        self.workspace = workspace.resolve(strict=True)
        if not workspace.is_absolute() or workspace != self.workspace:
            raise ValueError("workspace tools require a canonical absolute workspace path")
        if any(character in str(workspace) for character in (":", ",", "\n", "\r")):
            raise ValueError("workspace path contains a Podman mount delimiter")
        self.uid = os.geteuid()
        self.gid = os.getegid()
        if self.uid == 0:
            raise ValueError("workspace tools require rootless Podman")
        self.identity = self._workspace_identity()

    def _workspace_identity(self) -> tuple[int, int]:
        return self._validate_workspace_status(self.workspace.lstat())

    def _validate_workspace_status(self, status: os.stat_result) -> tuple[int, int]:
        if (
            not stat.S_ISDIR(status.st_mode)
            or status.st_uid != self.uid
            or status.st_mode & (stat.S_IWGRP | stat.S_IWOTH)
        ):
            raise ValueError("workspace must be an owner-controlled directory")
        return status.st_dev, status.st_ino

    def open_workspace(self) -> int:
        """Open and validate the captured owner-controlled directory, not its pathname."""
        descriptor = os.open(self.workspace, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            if self._validate_workspace_status(os.fstat(descriptor)) != self.identity:
                raise ValueError("workspace identity changed before file access")
            return descriptor
        except BaseException:
            os.close(descriptor)
            raise

    def acquire(
        self, kind: str, *, profile: SandboxProfile, network: bool, tool_id: str
    ) -> PodmanBackend:
        if (
            kind != "podman"
            or network
            or profile.network
            or profile.podman_network_mode is not None
            or profile.allow_host_mounts
            or profile.gpus
        ):
            raise ValueError("workspace tools require an offline CPU-only Podman profile")
        if self._workspace_identity() != self.identity:
            raise ValueError("workspace identity changed before tool sandbox acquisition")
        scoped_profile = profile.with_overrides(
            image=self.image,
            read_only_root=True,
            drop_all_capabilities=True,
            no_new_privileges=True,
            run_as_user=f"{self.uid}:{self.gid}",
            workspace_tmpfs_bytes=None,
            tmp_tmpfs_bytes=_TMP_BYTES,
        )
        return _WorkspacePodmanBackend(
            profile=scoped_profile, tool_id=tool_id, workspace=self.workspace
        )


class _WorkspacePodmanBackend(PodmanBackend):
    def __init__(self, *, profile: SandboxProfile, tool_id: str, workspace: Path) -> None:
        runner = _workspace_creation_runner(workspace, profile.timeout_seconds, default_runner)
        super().__init__(profile=profile, tool_id=tool_id, runner=runner)
        # Core's default runner selects its streaming and timeout-aware exec path.
        self._runner = default_runner

    @property
    def replace_before_next_tool(self) -> bool:
        """The mounted task workspace outlives this failed container."""
        return self._poisoned


def _workspace_creation_runner(
    workspace: Path, startup_timeout: float | None, runner: Runner
) -> Runner:
    def run(argv: Sequence[str], *, timeout_seconds: float | None = None) -> PodmanResult:
        if tuple(argv[:2]) != ("podman", "run"):
            return runner(argv, timeout_seconds=timeout_seconds)
        argv = list(argv)
        scratch_index = argv.index("--tmpfs") + 1
        if not argv[scratch_index].startswith("/tmp:"):
            raise ValueError("workspace tool sandbox is missing its /tmp mount")
        # Images may have build artifacts in /tmp larger than this mount.
        argv[scratch_index] += ",notmpcopyup"
        return runner(
            [
                *argv[:2],
                "--pull=never",
                "--userns=keep-id",
                "--http-proxy=false",
                "--image-volume=ignore",
                "--volume",
                f"{workspace}:/workspace:rw,nodev,nosuid,bind",
                *argv[2:],
            ],
            timeout_seconds=startup_timeout,
        )

    return run
