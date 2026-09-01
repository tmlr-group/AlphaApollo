# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Build the filesystem, namespace, and network boundary for external CLIs.

This module deliberately does not own a process lifecycle.  It prepares one
Bubblewrap invocation, then delegates one-shot and interactive execution to
``external.cli`` so timeout, cancellation, process-group cleanup, and output
limits retain one implementation.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import platform
import re
import shutil
import stat
import subprocess
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Any

from alphaapollo.reasoning.runtime.external.cli import (
    CliRun,
    ManagedCliProcess,
    host_cli_runner,
    open_cli_process,
)

__all__ = [
    "BubblewrapCliRunner",
    "BubblewrapIdentity",
    "BubblewrapInvocation",
    "BubblewrapLauncherError",
    "PinnedRuntimeAsset",
]

_SANDBOX_WORKSPACE = PurePosixPath("/workspace")
_SANDBOX_HOME = PurePosixPath("/home/agent")
_SANDBOX_TMP = PurePosixPath("/tmp")
_SECURITY_MINIMUM_VERSION = (0, 12, 0)
_VERSION_TIMEOUT_S = 5.0
_DEFAULT_MAX_OUTPUT_BYTES = 64 * 1024 * 1024
_TRUSTED_CONTROL_PATH = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
# Bubblewrap remains PID 1 inside the PID namespace, so the agent can read its
# environment through /proc/1/environ. Resolve the executable before spawning
# and give the control process an actually empty environment; ``--clearenv``
# alone only sanitizes the final agent child.
_CONTROL_ENV: Mapping[str, str] = MappingProxyType({})
_FIXED_AGENT_ENV = (
    ("HOME", str(_SANDBOX_HOME)),
    ("PATH", "/runtime/bin"),
    ("LANG", "C.UTF-8"),
    ("LC_ALL", "C.UTF-8"),
    ("TMPDIR", str(_SANDBOX_TMP)),
)
_FIXED_AGENT_ENV_NAMES = frozenset(name for name, _value in _FIXED_AGENT_ENV)
_RESERVED_MOUNT_ROOTS = (
    _SANDBOX_WORKSPACE,
    _SANDBOX_HOME,
    PurePosixPath("/proc"),
    PurePosixPath("/dev"),
    _SANDBOX_TMP,
)
_ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
_VERSION = re.compile(
    r"(?:bubblewrap|bwrap)\s+"
    r"(?P<version>[0-9]+\.[0-9]+(?:\.[0-9]+)?)"
    r"(?:[-+][0-9A-Za-z.-]+)?\Z"
)
_CREDENTIAL_ENV = re.compile(
    r"(?:^|_)(?:API_?KEY|AUTH(?:ORIZATION)?|BEARER|COOKIE|KEY|TOKEN|SECRET|"
    r"PASSWORD|PASSWD|CREDENTIALS?)(?:_|$)"
)
_FORBIDDEN_ENV_NAMES = frozenset(
    {
        "ALL_PROXY",
        "ALPHAAPOLLO_EXTERNAL_CONTAINER",
        "ALPHAAPOLLO_MCP_SERVERS",
        "DOCKER_CONFIG",
        "GIT_ASKPASS",
        "GOOGLE_APPLICATION_CREDENTIALS",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "KUBECONFIG",
        "LOGNAME",
        "NETRC",
        "NODE_PATH",
        "NO_PROXY",
        "OLDPWD",
        "PWD",
        "SHELL",
        "SSH_ASKPASS",
        "SSL_CERT_DIR",
        "SSL_CERT_FILE",
        "TEMP",
        "TMP",
        "USER",
    }
)
_FORBIDDEN_ENV_PREFIXES = (
    "ANTHROPIC_",
    "AWS_",
    "AZURE_",
    "BUBBLEWRAP_",
    "BWRAP_",
    "DYLD_",
    "GCP_",
    "GH_",
    "GITHUB_",
    "GIT_",
    "GOOGLE_",
    "HF_",
    "HUGGINGFACE_",
    "LD_",
    "NPM_CONFIG_",
    "OPENAI_",
    "PYTHONHOME",
    "PYTHONPATH",
    "SSH_",
    "XDG_",
)


class BubblewrapLauncherError(RuntimeError):
    """The selected Bubblewrap launcher could not uphold its isolation contract."""


@dataclass(frozen=True, slots=True)
class _MountIdentity:
    device: int
    inode: int
    file_type: int


@dataclass(frozen=True, slots=True)
class _PinnedFdIdentity:
    device: int
    inode: int
    mode: int
    size: int
    modified_ns: int


@dataclass(frozen=True, slots=True)
class PinnedRuntimeAsset:
    """Project one caller-verified open file into a Bubblewrap sandbox.

    ``source_path`` is only the host-side spelling that argv and environment
    projection recognize. The launcher never opens it. Mount authority comes
    exclusively from a duplicate of ``fd``, and the caller retains ownership
    of the original descriptor.
    """

    source_path: Path
    sandbox_path: PurePosixPath
    fd: int = field(repr=False, compare=False)
    _identity: _PinnedFdIdentity = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.source_path, Path):
            raise TypeError("pinned runtime asset source_path must be a Path")
        if not self.source_path.is_absolute() or self.source_path == Path(self.source_path.anchor):
            raise ValueError("pinned runtime asset source_path must be an absolute file path")
        if "\0" in os.fspath(self.source_path):
            raise ValueError("pinned runtime asset source_path must not contain null bytes")
        if isinstance(self.fd, bool) or not isinstance(self.fd, int) or self.fd < 0:
            raise ValueError("pinned runtime asset fd must be a non-negative file descriptor")
        target = _normalize_target(self.sandbox_path)
        for reserved in _RESERVED_MOUNT_ROOTS:
            if _posix_paths_overlap(target, reserved):
                raise ValueError(
                    f"pinned runtime asset target {target} overlaps launcher mount {reserved}"
                )
        try:
            fd_stat = os.fstat(self.fd)
        except OSError as exc:
            raise ValueError("pinned runtime asset fd must be open") from exc
        if not (stat.S_ISREG(fd_stat.st_mode) or stat.S_ISDIR(fd_stat.st_mode)):
            raise ValueError("pinned runtime asset fd must identify a file or directory")
        object.__setattr__(self, "sandbox_path", target)
        object.__setattr__(self, "_identity", _pinned_fd_identity(fd_stat))

    def duplicate_fd(self) -> int:
        """Duplicate the verified capability without consulting its pathname."""

        try:
            before = os.fstat(self.fd)
        except OSError as exc:
            raise BubblewrapLauncherError("pinned runtime asset fd is no longer open") from exc
        if _pinned_fd_identity(before) != self._identity:
            raise BubblewrapLauncherError("pinned runtime asset changed after verification")
        try:
            duplicate = os.dup(self.fd)
        except OSError as exc:
            raise BubblewrapLauncherError(
                "pinned runtime asset fd could not be duplicated"
            ) from exc
        try:
            if _pinned_fd_identity(os.fstat(duplicate)) != self._identity:
                raise BubblewrapLauncherError("pinned runtime asset changed while duplicated")
            return duplicate
        except BaseException:
            with contextlib.suppress(OSError):
                os.close(duplicate)
            raise


class _FdOwner:
    """Idempotently own mount capabilities until Bubblewrap has inherited them."""

    def __init__(self, fds: Sequence[int]) -> None:
        self._fds = list(fds)
        self._lock = threading.Lock()

    @property
    def fds(self) -> tuple[int, ...]:
        with self._lock:
            return tuple(self._fds)

    def close(self) -> None:
        with self._lock:
            fds, self._fds = self._fds, []
        for fd in fds:
            try:
                os.close(fd)
            except OSError:
                pass

    def add(self, fd: int) -> None:
        """Take ownership of one already-open descriptor."""

        with self._lock:
            self._fds.append(fd)

    def __del__(self) -> None:  # pragma: no cover - defensive leak guard
        self.close()


@dataclass(frozen=True, slots=True)
class BubblewrapIdentity:
    """The executable identity checked immediately before preparing a launch."""

    executable: Path
    version: tuple[int, int, int]

    @property
    def version_string(self) -> str:
        """Return the normalized version suitable for run metadata."""

        return ".".join(str(part) for part in self.version)


@dataclass(frozen=True, slots=True)
class BubblewrapInvocation:
    """One immutable isolation plan shared by one-shot and interactive CLIs."""

    argv: tuple[str, ...]
    workspace: Path
    identity: BubblewrapIdentity
    network: str
    forwarded_env: tuple[str, ...]
    control_env: Mapping[str, str] = field(repr=False, compare=False)
    _fd_owner: _FdOwner = field(repr=False, compare=False)

    @property
    def pass_fds(self) -> tuple[int, ...]:
        """Return the pinned host mount capabilities Bubblewrap must inherit."""

        return self._fd_owner.fds

    def close(self) -> None:
        """Release this plan's host mount capabilities."""

        self._fd_owner.close()

    def __enter__(self) -> BubblewrapInvocation:
        return self

    def __exit__(self, _exc_type: object, _exc: object, _traceback: object) -> bool:
        self.close()
        return False


@dataclass(frozen=True, slots=True)
class BubblewrapCliRunner:
    """Prepare a fail-closed Bubblewrap sandbox and delegate its process lifecycle.

    ``runtime_assets`` maps an absolute host file or directory to an absolute
    sandbox destination. Assets are always mounted read-only. The only writable
    host mount is the resolved task workspace at ``/workspace``.
    """

    runtime_assets: Mapping[Path | str, PurePosixPath | str] = field(default_factory=dict)
    network: str = "none"
    pass_env: Sequence[str] = ()
    bwrap: str = "bwrap"
    max_output_bytes: int = _DEFAULT_MAX_OUTPUT_BYTES
    pinned_runtime_assets: Sequence[PinnedRuntimeAsset] = ()
    _asset_identities: Mapping[Path, _MountIdentity] = field(
        init=False,
        repr=False,
        compare=False,
    )

    def __post_init__(self) -> None:
        if not isinstance(self.bwrap, str) or not self.bwrap.strip() or "\0" in self.bwrap:
            raise ValueError("bubblewrap executable must be a non-empty string")
        if not Path(self.bwrap).is_absolute() and os.sep in self.bwrap:
            raise ValueError("bubblewrap executable must be an absolute path or command name")
        if not isinstance(self.network, str):
            raise TypeError("bubblewrap network must be 'none' or 'host'")
        if self.network not in {"none", "host"}:
            raise ValueError("bubblewrap network must be 'none' or 'host'")
        if isinstance(self.pass_env, (str, bytes)) or not isinstance(self.pass_env, Sequence):
            raise TypeError("bubblewrap pass_env must be a sequence of names")
        pass_env = tuple(self.pass_env)
        _validate_pass_env(pass_env)
        if (
            isinstance(self.max_output_bytes, bool)
            or not isinstance(self.max_output_bytes, int)
            or self.max_output_bytes <= 0
        ):
            raise ValueError("bubblewrap max_output_bytes must be a positive integer")
        assets = _normalize_runtime_assets(self.runtime_assets)
        pinned_assets = _normalize_pinned_runtime_assets(self.pinned_runtime_assets)
        _validate_asset_layout(
            (*assets, *((asset.source_path, asset.sandbox_path) for asset in pinned_assets))
        )
        identities = {source: _mount_identity(source) for source, _target in assets}
        object.__setattr__(self, "bwrap", self.bwrap.strip())
        object.__setattr__(self, "pass_env", pass_env)
        object.__setattr__(self, "runtime_assets", MappingProxyType(dict(assets)))
        object.__setattr__(self, "pinned_runtime_assets", pinned_assets)
        object.__setattr__(self, "_asset_identities", MappingProxyType(identities))

    @property
    def minimum_version(self) -> tuple[int, int, int]:
        """The non-configurable security floor for this sandbox boundary."""

        return _SECURITY_MINIMUM_VERSION

    @property
    def strict(self) -> bool:
        """Whether this profile retains Bubblewrap's private network namespace."""

        return self.network == "none"

    def preflight(self) -> BubblewrapIdentity:
        """Resolve and version-check Bubblewrap without falling back to the host."""

        if platform.system() != "Linux":
            raise BubblewrapLauncherError("bubblewrap launcher requires Linux")
        executable = _resolve_bwrap(self.bwrap)
        try:
            executable_stat = executable.stat()
        except OSError as exc:
            raise BubblewrapLauncherError("bubblewrap executable is unavailable") from exc
        if not stat.S_ISREG(executable_stat.st_mode) or not os.access(executable, os.X_OK):
            raise BubblewrapLauncherError("bubblewrap executable must be an executable file")
        if executable_stat.st_mode & (stat.S_ISUID | stat.S_ISGID):
            raise BubblewrapLauncherError("setuid or setgid bubblewrap executables are unsupported")
        version = _probe_version(executable)
        if version < self.minimum_version:
            required = ".".join(str(part) for part in self.minimum_version)
            actual = ".".join(str(part) for part in version)
            raise BubblewrapLauncherError(
                f"bubblewrap >= {required} is required for the isolation boundary; found {actual}"
            )
        return BubblewrapIdentity(executable=executable, version=version)

    def prepare_invocation(
        self,
        argv: Sequence[str],
        *,
        workspace: Path,
        env: Mapping[str, str] | None,
    ) -> BubblewrapInvocation:
        """Validate inputs and return the complete immutable Bubblewrap launch plan."""

        command, host_workspace, workspace_identity, source_env = _validate_invocation(
            argv,
            workspace,
            env,
        )
        pathname_assets = tuple(self.runtime_assets.items())
        pinned_assets = tuple(self.pinned_runtime_assets)
        assets = (
            *pathname_assets,
            *((asset.source_path, asset.sandbox_path) for asset in pinned_assets),
        )
        _validate_workspace_mount(host_workspace, assets)
        identity = self.preflight()
        projected_command = tuple(
            _project_argument(
                argument,
                workspace=host_workspace,
                assets=assets,
            )
            for argument in command
        )
        forwarded = tuple(name for name in self.pass_env if name in source_env)
        agent_env = list(_FIXED_AGENT_ENV)
        agent_env.extend(
            (
                name,
                _project_value(
                    source_env[name],
                    workspace=host_workspace,
                    assets=assets,
                    where=f"environment variable {name}",
                ),
            )
            for name in forwarded
        )

        mount_specs = (
            (host_workspace, workspace_identity, False, _SANDBOX_WORKSPACE),
            *(
                (source, self._asset_identities[source], True, target)
                for source, target in pathname_assets
            ),
        )
        fd_owner = _pin_mounts(mount_specs)
        try:
            for asset in pinned_assets:
                fd_owner.add(asset.duplicate_fd())
            launch_argv = [
                str(identity.executable),
                "--die-with-parent",
                "--new-session",
                "--unshare-all",
                # Bubblewrap 0.12 requires the user namespace to be requested
                # explicitly before it can disable nested user namespaces.
                # ``--unshare-all`` alone does not satisfy that validation.
                "--unshare-user",
            ]
            if self.network == "host":
                launch_argv.append("--share-net")
            launch_argv.extend(
                [
                    "--disable-userns",
                    "--assert-userns-disabled",
                    "--cap-drop",
                    "ALL",
                    "--clearenv",
                ]
            )
            for name, value in agent_env:
                launch_argv.extend(("--setenv", name, value))
            launch_argv.extend(
                (
                    "--proc",
                    "/proc",
                    "--dev",
                    "/dev",
                    "--tmpfs",
                    str(_SANDBOX_TMP),
                    "--dir",
                    "/home",
                    "--tmpfs",
                    str(_SANDBOX_HOME),
                )
            )
            all_mounts = (
                *mount_specs,
                *((asset.source_path, None, True, asset.sandbox_path) for asset in pinned_assets),
            )
            for fd, (_source, _expected, read_only, target) in zip(
                fd_owner.fds,
                all_mounts,
                strict=True,
            ):
                launch_argv.extend(
                    ("--ro-bind-fd" if read_only else "--bind-fd", str(fd), str(target))
                )
            launch_argv.extend(("--chdir", str(_SANDBOX_WORKSPACE), "--", *projected_command))
            return BubblewrapInvocation(
                argv=tuple(launch_argv),
                workspace=host_workspace,
                identity=identity,
                network=self.network,
                forwarded_env=forwarded,
                control_env=_CONTROL_ENV,
                _fd_owner=fd_owner,
            )
        except BaseException:
            fd_owner.close()
            raise

    def __call__(
        self,
        argv: Sequence[str],
        *,
        prompt: str,
        workspace: Path,
        timeout_s: float,
        env: Mapping[str, str] | None,
        cancel: threading.Event | None = None,
    ) -> CliRun:
        """Run one isolated CLI through the shared one-shot process owner."""

        _validate_lifecycle(prompt=prompt, timeout_s=timeout_s, cancel=cancel)
        invocation = self.prepare_invocation(argv, workspace=workspace, env=env)
        try:
            return host_cli_runner(
                invocation.argv,
                prompt=prompt,
                workspace=invocation.workspace,
                timeout_s=timeout_s,
                env=invocation.control_env,
                cancel=cancel,
                max_output_bytes=self.max_output_bytes,
                pass_fds=invocation.pass_fds,
            )
        finally:
            invocation.close()

    def open(
        self,
        argv: Sequence[str],
        *,
        workspace: Path,
        timeout_s: float,
        env: Mapping[str, str] | None,
        cancel: threading.Event | None = None,
    ) -> ManagedCliProcess:
        """Open one isolated interactive CLI through the shared process owner."""

        _validate_lifecycle(prompt=None, timeout_s=timeout_s, cancel=cancel)
        invocation = self.prepare_invocation(argv, workspace=workspace, env=env)
        try:
            return open_cli_process(
                invocation.argv,
                workspace=invocation.workspace,
                timeout_s=timeout_s,
                env=invocation.control_env,
                cancel=cancel,
                max_output_bytes=self.max_output_bytes,
                pass_fds=invocation.pass_fds,
            )
        finally:
            invocation.close()


def _normalize_runtime_assets(
    value: Mapping[Path | str, PurePosixPath | str],
) -> tuple[tuple[Path, PurePosixPath], ...]:
    if not isinstance(value, Mapping):
        raise TypeError("bubblewrap runtime_assets must be a mapping of source to target")
    assets: list[tuple[Path, PurePosixPath]] = []
    seen_sources: set[Path] = set()
    seen_targets: list[PurePosixPath] = []
    for raw_source, raw_target in value.items():
        if not isinstance(raw_source, (str, os.PathLike)):
            raise TypeError("bubblewrap runtime asset sources must be paths")
        source = Path(raw_source)
        if not source.is_absolute():
            raise ValueError("bubblewrap runtime asset sources must be absolute")
        try:
            source_lstat = source.lstat()
        except OSError as exc:
            raise ValueError(f"bubblewrap runtime asset does not exist: {source}") from exc
        if stat.S_ISLNK(source_lstat.st_mode):
            raise ValueError(f"bubblewrap runtime asset must not be a symlink: {source}")
        if not (stat.S_ISREG(source_lstat.st_mode) or stat.S_ISDIR(source_lstat.st_mode)):
            raise ValueError(f"bubblewrap runtime asset must be a file or directory: {source}")
        try:
            source = source.resolve(strict=True)
        except OSError as exc:
            raise ValueError(f"bubblewrap runtime asset cannot be resolved: {source}") from exc
        if source == Path(source.anchor):
            raise ValueError("filesystem root cannot be a bubblewrap runtime asset")
        if source in seen_sources:
            raise ValueError(f"bubblewrap runtime asset sources resolve to the same path: {source}")
        target = _normalize_target(raw_target)
        for reserved in _RESERVED_MOUNT_ROOTS:
            if _posix_paths_overlap(target, reserved):
                raise ValueError(
                    f"bubblewrap runtime asset target {target} overlaps launcher mount {reserved}"
                )
        for existing in seen_targets:
            if _posix_paths_overlap(target, existing):
                raise ValueError(
                    f"bubblewrap runtime asset targets overlap: {existing} and {target}"
                )
        seen_sources.add(source)
        seen_targets.append(target)
        assets.append((source, target))
    return tuple(assets)


def _normalize_pinned_runtime_assets(
    value: Sequence[PinnedRuntimeAsset],
) -> tuple[PinnedRuntimeAsset, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError("bubblewrap pinned_runtime_assets must be a sequence")
    assets = tuple(value)
    if any(not isinstance(asset, PinnedRuntimeAsset) for asset in assets):
        raise TypeError("bubblewrap pinned_runtime_assets must contain PinnedRuntimeAsset values")
    return assets


def _validate_asset_layout(assets: Sequence[tuple[Path, PurePosixPath]]) -> None:
    for index, (source, target) in enumerate(assets):
        for other_source, other_target in assets[index + 1 :]:
            if source == other_source:
                raise ValueError(f"bubblewrap runtime asset sources must be unique: {source}")
            if _posix_paths_overlap(target, other_target):
                raise ValueError(
                    f"bubblewrap runtime asset targets overlap: {target} and {other_target}"
                )


def _normalize_target(value: PurePosixPath | str) -> PurePosixPath:
    if not isinstance(value, (str, os.PathLike)):
        raise TypeError("bubblewrap runtime asset targets must be paths")
    encoded = os.fspath(value)
    if not isinstance(encoded, str) or "\0" in encoded:
        raise ValueError("bubblewrap runtime asset targets must be valid paths")
    if any(part in {"", ".", ".."} for part in encoded.split("/")[1:]):
        raise ValueError("bubblewrap runtime asset targets must be normalized absolute paths")
    target = PurePosixPath(encoded)
    if not target.is_absolute() or target.anchor != "/" or target == PurePosixPath("/"):
        raise ValueError("bubblewrap runtime asset targets must be absolute sandbox paths")
    return target


def _validate_pass_env(names: tuple[Any, ...]) -> None:
    for name in names:
        if not isinstance(name, str) or not _ENV_NAME.fullmatch(name):
            raise ValueError("bubblewrap pass_env entries must be environment variable names")
        upper = name.upper()
        if (
            upper in _FIXED_AGENT_ENV_NAMES
            or upper in _FORBIDDEN_ENV_NAMES
            or _CREDENTIAL_ENV.search(upper)
            or upper.startswith(_FORBIDDEN_ENV_PREFIXES)
        ):
            raise ValueError(
                f"bubblewrap pass_env cannot include credential or launcher-owned name {name!r}"
            )
    if len(set(names)) != len(names):
        raise ValueError("bubblewrap pass_env entries must be unique")


def _resolve_bwrap(value: str) -> Path:
    configured = Path(value)
    if configured.is_absolute():
        candidate = configured
    else:
        resolved = shutil.which(value, path=_TRUSTED_CONTROL_PATH)
        if resolved is None:
            raise BubblewrapLauncherError(
                "bubblewrap launcher was selected but no trusted bwrap executable was found"
            )
        candidate = Path(resolved)
    try:
        return candidate.resolve(strict=True)
    except OSError as exc:
        raise BubblewrapLauncherError("bubblewrap executable is unavailable") from exc


def _probe_version(executable: Path) -> tuple[int, int, int]:
    try:
        result = subprocess.run(  # noqa: S603 - resolved executable, fixed version argument
            [str(executable), "--version"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=_VERSION_TIMEOUT_S,
            env=dict(_CONTROL_ENV),
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise BubblewrapLauncherError("bubblewrap version probe timed out") from exc
    except OSError as exc:
        raise BubblewrapLauncherError("bubblewrap version probe failed") from exc
    if result.returncode != 0:
        raise BubblewrapLauncherError(
            f"bubblewrap version probe exited with status {result.returncode}"
        )
    encoded = result.stdout.strip()
    match = _VERSION.fullmatch(encoded)
    if match is None:
        raise BubblewrapLauncherError("bubblewrap version probe returned an invalid version")
    parts = tuple(int(part) for part in match.group("version").split("."))
    return (parts + (0, 0, 0))[:3]


def _mount_identity(path: Path) -> _MountIdentity:
    try:
        path_stat = path.lstat()
    except OSError as exc:
        raise BubblewrapLauncherError(f"bubblewrap mount source is unavailable: {path}") from exc
    if stat.S_ISLNK(path_stat.st_mode) or not (
        stat.S_ISREG(path_stat.st_mode) or stat.S_ISDIR(path_stat.st_mode)
    ):
        raise BubblewrapLauncherError(
            f"bubblewrap mount source must remain a non-symlink file or directory: {path}"
        )
    return _MountIdentity(
        device=path_stat.st_dev,
        inode=path_stat.st_ino,
        file_type=stat.S_IFMT(path_stat.st_mode),
    )


def _pinned_fd_identity(value: os.stat_result) -> _PinnedFdIdentity:
    return _PinnedFdIdentity(
        device=value.st_dev,
        inode=value.st_ino,
        mode=value.st_mode,
        size=value.st_size,
        modified_ns=value.st_mtime_ns,
    )


def _pin_mounts(
    mounts: Sequence[tuple[Path, _MountIdentity, bool, PurePosixPath]],
) -> _FdOwner:
    """Open immutable capabilities and reject any source swapped since validation."""

    opened: list[int] = []
    # O_PATH is the intended Linux primitive: it requires no read permission and
    # gives Bubblewrap a stable mount capability. The fallback only supports
    # non-Linux unit tests; preflight rejects real non-Linux launches.
    flags = getattr(os, "O_PATH", os.O_RDONLY) | os.O_CLOEXEC | os.O_NOFOLLOW
    try:
        for source, expected, _read_only, _target in mounts:
            try:
                fd = os.open(source, flags)
            except OSError as exc:
                raise BubblewrapLauncherError(
                    f"bubblewrap mount source could not be pinned: {source}"
                ) from exc
            opened.append(fd)
            actual_stat = os.fstat(fd)
            actual = _MountIdentity(
                device=actual_stat.st_dev,
                inode=actual_stat.st_ino,
                file_type=stat.S_IFMT(actual_stat.st_mode),
            )
            if actual != expected:
                raise BubblewrapLauncherError(
                    f"bubblewrap mount source changed after validation: {source}"
                )
        return _FdOwner(opened)
    except BaseException:
        for fd in opened:
            with contextlib.suppress(OSError):
                os.close(fd)
        raise


def _validate_invocation(
    argv: Sequence[str],
    workspace: Path,
    env: Mapping[str, str] | None,
) -> tuple[tuple[str, ...], Path, _MountIdentity, Mapping[str, str]]:
    if isinstance(argv, (str, bytes)) or not isinstance(argv, Sequence) or not argv:
        raise TypeError("bubblewrap argv must be a non-empty sequence")
    command = tuple(argv)
    if any(not isinstance(argument, str) for argument in command):
        raise TypeError("bubblewrap argv must contain strings")
    if not command[0]:
        raise ValueError("bubblewrap executable argument must be a non-empty string")
    if any("\0" in argument for argument in command):
        raise ValueError("bubblewrap argv must not contain null bytes")
    if not isinstance(workspace, Path):
        raise TypeError("bubblewrap workspace must be a Path")
    if not workspace.is_dir():
        raise ValueError("bubblewrap workspace must be an existing directory")
    try:
        workspace_lstat = workspace.lstat()
    except OSError as exc:
        raise ValueError("bubblewrap workspace cannot be inspected") from exc
    if stat.S_ISLNK(workspace_lstat.st_mode):
        raise ValueError("bubblewrap workspace must not be a symlink")
    try:
        host_workspace = workspace.resolve(strict=True)
    except OSError as exc:
        raise ValueError("bubblewrap workspace cannot be resolved") from exc
    if host_workspace == Path(host_workspace.anchor):
        raise ValueError("filesystem root cannot be used as a bubblewrap workspace")
    source_env: Mapping[str, str] = os.environ if env is None else env
    if not isinstance(source_env, Mapping):
        raise TypeError("bubblewrap env must be a mapping")
    if any(
        not isinstance(name, str) or not isinstance(value, str)
        for name, value in source_env.items()
    ):
        raise TypeError("bubblewrap env must map strings to strings")
    workspace_identity = _mount_identity(host_workspace)
    original_identity = _MountIdentity(
        device=workspace_lstat.st_dev,
        inode=workspace_lstat.st_ino,
        file_type=stat.S_IFMT(workspace_lstat.st_mode),
    )
    if workspace_identity != original_identity:
        raise BubblewrapLauncherError("bubblewrap workspace changed while it was resolved")
    return command, host_workspace, workspace_identity, source_env


def _validate_lifecycle(
    *,
    prompt: str | None,
    timeout_s: float,
    cancel: threading.Event | None,
) -> None:
    if prompt is not None and not isinstance(prompt, str):
        raise TypeError("bubblewrap prompt must be a string")
    if (
        isinstance(timeout_s, bool)
        or not isinstance(timeout_s, (int, float))
        or not math.isfinite(float(timeout_s))
        or timeout_s <= 0
        or timeout_s > threading.TIMEOUT_MAX
    ):
        raise ValueError("bubblewrap timeout_s must be a finite positive number")
    if cancel is not None and not isinstance(cancel, threading.Event):
        raise TypeError("bubblewrap cancel must be a threading.Event")


def _validate_workspace_mount(
    workspace: Path,
    assets: tuple[tuple[Path, PurePosixPath], ...],
) -> None:
    for source, _target in assets:
        if _host_paths_overlap(workspace, source):
            raise BubblewrapLauncherError(
                "bubblewrap workspace and read-only runtime assets must not overlap"
            )


def _project_argument(
    value: str,
    *,
    workspace: Path,
    assets: tuple[tuple[Path, PurePosixPath], ...],
) -> str:
    direct = _project_value(value, workspace=workspace, assets=assets, where="argv")
    if direct != value or "=" not in value:
        return direct
    name, encoded = value.split("=", 1)
    projected = _project_value(encoded, workspace=workspace, assets=assets, where="argv")
    return f"{name}={projected}"


def _project_value(
    value: str,
    *,
    workspace: Path,
    assets: tuple[tuple[Path, PurePosixPath], ...],
    where: str,
) -> str:
    direct = _project_path(value, workspace=workspace, assets=assets, where=where)
    if direct != value:
        return direct
    try:
        decoded = json.loads(value)
    except json.JSONDecodeError:
        return value
    projected = _project_json(decoded, workspace=workspace, assets=assets, where=where)
    if projected == decoded:
        return value
    return json.dumps(projected, sort_keys=True, separators=(",", ":"))


def _project_json(
    value: Any,
    *,
    workspace: Path,
    assets: tuple[tuple[Path, PurePosixPath], ...],
    where: str,
) -> Any:
    if isinstance(value, str):
        return _project_path(value, workspace=workspace, assets=assets, where=where)
    if isinstance(value, list):
        return [
            _project_json(item, workspace=workspace, assets=assets, where=where) for item in value
        ]
    if isinstance(value, Mapping):
        return {
            str(name): _project_json(item, workspace=workspace, assets=assets, where=where)
            for name, item in value.items()
        }
    return value


def _project_path(
    value: str,
    *,
    workspace: Path,
    assets: tuple[tuple[Path, PurePosixPath], ...],
    where: str,
) -> str:
    if not value.startswith("/"):
        return value
    sandbox_path = PurePosixPath(value)
    allowed_roots = (*_RESERVED_MOUNT_ROOTS, *(target for _source, target in assets))
    if any(_is_relative_to_posix(sandbox_path, root) for root in allowed_roots):
        return value
    host_path = Path(value).resolve(strict=False)
    if _is_relative_to_host(host_path, workspace):
        return str(_SANDBOX_WORKSPACE / host_path.relative_to(workspace))
    for source, target in assets:
        if host_path == source:
            return str(target)
        if source.is_dir() and _is_relative_to_host(host_path, source):
            return str(target / host_path.relative_to(source))
    raise BubblewrapLauncherError(f"{where} contains an absolute path outside sandbox mounts")


def _host_paths_overlap(left: Path, right: Path) -> bool:
    return _is_relative_to_host(left, right) or _is_relative_to_host(right, left)


def _posix_paths_overlap(left: PurePosixPath, right: PurePosixPath) -> bool:
    return _is_relative_to_posix(left, right) or _is_relative_to_posix(right, left)


def _is_relative_to_host(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
    except ValueError:
        return False
    return True


def _is_relative_to_posix(path: PurePosixPath, parent: PurePosixPath) -> bool:
    try:
        path.relative_to(parent)
    except ValueError:
        return False
    return True
