# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Hardened host-local subprocess execution backend."""

from __future__ import annotations

import logging
import os
import resource
import shutil
import subprocess
import sys
import tempfile

from alphaapollo.common.execution.backends.base import SandboxError
from alphaapollo.common.execution.tools.schemas import ToolCallRecord

DEFAULT_TIMEOUT_SECONDS = 30
DEFAULT_CPU_SECONDS = 30
DEFAULT_ADDRESS_SPACE_BYTES = 2 * 1024 * 1024 * 1024  # 2 GiB
DEFAULT_MAX_PROCESSES = 64
DEFAULT_MAX_OPEN_FILES = 64  # A low fd cap limits sockets without a network namespace.

logger = logging.getLogger(__name__)


def _build_clean_env() -> dict[str, str]:
    """Return the minimal clean environment instead of copying the host environment.

    Only ``PATH`` (so the interpreter resolves), deterministic hashing,
    user-site suppression, and a fixed locale are exported. No host secrets, no
    proxy/network env. ``LC_CTYPE`` is pinned explicitly because CPython would
    otherwise inject a host-derived ``LC_CTYPE`` at startup (locale coercion) —
    pinning it keeps the child env fully deterministic and host-independent.
    """
    return {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "PYTHONHASHSEED": "0",
        "PYTHONNOUSERSITE": "1",
        "LC_CTYPE": "C.UTF-8",
    }


def _make_rlimit_preexec(
    cpu_seconds: int,
    address_space_bytes: int,
    max_processes: int,
    max_open_files: int,
):
    """Build a ``preexec_fn`` applying ``resource.setrlimit`` caps.

    Runs in the forked child before ``exec``. Caps are best-effort — a platform
    that rejects a given limit is skipped rather than crashing the parent (the
    wall-clock ``timeout`` remains the backstop).
    """

    def _preexec() -> None:  # pragma: no cover — runs in the forked child
        for res_id, soft in (
            (resource.RLIMIT_CPU, cpu_seconds),
            (resource.RLIMIT_AS, address_space_bytes),
            (resource.RLIMIT_NPROC, max_processes),
            (resource.RLIMIT_NOFILE, max_open_files),
        ):
            try:
                resource.setrlimit(res_id, (soft, soft))
            except (ValueError, OSError):
                pass

    return _preexec


class LocalSubprocessBackend:
    """Hardened host-local Python execution backend.

    Each instance owns a fresh ``tempfile.mkdtemp()`` cwd and runs Python under
    a clean environment, resource limits, and a timeout. It is intended for
    trusted-shape code where the threat is accidental failure rather than an
    adversarial program; untrusted code belongs in a container backend.
    """

    def __init__(
        self,
        *,
        timeout: int = DEFAULT_TIMEOUT_SECONDS,
        cpu_seconds: int = DEFAULT_CPU_SECONDS,
        address_space_bytes: int = DEFAULT_ADDRESS_SPACE_BYTES,
        max_processes: int = DEFAULT_MAX_PROCESSES,
        max_open_files: int = DEFAULT_MAX_OPEN_FILES,
    ) -> None:
        if timeout <= 0:
            raise ValueError("timeout must be a positive number of seconds")
        self._timeout = timeout
        self._cpu_seconds = cpu_seconds
        self._address_space_bytes = address_space_bytes
        self._max_processes = max_processes
        self._max_open_files = max_open_files
        self._workdir = tempfile.mkdtemp(prefix="apollo_local_sbx_")
        self._released = False
        logger.debug("LocalSubprocessBackend acquired; cwd=%s", self._workdir)

    @property
    def workdir(self) -> str:
        """The backend's isolated temp working directory."""
        return self._workdir

    def copy_out(self, container_path: str, host_dest: str) -> None:
        """Copy the local workdir out to ``host_dest`` for workspace export parity."""
        del container_path
        if self._released:
            raise SandboxError("backend has been released")
        shutil.copytree(self._workdir, host_dest, dirs_exist_ok=True)

    def exec(self, cmd: str) -> ToolCallRecord:
        """Run Python source under resource limits and capture command failures.

        A timeout or crash becomes a non-zero ``ToolCallRecord``; no exception
        escapes the manager boundary.
        """
        if self._released:
            raise SandboxError("backend has been released")
        if not cmd or not cmd.strip():
            return ToolCallRecord(
                tool_id="local_python",
                exit_code=-1,
                stderr="No code provided.",
            )

        fd, temp_file = tempfile.mkstemp(suffix=".py", prefix="code_", dir=self._workdir, text=True)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(cmd)
            try:
                completed = subprocess.run(  # noqa: S603 — sandboxed, fixed argv
                    [sys.executable, temp_file],
                    capture_output=True,
                    text=True,
                    timeout=self._timeout,
                    cwd=self._workdir,
                    env=_build_clean_env(),
                    preexec_fn=_make_rlimit_preexec(  # noqa: PLW1509 — POSIX rlimits
                        self._cpu_seconds,
                        self._address_space_bytes,
                        self._max_processes,
                        self._max_open_files,
                    ),
                )
            except subprocess.TimeoutExpired:
                logger.warning("Local subprocess timed out after %ss", self._timeout)
                return ToolCallRecord(
                    tool_id="local_python",
                    exit_code=-1,
                    stderr=f"Code execution timed out after {self._timeout}s",
                )
            except Exception as exc:  # noqa: BLE001 — never-crash boundary
                logger.error("Local subprocess execution error: %s", exc)
                return ToolCallRecord(
                    tool_id="local_python",
                    exit_code=-1,
                    stderr=f"Exception during execution: {exc}",
                )
            return ToolCallRecord(
                tool_id="local_python",
                stdout=completed.stdout,
                stderr=completed.stderr,
                exit_code=completed.returncode,
                fs_diff={},
            )
        finally:
            try:
                os.unlink(temp_file)
            except OSError as exc:
                logger.debug("Failed to remove temp code file %s: %s", temp_file, exc)

    def release(self) -> None:
        """Remove the temp cwd. Idempotent (safe to call twice)."""
        if self._released:
            return
        self._released = True
        shutil.rmtree(self._workdir, ignore_errors=True)
        logger.debug("LocalSubprocessBackend released; removed cwd=%s", self._workdir)
