"""Pluggable multi-backend SandboxManager (EXEC-01, D-01/D-02).

``SandboxManager`` exposes the thin ``acquire -> exec -> release`` contract from
HLD §3.8 / CONTEXT D-01: it dispatches a sandbox *kind* to a concrete backend and
returns a frozen :class:`~alphaapollo.schema.models.ToolCallRecord` for every
command, with the correct ``exit_code`` and (for Docker) a ``fs_diff``.

Two backends live here:

``LocalSubprocessBackend`` (``kind="python"``)
    Cheap, host-local Python execution for AIME answer-compute (D-02). It reuses
    the ``subprocess`` + ``tempfile`` skeleton of
    ``core/tools/python_code.py:execute_python_code`` but **hardens** it — this is
    the explicit STATE.md known-debt fix. It diverges from the analog on the two
    security bugs flagged in 02-RESEARCH Pitfall 3:

    * **Clean, non-inherited env** — only ``PATH`` / ``PYTHONHASHSEED=0`` /
      ``PYTHONNOUSERSITE=1`` are passed, **never** ``os.environ.copy()`` (the
      ``python_code.py:237`` leak — threat T-02-04).
    * **Resource caps** — ``resource.setrlimit(RLIMIT_CPU, RLIMIT_AS,
      RLIMIT_NPROC)`` in a ``preexec_fn`` (threat T-02-06), plus a wall-clock
      ``timeout``.
    * **Fresh temp cwd** — a per-acquire ``tempfile.mkdtemp()`` so two sandboxes
      cannot see each other's files (threat T-02-08).
    * **No network** — no proxy env is exported into the child.

    The AST blocklist in ``python_code.py`` is *not* the security boundary
    (threat T-02-07, disposition accept): the **process boundary** is. Genuinely
    untrusted code must use the DockerBackend (OQ-3).

``DockerBackend`` (``kind in {"cli", "lean", "swe"}``)
    Wraps the existing ``CLISandboxEnv`` (Docker, git-based ``FsDiff``) through its
    public surface only — no reimplementation, ZERO verl coupling (XCUT-02). The
    ``EnvResult`` it returns is mapped onto ``ToolCallRecord`` via
    :func:`_envresult_to_record` (``dataclasses.asdict`` on the ``FsDiff``).
    Distinct ``instance_id``s give distinct container names
    (``openclaw_{instance_id}``) so two backends are isolated (EXEC-01).

This module imports NO verl symbols.
"""

from __future__ import annotations

import logging
import os
import resource
import shutil
import subprocess
import sys
import tempfile
import uuid
from dataclasses import asdict
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from alphaapollo.schema.models import ToolCallRecord

if TYPE_CHECKING:  # pragma: no cover — typing only, avoids importing core at module load
    from alphaapollo.common.execution.sandbox.base_env import EnvResult

logger = logging.getLogger(__name__)

# Sandbox-kind routing (D-01).
_LOCAL_KINDS = frozenset({"python"})
_DOCKER_KINDS = frozenset({"cli", "lean", "swe"})
# Rootless-Podman routing (additive; coexists with docker/local — those paths are
# unchanged). A tool declares ``required_sandbox.kind: podman`` to run in a rootless
# Podman container instead of Docker.
_PODMAN_KINDS = frozenset({"podman"})

# Hardened local-subprocess defaults (D-02 / threats T-02-04/06).
DEFAULT_TIMEOUT_SECONDS = 30
DEFAULT_CPU_SECONDS = 30
DEFAULT_ADDRESS_SPACE_BYTES = 2 * 1024 * 1024 * 1024  # 2 GiB
DEFAULT_MAX_PROCESSES = 64
DEFAULT_MAX_OPEN_FILES = 64  # CR-P3A2: low fd cap limits socket creation without network namespace


class SandboxError(Exception):
    """Raised for sandbox acquisition/configuration failures (fail-loud)."""


# ---------------------------------------------------------------------------
# Backend protocol (D-01)
# ---------------------------------------------------------------------------
@runtime_checkable
class Backend(Protocol):
    """The common sandbox-backend contract: ``exec`` a command, ``release`` it."""

    def exec(self, cmd: str) -> ToolCallRecord:
        """Run ``cmd`` and return a ToolCallRecord (never raises on command failure)."""
        ...

    def release(self) -> None:
        """Tear down the backend (container / temp cwd). Idempotent."""
        ...


# ---------------------------------------------------------------------------
# EnvResult -> ToolCallRecord helper (02-RESEARCH Pattern 2)
# ---------------------------------------------------------------------------
def _envresult_to_record(tool_id: str, env_result: EnvResult) -> ToolCallRecord:
    """Map a CLISandboxEnv ``EnvResult`` onto the frozen ``ToolCallRecord``.

    The ``FsDiff`` dataclass is converted to the ``fs_diff`` dict via
    ``dataclasses.asdict`` (the frozen contract takes a ``dict``, not the
    dataclass).
    """
    return ToolCallRecord(
        tool_id=tool_id,
        stdout=env_result.stdout,
        stderr=env_result.stderr,
        exit_code=env_result.exit_code,
        fs_diff=asdict(env_result.fs_diff),
    )


# ---------------------------------------------------------------------------
# LocalSubprocessBackend (D-02 — the hardened known-debt fix)
# ---------------------------------------------------------------------------
def _build_clean_env() -> dict[str, str]:
    """Return the minimal clean env (NOT ``os.environ.copy()`` — threat T-02-04).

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
    max_open_files: int,  # CR-P3A2: low fd cap limits socket creation without network namespace
):
    """Build a ``preexec_fn`` applying ``resource.setrlimit`` caps (threat T-02-06).

    Runs in the forked child before ``exec``. Caps are best-effort — a platform
    that rejects a given limit is logged and skipped rather than crashing the
    parent (the wall-clock ``timeout`` is the backstop).
    """

    def _preexec() -> None:  # pragma: no cover — runs in the forked child
        for res_id, soft in (
            (resource.RLIMIT_CPU, cpu_seconds),
            (resource.RLIMIT_AS, address_space_bytes),
            (resource.RLIMIT_NPROC, max_processes),
            (resource.RLIMIT_NOFILE, max_open_files),  # CR-P3A2: constrain outbound sockets
        ):
            try:
                resource.setrlimit(res_id, (soft, soft))
            except (ValueError, OSError):
                # Best-effort: skip a limit the platform won't accept.
                pass

    return _preexec


class LocalSubprocessBackend:
    """Hardened host-local Python execution backend (D-02).

    Each instance owns a fresh ``tempfile.mkdtemp()`` cwd (isolation, T-02-08)
    and runs untrusted-shape Python under a clean env + rlimits + timeout. It is
    intended for *trusted-shape* AIME answer-compute where the threat is buggy,
    not adversarial, code; genuinely untrusted code belongs in the DockerBackend
    (OQ-3).
    """

    def __init__(
        self,
        *,
        timeout: int = DEFAULT_TIMEOUT_SECONDS,
        cpu_seconds: int = DEFAULT_CPU_SECONDS,
        address_space_bytes: int = DEFAULT_ADDRESS_SPACE_BYTES,
        max_processes: int = DEFAULT_MAX_PROCESSES,
        max_open_files: int = DEFAULT_MAX_OPEN_FILES,  # CR-P3A2: low fd cap to constrain sockets
    ) -> None:
        if timeout <= 0:
            raise ValueError("timeout must be a positive number of seconds")
        self._timeout = timeout
        self._cpu_seconds = cpu_seconds
        self._address_space_bytes = address_space_bytes
        self._max_processes = max_processes
        self._max_open_files = max_open_files
        # Fresh, isolated working directory per acquire (T-02-08).
        self._workdir = tempfile.mkdtemp(prefix="apollo_local_sbx_")
        self._released = False
        logger.debug("LocalSubprocessBackend acquired; cwd=%s", self._workdir)

    @property
    def workdir(self) -> str:
        """The backend's isolated temp working directory."""
        return self._workdir

    def copy_out(self, container_path: str, host_dest: str) -> None:
        """Copy the local workdir out to host_dest (workspace-export parity).

        The local backend's "container" is its host temp workdir; copy_out
        copies that tree so the SandboxBackend export seam works uniformly across
        podman/docker/local. container_path is accepted for signature parity; the
        local workdir is the single materialized workspace, so it is used as-is.
        """
        if self._released:
            raise SandboxError("backend has been released")
        shutil.copytree(self._workdir, host_dest, dirs_exist_ok=True)

    def exec(self, cmd: str) -> ToolCallRecord:
        """Run ``cmd`` (Python source) in the hardened subprocess.

        A timeout or crash is captured into a non-zero ``exit_code`` ToolCallRecord
        — no exception escapes the manager boundary (the never-crash contract).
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
                    cwd=self._workdir,  # fresh temp cwd, NOT the host cwd
                    env=_build_clean_env(),  # clean env, NOT os.environ.copy()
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
                fs_diff={},  # local backend has no git diff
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


# ---------------------------------------------------------------------------
# DockerBackend (D-01 — wraps CLISandboxEnv via its public surface)
# ---------------------------------------------------------------------------
class DockerBackend:
    """Docker sandbox backend wrapping ``CLISandboxEnv`` (CLI/SWE/Lean).

    Reuses the existing long-lived-container + git-``FsDiff`` machinery; this
    class only adapts ``EnvResult`` -> ``ToolCallRecord`` and supplies a distinct
    ``instance_id`` per acquire so two backends never share a container
    (EXEC-01 / T-02-08).
    """

    def __init__(
        self,
        *,
        image: str,
        instance_id: str | None = None,
        workdir: str = "/",
        tool_id: str = "docker",
        network_mode: str | None = None,
    ) -> None:
        if not image:
            raise ValueError("DockerBackend requires a non-empty image name")
        # Lazy import: keeps the module Docker-free at import time (XCUT-02 stays
        # a pure-stdlib import path; the heavy `docker` SDK only loads on use).
        from alphaapollo.common.execution.sandbox.cli_sandbox_env import CLISandboxEnv

        self._instance_id = instance_id or uuid.uuid4().hex[:12]
        self._tool_id = tool_id
        # #6: thread the Docker network policy through to the container runtime.
        self._network_mode = network_mode
        self._env = CLISandboxEnv(
            image_name=image,
            instance_id=self._instance_id,
            workdir=workdir,
            network_mode=network_mode,
        )
        self._released = False
        logger.debug(
            "DockerBackend acquired; image=%s instance_id=%s",
            image,
            self._instance_id,
        )

    @property
    def instance_id(self) -> str:
        """The distinct container instance id (container = ``openclaw_{id}``)."""
        return self._instance_id

    def exec(self, cmd: str) -> ToolCallRecord:
        """Run a bash ``cmd`` in the container; map EnvResult -> ToolCallRecord."""
        if self._released:
            raise SandboxError("backend has been released")
        env_result = self._env.execute(cmd)
        return _envresult_to_record(self._tool_id, env_result)

    def copy_out(self, container_path: str, host_dest: str) -> None:
        """Copy ``container_path`` out of the container to ``host_dest`` (``docker cp``).

        The workspace-export primitive, symmetric with ``PodmanBackend.copy_out``:
        after a problem finishes the final ``/workspace`` state is copied OUT to the
        host so it can be persisted / replayed / fed to training. Fails loud on a
        non-zero ``docker cp`` — an export must never silently produce an empty dir.
        """
        if self._released:
            raise SandboxError("backend has been released")
        container_name = f"openclaw_{self._instance_id}"
        completed = subprocess.run(  # noqa: S603 — fixed argv, no shell, injection-safe
            ["docker", "cp", f"{container_name}:{container_path}", str(host_dest)],
            capture_output=True,
            text=True,
        )
        if completed.returncode != 0:
            raise SandboxError(
                f"failed to copy {container_path!r} out of container "
                f"{container_name!r}: exit={completed.returncode} "
                f"stderr={completed.stderr!r}"
            )

    def release(self) -> None:
        """Stop + remove the container. Idempotent; teardown never raises."""
        if self._released:
            return
        self._released = True
        try:
            self._env.close()
        except Exception as exc:  # noqa: BLE001 — teardown is best-effort
            logger.warning("Error releasing DockerBackend: %s", exc)


# ---------------------------------------------------------------------------
# SandboxManager (D-01 — acquire/exec/release facade)
# ---------------------------------------------------------------------------
def _network_mode(network: bool | None) -> str | None:
    """Map a ``required_sandbox.network`` policy to a Docker ``network_mode``.

    ``False`` (the tools.yaml policy for the trust-bearing sandboxes) -> ``"none"``
    (no container network); ``True``/``None`` -> ``None`` (Docker's default bridge).
    """
    return "none" if network is False else None


class SandboxManager:
    """Dispatch a sandbox *kind* to a concrete backend (D-01).

    ``acquire(kind="python")`` -> :class:`LocalSubprocessBackend`;
    ``acquire(kind in {"cli","lean","swe"})`` -> :class:`DockerBackend`.
    Each ``acquire`` returns an isolated backend; the caller ``release()``s it.
    """

    def acquire(self, kind: str, *, network: bool | None = None, **kwargs: Any) -> Backend:
        """Acquire an isolated backend for ``kind``.

        Args:
            kind: ``"python"`` (local) or ``"cli"``/``"lean"``/``"swe"`` (Docker).
            network: the sandbox network policy from the tool config's
                ``required_sandbox.network`` (``tools.yaml``). ``False`` disables the
                container network (``network_mode="none"``); ``None`` falls back to the
                per-kind default (lean is no-network — tools.yaml declares
                ``network: false``). An explicit ``network_mode`` kwarg still wins.
            **kwargs: backend-specific options — ``timeout``/``cpu_seconds``/… for
                local; ``image``/``instance_id``/``workdir`` for Docker.

        Raises:
            ValueError: if ``kind`` is not a recognised sandbox kind.
        """
        if kind in _LOCAL_KINDS:
            return LocalSubprocessBackend(**kwargs)
        if kind in _DOCKER_KINDS:
            image = kwargs.pop("image", None)
            if image is None:
                # Sensible per-kind default images; Lean uses the pinned image.
                image = "alphaapollo-lean:v4.24.0" if kind == "lean" else "ubuntu:22.04"
            # #6: honor the network policy declared in tools.yaml
            # (``required_sandbox.network``) — threaded here, then to DockerBackend and
            # CLISandboxEnv -> ``docker run``. ``network=False`` disables the network;
            # the Lean sandbox defaults to no-network (tools.yaml ``network: false``;
            # the formal compile needs no egress — threat T-02-21). An explicit
            # ``network_mode`` kwarg overrides.
            policy = network if network is not None else (False if kind == "lean" else None)
            mode = _network_mode(policy)
            if mode is not None:
                kwargs.setdefault("network_mode", mode)
            return DockerBackend(image=image, tool_id=kind, **kwargs)
        if kind in _PODMAN_KINDS:
            # Rootless-Podman backend (additive path). Resolve a SandboxProfile:
            # an explicit ``profile`` kwarg wins; else a named ``profile_name`` is
            # looked up; else use the dedicated Podman profile. The profile carries
            # the image + resource caps + security policy (no network, no host
            # mounts). Backend-specific options are forwarded explicitly so a
            # caller cannot silently misspell a safety-critical setting.
            from alphaapollo.common.execution.sandbox.podman_backend import PodmanBackend
            from alphaapollo.common.execution.sandbox.profiles import (
                PODMAN_DEFAULT,
                SandboxProfile,
                get_profile,
            )

            profile = kwargs.pop("profile", None)
            if profile is None:
                profile_name = kwargs.pop("profile_name", None)
                profile = get_profile(profile_name) if profile_name else PODMAN_DEFAULT
            elif not isinstance(profile, SandboxProfile):
                raise ValueError("acquire(kind='podman') profile must be a SandboxProfile")
            # Let tools.yaml override the image / network policy on top of the profile.
            image = kwargs.pop("image", None)
            overrides: dict[str, Any] = {}
            if image is not None:
                overrides["image"] = image
            if network is not None:
                overrides["network"] = bool(network)
            profile_fields = {
                "timeout_seconds",
                "cpu_seconds",
                "memory_bytes",
                "max_processes",
                "max_open_files",
                "cpus",
                "allow_host_mounts",
            }
            for field_name in tuple(kwargs):
                if field_name in profile_fields:
                    overrides[field_name] = kwargs.pop(field_name)
            if overrides:
                profile = profile.with_overrides(**overrides)
            instance_id = kwargs.pop("instance_id", None)
            tool_id = kwargs.pop("tool_id", kind)
            runner = kwargs.pop("runner", None)
            if kwargs:
                raise TypeError(f"unknown podman backend option(s): {sorted(kwargs)}")
            if profile.image is None:
                raise ValueError(
                    f"profile {profile.name!r} has no container image; "
                    "provide image=... or choose a container profile"
                )
            podman_kwargs: dict[str, Any] = {
                "profile": profile,
                "instance_id": instance_id,
                "tool_id": tool_id,
            }
            if runner is not None:
                podman_kwargs["runner"] = runner
            return PodmanBackend(**podman_kwargs)
        raise ValueError(
            f"Unknown sandbox kind {kind!r} (expected one of "
            f"{sorted(_LOCAL_KINDS | _DOCKER_KINDS | _PODMAN_KINDS)})"
        )
