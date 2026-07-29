"""podman_cli — a thin, injectable wrapper over the ``podman`` command line.

This is the lowest layer of the Podman sandbox: it translates sandbox actions into
``podman`` argv and runs them via ``subprocess``. It deliberately does NOT use the
``podman-py`` SDK (less mature than docker-py, heavier dep); the CLI is zero-extra-
dependency, transparent, and rootless-friendly. It mirrors the actions the existing
docker backend performs through ``CLISandboxEnv`` (start a long-lived container →
``exec`` commands in it → remove it), but for Podman.

Container model (owner-confirmed): a **long-lived** container is started with
``sleep infinity`` and commands run via ``podman exec`` so state (installed packages,
written files) persists across calls — the basis for the later ``sandbox_session``.

Security boundary (this module owns the enforcement):

* **argv arrays, never a shell string** — every call is
  ``subprocess.run(["podman", ...])`` with the tool command passed as a *single*
  argv element to ``bash -c``, so a command containing ``;`` / ``$()`` / backticks
  cannot break out (no shell=True, no injection).
* **no network by default** — ``run_container(..., network=False)`` adds
  ``--network none``; egress is opt-in only.
* **no host mounts** — this wrapper NEVER emits a ``-v`` / ``--volume`` flag, so a
  container can never bind-mount a host path.

Testability: the actual ``subprocess`` call is isolated behind an injectable
``runner``. Tests pass a fake runner and assert the argv is built correctly, so this
module is fully unit-testable with NO Podman installed. Building the argv correctly
is the precondition for the real-container smoke that runs on a Podman host later.

This module imports NO verl symbols (XCUT-02).
"""

from __future__ import annotations

import logging
import subprocess
from collections.abc import Callable, Sequence
from dataclasses import dataclass

logger = logging.getLogger(__name__)

PODMAN = "podman"


class PodmanCliError(Exception):
    """Raised on a malformed podman_cli invocation (fail-loud)."""


@dataclass(frozen=True)
class PodmanResult:
    """The captured result of one ``podman`` invocation."""

    stdout: str
    stderr: str
    exit_code: int


#: A runner executes a podman argv and returns a PodmanResult. Production uses
#: ``default_runner`` (real subprocess); tests inject a fake to assert argv/behaviour.
Runner = Callable[[Sequence[str]], PodmanResult]


def default_runner(argv: Sequence[str]) -> PodmanResult:
    """Run ``argv`` via subprocess (never shell) and capture stdout/stderr/exit_code.

    Never raises on a non-zero exit — the caller inspects ``exit_code``. Only a
    genuinely missing ``podman`` binary raises (a configuration error, fail-loud).
    """
    try:
        completed = subprocess.run(  # noqa: S603 — fixed argv, no shell, injection-safe
            list(argv),
            capture_output=True,
            text=True,
        )
    except FileNotFoundError as exc:
        raise PodmanCliError(
            f"podman binary not found while running {list(argv)!r}; is Podman installed?"
        ) from exc
    return PodmanResult(
        stdout=completed.stdout,
        stderr=completed.stderr,
        exit_code=completed.returncode,
    )


def _build_run_argv(
    *,
    image: str,
    name: str,
    network: bool,
    memory_bytes: int | None,
    cpus: float | None,
    cpu_seconds: int | None,
    max_open_files: int | None,
    pids_limit: int | None,
) -> list[str]:
    """Build the ``podman run`` argv for a long-lived container.

    Emits ``-d`` (detached), a fixed ``--name``, ``--network none`` when
    ``network`` is False, and resource caps when provided. It NEVER emits a
    ``-v``/``--volume`` (no host mounts — the security boundary). The container's
    command is ``sleep infinity`` so it stays alive for subsequent ``podman exec``.
    """
    if not image or not image.strip():
        raise PodmanCliError("run_container requires a non-empty image")
    if not name or not name.strip():
        raise PodmanCliError("run_container requires a non-empty container name")
    argv: list[str] = [PODMAN, "run", "-d", "--name", name]
    if not network:
        argv += ["--network", "none"]
    if memory_bytes is not None:
        if memory_bytes <= 0:
            raise PodmanCliError("memory_bytes must be positive when provided")
        argv += ["--memory", f"{int(memory_bytes)}b"]
    if cpus is not None:
        if cpus <= 0:
            raise PodmanCliError("cpus must be positive when provided")
        argv += ["--cpus", str(cpus)]
    if cpu_seconds is not None:
        if cpu_seconds <= 0:
            raise PodmanCliError("cpu_seconds must be positive when provided")
        # --ulimit cpu= is RLIMIT_CPU (total CPU seconds) — the same mechanism the
        # local backend uses; it SIGKILLs a runaway command, unlike --cpus (rate).
        argv += ["--ulimit", f"cpu={int(cpu_seconds)}"]
    if max_open_files is not None:
        if max_open_files <= 0:
            raise PodmanCliError("max_open_files must be positive when provided")
        # Floor at 64: crun needs a handful of fds to create /dev/pts, so a tiny
        # nofile (e.g. 16, which SandboxProfile accepts) makes the container fail
        # to start. 64 is the profile default and the safe minimum here.
        argv += ["--ulimit", f"nofile={max(int(max_open_files), 64)}"]
    if pids_limit is not None:
        if pids_limit <= 0:
            raise PodmanCliError("pids_limit must be positive when provided")
        argv += ["--pids-limit", str(int(pids_limit))]
    # No -v / --volume: host mounts are never allowed (security boundary).
    argv += [image, "sleep", "infinity"]
    return argv


def run_container(
    name: str,
    image: str,
    *,
    network: bool = False,
    memory_bytes: int | None = None,
    cpus: float | None = None,
    cpu_seconds: int | None = None,
    max_open_files: int | None = None,
    pids_limit: int | None = None,
    runner: Runner = default_runner,
) -> PodmanResult:
    """Start a long-lived detached container named ``name`` from ``image``.

    No network unless ``network=True``; never mounts a host path. Returns the run
    result (its stdout is the container id on success). A non-zero exit is returned,
    not raised — the caller decides.
    """
    argv = _build_run_argv(
        image=image,
        name=name,
        network=network,
        memory_bytes=memory_bytes,
        cpus=cpus,
        cpu_seconds=cpu_seconds,
        max_open_files=max_open_files,
        pids_limit=pids_limit,
    )
    logger.debug("podman run: %s", argv)
    return runner(argv)


def exec_in(name: str, command: str, *, runner: Runner = default_runner) -> PodmanResult:
    """Run ``command`` inside container ``name`` via ``podman exec ... bash -c``.

    The command is passed as a SINGLE argv element to ``bash -c`` (no shell on the
    host side), so shell metacharacters in ``command`` run inside the container but
    cannot inject into the host podman invocation.
    """
    if not name or not name.strip():
        raise PodmanCliError("exec_in requires a non-empty container name")
    argv = [PODMAN, "exec", name, "bash", "-c", command]
    logger.debug("podman exec: %s ...", name)
    return runner(argv)


def remove_container(name: str, *, runner: Runner = default_runner) -> PodmanResult:
    """Force-remove container ``name`` (``podman rm -f``). Idempotent-friendly.

    ``rm -f`` on a missing container returns non-zero rather than raising; the
    result is returned so the caller can treat teardown as best-effort.
    """
    if not name or not name.strip():
        raise PodmanCliError("remove_container requires a non-empty container name")
    argv = [PODMAN, "rm", "-f", name]
    logger.debug("podman rm -f %s", name)
    return runner(argv)


def container_exists(name: str, *, runner: Runner = default_runner) -> bool:
    """Return True iff a container named ``name`` exists (``podman container exists``)."""
    if not name or not name.strip():
        raise PodmanCliError("container_exists requires a non-empty container name")
    argv = [PODMAN, "container", "exists", name]
    return runner(argv).exit_code == 0


def copy_out(
    name: str,
    container_path: str,
    host_dest: str,
    *,
    runner: Runner = default_runner,
) -> PodmanResult:
    """Copy ``container_path`` from container ``name`` to ``host_dest`` (``podman cp``).

    This is the workspace-export primitive: after a problem finishes, the final
    ``/workspace`` state is copied OUT of the container to the host filesystem so it
    can be persisted, replayed, or fed to training. It mirrors ``docker cp``.

    The paths are passed as fixed argv elements (no shell), so this shares the
    injection-safe posture of the other podman_cli calls. A non-zero exit (e.g. a
    missing source path) is returned, not raised — the caller decides.
    """
    if not name or not name.strip():
        raise PodmanCliError("copy_out requires a non-empty container name")
    if not container_path or not container_path.strip():
        raise PodmanCliError("copy_out requires a non-empty container path")
    if not host_dest or not str(host_dest).strip():
        raise PodmanCliError("copy_out requires a non-empty host destination")
    argv = [PODMAN, "cp", f"{name}:{container_path}", str(host_dest)]
    logger.debug("podman cp %s:%s -> %s", name, container_path, host_dest)
    return runner(argv)


__all__ = [
    "PODMAN",
    "PodmanCliError",
    "PodmanResult",
    "Runner",
    "default_runner",
    "run_container",
    "exec_in",
    "remove_container",
    "container_exists",
    "copy_out",
]
