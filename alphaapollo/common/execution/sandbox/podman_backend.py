"""PodmanBackend — a Backend that runs tool commands in a rootless Podman container.

This assembles the lower layers (podman_cli + SandboxProfile) into a drop-in
``Backend`` that satisfies the SAME contract as ``sandbox_manager.DockerBackend``:
``exec(cmd) -> ToolCallRecord`` and ``release() -> None``. Because the contract
matches, ``SandboxManager`` can dispatch a ``kind="podman"`` to this backend with no
change to any caller — only the substrate switches from Docker to rootless Podman.

Lifecycle (owner-confirmed container model): ``__init__`` starts ONE long-lived
container (``sleep infinity``) via ``podman_cli.run_container`` using the resource
caps + security policy from the injected :class:`SandboxProfile`; ``exec`` runs each
command in it via ``podman exec`` and maps the :class:`~podman_cli.PodmanResult` onto
the frozen :class:`~alphaapollo.schema.models.ToolCallRecord`; ``release`` removes the
container (idempotent, best-effort — teardown never raises).

Security boundary (enforced by the profile → podman_cli path):
* ``profile.network is False`` -> ``--network none`` (no egress);
* no ``-v`` is ever emitted (no host mounts — podman_cli never adds one);
* commands run as a single argv element to ``bash -c`` (no host-side injection).

Testability: the underlying ``podman_cli`` runner is injectable, so this backend is
fully unit-testable with a fake runner and NO Podman installed. The real-container
smoke (a genuine ``podman run``/``exec``) runs on a Podman host in a later step.

This module imports NO verl symbols (XCUT-02).
"""

from __future__ import annotations

import logging
import uuid

from alphaapollo.common.execution.sandbox import podman_cli
from alphaapollo.common.execution.sandbox.podman_cli import PodmanCliError, Runner, default_runner
from alphaapollo.common.execution.sandbox.profiles import PYTHON_DEFAULT, SandboxProfile
from alphaapollo.schema.models import ToolCallRecord

logger = logging.getLogger(__name__)


class PodmanBackendError(Exception):
    """Raised when the Podman container cannot be started/managed (fail-loud)."""


class PodmanBackend:
    """Long-lived rootless-Podman sandbox backend (mirrors DockerBackend's contract).

    Starts a container from ``profile.image`` at construction and runs commands in it
    until ``release``. Distinct ``instance_id``s give distinct container names so two
    backends never share a container (isolation).
    """

    def __init__(
        self,
        *,
        profile: SandboxProfile = PYTHON_DEFAULT,
        instance_id: str | None = None,
        tool_id: str = "podman",
        runner: Runner = default_runner,
    ) -> None:
        if profile.image is None or not str(profile.image).strip():
            raise PodmanBackendError(
                f"PodmanBackend requires a profile with a container image; "
                f"profile {profile.name!r} has image=None"
            )
        self._profile = profile
        self._tool_id = tool_id
        self._runner = runner
        self._instance_id = instance_id or uuid.uuid4().hex[:12]
        self._name = f"apollo_pod_{self._instance_id}"
        self._released = False
        self._poisoned = False

        result = podman_cli.run_container(
            self._name,
            profile.image,
            network=profile.network,
            memory_bytes=profile.memory_bytes,
            cpus=profile.cpus,
            cpu_seconds=profile.cpu_seconds,
            max_open_files=profile.max_open_files,
            pids_limit=profile.max_processes,
            timeout_seconds=profile.timeout_seconds,
            runner=runner,
        )
        if result.exit_code != 0:
            raise PodmanBackendError(
                f"failed to start Podman container {self._name!r} from image "
                f"{profile.image!r}: exit={result.exit_code} stderr={result.stderr!r}"
            )
        logger.debug("PodmanBackend started container %s (profile=%s)", self._name, profile.name)

    @property
    def instance_id(self) -> str:
        """The distinct container instance id (container = ``apollo_pod_{id}``)."""
        return self._instance_id

    @property
    def container_name(self) -> str:
        """The container name this backend manages."""
        return self._name

    def exec(self, cmd: str) -> ToolCallRecord:
        """Run ``cmd`` in the container; map the PodmanResult onto a ToolCallRecord.

        A tool command failure is captured into the record's ``exit_code``/``stderr``
        (never raised) — the never-crash contract. Only calling after ``release``
        raises (a programming error).
        """
        if self._released:
            raise PodmanBackendError("backend has been released")
        if self._poisoned:
            return ToolCallRecord(
                tool_id=self._tool_id,
                exit_code=-1,
                stderr="sandbox is unavailable after a timed-out command; release it",
            )
        try:
            result = podman_cli.exec_in(
                self._name,
                cmd,
                timeout_seconds=self._profile.timeout_seconds,
                runner=self._runner,
            )
        except PodmanCliError as exc:
            return ToolCallRecord(
                tool_id=self._tool_id,
                stderr=f"podman exec failed: {exc}",
                exit_code=-1,
            )
        except Exception as exc:  # noqa: BLE001 — never-crash execution boundary
            logger.exception("unexpected Podman exec failure in %s", self._name)
            return ToolCallRecord(
                tool_id=self._tool_id,
                stderr=f"podman exec failed: {type(exc).__name__}: {exc}",
                exit_code=-1,
            )
        if result.timed_out:
            self._poisoned = True
            try:
                killed = podman_cli.kill_container(self._name, runner=self._runner)
                if killed.exit_code != 0:
                    logger.error(
                        "failed to kill timed-out Podman container %s: exit=%s stderr=%r",
                        self._name,
                        killed.exit_code,
                        killed.stderr,
                    )
            except Exception as exc:  # noqa: BLE001 — preserve the timeout record
                logger.exception("error killing timed-out Podman container %s", self._name)
                timeout_stderr = f"{result.stderr}\nfailed to kill sandbox: {exc}"
            else:
                timeout_stderr = result.stderr
            return ToolCallRecord(
                tool_id=self._tool_id,
                stdout=result.stdout,
                stderr=timeout_stderr,
                exit_code=124,
                fs_diff={},
            )
        return ToolCallRecord(
            tool_id=self._tool_id,
            stdout=result.stdout,
            stderr=result.stderr,
            exit_code=result.exit_code,
            fs_diff={},  # podman backend does not compute a git fs_diff here
        )

    def copy_out(self, container_path: str, host_dest: str) -> None:
        """Copy ``container_path`` from this backend's container to ``host_dest``.

        The workspace-export primitive (``podman cp``): after a problem finishes, the
        caller copies the final ``/workspace`` state OUT to the host so it can be
        persisted. Fails loud (``PodmanBackendError``) on a non-zero ``podman cp`` — an
        export must never silently produce an empty/partial directory.
        """
        if self._released:
            raise PodmanBackendError("backend has been released")
        result = podman_cli.copy_out(self._name, container_path, host_dest, runner=self._runner)
        if result.exit_code != 0:
            raise PodmanBackendError(
                f"failed to copy {container_path!r} out of container {self._name!r}: "
                f"exit={result.exit_code} stderr={result.stderr!r}"
            )

    def release(self) -> None:
        """Remove the container. Failed cleanup remains retryable and is observable."""
        if self._released:
            return
        try:
            result = podman_cli.remove_container(self._name, runner=self._runner)
            if result.exit_code != 0:
                raise PodmanBackendError(
                    f"failed to remove Podman container {self._name!r}: "
                    f"exit={result.exit_code} stderr={result.stderr!r}"
                )
        except Exception as exc:  # noqa: BLE001 — teardown is best-effort
            logger.warning("error releasing Podman container %s: %s", self._name, exc)
            raise
        self._released = True


__all__ = [
    "PodmanBackend",
    "PodmanBackendError",
]
