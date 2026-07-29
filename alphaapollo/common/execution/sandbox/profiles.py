"""SandboxProfile — named, immutable resource + security configs for sandboxes.

A :class:`SandboxProfile` collects, in ONE named place, the resource caps and
security policy a sandbox should run under. Today those knobs are scattered:
the five ``DEFAULT_*`` constants in ``sandbox_manager.py``, loose ``acquire()``
kwargs, and per-tool ``required_sandbox: {kind, network, image}`` blocks in
``configs/tools.yaml``. A profile lets a caller say "give me the ``python_default``
sandbox" instead of threading a fistful of parameters.

Two field groups:

* **Resource caps** (mirror the ``sandbox_manager.DEFAULT_*`` values 1:1 so this
  module changes NO existing behaviour — it only names them):
  ``timeout_seconds`` / ``cpu_seconds`` / ``memory_bytes`` / ``max_processes`` /
  ``max_open_files``.
* **Security policy** (the execution-substrate security boundary): ``network``
  (False = no network) and ``allow_host_mounts`` (False = never bind-mount the
  host). A container profile also carries an ``image`` (the OCI image to run) and
  a ``kind`` tag naming the backend family.

Design constraints:

* **Pure data, zero heavy deps** — a frozen ``dataclass`` importing only stdlib,
  so it is usable and unit-testable now, without Podman/Docker present.
* **Additive only** — the existing ``DEFAULT_*`` constants and
  ``LocalSubprocessBackend`` are NOT touched; a profile just collects those values
  under a name. Later steps (podman_backend / sandbox_lifecycle) can adopt profiles.
* **No frozen-contract change** — this is an execution-layer local config; it adds
  NO field to any §3 schema model (XCUT-03). ``kind``/``network`` here can later be
  mapped from a ``ToolSpec.required_sandbox`` block, but the schema bus is untouched.

This module imports NO verl symbols (XCUT-02).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any

# Resource-cap defaults — kept identical to sandbox_manager.DEFAULT_* so a profile
# is a pure rename/collection of the current values (verified by the profile tests).
_DEFAULT_TIMEOUT_SECONDS = 30
_DEFAULT_CPU_SECONDS = 30
_DEFAULT_MEMORY_BYTES = 2 * 1024 * 1024 * 1024  # 2 GiB (== DEFAULT_ADDRESS_SPACE_BYTES)
_DEFAULT_MAX_PROCESSES = 64
_DEFAULT_MAX_OPEN_FILES = 64


class SandboxProfileError(Exception):
    """Raised on a malformed profile (fail-loud, never a silent bad config)."""


@dataclass(frozen=True)
class SandboxProfile:
    """An immutable resource + security config for one sandbox acquisition.

    A profile is a pure-data descriptor: it holds the caps and policy a backend
    should enforce, but performs no execution itself. ``kind`` names the backend
    family the profile targets (``"local_subprocess"`` / ``"podman"`` / ``"docker"``);
    ``image`` is the OCI image for container kinds and is ``None`` for the local
    subprocess kind.

    All fields are validated in ``__post_init__`` so an out-of-range profile fails
    at construction, not at run time.
    """

    name: str
    kind: str
    # Resource caps.
    # ``None`` is an explicit caller opt-out of a wall-clock command timeout.
    # Preset profiles retain their finite defaults; M2 keeps the Podman default
    # when neither the system nor the tool requests a shorter timeout.
    timeout_seconds: float | None = _DEFAULT_TIMEOUT_SECONDS
    cpu_seconds: int = _DEFAULT_CPU_SECONDS
    memory_bytes: int = _DEFAULT_MEMORY_BYTES
    max_processes: int = _DEFAULT_MAX_PROCESSES
    max_open_files: int = _DEFAULT_MAX_OPEN_FILES
    # Security policy (the execution-substrate boundary).
    network: bool = False
    allow_host_mounts: bool = False
    # Container-only: the OCI image to run (None for local_subprocess).
    image: str | None = None
    # Container-only: --cpus rate cap (cores, e.g. 0.5). None = no rate limit.
    # Orthogonal to cpu_seconds: --cpus throttles rate, cpu_seconds (RLIMIT_CPU)
    # bounds total CPU time and kills a runaway command.
    cpus: float | None = None

    def __post_init__(self) -> None:
        if not self.name or not self.name.strip():
            raise SandboxProfileError("SandboxProfile.name must be a non-empty string")
        if not self.kind or not self.kind.strip():
            raise SandboxProfileError("SandboxProfile.kind must be a non-empty string")
        timeout = self.timeout_seconds
        if timeout is not None and (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or not math.isfinite(timeout)
            or timeout <= 0
        ):
            raise SandboxProfileError(
                "SandboxProfile.timeout_seconds must be None or a finite positive number"
            )
        for field_name in (
            "cpu_seconds",
            "memory_bytes",
            "max_processes",
            "max_open_files",
        ):
            value = getattr(self, field_name)
            if not isinstance(value, int) or isinstance(value, bool):
                raise SandboxProfileError(
                    f"SandboxProfile.{field_name} must be an int, got {type(value).__name__}"
                )
            if value <= 0:
                raise SandboxProfileError(
                    f"SandboxProfile.{field_name} must be positive, got {value}"
                )
        if not isinstance(self.network, bool):
            raise SandboxProfileError("SandboxProfile.network must be a bool")
        if not isinstance(self.allow_host_mounts, bool):
            raise SandboxProfileError("SandboxProfile.allow_host_mounts must be a bool")
        if self.image is not None and (not isinstance(self.image, str) or not self.image.strip()):
            raise SandboxProfileError("SandboxProfile.image must be None or a non-empty string")
        if self.cpus is not None:
            if isinstance(self.cpus, bool) or not isinstance(self.cpus, (int, float)):
                raise SandboxProfileError("SandboxProfile.cpus must be None or a number")
            if not math.isfinite(self.cpus):
                raise SandboxProfileError(f"SandboxProfile.cpus must be finite, got {self.cpus}")
            if self.cpus <= 0:
                raise SandboxProfileError(f"SandboxProfile.cpus must be positive, got {self.cpus}")

    def with_overrides(self, **overrides: Any) -> SandboxProfile:
        """Return a NEW profile with ``overrides`` applied; the original is unchanged.

        Only declared fields may be overridden (an unknown field fails loud). The
        result is re-validated, so an override that violates a bound is rejected.
        """
        allowed = set(self.__dataclass_fields__)  # type: ignore[attr-defined]
        unknown = set(overrides) - allowed
        if unknown:
            raise SandboxProfileError(
                f"unknown profile field(s) {sorted(unknown)}; allowed={sorted(allowed)}"
            )
        return replace(self, **overrides)


# ---------------------------------------------------------------------------
# Preset profiles — the named catalog. Resource values mirror the current
# sandbox_manager.DEFAULT_* so adopting a profile changes no existing behaviour.
# ---------------------------------------------------------------------------

#: Host-local Python answer-compute (AIME). Mirrors LocalSubprocessBackend defaults.
PYTHON_DEFAULT = SandboxProfile(
    name="python_default",
    kind="local_subprocess",
    network=False,
    allow_host_mounts=False,
)

#: Running a pytest suite — a longer wall-clock than a one-shot compute.
PYTEST_DEFAULT = SandboxProfile(
    name="pytest_default",
    kind="local_subprocess",
    timeout_seconds=120,
    cpu_seconds=120,
    network=False,
    allow_host_mounts=False,
)

#: Lean4 formal compile-check — container kind, no network (compile needs no egress).
LEAN_DEFAULT = SandboxProfile(
    name="lean_default",
    kind="docker",
    timeout_seconds=300,
    cpu_seconds=300,
    network=False,
    allow_host_mounts=False,
    image="alphaapollo-lean:v4.24.0",
)

# Generic rootless-Podman profile used by the sandbox manager when a caller does
# not select a more specific container image.  Keeping this separate from
# ``LEAN_DEFAULT`` avoids treating a Docker/Lean profile as a Podman profile.
PODMAN_DEFAULT = SandboxProfile(
    name="podman_default",
    kind="podman",
    network=False,
    allow_host_mounts=False,
    image="python:3.11-slim",
)

#: Verifier-side isolated workspace — the strictest policy (no net, no host mounts).
VERIFIER_DEFAULT = SandboxProfile(
    name="verifier_default",
    kind="local_subprocess",
    timeout_seconds=120,
    cpu_seconds=120,
    network=False,
    allow_host_mounts=False,
)

_PRESETS: dict[str, SandboxProfile] = {
    profile.name: profile
    for profile in (
        PYTHON_DEFAULT,
        PYTEST_DEFAULT,
        LEAN_DEFAULT,
        VERIFIER_DEFAULT,
        PODMAN_DEFAULT,
    )
}


def get_profile(name: str) -> SandboxProfile:
    """Return the preset profile named ``name``; fail loud on an unknown name."""
    try:
        return _PRESETS[name]
    except KeyError:
        raise SandboxProfileError(
            f"unknown sandbox profile {name!r}; known profiles: {sorted(_PRESETS)}"
        ) from None


def list_profiles() -> list[str]:
    """Return the sorted names of all preset profiles."""
    return sorted(_PRESETS)


__all__ = [
    "SandboxProfile",
    "SandboxProfileError",
    "PYTHON_DEFAULT",
    "PYTEST_DEFAULT",
    "LEAN_DEFAULT",
    "PODMAN_DEFAULT",
    "VERIFIER_DEFAULT",
    "get_profile",
    "list_profiles",
]
