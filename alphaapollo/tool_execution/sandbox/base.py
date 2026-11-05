"""Apollo named sandbox profiles and Core mechanism compatibility exports."""

from dataclasses import dataclass

from alphacore.execution.sandbox import base as _owner
from alphacore.execution.sandbox.base import BackendFactory as BackendFactory
from alphacore.execution.sandbox.base import CancellationToken as CancellationToken
from alphacore.execution.sandbox.base import OutputChunk as OutputChunk
from alphacore.execution.sandbox.base import OutputSink as OutputSink
from alphacore.execution.sandbox.base import SandboxBackend as SandboxBackend
from alphacore.execution.sandbox.base import SandboxError as SandboxError
from alphacore.execution.sandbox.base import SandboxLifecycle as SandboxLifecycle
from alphacore.execution.sandbox.base import SandboxLifecycleError as SandboxLifecycleError
from alphacore.execution.sandbox.base import SandboxLifecycleManager as _CoreLifecycleManager
from alphacore.execution.sandbox.base import SandboxProfile as SandboxProfile
from alphacore.execution.sandbox.base import SandboxProfileError as SandboxProfileError
from alphacore.execution.sandbox.base import Snapshotter as Snapshotter
from alphacore.execution.sandbox.base import StreamingSandboxBackend as StreamingSandboxBackend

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
    # Rootless crun opens host CPU sysfs descriptors before entering the
    # container. The local-subprocess default of 64 can therefore fail during
    # OCI startup on many-core hosts before a sandboxed command ever runs.
    max_open_files=4096,
    network=False,
    allow_host_mounts=False,
    image="python:3.11-slim",
)

#: Lightweight Apollo-Bio operations. The image is supplied as a digest-pinned
#: binding at composition time; this preset owns only the isolation policy.
BIO_TOOL_SANDBOX_PROFILE = SandboxProfile(
    name="bio_tool_sandbox",
    kind="podman",
    timeout_seconds=30,
    cpu_seconds=30,
    memory_bytes=2 * 1024 * 1024 * 1024,
    max_processes=64,
    # Rootless crun opens host CPU sysfs descriptors before entering the container;
    # 64 fails during OCI startup on the captured host ("Too many open files").
    # Keep this explicit so the receipt's policy digest records the reviewed cap.
    max_open_files=4096,
    network=False,
    allow_host_mounts=False,
    read_only_root=True,
    drop_all_capabilities=True,
    no_new_privileges=True,
    run_as_user="65532:65532",
    workspace_tmpfs_bytes=1536 * 1024 * 1024,
    tmp_tmpfs_bytes=256 * 1024 * 1024,
    image="python:3.11-slim",
)

#: Virtual Cell inference (STATE et al.) — rootless Podman + CDI GPU passthrough.
#: Long wall-clock and memory for model load + inference; no network; no host
#: mounts (verified artifact staging is the only input channel, added at call time).
VC_SANDBOX_PROFILE = SandboxProfile(
    name="vc_sandbox",
    kind="podman",
    timeout_seconds=1800,
    cpu_seconds=1800,
    memory_bytes=16 * 1024 * 1024 * 1024,  # 16 GiB
    max_open_files=4096,  # CDI GPU passthrough opens many /dev/nvidia* files
    max_processes=1024,  # torch/numpy fork many worker processes; 64 is too small
    network=False,
    allow_host_mounts=False,
    read_only_root=True,
    drop_all_capabilities=True,
    no_new_privileges=True,
    run_as_user="65532:65532",
    workspace_tmpfs_bytes=12 * 1024 * 1024 * 1024,
    tmp_tmpfs_bytes=2 * 1024 * 1024 * 1024,
    image="localhost/alphaapollo-bio-vc:v1",
    gpus=(),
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
        BIO_TOOL_SANDBOX_PROFILE,
        VC_SANDBOX_PROFILE,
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


@dataclass
class SandboxLifecycleManager(_CoreLifecycleManager):
    """Retain Apollo's historical default while Core requires explicit policy."""

    default_profile: SandboxProfile = PYTHON_DEFAULT


def __getattr__(name):
    return getattr(_owner, name)
