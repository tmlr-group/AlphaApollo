# Optional read-only episode workspace

`RobotEnvironment` can opt into one rootless Podman workspace shared by its
read-only calls. The model and native robot runtime remain on the host. This
first stage exposes only `read`, `ls`, literal `grep`, and glob `find`; it does
not expose shell execution, writes, persistent memory, or a writable skill kit.
Existing workflows and default tool grants are unchanged.

An operator registers public robot-card or skill files by relative path and
SHA-256. Do not register task-private scoring files, checkpoints, credentials,
or other episodes' output. Registration verifies regular UTF-8 files without
following symlinks, then retains an immutable snapshot of at most 32 files,
64 KiB per file, and 256 KiB in total. The original directory is never mounted.
Only that snapshot, a generated manifest, and the fixed reader are mounted.

```python
from alphaapollo.domains.robotics.environment import RobotEnvironment
from alphaapollo.tool_execution.tools.readonly_podman import (
    PodmanReadOnlyWorkspaceExecutor,
)

workspace = PodmanReadOnlyWorkspaceExecutor(
    public_kit_directory,  # operator-selected absolute directory
    {"robokit/robot.md": robot_card_sha256},
    image=local_immutable_image_id,  # "sha256:" followed by 64 hex characters
    python_executable="/usr/local/bin/python",
)
env = RobotEnvironment(
    episode=episode,
    instruction=instruction,
    task_id=task_id,
    benchmark=benchmark,
    tool_bridge=native_bridge,
    catalog=native_catalog,
    readonly_workspace=workspace,
)
try:
    env.init(context)
    # Normal Environment dispatch authorizes and accounts for all tools.
finally:
    env.close()
```

The supplied image must already exist in a local Linux **rootless** Podman
engine and contain a standard-library Python at `/usr/bin/python3` or
`/usr/local/bin/python`. Floating tags, remote engines, automatic pulls, and
rootful engines are refused. Use an operator-reviewed minimal image; the API
does not make arbitrary image contents trustworthy. No dependencies are
installed at episode startup.

Before native reset or model use, initialization checks the actual worker's
UID/GID 65532, zero effective capabilities, no-new-privileges, read-only root,
read-only/noexec/nodev/nosuid workspace, and a network namespace with only
loopback. The container has no GPU devices, host network, engine socket, home
mount, or inherited host credential environment. Each request starts a fresh
fixed reader process in the same episode container. Model arguments remain
bounded JSON data and never become executable code or container options.

The fixed reader limits its address space to 256 MiB, CPU time to two seconds,
open descriptors to 64, file size to zero, and core dumps to zero. Its process
limit is per real UID, **not** a container-wide process quota. The idle owner
process and OCI startup are outside these per-worker limits. This implementation
does not claim aggregate cgroup memory/CPU isolation or support arbitrary shell
code; those require a separate implementation and real validation. Each call
also has an elapsed-time deadline bounded by the Environment context and a
maximum 30-second executor timeout. Output is capped at 1024 UTF-8 bytes.

Environment tool grants, argument validation, remaining time, turn budget, and
canonical tool-call evidence apply to these routes. Read-only calls consume a
turn and no native physics steps. A workspace binds one Environment and one
stable session/branch/actor; changing remaining time or steps does not change
that identity. Duplicate call IDs are refused and failed calls are not replayed.

Each canonical workspace tool record includes the image/snapshot/container
identity, observed kernel boundary, and that call's outcome. Final
`env.execution_evidence["readonly_workspace"]` retains the bounded call ledger
and removal status. Failures close only a label-verified owned container;
uncertain ownership or removal is reported as cleanup failure. `close()` can
retry failed workspace removal without restarting the episode. Shutdown also
removes the private host snapshot after confirmed container removal.

## Real validation

The opt-in tests use only an existing immutable image and no model or simulator:

```sh
ALPHAAPOLLO_RUN_REAL_PODMAN=1 \
ALPHAAPOLLO_READONLY_PODMAN_IMAGE=sha256:... \
ALPHAAPOLLO_READONLY_PODMAN_PYTHON=/usr/local/bin/python \
python -m pytest -q tests/unit/common/execution/test_readonly_podman.py
```

Without explicit opt-in the real-engine cases are skipped. With opt-in they
fail if the requested runtime or isolation boundary is unavailable. The tests
exercise real write and network denial, per-worker memory/CPU limits, shared
container reuse, separate episode identities, and timeout-triggered removal.
Their operator-only probes are not exposed as model tools.
