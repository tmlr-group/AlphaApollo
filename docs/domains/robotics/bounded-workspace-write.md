# Bounded file writes and script-request routing

This opt-in component extends the read-only workspace with a fixed `write`
operation. Agent-authored files remain text. It does not execute Python, shell,
or other programs, and does not establish an arbitrary-code sandbox.

A full shell runner additionally needs independently enforced aggregate memory,
CPU and PID limits for its entire process tree. The available rootless cgroup-v1
runtime accepted resource flags while explicitly warning that they were ignored;
its effective limits did not establish that boundary. An existing Slurm CPU step
also lacked an independent delegated PID controller. Neither a per-worker RLIMIT
nor a shared real-UID process count substitutes for those missing limits. Shell
execution remains unavailable while those runtime requirements are unresolved.

## Fixed write capability

Instantiate `PodmanBoundedWorkspaceExecutor` with public, checksum-registered
files beneath `robokit/`, then pass it as `RobotEnvironment(workspace=...)`.
`readonly_workspace=` remains compatible; supplying both arguments is refused.
No workflow enables this capability by default.

```python
from alphaapollo.tool_execution.tools.bounded_workspace import (
    PodmanBoundedWorkspaceExecutor,
)

workspace = PodmanBoundedWorkspaceExecutor(
    public_kit_directory,
    {"robokit/robot.md": robot_card_sha256},
    image=approved_local_immutable_image_id,
    python_executable="/usr/local/bin/python",
)
# Compose the existing native episode and bridge as usual.
env = RobotEnvironment(
    episode=episode, instruction=instruction, task_id=task_id,
    benchmark=benchmark, tool_bridge=native_bridge,
    workspace=workspace, tool_timeout_s=10,
)
```

The model-visible tools are `read`, `ls`, literal `grep`, glob `find`, and `write`.
Writes accept only `notes/name` or `scripts/name`: no absolute paths, nested
paths, hidden names, symlinks, hard links, or special files. Each write carries
at most 16 KiB of UTF-8 text. Writable state is limited to 32 files and 256 KiB
for the entire episode. Replacing a file requires its current `expected_sha256`;
omit that field only when creating a new file. A successful write returns the
virtual path, byte count and SHA-256. The shared JSON request limit is 112 KiB,
including escaping and inventory; a maximum-size valid text write fits below
Linux's 128-KiB single-argument limit. Encoded overflow is refused before
worker dispatch and leaves the workspace available.

The fixed worker verifies the complete expected writable inventory and public
kit checksums before each operation. Writes use an opened directory capability,
`O_NOFOLLOW`, an exclusive temporary file, atomic replacement, and file/directory
`fsync`. Unexpected files or content cause refusal and owned-container cleanup;
the call is not replayed. Public robokit files are mounted read-only. The private
writable volume uses rootless keep-id mapping to UID/GID 65532, with noexec,
nodev and nosuid; the root and worker code remain read-only. Host credentials,
network access, engine sockets and arbitrary host mounts are unavailable.

The writer is a fixed nonforking process. It uses bounded address-space, CPU,
file-size and descriptor limits. It does **not** set `RLIMIT_NPROC` or change
shared-UID limits. API byte/file limits cover this fixed file capability; they
are not filesystem quotas for arbitrary future shell code. The container owner
and OCI startup are outside per-worker RLIMIT scope.

Environment grants, argument validation, turns, deadlines supplied through the
existing execution context, canonical call evidence, and cleanup ownership all
apply. Writes consume turns and zero native physics steps. The optional
`env.execution_evidence["workspace"]` records the immutable image/public
snapshot identity, writable-file hashes, observed boundary and removal status.
Notes/scripts are destroyed with this episode's private workspace. This is not
persistent cross-episode memory.

## Typed script requests

`ScriptRequestBroker` is a trusted host endpoint for a future qualified script
transport. It starts no code and opens no socket. A transport may forward bounded
JSON envelopes over its own controlled stdio; it must never grant a script a
native backend or a generic host control socket.

```python
from alphaapollo.domains.robotics.environment.script_requests import ScriptRequestBroker

# Initialize the Environment with an explicit finite tool_timeout_s first.
broker = ScriptRequestBroker(
    env,
    allowed_tool_ids={"vla_act", "read", "write"},  # actual granted catalog IDs
    deadline_monotonic=episode_absolute_deadline,
    max_requests=32,
)
# Keep broker.session_token in the private operator transport, out of files/logs.
reply = broker.handle(request_json, session_token=transport_capability)
```

Each envelope contains exactly `id`, increasing integer `sequence`, `tool`, and
`arguments`. Admitted requests become ordinary `Environment.step` calls with the
frozen grant set and script-channel evidence. Even ungranted tools are refused
by the Environment and count against its turn budget. Protocol errors consume
the broker's bounded attempt budget; foreign tokens do not consume another
session's budget. Duplicate IDs, reordering, nonfinite JSON, oversized messages,
session/branch/actor changes, and exhausted deadlines are refused.

The deadline is an absolute operator-owned monotonic deadline. The broker requires
an explicitly bounded Environment tool timeout and admits a call only when its
entire configured timeout fits before that deadline. This is admission control;
it does not replace the episode owner's existing absolute Runtime watchdog or
in-flight timeout/cancellation mechanisms. It does not retarget or extend their
budgets. Replies contain only request identity, the
Environment's public observation, and its public terminal-control flag; private
transition metadata, rewards and scoring labels are not returned.

`cancel()` prevents further request admission. The existing Environment/runtime
owns stopping an already admitted action and the episode owner must still call
`env.close()` in `finally`. Closing a broker does not transfer or silently close
that Environment. This endpoint and bounded writes are independently testable
components; a qualified arbitrary-script launcher/stdio transport and full shell
resource isolation remain separate work.
