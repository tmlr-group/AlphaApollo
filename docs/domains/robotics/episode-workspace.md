# Episode workspace (harness-written, opt-in)

This opt-in component provides an episode-local, harness-written rootless Podman
workspace (UID/GID 65532, `--network=none`, read-only rootfs, `cap-drop=ALL`,
`no-new-privileges`, `noexec` mounts, and immutable operator-selected local
`sha256:` image IDs) so the agent can inspect earlier observations, tool
receipts, and compaction summaries as files and optionally run bounded `bash`
programs through `ScriptRequestBroker` / `robot_relay`. Each episode gets its
own workspace; it is destroyed when the episode ends and nothing carries over to
another episode.

## Layout and ownership

```
/workspace/                 harness area, mounted read-only into the container
  CONTEXT.md                task text and prompt layers, written once at init
  receipts.jsonl            one line per tool call
  summary.md                the agent's context summary, after each compaction
  entities.jsonl            object registry: one line per measured locate result
  obs/index.jsonl           one line per new observation
  obs/call_NNNN/            frames of the call that produced a new observation
    <camera>.png|jpg        the frames exactly as the planner received them
    state.json              the observation fields the planner received
  notes/  scripts/          agent area: writable; with shell enabled, run scripts via `python scripts/<name>.py`
  robokit/                  public, read-only: robokit/README.md describes this layout
```

| Area | Writer | Agent access | Mount |
|---|---|---|---|
| Harness files | the harness, from the host | read | read-only |
| `notes/`, `scripts/` | the agent, through `write` | read and write | read-write, `noexec` |
| `robokit/` (also `skills/`, `memory/` when registered) | registered before the episode | read | read-only |

The kernel enforces the harness area as read-only; a write from inside the
container fails with `EROFS`. The harness replaces files atomically (temporary
file, then rename) and appends `.jsonl` lines in place, so a long episode does
not rewrite `receipts.jsonl` on every call. Harness writes and agent calls are
serialized by the workspace lock, so a read never sees a partial file or line.

`N` in `obs/call_NNNN` is the call's `seq` in `receipts.jsonl`. Only calls that
advance the simulator (and therefore produce a new observation) get a
directory; file tools and rejected calls do not. The initial observation is
`obs/call_0000`.

## What is written

Everything comes from what the model already received, so the workspace adds
no information channel:

- `CONTEXT.md`: `## Task` with the instruction given to the planner (for
  RoboDojo, the official Detail Description verbatim), then `## Prompt layers`
  with the prompt layers the planner received in its first observation, as
  indented JSON with the same content, when `prompt_layers` is enabled (L1
  robot card, L2 task requirements, L4 skill summaries).
  `obs/call_0000/state.json` leaves the prompt layers out.
- `receipts.jsonl`: `seq`, `sim_step` (cumulative simulator steps after the
  call), `call_id`, `tool`, `args`, `disposition`, `result` (the public tool
  projection the model saw), `done`, `obs_before`, `obs_after`. For workspace
  tools, `result` keeps the byte count and SHA-256 of the returned text instead
  of the text, which is already in the workspace. `args` is bounded at 4 KiB and
  `result` at 8 KiB of UTF-8; a longer field becomes a marked prefix.
- `obs/call_N/`: the projected camera frames (upright orientation, as shown to
  the planner) and the public observation fields.
- `summary.md`: Pi's compaction summary. The bundled Pi extension sends it to
  the Environment through the existing environment socket
  (`record_compaction_summary`) when `session_compact` fires, for both Pi's
  native compaction and Apollo-handled compaction. It is not a tool call and
  consumes no turn or simulator step. The extension sends it only when the
  endpoint file advertises `compaction_summary: true`, which the socket writes
  only for an Environment with an episode workspace; other runs make no extra
  connection.
- `entities.jsonl`: one line per `locate` call whose public result is
  `measured`: `seq`, `sim_step`, `call_id`, `query` (segment queries),
  `obs` (the `obs/call_N` the frames came from), and the public geometry reference fields
  `ref_id`, `frame`, `point_m`, `uncertainty_m`, `cameras`, `method`,
  `issued_step`. `obs` (and a receipt's `obs_before`) is null when the robot
  has moved since the last frames were stored; the directory it names may later
  be removed when space runs out. Ambiguous and rejected results
  are not registered. The registry is written by the harness only;
  corrections belong in `notes/`.

No reward, score, success verdict or simulator state is read. Harness write
failures never end the episode. They are reported in
`execution_evidence["workspace"]`:

- `harness_errors`: one `{"error", "count"}` entry per kind of failure. The
  per-call `call_N` is normalized, so a failure that repeats on every call
  (for example a full `receipts.jsonl`) is one entry with a count. At most 32
  kinds are kept; further kinds are counted under one entry.
- `harness_complete`: `false` as soon as any receipt, frame or summary could
  not be written.

Each kind is logged with its traceback once, and closing the Environment logs
one warning that summarizes an incomplete record. A frame that fails is skipped
on its own: the other cameras, `state.json` and the call's receipt are still
written.

## Agent tools

| Tool | Behavior |
|---|---|
| `read` | Text: at most 8 KiB per call, paged at line boundaries with the next offset. An image under `obs/` is attached to the tool result instead. |
| `ls` | Direct children of a directory; directories end with `/`. |
| `grep` | Literal search over text files (path:line:text). |
| `find` | Glob over workspace paths. |
| `write` | `notes/<name>` or `scripts/<name>` (a `/workspace/` prefix is accepted), at most 16 KiB per write, 32 files and 256 KiB per episode; replacing a file needs its current SHA-256. |

Mistakes such as a missing path, a write outside `notes/` and `scripts/`, or
a replacement without the current SHA-256 are refused with a fixed message and
leave the workspace usable. Workspace output and refusals reach the model as
text (`result.text` / `error`). A preflight refusal passes its message through
only for a reviewed list of workspace error codes; any other rejection keeps
the generic message. Up to 256 workspace calls are allowed per episode.

A workspace call does not move the robot, so its result carries no camera
frames, including a call the schema rejects; only a `read` of an image under
`obs/` attaches that image. The frames
of the last step stay in the planner's image history instead of being repeated.

### Pi's own file tools (`file_tools: pi`)

With `file_tools: pi` the five tools are Pi Coding Agent's own `read`, `ls`,
`grep`, `find` and `write`: the model sees Pi's descriptions and schemas and
gets Pi's output, paging (2000 lines or 50 KB per `read`, with the next
offset) and error text. Only where the files live changes:

- Each call is still one Environment step, like any workspace call: receipts,
  the 256-call bound, refusal codes and records are unchanged.
- The workspace executor runs Pi's tool code with Node on the host
  (`pi_file_tools.mjs`). Every file access inside it is one fixed operation in
  the episode container (`_pi_operations.py`) on a `/workspace` path, so the
  container mounts remain the boundary. Pi's path resolution only checks
  whether a host path exists (macOS file-name variants); it never reads one.
- Pi's `grep` starts ripgrep. The runner points Pi's agent directory at a
  private temporary one whose `bin/rg` forwards the argument list to the
  container's `search` operation. That operation accepts only the exact list
  Pi's `grep` builds (fixed flags, `--ignore-case`, `--fixed-strings`,
  `--glob`, pattern, path) and answers in ripgrep's JSON format. Patterns are
  Python regular expressions, which differ from ripgrep's Rust syntax in rare
  constructs.
- `find` uses fd's glob rules as Pi applies them: a pattern without `/`
  matches file and directory names, a pattern with `/` matches the full path.
- `write` keeps the workspace rules (`notes/<name>` and `scripts/<name>`, 16
  KiB per write, 32 files and 256 KiB per episode) but, like Pi, replaces an
  existing file without a SHA-256. It never creates directories.
- Images under `obs/` are returned as Pi returns them, without resizing, so
  they stay the frames the planner received.
- The [memory aids](#memory-aids-opt-in) work the same way: Pi's `read` opens
  the paths an image pointer names, and notes written with Pi's `write` choose
  the key frames.

Each call starts Node once (about 0.25 s) and makes 2 to 3 container
operations (about 0.15 s each). `prepare` runs Pi's `ls` once, so a missing
Node or Pi package fails the episode before the model is called.

A workspace call that runs past its deadline (`timeout_s`, per call) fails
alone: the container is stopped and started again, which ends whatever the
call left running, the record of the agent's files is read back from `notes/`
and `scripts/`, and the model gets a failed tool call. The episode continues.

### Shell (`bash`/`edit`)

With `shell.enabled: true` (which requires `file_tools: pi`) the model can
also be granted Pi's own `bash` and `edit`, with Pi's descriptions, schemas,
output truncation (the last 2000 lines or 50 KB) and exit-code texts. Pi's
tool code runs with Node on the host (`pi_shell_tools.mjs`), as for the file
tools; nothing it does runs on, reads or writes the host:

- `edit` reads and writes through the same container operations as `read`
  and `write`, so it keeps the write rules: only `notes/<name>` and
  `scripts/<name>`, 16 KiB per file, 32 files and 256 KiB per episode.
- `bash` runs the command in the episode container with `podman exec`, under
  the fixed runner `_shell_runner.py` (`/opt/shell-runner.py`). The command
  starts in `/workspace` with a fixed environment (`PATH`, `HOME=/tmp`,
  `TMPDIR=/tmp`, `LANG`, `TERM`, `PYTHONDONTWRITEBYTECODE`,
  `PYTHONUNBUFFERED` and thread counts equal to `cpus`); no variable of the
  host or of the Pi process reaches it. Programs it starts use the image's
  ordinary `python` (with site-packages), not the `-I -S` interpreter of the
  fixed worker.

The isolation of the container is unchanged: no network, read-only root file
system, user 65532, all capabilities dropped, `no-new-privileges`, and every
mount `noexec`. A command can therefore write only `notes/`, `scripts/` and
`/tmp` (a 64 MB `noexec` tmpfs that exists only with the shell), and cannot
execute a file it wrote: scripts run as `python scripts/x.py` or
`sh scripts/x.sh`, not `./scripts/x.py`. The workspace README tells the model
this.

What bounds a command:

| Bound | Default | How |
|---|---|---|
| Time | `timeout_s: 120` | The model may pass a smaller `timeout`, never a larger one; a smaller one also bounds a call that drove the robot. With `robot_cli` enabled, a call whose program keeps acting on the robot (the relay calls `note_robot_activity()` before and after each action) runs until no action happened in the last `timeout_s`, and at most up to `robot_cli.bash_timeout_s`; there is no separate shell key for that limit. Pi's text `Command timed out after N seconds` is returned. |
| Processes | `pids_limit: 128` | `--pids-limit` where the engine can set cgroup limits; otherwise the runner samples the container's tasks (threads included) every 0.1 s and stops the command past the limit (`runner_watch`). `RLIMIT_NPROC` is only a backstop at 4x: tasks entering by `podman exec` are counted for the rootless user namespace, shared by all of the user's containers, so at 1x one episode could block forks in the others. `--userns=auto` would separate them but needs a subuid range per container (each account has 65536) and breaks the `keep-id` ownership of `notes/`. Where the account has no subordinate IDs (for example on shared HPC clusters without subuid allocations), the container's user is the host user itself and `RLIMIT_NPROC` would count all of that user's processes, simulators included; the runner then leaves the backstop out (`nproc_backstop_skipped` in the observed limits) and only its 0.1 s watch applies (so a fork loop faster than the sampling interval can briefly spawn tasks under the host user before the command is stopped and the container restarted). |
| Memory | `memory: 2g` | `--memory` (and no swap) with cgroup limits; otherwise the runner samples the summed resident memory of the container's processes every 0.1 s and stops the command past the limit (`runner_watch`), with `RLIMIT_AS` bounding each process. |
| CPU | `cpus: 2` | `--cpus` with cgroup limits; otherwise CPU affinity to that many cores, which a process can widen again: recorded as `none`, not contained. |
| File size | 16 MiB | `RLIMIT_FSIZE`, always. |
| `notes/` + `scripts/` while a command runs | 64 MiB or 2000 entries | The host samples both bind mounts every 0.5 s (descriptor-based, never following a link) and stops the command past either bound, or when the host file system they are on falls below 1 GiB free during the call; the container is restarted and the result ends with a notice. |
| Output | 4 MiB | Beyond it the command is stopped; the result ends with a notice and Pi's exit-code text. |

Rootless Podman can set cgroup limits only on a cgroup v2 host whose user
session has the `cpu`, `memory` and `pids` controllers. On other hosts
(for example cgroups v1) Podman ignores the three options, so the executor
does not pass them and the runner applies the per-process limits instead.
`execution_evidence.resource_limits` records which of the two was in force
per limit (`cgroup`, `runner_watch` or `none`), the requested values, the
bounds of the `notes/`/`scripts/` watch and the limits the
runner saw from inside; `resource_scope` says the same in words.

When a command ends, is stopped or times out, the runner kills every other
process in the container (`kill(-1)` inside its PID namespace) and reaps it,
so nothing a command started runs between calls, including processes that
left its process group. The runner makes itself undumpable before the command
starts, so the command (same user) cannot reach the runner's stderr through
`/proc` to forge its status, and the container's init is undumpable too. The
host trusts the runner's status only for a command that ended by itself; after
a timeout, the output limit, a stop by the host (the `notes/` watch, or the
robot relay when the program can act no more) or a lost runner (for example
killed by the kernel for memory, or by the command), and whenever
`podman top` shows any process besides init after the call, the container is
stopped and started again. A lost runner gives Pi's `Command terminated
without an exit code`. A runner that fails before or while starting the
command (for example when no fork is possible) reports why in a status line
without an exit code: the container is restarted all the same, the call's
shell receipt records `runner_error`, and the result tells the model that the
workspace, not the command, failed.

After each `bash` call the executor reads `notes/` and `scripts/` again, so
files a command wrote are visible to `read`, `edit`, the key-frame rule and
the archive. Entries that break the write rules (a subdirectory, a link, a
file that is not UTF-8 text, over 16 KiB, or over the episode quota) are
removed and listed at the end of the tool result. Each entry is opened once
(`O_NOFOLLOW|O_NONBLOCK`) and its type, size, mode and text come from that
descriptor, so a link or FIFO swapped in is neither followed, read nor waited
on; directories are removed top-down, made listable first, so `chmod 000` on
nested directories does not stop the removal.

Setting up the container (engine queries, create, start and the first worker
call) has its own limit, `setup_timeout_s` (120 s), longer than one tool call,
and so does the first call until one has completed: on a loaded host (a
simulator booting, a busy engine database) each engine call can take tens of
seconds. A setup that still fails raises `WorkspaceSetupError`, whose message
says it is an infrastructure failure, how long it took and what failed.

Each `bash` or `edit` call is one Environment step and counts toward the 256
workspace calls. A `bash` call adds a `shell` object to its line in
`receipts.jsonl` and to its row in `execution_evidence.calls`: `exit_code`,
`duration_s`, `timeout_s`, `timed_out`, `timeout_extended`, `output_bytes`
(what the command wrote), `returned_bytes` (what the model received after
truncation), `output_capped`, `command_bytes`, `container_restarted` and
`removed_files`, `stopped_by_host` and, after a stop by the watch,
`agent_area_exceeded`. The command itself is the call's `args`.

Known limits: the "Full output" file Pi names in a truncated result is a
host file that is removed with the call, and the README tells the model to
filter the output instead. The write quota is applied after the call; during
it only the watch above bounds `notes/` and `scripts/`, so a command can exceed
the quota for up to one sampling interval plus the stop, and a file it deletes
but keeps open is seen only through the free-space floor.

## Limits

| Item | Bound |
|---|---|
| Harness area | 128 MiB in total |
| `obs/` | above 96 MiB or 2048 files, the oldest `call_N/` directories are removed (key frames last when `protect_key_frames` is enabled), dropped from `obs/index.jsonl` and listed in `evicted_observation_calls`; the file bound keeps the harness below the worker's 4096-entry walk bound |
| One text file | 4 MiB; one `.jsonl` line 16 KiB. `receipts.jsonl` stops growing at 4 MiB; later receipts are counted in `harness_errors` |
| One frame | 2 MiB |

## Enabling it

The workspace currently requires the external Pi runtime. Grant the file tools
to the runtime and add `driver.options.workspace`:

```yaml
driver:
  type: agent
  options:
    runtime: robot_agent
    workspace:
      image: sha256:<locally installed image with Python>
      python: /usr/local/bin/python   # or /usr/bin/python3
      timeout_s: 20
      archive_dir: /abs/path/archive  # optional: copy each episode before removal
      file_tools: apollo              # or pi, with node and pi_package (see above)
      # node: /abs/path/bin/node
      # pi_package: /abs/path/node_modules/@earendil-works/pi-coding-agent
      # shell:                        # Pi's bash and edit; requires file_tools: pi
      #   enabled: true
      #   timeout_s: 120              # per bash call, within (0, 1800]
      #   pids_limit: 128
      #   memory: 2g
      #   cpus: 2
runtimes:
  robot_agent:
    options:
      tools: [vla_act, ..., read, ls, grep, find, write]   # with the shell also: edit, bash
```

Any subset of the workspace tools can be granted, for example only `read`,
`bash`, `edit` and `write`. Granting `bash` or `edit` without
`shell.enabled: true`, enabling the shell without granting either, or enabling
it without `file_tools: pi` is a configuration error. The image must contain
a shell (`/bin/bash`, or `/bin/sh`).

Granting a workspace tool without the option, or the option without a tool, is
a configuration error. The method identity records the layout version, the
image ID, the granted workspace tools and `interface_sha256`, a digest of the
workspace README and the granted tool specs, so a change to what the agent is
told changes the identity. With `file_tools: pi`, `interface_sha256` covers
Pi's tool specs, and `workspace.file_tools` records the Pi version and a digest
of the adapter (`pi_file_tools.mjs`, `_pi_operations.py`). With the shell,
`interface_sha256` also covers the specs of `bash` and `edit`, the shell
paragraph of the README and `workspace.shell`, which records a digest of the
shell adapter (`pi_shell_tools.mjs`, `_shell_runner.py`) and every limit
above. Without the shell none of this is present and the identity is the one
from before. The archive, interpreter, Node and Pi package paths are
locations and stay out of it.

With `archive_dir`, the Environment copies the harness files and agent notes to
`<archive_dir>/<environment_execution_id>/` just before the workspace is
removed. These archives provide per-episode records for offline inspection and
replay analysis.

## Memory aids (opt-in)

The planner keeps text in its context much longer than images: the external Pi
runtime keeps only the most recent image messages and replaces older images
with a placeholder, the initial observation included. Tasks that need something
seen early (what a cover hides, an order of events, an earlier layout) then
depend on the agent finding the frames again or having written the fact down.
Four aids help with this. Each is off by default and can be enabled on its own
for ablations:

```yaml
driver:
  options:
    workspace:
      memory_aids: {image_pointers: true, protect_key_frames: true, facts_guide: true,
                    compaction_guide: true}
```

| Aid | Effect |
|---|---|
| `image_pointers` | The images of each new observation, the initial one included, are preceded by one text block that names the files the harness wrote for them, for example `These camera frames are saved as obs/call_0012/head_camera.png, obs/call_0012/wrist_camera.png.` When the runtime drops the images, this text stays, so the agent can `read` them again. Only files that were actually written are named. |
| `protect_key_frames` | When `obs/` must shrink, `obs/call_0000` and the earliest 16 other `obs/call_N` directories cited anywhere in `notes/` are removed after all other directories, and the directory just written is removed last. Citations are read again at every removal. Key frames still count toward the bounds, so they are removed when nothing else is left. |
| `facts_guide` | Appends one paragraph, the same for every task, to `robokit/README.md`: write what may later become hidden, leave the view or change to `notes/facts.md` when it is seen, one line per fact as `- [obs/call_N] <what you saw> \| <what could make it stop being true>`, and progress as `- [progress] <what is done and what remains>`. |
| `compaction_guide` | Changes how Pi summarizes the context when it compacts (see below). Requires the Pi session to set `context_limit` or `sampling`, the path where the Pi extension issues the summary request itself. |

### Compaction guide

A robot episode is one long Pi turn: the task message, then tool calls. When the
context reaches Pi's limit, Pi summarizes the task message alone as "history" and
the tool calls as a separate "split-turn" prefix, and joins the two. The history
part then reads as if nothing had happened yet. In an earlier long-horizon run
that triggered compaction, the history summary said "Awaiting first observation
image" while the split-turn part said all objects were sorted.

With `compaction_guide`, the Environment writes a fixed focus (`COMPACTION_GUIDE`
in `episode_workspace.py`) into the endpoint file the Pi extension already
reads. At compaction the extension then:

- summarizes the task message and the split-turn prefix together, as one history;
- passes the focus to Pi's own `compact()` as its custom instructions, which Pi
  appends to its summary prompt as "Additional focus". The focus asks for the
  latest observed state with the call it came from, what was verified versus
  assumed, what failed, the remaining step budget, which identifiers may be
  stale, and where the details are in the workspace. With `facts_guide` it also
  names `notes/facts.md`.

Pi's own summary format, its kept recent messages and its file lists are
unchanged. The audit records a `compaction_guide` event for each guided
compaction.

The choice was tested by re-running Pi 1.5.0's `compact()` with Qwen3.8-27B
(thinking medium) on the recorded input of that compaction (115,860
tokens). Each variant ran twice:

| Variant | History part says nothing has happened yet | Current state correct | Stale ids flagged, workspace named |
|---|---|---|---|
| Pi as is | 2 of 2 | yes | no |
| Focus only | 2 of 2 | yes | yes |
| One history, no focus | 0 of 2 | yes | no |
| One history with the focus (this aid) | 0 of 2 | yes | yes, 2 of 2 name the workspace; 1 of 2 marks ids stale |

The method identity lists the enabled aids under `workspace.memory_aids`, and
`facts_guide` and `compaction_guide` also change `interface_sha256`. Without
`memory_aids`, the identity, the README, the observations and compaction are
unchanged. The aids add no information: the pointers name files built from
frames the planner already received, the key frames are chosen only by the
agent's own notes, and the compaction guide is the same text for every task and
only shapes the summary of what the agent already saw.

## Robot module for programs (`robot_cli`, opt-in)

With `driver.options.workspace.robot_cli` a program that the container `bash`
tool starts can act on the robot:

```python
from robot import observe, locate, move, grasp, release, wait
result = move(targets=[{"arm": "left", "pose": [...]}], profile="precision")
```

```yaml
driver:
  options:
    tool_timeout_s: 120          # required, < bash_timeout_s: bounds every robot action
    workspace:
      shell: {enabled: true}     # required
      robot_cli: {enabled: true, bash_timeout_s: 600, max_actions_per_call: 64}
```

- `robot` is one fixed, standard-library file (`_robot_module.py`), mounted
  read-only at `/opt/robot/robot.py`; every `bash` command gets `PYTHONPATH=/opt/robot`
  in its fixed environment (`_shell_environment()`). Its functions
  are the robot tools this episode grants (never `finish`, `bash` or a workspace
  tool), with the tools' own arguments; they return the result the model would
  read, as a dict. `help(robot)`, `python -m robot --help` and `python -m robot
  <tool> --help` print each tool's description and parameters from its spec
  (`/opt/robot/tools.json`); `python -m robot <tool> --json '<arguments>'` calls
  one tool from a shell. `above`, `distance` and `top_down_pose` are pure helpers.
- The container has no network. The module writes one JSON line
  (`{"tool", "arguments"}`, at most 64 KiB) to the Unix socket `/run/robot.sock`,
  a read-only bind mount of a socket in a private host directory, and reads one
  JSON line back. The host end (`robot_relay.py`) hands the request to the
  existing `ScriptRequestBroker`, so the action is an ordinary
  `RobotEnvironment.step` with the frozen grant set. The gateway endpoint file,
  port and bearer token are not mounted, exported or sent.
- Time (one rule): a `bash` command runs up to `shell.timeout_s` (120 s) without a
  robot action by its program, measured from the start or the last action, and at
  most up to `robot_cli.bash_timeout_s` (600 s),
  which also sets `shell.robot_timeout_s` in the resolved options. The Environment
  gives a `bash` call that limit plus 30 s instead of `tool_timeout_s`; every robot
  action, direct or relayed, keeps `tool_timeout_s`, and the relay admits an action
  only while at least `tool_timeout_s` of the call's limit is left. Other workspace
  calls keep the workspace `timeout_s`. The Pi-to-Environment socket has no call
  timeout of its own; the Pi session timeout bounds the episode.
- Requests are answered only while a `bash` call is running, one at a time, on
  that call's own thread. Each action is one environment step and uses the
  episode's native steps and turns exactly like a direct call. Its record is the
  direct call's record plus `scope.origin = {"via": "bash", "call_id": ...}` in
  the execution turn and `origin` in `receipts.jsonl`. The `bash` turn records
  `program_actions`.
- One `bash` call may relay `max_actions_per_call` actions (1 to 128). After
  that, or once the episode has ended, a call raises `robot.RobotStop` (a
  `SystemExit`), so the program stops with a non-zero exit code and the message
  on stderr; after the end of the episode the message is the same guidance a
  direct call receives.
- Images never reach the program as bytes. A result that would carry images for
  the model lists the files instead (`"images": ["/workspace/obs/call_N/..."]`):
  the frames the harness stored for that step, or `view_<label>.png` written
  next to them (for example for `observe`, which moves nothing). When a `bash`
  call that relayed at least one action returns, the Environment attaches the
  current camera images to its result, so the model sees the scene the program
  left. If a program's action ended the episode, the `bash` call returns that
  end.
- The method identity records `workspace.robot_cli` (module and relay digests,
  protocol, limits), and `interface_sha256` then covers the README paragraph
  about the module. Without the option nothing changes.

## Skills (opt-in)

A skill is a task-independent procedure the agent can run or adapt: a directory
with a `SKILL.md` (frontmatter `name` and `description`, then when to use it, how
to run it, what its output means and what it does not prove) and `scripts/*.py`
built on the in-container `robot` module. The source is
`alphaapollo/domains/robotics/skills/<name>/`.

```yaml
driver:
  options:
    workspace:
      skills: {enabled: true}   # requires shell.enabled and robot_cli.enabled
```

| With skills enabled | |
|---|---|
| Mount | Every skill's `SKILL.md` and `scripts/*.py` are registered as public files and mounted read-only at `/workspace/skills/<name>/`, like `robokit/`. |
| Prompt | The system prompt lists each skill's name and one-line description (`discover_skills()`); the agent reads `skills/<name>/SKILL.md` with `read` when it needs the skill. Pi's own skill loader stays off (`--no-skills`). |
| Use | `python skills/<name>/scripts/<script>.py ...` through `bash`, or copy the script to `scripts/` and edit the copy. |
| Identity | `workspace.skills` in the method identity holds the skill names and a SHA-256 over every mounted file, so a changed skill is a different method. |

Off (the default), nothing is mounted and the options, mounts and method identity
are unchanged. The skill files count toward the public snapshot limits (32 files,
64 KiB each, 256 KiB in total).

The first skill is `pick_and_place`: `scripts/pick_place.py` runs open, approach,
descend, grasp, lift check, carry, place, release and retreat with one arm, checks
each result before the next stage, and stops with the stage and the reason at the
first result it did not expect.

## Compliance

The layout follows the RoboDojo Agent Track protocol rules in
[eval_setting.md](eval_setting.md#protocol-rules): one fresh workspace per
episode with no sharing between concurrent episodes, only model-visible content,
and `robokit/README.md` identical for every task. `CONTEXT.md` contains exactly
the task text and prompt layers the planner receives; for RoboDojo the task text
is the official Detail Description.
