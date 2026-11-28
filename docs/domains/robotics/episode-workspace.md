# Episode workspace

The episode workspace gives the agent a private, per-episode rootless Podman
container. Inside it the agent can re-read earlier camera frames, tool receipts
and its own context summary as files, keep notes, and run short Python programs
that act on the robot through the `robot` module. Each episode gets a fresh
workspace; it is removed when the episode ends and nothing carries over to
another episode.

The workspace is off unless `driver.options.workspace` is set. Every published
default-toolset recipe (`examples/robotics/configs/runs/robodojo_default_toolset_*.yaml`)
sets it and needs a local
[workspace image](../../../examples/robotics/ROBODOJO.md#episode-workspace-image).
Options are validated in `alphaapollo/workflows/setup/robotics/_methods/workspace.py`.

## Layout and ownership

```
/workspace/                 harness area, read-only inside the container
  CONTEXT.md                task text and prompt layers, written once at init
  receipts.jsonl            one line per tool call
  summary.md                the agent's context summary, after each compaction
  entities.jsonl            one line per measured `locate` result
  obs/index.jsonl           one line per new observation
  obs/call_NNNN/            frames of the call that produced a new observation
    <view>.jpg|png          the frames exactly as the model received them
    state.json              the observation fields the model received
  notes/  scripts/          agent area: writable
  robokit/README.md         read-only: describes this layout and the rules
  skills/<name>/            read-only, only when skills are enabled
```

| Area | Writer | Agent access | Mount |
|---|---|---|---|
| Harness files | the harness, from the host | read | read-only |
| `notes/`, `scripts/` | the agent | read and write | read-write, `noexec` |
| `robokit/`, `skills/` | registered before the episode | read | read-only |

`NNNN` is the call's `seq` in `receipts.jsonl`. Only calls that advance the
simulator get a directory; the initial observation is `obs/call_0000`. Frame
files are named after the environment's camera views; for RoboDojo these are
`fixed_camera`, `left_wrist_camera` and `right_wrist_camera` (the `head`,
`left_wrist` and `right_wrist` cameras of the robot tools). The extension follows
`driver.options.model_image_format`, so the published recipes
(`model_image_format: jpeg`) store `obs/call_0012/fixed_camera.jpg`.

## What is written

Everything comes from what the model already received, so the workspace adds no
information channel:

- `CONTEXT.md`: the planner's task text (for RoboDojo, the official Detail
  Description verbatim) and, with `prompt_layers`, the first observation's prompt layers.
- `receipts.jsonl`: `seq`, `sim_step`, `call_id`, `tool`, `args`, `disposition`,
  `result` (as the model saw it), `done`, `obs_before`, `obs_after`.
- `summary.md`: Pi's compaction summary, sent by the bundled Pi extension; not a
  tool call.
- `entities.jsonl`: each `measured` `locate` result: query, source `obs/call_N`,
  and the public geometry fields (`ref_id`, `frame`, `point_m`, `uncertainty_m`, ...).

No reward, score, success verdict or simulator state is read. A failed harness
write never ends the episode; it is reported in
`execution_evidence["workspace"]` (`harness_errors`, `harness_complete`).

## Isolation

The container is created with `--network=none`, `--read-only`,
`--cap-drop=ALL`, `--security-opt=no-new-privileges`, user `65532:65532`,
private IPC/PID/UTS namespaces and `--pull=never` (a local image named by its
full `sha256:` ID); every mount is `noexec`. The agent can write only `notes/`, `scripts/` and `/tmp` (a 64 MB `noexec` tmpfs),
and cannot execute a file it wrote: scripts run as `python scripts/x.py` or
`sh scripts/x.sh`. Nothing a command starts keeps running between calls. The
model gateway endpoint and credentials are never mounted or exported.

## Agent tools

The published recipes use `file_tools: pi` with the shell enabled and grant
four workspace tools next to the robot tools:

```yaml
tools: [observe, locate, move, grasp, release, wait, finish, read, bash, edit, write]
```

These are Pi Coding Agent's own tools, with Pi's descriptions, schemas, output
and error texts; only where the files live changes.

| Tool | Behavior |
|---|---|
| `read` | Pages text files (Pi's 2000 lines or 50 KB per call, with the next offset). Reading an image under `obs/` attaches the image. |
| `write` | Writes `notes/<name>` or `scripts/<name>`: at most 16 KiB per file, 32 files and 256 KiB per episode. It does not create directories. |
| `edit` | Exact-text replacement in the same files, under the same limits. |
| `bash` | Runs a command in the container, starting in `/workspace`, with a fixed environment and the image's `python`. `ls`, `grep` and `find` are run through `bash`. |

Each workspace call is one Environment step that does not move the robot, so its
result carries no camera frames. Mistakes such as a missing path or a write outside `notes/` and
`scripts/` are refused with a fixed message and leave the workspace usable.
After each `bash` call, anything in `notes/` or `scripts/` that is not a plain
UTF-8 text file within the limits is removed and listed in the result.

`ls`, `grep` and `find` can also be granted as separate tools, and
`file_tools: apollo` (the default when the key is left out) selects AlphaApollo's
own `read`, `ls`, `grep`, `find` and `write` without the shell; the published
recipes use neither.

### Shell limits

| Bound | Default | Key |
|---|---|---|
| Time per command | 120 s (range (0, 1800]) | `shell.timeout_s`; the model may ask for less |
| Processes | 128 | `shell.pids_limit` |
| Memory | 2g, no swap | `shell.memory` |
| CPU | 2 | `shell.cpus` |
| File size / output / agent area | 16 MiB / 4 MiB / 64 MiB or 2000 entries | fixed |

Process, memory and CPU limits use cgroups where rootless Podman can set them
(cgroup v2 with delegated controllers), else a runner fallback;
`execution_evidence.resource_limits` records which applied.

## Limits

| Item | Bound |
|---|---|
| Harness area | 128 MiB in total |
| `obs/` | above 96 MiB or 2048 files, the oldest `call_N/` directories are removed and dropped from `obs/index.jsonl` |
| One text file | 4 MiB; one `.jsonl` line 16 KiB; `receipts.jsonl` stops growing at 4 MiB |
| One frame | 2 MiB |
| Workspace calls | 256 per episode |
| `driver.options.workspace.timeout_s` | per non-`bash` workspace call, within (0, 30], default 20 |

## Enabling it

From `examples/robotics/configs/runs/robodojo_default_toolset_v1_2_4_lean.yaml`:

```yaml
driver:
  options:
    model_image_format: jpeg
    tool_timeout_s: 120
    workspace:
      image: ${oc.env:ALPHAAPOLLO_WORKSPACE_IMAGE,sha256:...}
      python: /usr/local/bin/python
      timeout_s: 30
      archive_dir: ${oc.env:ALPHAAPOLLO_ROBOTICS_RUN_DIR}/workspace-archive
      file_tools: pi
      node: ${oc.env:ALPHAAPOLLO_WORKSPACE_NODE}
      pi_package: ${oc.env:ALPHAAPOLLO_WORKSPACE_PI_PACKAGE}
      shell:
        enabled: true
        timeout_s: 120
      robot_cli:
        enabled: true
        bash_timeout_s: 600
        stop_after_failure: true
        max_actions_per_call: 16
```

The GPT recipes (`robodojo_default_toolset_gpt.yaml` and the
`robodojo_default_toolset_programs_*_gpt.yaml` family) inherit this block and set
`robot_cli.max_actions_per_call: 32`.

Granting a workspace tool without the option (or the reverse), or `bash`/`edit`
without `shell.enabled: true`, is a configuration error. With `archive_dir`, each
episode's harness files and notes are copied to
`<archive_dir>/<environment_execution_id>/` before removal. The method identity
records the image ID, granted tools, a digest of the README and tool specs, and the
enabled options; host paths stay out of it.

## Memory aids (opt-in)

The Pi runtime keeps only the most recent images in context, so facts seen early
can drop out. Four aids, each off by default and switchable on its own, help the
agent recover them:

```yaml
driver:
  options:
    workspace:
      memory_aids: {image_pointers: true, protect_key_frames: true, facts_guide: true,
                    compaction_guide: true}
```

| Aid | Effect |
|---|---|
| `image_pointers` | A text line naming each new observation's files (`These camera frames are saved as obs/call_0012/fixed_camera.jpg, ...`) stays after the images are dropped. |
| `protect_key_frames` | `obs/call_0000` and up to 16 directories cited in `notes/` are evicted last. |
| `facts_guide` | `robokit/README.md` asks the agent to record facts that may become hidden in `notes/facts.md`, citing `obs/call_N`. |
| `compaction_guide` | Pi's compaction gets a fixed robot-episode focus; requires the Pi session to set `context_limit` or `sampling`. |

All aids are the same text for every task and add no information.

## Robot module for programs (`robot_cli`)

With `workspace.robot_cli.enabled: true` (which requires `shell.enabled: true`), a
program started by `bash` can act on the robot:

```python
from robot import observe, locate, move, grasp, release, wait
result = move(targets=[{"arm": "left", "pose": [...]}], profile="precision")
```

- `robot` (`alphaapollo/tool_execution/tools/_robot_module.py`, on `PYTHONPATH`)
  exposes the granted robot tools (never `finish`) with the same arguments,
  returning the model-visible result as a dict; `python -m robot --help` lists them.
- Each call is relayed over a read-only Unix socket to the host
  (`alphaapollo/domains/robotics/environment/robot_relay.py`) and runs as an
  ordinary environment step, counted like a direct call.
- One `bash` call may make `max_actions_per_call` actions (integer 1 to 128;
  default 64; 16 in the v1.2.4 lean base recipes, 32 in the default and composed recipes). After that,
  or once the episode has ended, the program is stopped with `robot.RobotStop`.
  With `stop_after_failure: true` it is also stopped after its first grasp
  without contact or first move that ends unreachable or stalled.
- Time: a command runs up to `shell.timeout_s` without a robot action, and at
  most `robot_cli.bash_timeout_s` (range up to 1800 s, at least
  `shell.timeout_s`). Each action keeps `driver.options.tool_timeout_s`.
- Programs never receive image bytes: results list image file paths under
  `/workspace/obs/`. When a `bash` call that made actions returns, the current
  camera images are attached to its result for the model.

## Skills (opt-in)

A skill is a task-independent procedure: a directory under
`alphaapollo/domains/robotics/skills/<name>/` with a `SKILL.md` (frontmatter
`name` and `description`, then usage) and `scripts/*.py` built on the `robot`
module. Skills require `shell.enabled` and `robot_cli.enabled`.

```yaml
driver:
  options:
    workspace:
      skills: {enabled: true, mode: inline, names: [rigid_skills]}
```

| Key | Values |
|---|---|
| `mode` | `pull` (default): the system prompt lists each skill's name, description and `skills/<name>/SKILL.md` path, and the agent reads the file when needed. `inline`: the body of each `SKILL.md` is rendered into the system prompt. |
| `names` | Distinct skill names to use. Without it, every shipped skill except opt-in ones is used (`pick_and_place`). |

In both modes the selected skills' `SKILL.md` and `scripts/*.py` are mounted
read-only at `/workspace/skills/<name>/`, and each `skills/<name>/scripts`
directory is added to `PYTHONPATH`. The method identity records the mode, the
names and a digest of the mounted files.

| Skill | What it provides |
|---|---|
| `pick_and_place` | `scripts/pick_place.py`: one-arm top-down pick and place (open, approach, descend, grasp, lift check, carry, place, release, retreat) that checks each result and stops at the first unexpected one. |
| `rigid_skills` (opt-in, by name) | `from rigid_skills import pick, place, pick_and_place`: composable precision helpers that validate arguments before moving, return `{"ok": ...}` instead of raising, and fit about three pick-and-place operations into a 32-action `bash` call. |

The recipe `robodojo_default_toolset_programs_single_view_vla_skill_v2_gpt.yaml`
uses the inline `rigid_skills` setting above.

## Compliance

The layout follows the RoboDojo Agent Track protocol rules in
[eval_setting.md](eval_setting.md#protocol-rules): one fresh workspace per
episode with no sharing between concurrent episodes, only model-visible content,
and `robokit/README.md` identical for every task. `CONTEXT.md` contains exactly
the task text and prompt layers the planner receives; for RoboDojo the task text
is the official Detail Description.
