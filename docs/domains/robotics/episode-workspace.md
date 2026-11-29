# Episode workspace

The episode workspace is a private rootless Podman container that the agent
gets for one episode. In it the agent can reread earlier frames and tool
results, keep notes, and run Python programs that drive the robot. Read this
page if you write prompts, skills or programs for the agent.

Each episode gets a new workspace, deleted when the episode ends. Nothing
carries over between episodes.

## Enabling it

The workspace is on when `driver.options.workspace` is set, as in all released
default-toolset recipes. It needs a local
[workspace image](../../../examples/robotics/ROBODOJO.md#episode-workspace-image).
Shortened from `robodojo_default_toolset_base.yaml`:

```yaml
driver:
  options:
    workspace:
      image: ${oc.env:ALPHAAPOLLO_WORKSPACE_IMAGE,sha256:...}
      python: /usr/local/bin/python
      timeout_s: 30
      archive_dir: ${oc.env:ALPHAAPOLLO_ROBOTICS_RUN_DIR}/workspace-archive
      file_tools: pi
      node: ${oc.env:ALPHAAPOLLO_WORKSPACE_NODE}
      pi_package: ${oc.env:ALPHAAPOLLO_WORKSPACE_PI_PACKAGE}
      shell: {enabled: true, timeout_s: 120}
      robot_cli:
        enabled: true
        bash_timeout_s: 600
        stop_after_failure: true
        max_actions_per_call: 16
```

- All other recipes inherit this block.
- All but the base recipes raise `max_actions_per_call` to 32.
- With `archive_dir`, each episode's files are copied there before removal.

## Files

```
/workspace/
  CONTEXT.md          task text and prompt layers, written once at the start
  receipts.jsonl      one line per tool call, with the result the model saw
  summary.md          the agent's context summary, after each compaction
  entities.jsonl      one line per measured locate result
  obs/index.jsonl     one line per new observation
  obs/call_NNNN/      the frames and state.json of call NNNN, as the model saw them
  notes/  scripts/    the agent's own files
  robokit/README.md   describes this layout and its rules
  skills/<name>/      only when skills are enabled
```

- The agent can write only `notes/` and `scripts/`. Everything else is
  read-only; the harness writes the top-level files and `obs/`.
- `NNNN` is the call's `seq` in `receipts.jsonl`. Only calls that advance the
  simulator get a directory; the first observation is `obs/call_0000`.
- Frames use the simulator camera names, not the public tool camera names: the
  `head` frame of call 12 is `obs/call_0012/fixed_camera.jpg`.
- Files hold only what the model already received, never rewards, scores or
  simulator state.

## Tools

The released recipes grant four workspace tools next to the robot tools. They
are Pi Coding Agent's own tools; only the file location changes.

| Tool | What it does |
|---|---|
| `read` | Reads a text file, up to 2000 lines or 50 KB per call. Reading an image under `obs/` attaches the image. |
| `write` | Writes a file in `notes/` or `scripts/`. It does not create directories. |
| `edit` | Replaces exact text in those files. |
| `bash` | Runs a command in `/workspace` with the image's `python`. Use it for `ls`, `grep` and `find`. |

- Workspace calls do not move the robot and return no images.
- A bad path or a write elsewhere is refused.
- Files the agent wrote cannot be executed directly; run them as
  `python scripts/x.py`.
- After each `bash` call, files in `notes/` or `scripts/` that are not plain
  UTF-8 text within the limits are deleted and listed.

## Programs and the `robot` module

A Python program started with `bash` can drive the robot:

```python
from robot import observe, locate, move, grasp, release, wait
result = move(targets=[{"arm": "left", "pose": [...]}], profile="precision")
```

- The module has the granted robot tools except `finish`, with the same
  arguments. Each returns the model-visible result as a dict. `python -m robot
  --help` lists them.
- Each call runs on the host as a normal environment step and counts like a
  direct tool call.
- Programs get image paths under `obs/`, not image data. When a `bash` call that
  moved the robot returns, the current images are attached.
- One `bash` call may make at most `max_actions_per_call` actions (1–128,
  default 64). Past that limit, or after the episode ends, the program is
  stopped.
- With `stop_after_failure: true`, the program also stops after its first grasp
  without contact or its first move that ends unreachable or stalled.
- A command may run `shell.timeout_s` without a robot action and
  `robot_cli.bash_timeout_s` in total.

## Limits

| Item | Default |
|---|---|
| Time per command | 120 s (`shell.timeout_s`, at most 1800) |
| Processes, memory, CPUs | 128, 2g with no swap, 2 (`shell.pids_limit`, `shell.memory`, `shell.cpus`) |
| Agent files | 16 KiB per file, 32 files and 256 KiB per episode through `write` and `edit` |
| Each non-`bash` workspace call | `workspace.timeout_s`: 30 s in the recipes, 20 s if unset, at most 30 |
| Workspace calls | 256 per episode |
| Harness files | 128 MiB in total. Above 96 MiB or 2048 files in `obs/`, the oldest call directories are deleted. |

## Isolation

- No network, a read-only root filesystem and no Linux capabilities.
- Runs as an unprivileged user, with every mount `noexec`.
- The agent can write only `notes/`, `scripts/` and a 64 MB `/tmp`.
- No process keeps running between calls.
- The model endpoint and its credentials are never mounted or exported.

## Memory aids (opt-in)

Pi keeps only the latest images in context, so early facts can drop out. Four
aids, each off by default, help the agent recover them.

```yaml
driver:
  options:
    workspace:
      memory_aids: {image_pointers: true, protect_key_frames: true, facts_guide: true, compaction_guide: true}
```

| Aid | Effect |
|---|---|
| `image_pointers` | Leaves a text line with each observation's file names after the images leave the context. |
| `protect_key_frames` | When `obs/` is trimmed, `obs/call_0000` and up to 16 directories cited in `notes/` go last. |
| `facts_guide` | `robokit/README.md` asks the agent to record facts in `notes/facts.md` and cite `obs/call_N`. |
| `compaction_guide` | Gives Pi's compaction a fixed robot-episode focus. Needs `context_limit` or `sampling` in the Pi session. |

The aids are the same text for every task.

## Skills (opt-in)

A skill is a task-independent procedure: a `SKILL.md` and Python scripts built
on the `robot` module, in `alphaapollo/domains/robotics/skills/<name>/`. Skills
need the shell and `robot_cli`.

```yaml
driver:
  options:
    workspace:
      skills: {enabled: true, mode: inline, names: [rigid_skills]}
```

| `mode` | System prompt contains |
|---|---|
| `pull` (default) | Each skill's name and description; the agent reads `SKILL.md` when it needs it. |
| `inline` | Each skill's full `SKILL.md`. |

Either way the skill is mounted read-only at `/workspace/skills/<name>/` and its
scripts are importable. Without `names`, every skill except `rigid_skills` is
used.

| Skill | What it gives the agent |
|---|---|
| `pick_and_place` | `scripts/pick_place.py`: a one-arm top-down pick and place that checks each step and stops at the first unexpected result |
| `rigid_skills` | `pick`, `place` and `pick_and_place` helpers; see [rigid skills](robodojo-default-toolset.md#rigid-skills) |

## Protocol compliance

The workspace follows the [protocol rules](eval_setting.md#protocol-rules).
Concurrent episodes share nothing. `robokit/README.md` is the same for every
task, and `CONTEXT.md` holds exactly the task text and prompt layers the
planner receives.
