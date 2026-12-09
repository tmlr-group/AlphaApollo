# Robokit Technical Guide

Complete technical reference for Robokit's robot primitives, per-episode Podman workspace, programmatic `robot` module, optional skills, closed-loop workflow, and isolation limits. Read this page if you write prompts, skills, or recipes for Robokit.

- **Overview & principles**: [README.md](README.md)
- **Setup, sidecars & run configs**: [setup.md](setup.md)
- **Evaluation protocol & results**: [eval_setting.md](eval_setting.md) · [results.md](results.md)

The default toolset implementation lives in `alphaapollo/domains/robotics/tools/_default_toolset/`, skills in `alphaapollo/domains/robotics/skills/`, and closed-loop orchestration in `alphaapollo/domains/robotics/environment/_workflow_control/`.

---

## 1. Robot, Cameras & Coordinates

Robokit controls the dual-arm ARX X5 robot under a strict RGB-only observation boundary: three `640×480` RGB cameras (`head`, `left_wrist`, `right_wrist`) plus camera calibration and measured dual-arm proprioception. Simulator depth is off.

- Positions are world coordinates in meters: `+x` right, `+y` forward, `+z` up.
- The table surface is at `z = 0.765`. The left arm base is at `x = -0.30`, the right at `x = +0.30`.
- A pose is `[x, y, z, roll, pitch, yaw]` for the grasp site (the point between the finger pads). Angles are fixed-axis XYZ Euler angles; `pitch = 1.5708` points the gripper straight down.
- The gripper opens from `0` to `0.088 m`.

The system prompt and tool descriptions depend only on the toolset and granted tools, never on the task. The first user message is always the official RoboDojo Detail Description verbatim.

---

## 2. Robot Primitives & Toolset IDs

### Robot tools

| Tool | Control steps | What it does |
|---|---:|---|
| `observe` | 0 | Returns camera images (all three by default), arm poses, gripper openings, and remaining steps/seconds. |
| `locate` | 0 | Turns pixel marks into 3D world points. Mark the same point in two cameras (up to 4 pairs per call, with epipolar auto-correction and optional top-face `outline` fitting). Single-view toolsets also accept 1–8 points in one camera (`head`, backed by MoGe-2). |
| `move` | up to 96 | Moves one or both grasp sites in a straight line (no collision avoidance). `approach` slows down near the target; `precision` uses small steps throughout. |
| `grasp` | 3–12 | Closes the gripper until it stops. Reports `contact: true` if fingers stop more than 4 mm apart. |
| `release` | 7–12 | Opens the gripper and waits long enough for a dropped object to land. |
| `wait` | 1–40 | Holds the arms still and returns the `head` image. |
| `finish` | 0 | Ends the episode with `success`, `failure`, or `stuck` and a summary. |
| `vla_act` | 1–100 | Optional (VLA toolsets only). Runs the shared π0.5 policy (50 steps by default); stops early once an object is lifted or the arms stop moving. |

Action tools return the `head` image and the wrist images of the arms that moved.

### Toolset IDs

Select the toolset in a recipe with `driver.options.toolset`:

| Toolset ID | Robot tools | Single-view `locate` | `vla_act` | Role |
|---|---:|:---:|:---:|---|
| `robodojo_programs` | 7 | no | no | Default standalone core. Prompts the agent to batch measured steps into short fail-fast programs. |
| `robodojo_programs_single_view` | 7 | yes | no | Standalone core + MoGe-2 single-view `locate`. |
| `robodojo_programs_vla` | 8 | no | yes | Core + VLA (no released recipe). |
| `robodojo_programs_single_view_vla` | 8 | yes | yes | Core + MoGe-2 single-view `locate` + π0.5 `vla_act`. |
| `robodojo_base` | 7 | no | no | Base control toolset (programs only for repeated operations). |
| `robodojo_general` | 7 | no | no | General baselines (`Vanilla` / `Pi Coding Agent`): no pick/carry/place guidance and no skills. |

---

## 3. Episode Workspace & Programmatic Relay

Each episode gets a private, ephemeral **rootless Podman container**, deleted when the episode ends—nothing carries over between episodes.

### Enabling it

Enabled whenever `driver.options.workspace` is set (true for all released default-toolset recipes). Requires a local [workspace image](setup.md#episode-workspace-image). Shortened from `robodojo_default_toolset_base.yaml`:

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

- All non-base recipes inherit this block and raise `max_actions_per_call` to `32`.
- Setting `archive_dir` copies each episode's workspace files there before container removal.

### Container filesystem layout

```text
/workspace/
  CONTEXT.md          task text and prompt layers, written once at the start
  receipts.jsonl      one line per tool call, with the exact result the model saw
  summary.md          the agent's context summary, updated after each compaction
  entities.jsonl      one line per measured locate result
  obs/index.jsonl     one line per new observation
  obs/call_NNNN/      frames and state.json of call NNNN, as the model saw them
  notes/  scripts/    writable directories for the agent's own files
  robokit/README.md   describes this layout and its rules
  skills/<name>/      mounted read-only when skills are enabled
```

- The agent can write **only** `notes/` and `scripts/`; everything else is read-only.
- `NNNN` is the call's `seq` in `receipts.jsonl`. Only calls that advance the simulator create a directory (`obs/call_0000` is the initial observation).
- Frames use simulator camera names (e.g., `head` is `obs/call_0012/fixed_camera.jpg`).
- Files contain only model-visible data—never rewards, scores, or ground-truth simulator state.

### Workspace tools

All released recipes grant four workspace tools (Pi Coding Agent's own tools, scoped to `/workspace`):

| Tool | What it does |
|---|---|
| `read` | Reads a text file (up to 2,000 lines or 50 KB per call). Reading an image under `obs/` attaches the image. |
| `write` | Writes a file in `notes/` or `scripts/` (does not create subdirectories). |
| `edit` | Replaces exact text in those files. |
| `bash` | Runs a command in `/workspace` with the image's `python` (use for `ls`, `grep`, `find`, and running scripts). |

- Workspace-only calls do not move the robot and return no images.
- Invalid paths or writes outside `notes/` and `scripts/` are refused.
- Agent-written files are mounted `noexec`; invoke them as `python scripts/x.py`.
- After each `bash` call, files in `notes/` or `scripts/` that are not plain UTF-8 text within size limits are deleted and listed.

### Programs and the `robot` module

A Python script run via `bash` can drive the robot directly through the host-relayed `robot` module:

```python
from robot import observe, locate, move, grasp, release, wait
result = move(targets=[{"arm": "left", "pose": [...]}], profile="precision")
```

- Exposes all granted robot tools except `finish`, with identical arguments; each returns the model-visible result dict (`python -m robot --help` lists them).
- Every call runs on the host as a normal audited environment step and counts identically to a direct tool call.
- Inside a script, observations return image paths under `obs/`; when a `bash` call that moved the robot finishes, the latest camera images are attached automatically.
- One `bash` call may issue at most `max_actions_per_call` actions (`32` in default recipes, `16` in base recipes; valid range `1–128`).
- With `stop_after_failure: true` (set in all released recipes), the script halts immediately after the first grasp without contact or the first unreachable/stalled move.
- A command may run at most `shell.timeout_s` without a robot action and `robot_cli.bash_timeout_s` in total.

---

## 4. Opt-In Modular Layers

### Reusable skills (`rigid_skills` / `pick_and_place`)

A skill is a task-independent procedure (`SKILL.md` + Python scripts built on `robot`) stored under `alphaapollo/domains/robotics/skills/<name>/`. Skills require `shell` and `robot_cli`.

```yaml
driver:
  options:
    workspace:
      skills: {enabled: true, mode: inline, names: [rigid_skills]}
```

| `mode` | System prompt contains |
|---|---|
| `pull` (default) | Each skill's name and description; the agent reads `SKILL.md` on demand. |
| `inline` | Each skill's full `SKILL.md`. |

Selected skills are mounted read-only at `/workspace/skills/<name>/` with their scripts on `PYTHONPATH`. Without `names`, every skill except `rigid_skills` is mounted.

| Skill | What it provides |
|---|---|
| `pick_and_place` | `scripts/pick_place.py`: one-arm top-down pick-and-place that checks each stage and stops at the first unexpected result. |
| `rigid_skills` | `from rigid_skills import pick, place, pick_and_place`: pre-validates arguments, reach, and action budget before moving; caches arm state (~8–10 actions per `pick_and_place`, fitting up to 3 consecutive transfers in a 32-action bash call); uses `profile="precision"` on contact steps; measures and propagates `bottom_offset`; always returns structured `{"ok": bool, ...}` diagnostics instead of raising. |

### Closed-loop workflow coordination

Added on top of `robodojo_programs_single_view_vla` without changing the toolset ID (configured under `driver.options.workflow_control` and `driver.options.physical_form_routing` in `robodojo_default_toolset_programs_single_view_vla_workflow_gpt.yaml`):

- At episode start, the harness profiles the task from its raw instruction text alone (no task IDs or layout branching) along two axes: **symbolic/memory load** vs. **continuous/contact-rich load**.
- Tasks requiring symbolic reasoning or episodic memory stay purely with the agent (zero hints, zero unrequested moves).
- For eligible non-symbolic tasks, the harness can escalate to `vla_act` once per episode (`max_escalations: 1`, `100`-action chunks):
  - *Precision-contact tasks* (e.g., stacking) hand off upfront before the agent disturbs the scene.
  - *Deformable tasks* escalate if initial moves stall/fail or exceed a step-budget threshold.
  - *Other rigid tasks* escalate only on sustained combined motion failure and stall.
- Control returns to the planner as soon as VLA progress stops or completes. A **fail-open circuit breaker** disables orchestration for the rest of the episode if any internal error occurs.

### Memory aids (opt-in)

Pi retains only the latest image messages in context, so earlier facts can be evicted. Four task-independent aids (all off by default) help preserve key evidence:

```yaml
driver:
  options:
    workspace:
      memory_aids:
        image_pointers: true
        protect_key_frames: true
        facts_guide: true
        compaction_guide: true
```

| Aid | Effect |
|---|---|
| `image_pointers` | Leaves a text line with each observation's filenames after inline images leave context. |
| `protect_key_frames` | When `obs/` is trimmed, `obs/call_0000` and up to 16 directories cited in `notes/` are evicted last. |
| `facts_guide` | `robokit/README.md` asks the agent to log facts in `notes/facts.md` with `obs/call_N` citations. |
| `compaction_guide` | Supplies a fixed robot-episode focus for Pi compaction (requires `context_limit` or `sampling`). |

---

## 5. Limits, Isolation & Limitations

### Resource limits

| Item | Default |
|---|---|
| Time per command | 120 s (`shell.timeout_s`, max 1800) |
| Processes / memory / CPUs | 128 PIDs, 2 GB (no swap), 2 CPUs |
| Agent files (`write` / `edit`) | 16 KiB per file, 32 files, 256 KiB total per episode |
| Non-`bash` workspace call | `workspace.timeout_s`: 30 s in recipes (20 s unset, max 30) |
| Workspace calls | 256 per episode |
| Harness files | 128 MiB total; above 96 MiB or 2,048 files in `obs/`, oldest call dirs are trimmed |

### Isolation & protocol compliance

- No network, read-only root filesystem, zero Linux capabilities, unprivileged UID, all mounts `noexec`.
- Writable surface is restricted to `notes/`, `scripts/`, and a 64 MB `/tmp`.
- No process persists between calls; model endpoints and credentials are never mounted or exported.
- Fully adheres to [eval_setting.md#protocol-rules](eval_setting.md#protocol-rules): concurrent episodes share nothing, `robokit/README.md` is identical for every task, and `CONTEXT.md` contains only the planner's exact task text and prompt layers.

### Known limitations

- `move` has no active collision avoidance—the agent must lift objects high enough before carrying.
- Single-view `locate` (`MoGe-2`) fits the table plane to set depth scale, so close wrist views lacking visible table surface can fail (use two-view marks for small/thin objects).
- The prompt's `vla_act` guidance and `rigid_skills` were tuned primarily on the five Fast tasks with GPT-6.1 Terra; Qwen recipes reuse the same toolset and limits without separate tuning.
