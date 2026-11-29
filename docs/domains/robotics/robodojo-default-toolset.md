# RoboDojo default toolset

The default toolset is the set of robot tools and prompts the AlphaApollo agent uses in RoboDojo. Read this page to choose a toolset and recipe, or to see what each tool does. The code is in `alphaapollo/domains/robotics/tools/_default_toolset/`.

## Robot, cameras and coordinates

The agent controls the dual-arm ARX X5 robot. It sees RGB images and calibration from three 640x480 cameras: `head`, `left_wrist` and `right_wrist`. Simulator depth is off.

- Positions are world coordinates in meters: `+x` right, `+y` forward, `+z` up.
- The table surface is at `z = 0.765`. The left arm base is at `x = -0.30`, the right at `x = +0.30`.
- A pose is `[x, y, z, roll, pitch, yaw]` for the grasp site, the point between the finger pads. Angles are fixed-axis XYZ Euler angles. `pitch = 1.5708` points the gripper straight down.
- The gripper opens from 0 to 0.088 m.

The prompt and tool descriptions depend only on the toolset and the granted tools, never on the task. The first user message is the official Detail Description.

## Robot tools

| Tool | Control steps | What it does |
|---|---:|---|
| `observe` | 0 | Returns camera images (all three by default), arm poses, gripper openings, and the steps and seconds left. |
| `locate` | 0 | Turns pixel marks into 3D world points. Mark the same point in two cameras, up to 4 pairs per call. Single-view toolsets also accept 1–8 points in one camera. |
| `move` | up to 96 | Moves one or both grasp sites in a straight line. `approach` slows down near the target; `precision` uses small steps throughout. |
| `grasp` | 3–12 | Closes the gripper until it stops. Reports `contact: true` if the fingers stopped more than 4 mm apart. |
| `release` | 7–12 | Opens the gripper and waits long enough for a dropped object to land. |
| `wait` | 1–40 | Holds the arms still and returns the `head` image. |
| `finish` | 0 | Ends the episode with `success`, `failure` or `stuck` and a summary. |
| `vla_act` | 1–100 | VLA toolsets only. Runs the π0.5 policy, 50 steps by default. Stops early once an object is lifted or the arms stop moving. |

Action tools return the `head` image and the wrist images of the arms that moved. Single-view `locate` gets depth from a MoGe-2 service; use the `head` camera for it.

## Programs

All released recipes add four tools, `read`, `bash`, `edit` and `write`, that run in the per-episode [workspace](episode-workspace.md) container.

- A Python script started with `bash` can call every robot tool except `finish` through the `robot` module.
- Each action counts the same as a direct tool call.
- One `bash` call may run at most 32 actions in the default recipes and 16 in the base recipes.
- With `stop_after_failure: true`, which all released recipes set, a script stops after its first failed grasp or move.

## Toolset IDs

A recipe picks the toolset with `driver.options.toolset`.

| Toolset ID | Robot tools | Single-view `locate` | `vla_act` | Use |
|---|---:|:---:|:---:|---|
| `robodojo_programs` | 7 | no | no | Default. The prompt asks the agent to batch measured steps into short programs. |
| `robodojo_programs_single_view` | 7 | yes | no | Default + single-view `locate` |
| `robodojo_programs_vla` | 8 | no | yes | Default + VLA. No released recipe. |
| `robodojo_programs_single_view_vla` | 8 | yes | yes | Default + single-view `locate` + VLA |
| `robodojo_base` | 7 | no | no | Base toolset. Its prompt uses programs only for repeated operations. |
| `robodojo_general` | 7 | no | no | General baselines. The prompt has no pick, carry and place guidance, and skills are not allowed. |

## Optional layers

Two layers can be added on top of `robodojo_programs_single_view_vla` without changing the toolset ID. In [results.md](results.md), "AlphaApollo" uses both and "AlphaApollo (w/o skills & workflow)" uses neither.

### Rigid skills

Scripts can call `from rigid_skills import pick, place, pick_and_place`. The helpers check arguments before moving, use precision moves for contact steps, and return `{"ok": ...}` instead of raising on a failed grasp or place. One `pick_and_place` takes about 8–10 actions. The recipes enable it in inline mode; [Skills](episode-workspace.md#skills-opt-in) shows the setting.

### Closed-loop workflow

At the start of each episode, the harness classifies the task from its instruction text. Tasks that need symbolic reasoning or memory stay with the agent. For the others, the harness can hand control to `vla_act` once per episode (`max_escalations: 1` in the recipe):

- Precision-contact tasks, such as stacking, go to the policy at the start, before the agent moves the robot.
- Deformable tasks go to the policy after the agent's first moves stall or fail, or after a set share of the step budget.
- Other tasks go to the policy only when the agent's moves both fail and stall.

The policy runs in 100-action chunks, and control returns to the agent as soon as it stops making progress. Deformable and precision-contact tasks get a longer VLA run than plain rigid pick-and-place.

The settings are under `driver.options.workflow_control` and `driver.options.physical_form_routing` in `robodojo_default_toolset_programs_single_view_vla_workflow_gpt.yaml`.

## Run configs

Recipes live in `examples/robotics/configs/runs/`. Recipes that end in `_gpt.yaml` use GPT through Pi; the others use Qwen.

| Recipe | Toolset ID | Sidecars | Role |
|---|---|---|---|
| `robodojo_default_toolset_gpt.yaml` | `robodojo_programs` | none | Default agent (GPT) |
| `robodojo_default_toolset.yaml` | `robodojo_programs` | none | Default agent (Qwen) |
| `robodojo_default_toolset_programs_single_view_gpt.yaml` | `robodojo_programs_single_view` | MoGe-2 | Single-view, no VLA |
| `robodojo_default_toolset_programs_single_view_vla_gpt.yaml` | `robodojo_programs_single_view_vla` | MoGe-2, π0.5 | Single-view + VLA |
| `robodojo_default_toolset_programs_single_view_vla_skills_gpt.yaml` | `robodojo_programs_single_view_vla` | MoGe-2, π0.5 | + rigid skills |
| `robodojo_default_toolset_programs_single_view_vla_workflow_gpt.yaml` | `robodojo_programs_single_view_vla` | MoGe-2, π0.5 | + closed-loop workflow |
| `robodojo_default_toolset_programs_single_view_vla_skills_workflow_gpt.yaml` | `robodojo_programs_single_view_vla` | MoGe-2, π0.5 | + both layers (full AlphaApollo) |
| `robodojo_default_toolset_base_gpt.yaml` | `robodojo_base` | none | Base toolset (GPT) |
| `robodojo_default_toolset_base.yaml` | `robodojo_base` | none | Base toolset (Qwen). All other recipes inherit from it. |

All recipes run Fast-10 by default. For Fast-50 or Fast-100, set `evaluation_profile.profile_id` and use a matching dataset; see [eval_setting.md](eval_setting.md) and the [launch commands](../../../examples/robotics/ROBODOJO.md#preparation-and-launch).

Single-view recipes need the MoGe-2 sidecar, and VLA recipes the shared π0.5 server. [ROBODOJO.md](../../../examples/robotics/ROBODOJO.md#2-start-optional-sidecars) shows how to start them.

## Limitations

- The prompt's `vla_act` guidance was written for the five Fast tasks: deformable and drawer work goes to `vla_act`, rigid pick-and-place does not. It is untested on other tasks.
- `move` has no collision avoidance. The agent must lift objects high enough before it carries them.
- Single-view `locate` fits the table plane to set the depth scale, so views with little table, such as close wrist views, can fail. Use two-view marks for small or thin objects.
- The program toolset was tuned mainly with GPT. The Qwen recipe uses the same toolset and limits without separate tuning.
