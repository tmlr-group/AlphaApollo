# RoboDojo Default Toolset

Reference for the RoboDojo default agent toolset (`alphaapollo/domains/robotics/tools/_default_toolset/`) and its run configs under `examples/robotics/configs/runs/robodojo_default_toolset*.yaml`.

## Interface & Observations

The toolset gives a coding agent (Pi Coding Agent) a calibrated, task-independent interface to the dual-arm ARX X5 robot in RoboDojo:

- Coordinates are in the world frame (`environment_origin`, meters): `+x` right, `+y` forward, `+z` up, table surface at `z = 0.765 m`, left arm base at `x = -0.30 m`, right arm base at `x = +0.30 m`.
- Poses control the grasp site (finger-pad midpoint, `0.1493 m` ahead of `link6`) as `[x, y, z, roll, pitch, yaw]` using fixed-axis XYZ Euler angles (`pitch = 1.5708` points straight down). Gripper opening ranges from `0` to `0.088 m`.
- Observations use RGB and camera calibration only (`enable_calibration: true`, simulator depth off) from three upright `640x480` cameras: `head` (`fixed_camera`), `left_wrist` (`left_wrist_camera`), and `right_wrist` (`right_wrist_camera`).
- The system prompt and tool schemas depend only on the selected toolset ID and tool grant, never on the task. The user message is the official RoboDojo Detail Description verbatim (`task_message()`). `toolset_identity()` hashes the prompt, tool descriptions, granted general tools, skills, and version (`v1.2.4`).
- Default configs send JPEG images to the model (`model_image_format: jpeg`, quality 90; archived images stay PNG) and keep a sliding window (`image_history_messages: 2`, `image_history_slack: 6`) that grows to 8 image messages before dropping back to the latest 2 to preserve prefix cache hits.

## Robot Tools

| Tool | Control Steps | Behavior |
|---|---:|---|
| `observe` | 0 | Captures requested cameras (default all three) and returns arm poses, `opening_m`, `home_pose`, `steps_remaining`, and `seconds_remaining`. Action tools already return `head` and active wrist views. |
| `locate` | 0 | Estimates 3D world points from calibrated RGB. Supports two-view triangulation (up to 4 pixel pairs per call, `<= 3.0 px` reprojection error, epipolar snap within `0.01 m`, optional `outline: true`). Single-view variants also accept `1–8` points in one camera (preferring `head`), scaled to the `z = 0.765 m` table plane via a MoGe-2 service. |
| `move` | up to 96 | Straight-line 6-DOF grasp-site motion for one or both arms (no obstacle avoidance). `approach` (default) steps at `0.04 m / 0.20 rad` and slows to `0.01 m / 0.05 rad` in the final `0.03 m / 0.15 rad` to settle within `5 mm / 0.05 rad`; `precision` uses fine steps throughout. Reports `at_reach_limit` and backs out straight up to `0.05 m` after a release. |
| `grasp` | 3–12 (default max 10) | Closes one or both grippers in place until two consecutive steps stay within `0.2 mm`. Reports `opening_m` and `contact` (`true` when settled opening `> 4 mm`). |
| `release` | 7–12 (default max 10) | Opens one or both grippers fully or to `opening_m`, waiting at least `7` steps (`RELEASE_MIN_STEPS`) so released objects settle. |
| `wait` | 1–40 | Holds robot position while moving objects settle and returns `head`. |
| `finish` | 0 | Signals episode end (`success`, `failure`, or `stuck` plus summary). Never exposes ground-truth scores to the agent. |
| `vla_act` (opt-in) | 1–100 (default 50) | Included only in VLA toolsets. Runs RoboDojo π0.5 with the task's native short instruction in 10-step chunks, stopping early on `holding` (`>= 4 cm` lift with closed grip) or `no_motion` (3 still chunks), and keeps partial policy grip (`vla_keep_policy_grip`) for follow-up `move` calls. |

## Container Workspace & `robot` Relay (`P1`)

The `robodojo_default_v1_2_4_programs*` toolsets add four workspace tools (`read`, `bash`, `edit`, `write`) inside a per-episode rootless Podman container (see [episode-workspace.md](episode-workspace.md)). The container runs with `--network=none`, read-only rootfs, `cap-drop=ALL`, `noexec` mounts, 128 PIDs, 2 GB RAM, 2 CPUs, and a Python environment with `numpy`, `scipy`, `Pillow`, and `opencv-python-headless`.

Short Python scripts run through `bash` can import `observe`, `locate`, `move`, `grasp`, `release`, `wait` and geometry helpers (`above`, `distance`, `top_down_pose`) from `robot` (`finish` is not exposed to scripts). Calls travel over `/run/robot.sock` through the same `RobotEnvironment.step` accounting as direct tool calls. `P1` configs set `robot_cli.max_actions_per_call: 32` (`16` in base `v1.2.4`), `bash_timeout_s: 600` (`120 s` idle), and `stop_after_failure: true` (halting a script right after the first no-contact `grasp`, `unreachable` `move`, or `move` stalling `> 1.5 cm` from target).

## Toolset IDs

Registered in `alphaapollo/domains/robotics/tools/_default_toolset/constants.py`:

| Toolset ID | Tools | Single-view `locate` | `vla_act` | Notes |
|---|---:|:---:|:---:|---|
| `robodojo_default_v1_2_4_programs` (default) | 7 | no | no | `P1` baseline (`v1.2.4` + program prompt) |
| `robodojo_default_v1_2_4_programs_single_view_vla` | 8 | MoGe-2 | yes | `P1 + MoGe-2 + VLA` |
| `robodojo_default_v1_2_4_programs_single_view` | 7 | MoGe-2 | no | `P1 + MoGe-2` ablation |
| `robodojo_default_v1_2_4_programs_vla` | 8 | no | yes | `P1 + VLA` ablation (two-view `locate` only) |
| `robodojo_default_v1_2_4` | 7 | no | no | Base `v1.2.4` (16-action relay cap, pre-`P1` prompt) |
| `robodojo_general_v1_2_4` | 7 | no | no | General baseline without the pick/carry/place prompt or skills |

## Run Configs

All configs live in `examples/robotics/configs/runs/`:

| Config | Toolset ID | Sidecars | Role |
|---|---|---|---|
| `robodojo_default_toolset_gpt.yaml` | `robodojo_default_v1_2_4_programs` | none | Default GPT baseline (`P1`) |
| `robodojo_default_toolset.yaml` | `robodojo_default_v1_2_4_programs` | none | Default Qwen baseline (`P1`) |
| `robodojo_default_toolset_programs_single_view_vla_gpt.yaml` | `robodojo_default_v1_2_4_programs_single_view_vla` | MoGe-2 + π0.5 | Primary `P1 + MoGe-2 + VLA` config (GPT) |
| `robodojo_default_toolset_programs_gpt.yaml` | `robodojo_default_v1_2_4_programs` | none | Same as `robodojo_default_toolset_gpt.yaml` with `run_id: robodojo-default-toolset-programs-gpt` |
| `robodojo_default_toolset_programs_single_view_gpt.yaml` | `robodojo_default_v1_2_4_programs_single_view` | MoGe-2 | `P1 + MoGe-2` ablation |
| `robodojo_default_toolset_programs_vla_gpt.yaml` | `robodojo_default_v1_2_4_programs_vla` | π0.5 | `P1 + VLA` ablation |
| `robodojo_default_toolset_v1_2_4_lean_gpt.yaml` | `robodojo_default_v1_2_4` | none | Base `v1.2.4` control (GPT, 16-action cap) |
| `robodojo_default_toolset_v1_2_4_lean.yaml` | `robodojo_default_v1_2_4` | none | Base `v1.2.4` control (Qwen, `context_limit: 131072`, `thinking_token_budget: 1536`) |
| `robodojo_default_toolset_workflow_gpt.yaml` | `robodojo_default_v1_2_4_programs` | none | Experimental compatibility config (not default); enables `workflow_control` and advisory `physical_form_routing` on top of `P1` |

### Sidecar Services

Configs using MoGe-2 or `vla_act` expect their sidecars running on loopback:

```bash
# MoGe-2 single-view locate (ALPHAAPOLLO_LOCATE_SERVICE_URL, default http://127.0.0.1:18990)
python examples/robotics/services/single_view_locate.py \
  --moge-code /path/to/MoGe \
  --weights /path/to/moge-2-vitl/model.pt \
  --port 18990
```

`GET /health` returns the model, weights, and code SHA-256 recorded in method identity; `POST /locate` projects pixels to world coordinates. For the shared π0.5 server (`APOLLO_ROBODOJO_POLICY_PORT`, default `18830`), see [examples/robotics/ROBODOJO.md](../../../examples/robotics/ROBODOJO.md#2-start-optional-sidecars).

## Limitations

- The `vla_act` routing wording in V2 was written for the RoboDojo Fast-5 task family (delegating deformable/drawer interactions to `vla_act` and keeping rigid pick-and-place, sorting, stacking, and covering on geometric tools). Routing generality on unseen task families has not been evaluated.
- `move` interpolates straight lines in world coordinates without collision avoidance; lifting to safe carry clearance is up to the agent.
- Single-view `locate` anchors MoGe-2 depth scale by fitting the dominant horizontal table plane to `z = 0.765 m`. Views that do not see enough of the table (such as zoomed-in wrist frames) can fail scale fitting; use `head` for single-view calls and two-view triangulation for small or thin objects.
- `P1` was tuned primarily with GPT via Pi. `robodojo_default_toolset.yaml` mirrors the same toolset and relay limits for Qwen without separate Qwen prompt tuning.

## See Also

- [examples/robotics/ROBODOJO.md](../../../examples/robotics/ROBODOJO.md): setup, dataset preparation, sidecars, and launch commands
- [eval_setting.md](eval_setting.md): evaluation tiers, metrics, and Agent Track protocol rules
- [episode-workspace.md](episode-workspace.md): container workspace and `robot` relay details
- [evaluation/tool-metrics/README.md](evaluation/tool-metrics/README.md): offline per-tool metrics
