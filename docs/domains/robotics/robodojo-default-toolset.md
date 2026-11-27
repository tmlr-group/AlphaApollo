# RoboDojo Default Toolset & Recipes

Public reference for the AlphaApollo RoboDojo default agent toolset (`alphaapollo/domains/robotics/tools/_default_toolset/`) and its runnable evaluation recipes (`examples/robotics/configs/runs/robodojo_default_toolset*.yaml`).

## 1. Architecture Overview

The RoboDojo default toolset gives a vision-language coding agent (via Pi Coding Agent) a calibrated, task-independent interface to the dual-arm **ARX X5** robot in RoboDojo:

- **Robot & scene frame**: World frame (`environment_origin`, meters) with `+x` right, `+y` forward, `+z` up. Left arm base at `x = -0.30 m`, right arm base at `x = +0.30 m`, table height `z = 0.765 m`. Grippers open from `0` to `0.088 m`; poses control the **grasp site** (finger-pad midpoint, `0.1493 m` ahead of `link6`) as `[x, y, z, roll, pitch, yaw]` with fixed-axis XYZ Euler angles (`pitch = 1.5708` points fingers straight down).
- **Observations**: RGB + camera calibration only (`enable_calibration: true`, simulator depth off). Three `640x480` upright cameras: `head` (`fixed_camera`), `left_wrist` (`left_wrist_camera`), and `right_wrist` (`right_wrist_camera`).
- **Task input & compliance**: The system prompt and tool contracts are generated deterministically from the selected toolset ID and tool grant (never per task). The user message is strictly the official RoboDojo **Detail Description** verbatim (`task_message()`). Method identity (`toolset_identity()`) hashes the exact tool descriptions, system prompt, granted general tools, skills, and version (`v1.2.4`).
- **Lean image context**: Default recipes encode model-facing images as JPEG (`model_image_format: jpeg`, quality 90; archived observations remain lossless PNG) and use a sliding image window (`image_history_messages: 2`, `image_history_slack: 6`) that keeps the newest 2 image-bearing messages and grows to 8 before compacting back to 2 to preserve prefix caching.

### Core Robot Tools

| Tool | Category | Steps | Summary |
|---|---|---:|---|
| `observe` | Perception | 0 | Capture requested cameras (`head`, `left_wrist`, `right_wrist`; default all three) and read arm poses, `opening_m`, `home_pose`, `steps_remaining`, and `seconds_remaining`. Action tools already attach `head` and active wrist views. |
| `locate` | Localization | 0 | Measure 3D world points from calibrated RGB. Supports two-view triangulation (up to 4 mark pairs per call, `<= 3.0 px` reprojection error, automatic epipolar correction within `0.01 m`, optional `outline: true` top-face geometry) and, in single-view variants, monocular depth (`1–8` points in one camera, preferring `head`, scaled to the `z = 0.765 m` table plane via an external MoGe-2 service). |
| `move` | Arm control | Dynamic (up to 96) | Straight-line 6-DOF grasp-site motion for one or both arms (no collision avoidance). Default `approach` profile uses `0.04 m / 0.20 rad` steps and automatically slows to `0.01 m / 0.05 rad` for the final `0.03 m / 0.15 rad` to reach within `5 mm / 0.05 rad`; `precision` uses fine steps throughout. Includes distance-based default step budgeting, reach-limit arrival detection (`at_reach_limit`), and automatic post-release straight back-out (up to `0.05 m`). |
| `grasp` | Gripper control | 3–12 (default max 10) | Close one or both grippers in place until settled (two consecutive steady steps within `0.2 mm`). Reports `opening_m` and `contact` (`true` when settled opening `> 4 mm`). |
| `release` | Gripper control | 7–12 (default max 10) | Open one or both grippers in place (fully, or to an optional `opening_m`), waiting at least `7` control steps (`RELEASE_MIN_STEPS`) so released objects can land before returning. |
| `wait` | Timing | 1–40 | Hold robot still while dynamic scene elements move or settle; returns the `head` image. |
| `finish` | Termination | 0 | Advisory episode end (`status`: `success` / `failure` / `stuck`, plus `summary`). Never returns ground-truth scoring to the agent. |
| `vla_act` *(opt-in)* | Policy delegation | 1–100 (default 50) | Granted only in VLA toolset variants. Runs the RoboDojo π0.5 policy with the task's native short instruction in 10-step segments, adding phase interrupts (`holding` after `>= 4 cm` lift with closed grip, `no_motion` after 3 still segments) and preserving partial policy gripper commands (`vla_keep_policy_grip`) for subsequent `move` calls. |

### Workspace & Program Helpers (`P1`)

In the promoted `P1` toolsets (`robodojo_default_v1_2_4_programs*`), the agent also receives four Pi workspace tools (`read`, `bash`, `edit`, `write`; `ls`, `grep`, and `find` are run via `bash`) backed by a per-episode rootless Podman container (see [episode-workspace.md](episode-workspace.md)):

- **Isolation & libraries**: `--network=none`, read-only rootfs, `cap-drop=ALL`, `noexec` mounts, 128 PIDs / 2 GB RAM / 2 CPUs, scientific Python image with `numpy`, `scipy`, `Pillow`, and `opencv-python-headless`.
- **In-container `robot` module**: Programs run via `bash` (typically short heredocs `python - <<'EOF'`) can import `from robot import observe, locate, move, grasp, release, wait` plus pure geometry helpers `above(point, height)`, `distance(a, b)`, and `top_down_pose(point, yaw)`. (`finish` is never exposed to programs.)
- **Relay & safety bounds**: Calls are relayed over `/run/robot.sock` through the same `RobotEnvironment.step` accounting as direct tool calls. `P1` recipes set `robot_cli.max_actions_per_call: 32` (`16` in base `v1.2.4`), `bash_timeout_s: 600` (`120 s` idle timeout), and `stop_after_failure: true` (stopping a program shortly after the first no-contact `grasp`, `unreachable` `move`, or `move` stalling `> 1.5 cm` from target).

## 2. Active Toolset IDs

All six toolset IDs registered in `alphaapollo/domains/robotics/tools/_default_toolset/constants.py`:

| Toolset ID | Robot Tools | Single-View `locate` | `vla_act` | Role |
|---|---|:---:|:---:|---|
| `robodojo_default_v1_2_4_programs` *(default)* | 7 | No | No | **Baseline (`P1`)**: `v1.2.4` execution + program-oriented prompt. |
| `robodojo_default_v1_2_4_programs_single_view_vla` | 8 | Yes (MoGe-2) | Yes (gated) | **Recommended (`P1 + MoGe-2 + VLA`)**: combines single-view `locate` and gated `vla_act`. |
| `robodojo_default_v1_2_4_programs_single_view` | 7 | Yes (MoGe-2) | No | `P1` + MoGe-2 single-view `locate` (no VLA). |
| `robodojo_default_v1_2_4_programs_vla` | 8 | No | Yes (gated) | `P1` + gated `vla_act` (two-view `locate` only). |
| `robodojo_default_v1_2_4` | 7 | No | No | Base `v1.2.4` control toolset (16-action relay cap, pre-`P1` prompt). |
| `robodojo_general_v1_2_4` | 7 | No | No | General baseline without the "Pick, carry, place" workflow prompt or skills. |

## 3. Promoted & Supported Run Recipes

All default-toolset configs live under `examples/robotics/configs/runs/`:

### Promoted Release Recipes

| Tier | Recipe | Toolset ID | External Sidecars | Notes |
|---|---|---|---|---|
| **Baseline (`P1`)** | `examples/robotics/configs/runs/robodojo_default_toolset_gpt.yaml` | `robodojo_default_v1_2_4_programs` | None | Canonical GPT baseline (`P1`, lean JPEG context, `max_actions_per_call: 32`, RGB + calibration only). |
| **Baseline (`P1`, Qwen)** | `examples/robotics/configs/runs/robodojo_default_toolset.yaml` | `robodojo_default_v1_2_4_programs` | None | Qwen counterpart inheriting `robodojo_default_toolset_v1_2_4_lean.yaml` with the same `P1` toolset and relay cap. |
| **Recommended (`P1 + MoGe-2 + VLA`)** | `examples/robotics/configs/runs/robodojo_default_toolset_programs_single_view_vla_gpt.yaml` | `robodojo_default_v1_2_4_programs_single_view_vla` | MoGe-2 locate service + shared π0.5 VLA server | Recommended composed recipe adding MoGe-2 single-view `locate` and gated `vla_act` on top of `P1`. |

### Additional Supported `robodojo_default_toolset*.yaml` Recipes

| Recipe | Toolset ID | Purpose |
|---|---|---|
| `examples/robotics/configs/runs/robodojo_default_toolset_programs_gpt.yaml` | `robodojo_default_v1_2_4_programs` | Equivalent to `robodojo_default_toolset_gpt.yaml` with a distinct `run_id` (`robodojo-default-toolset-programs-gpt`). |
| `examples/robotics/configs/runs/robodojo_default_toolset_programs_single_view_gpt.yaml` | `robodojo_default_v1_2_4_programs_single_view` | `P1` + MoGe-2 single-view `locate` ablation (no VLA server required). |
| `examples/robotics/configs/runs/robodojo_default_toolset_programs_vla_gpt.yaml` | `robodojo_default_v1_2_4_programs_vla` | `P1` + gated `vla_act` ablation (two-view `locate` only; requires shared π0.5 VLA server). |
| `examples/robotics/configs/runs/robodojo_default_toolset_v1_2_4_lean_gpt.yaml` | `robodojo_default_v1_2_4` | Base `v1.2.4` lean-context control recipe for GPT (`max_actions_per_call: 16`). |
| `examples/robotics/configs/runs/robodojo_default_toolset_v1_2_4_lean.yaml` | `robodojo_default_v1_2_4` | Base `v1.2.4` lean-context control recipe for Qwen (`context_limit: 131072`, `thinking_token_budget: 1536`). |
| `examples/robotics/configs/runs/robodojo_default_toolset_workflow_gpt.yaml` | `robodojo_default_v1_2_4_programs` | **Optional / experimental compatibility recipe (NOT the default or promoted recipe).** Inherits `robodojo_default_toolset_gpt.yaml` and enables deterministic `workflow_control` telemetry guards and `physical_form_routing` (`mode: advisory`). |

### Optional Sidecar Services

When running recipes that use MoGe-2 single-view localization or `vla_act`:

1. **Single-view `locate` service (MoGe-2)** — Configured via `ALPHAAPOLLO_LOCATE_SERVICE_URL` (default `http://127.0.0.1:18990`):
   ```bash
   python examples/robotics/services/single_view_locate.py \
     --moge-code /path/to/MoGe \
     --weights /path/to/moge-2-vitl/model.pt \
     --port 18990
   ```
   The service exposes `GET /health` (returning model/weights/code SHA-256 recorded in method identity) and `POST /locate`.
2. **Shared RoboDojo π0.5 VLA service** — Configured via `APOLLO_ROBODOJO_POLICY_PORT` (default `18830`). See [docs/guides/robodojo-shared-vla.md](../../guides/robodojo-shared-vla.md) for launch and verification steps.

## 4. Known Limitations

- **VLA routing prompt generality**: The `vla_act` routing prompt guidance in V2 was tuned for the RoboDojo Fast-5 task family — specifically routing deformable and drawer-style continuous interactions to `vla_act` while keeping rigid pick-and-place, sorting, stacking, and covering on geometric primitives (`locate`, `move`, `grasp`, `release`). Its out-of-distribution routing generality on unseen task families has not yet been evaluated.
- **No collision avoidance in `move`**: `move` performs straight-line 6-DOF interpolation in world coordinates without obstacle avoidance; the agent is responsible for lifting to safe carry clearance and selecting clear routes.
- **Monocular depth table-plane assumption**: Single-view `locate` fixes MoGe-2's metric scale by fitting the dominant horizontal table plane to `z = 0.765 m`. Views that do not clearly see the table surface (such as zoomed-in wrist views) may fail scale estimation; use `head` for single-view batching and two-view triangulation for tight grasps or small/thin objects.
- **Model-specific tuning**: The `P1` default configuration was developed primarily on GPT via Pi; the Qwen default recipe (`robodojo_default_toolset.yaml`) mirrors the `P1` toolset and relay settings without separate Qwen-specific prompt tuning.

## 5. Related Documentation

- [examples/robotics/ROBODOJO.md](../../../examples/robotics/ROBODOJO.md) — Quickstart, dataset preparation, and full run-config catalog.
- [robodojo-sim-env.md](robodojo-sim-env.md) — Unified `rd-sim` simulation environment.
- [episode-workspace.md](episode-workspace.md) — Container workspace, `robot` relay module, and skills.
- [evaluation/robodojo-agent-track-compliance.md](evaluation/robodojo-agent-track-compliance.md) — Agent Track protocol and compliance rules.
- [evaluation/tool-metrics/README.md](evaluation/tool-metrics/README.md) — Offline per-tool and program-relay metrics.
