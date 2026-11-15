# RoboDojo in Apollo

Apollo uses the pinned `vla-evaluation-harness` RoboDojo benchmark directly.
GPT-as-Policy is not a runtime dependency. LIBERO and RoboCasa adapters are
unchanged. Evaluation remains diagnostic; passing integration tests is not a
claim of reproducing published success rates.

## Ownership

```mermaid
flowchart TD
  Dataset[Prepared tasks and frozen asset manifest] --> Evaluator[Apollo evaluator]
  Evaluator --> Method[Direct VLA or Agent]
  Method --> Tools[vla_act / control_arm]
  Tools --> Backend[Apollo RobotBackend]
  Backend --> RPC[Serial loopback RPC]
  RPC --> Worker[Isolated task worker]
  Worker --> Benchmark[Native RoboDojoBenchmark]
  Benchmark --> Isaac[RoboDojo / Isaac Sim]
  Tools --> Policy[Native RoboDojoPi05ModelServer]
  Policy --> OpenPI[OpenPI checkpoint and normalization]
  Worker --> Evidence[Actual layout / success / partial score / actions]
  Evidence --> Report[Apollo episode and aggregate report]
```

The native benchmark owns environment construction, `reset`, `make_obs`, `step`,
reward registration, termination and partial scoring. Apollo does not subclass
or replace those operations. Unlike the MuJoCo backends' owner thread, Isaac
runs in an isolated process, one per native task. Consecutive episodes retain
the same benchmark, environment and layout cursor; changing tasks starts a new
process. There is no GPT-as-Policy launcher, session, codec or model server.

The worker invokes the native benchmark synchronously on its process's main
thread. It adds serial transport, per-episode evidence and robot-only IK for
`control_arm`. It enables Isaac's conveyor extension for conveyor tasks before
environment construction. The isolated worker fixes the upstream capture soft
reset: unchanged camera topology reuses its first three CameraViews and buffers.
Upstream appends unused views on every reset but always reads the first set;
this exhausts Vulkan descriptors/VRAM. Camera pose reset still runs normally.
Changed camera topology fails explicitly and requires a new worker.

Policy inference delegates to `RoboDojoPi05ModelServer.predict`; the harness
owns config selection, normalization, image conversion and its one dummy
warmup inference. Apollo's server wrapper adds content hashes and inference
sequence IDs over the existing OpenPI websocket transport. This is not the
full harness CLI/orchestrator.

## Layouts, actions and scores

The frozen manifest hashes the source directories used by RoboDojo, the
complete ordered layout reserve and scripted support trajectories. It does
not deserialize trajectory pickles or expose layouts to the agent.
`simulator_seed` names published layout group 0–2, while native physics startup
uses seed 0. A rollout index names a slot in the task stream, not a guarantee
that the same numeric layout will be used: the pinned harness skips exceptions
during reset and advances to the next layout. Every completed reset records
the actual layout ID, its hash and skipped IDs. Exhaustion is an error.

Coverage must start at layout slot zero and remain consecutive within each
native task. Worker errors poison the stream; actions are never retried after
an uncertain acknowledgment. A stopped/failed task must not silently restart
midstream with different simulator or policy history.

The benchmark supplies success and partial `score`. Completed failures count
as failures, including the harness's handling of unstable support arms.
Apollo does not apply GPT-as-Policy's separate support-arm exclusion rule.
Missing evidence, infrastructure errors and early decision-budget stops are
invalid, not measured zeroes. Partial scores are retained in native evidence
and transition metadata; the Apollo aggregate still reports binary success.

`vla_act` uses 50×14 proposals: left six joint targets, left opening, right six
joint targets, right opening. The existing Apollo action contract clips policy
openings to [0,1] before execution; 0 is closed. `control_arm` requires explicit
`targets.left` and `targets.right`, each with absolute `position`,
`quaternion_xyzw` and boolean `gripper_closed`. Its bounded robot-only DLS IK
does not advance simulation; resulting joint commands use the same benchmark
step path as VLA. The default `duration` mode accepts nearby poses for 1–10 steps.
With `mode=until_reached`, `steps` caps feedback control at 1–200 native steps.
The receipt gives the position and orientation error of each arm. Both arms
must be within 1 cm and 0.05 radians for arrival. A stall, a step cap or
episode termination ends the call earlier.

An explicit Agent grant may also include `move_to`, `retreat`, `rotate_wrist`
and `set_gripper`. Each requires `arm: left` or `arm: right`; coordinates and
yaw use the measured `environment_origin` frame. The other arm holds its pose
at the start of that tool call. Each bounded servo step still uses the same
acknowledged native action path and episode budget.

Motion preserves the last validated boolean gripper commands. A VLA joint
action invalidates that intent because a continuous opening fraction is not a
boolean command. When unknown, pass `hold_gripper_closed` for the selected arm
and `other_grippers_closed` for the other arm; `set_gripper` instead takes the
selected arm's explicit `open` argument. For example:

```json
{"arm":"left","distance_m":0.03,"hold_gripper_closed":true,"other_grippers_closed":{"right":false}}
```

These are arguments to `retreat`. They close the selected gripper and hold the
other one open; they do not verify a grasp. Observed finger widths are never
used to infer command intent. Single-arm tool schemas and recipe defaults
retain their existing behavior.

Three upright RGB views and measured dual-arm state form public observations.
`cam_head`/`cam_high`, `cam_left_wrist`, `cam_right_wrist` become `fixed_camera`,
`left_wrist_camera`, `right_wrist_camera`. The native instruction is read from
the reset observation. No object coordinates, reward internals or layouts are
model inputs.

## Agent tool experiments

The [RGB recipe](configs/runs/robodojo_progress.yaml) grants five tools.
Use `inspect_image` with `compare_to` to inspect the same camera and crop at
two retained observation IDs. Both images cost one planner turn and zero
native steps. `move_to` accepts absolute coordinates, `relative` offsets in
the pose-frame axes or `gripper_relative` offsets in the starting link axes.
`quaternion_xyzw` sets an absolute orientation. `tool_point_local_m` places
a point on the tool at the goal. Without those fields the arm holds its
orientation and targets the measured link origin. The reported `target` and
pose error refer to that link origin.

The [RGB-D recipe](configs/runs/robodojo_progress_depth.yaml) adds
`back_project`. It uses optical-axis depth from the same native render
product as RGB. A point query takes full, upright image pixels, including
when the planner just inspected a crop. A second pixel on the same camera
optionally returns a measured span, midpoint and direction. A valid mask
from a separately configured perception provider can also return a
`target_ref` at a measured mask pixel near its median 3-D surface point.
A depth-enabled `move_to` re-measures the referenced pixel, adds its
XYZ offset in metres, and rejects a reference after the episode advances.
Native depth capture requires the single environment's origin to coincide
with world origin. Record RGB and RGB-D results separately.

For example, after measuring a visible point, pass the returned reference
and a clearance offset to approach with the right arm. Copy the current
camera, pixel and step from the measurement. These example grip commands
open both hands. Choose the grip state and clearance for the actual scene.

```json
{"arm":"right","target_ref":{"camera":"fixed_camera","pixel":{"x":436,"y":349},"episode_steps_used":0},"x":0,"y":0,"z":0.12,"hold_gripper_closed":false,"other_gripper_closed":false}
```

For named-arm `move_to`, the standard profile limits a pose command to 3 cm and
0.125 rad per step. Select `profile="precision"` near a placement target for
1 cm and 0.05 rad per step and a default 5 mm arrival tolerance. Both profiles
use the measured pose and stop on arrival, stall or the call budget.

For a fingertip approach, the pinned X5 measures the pose of link6. Its
nominal pad centre is about `[0.1493, 0, -0.00085]` metres in link6 axes.
Supply this as `tool_point_local_m` and select a suitable orientation.
A measured surface and nominal finger geometry alone cannot verify that the
jaws enclosed an object. Inspect the object during a short test lift.
[Reference X5 grasp site](https://github.com/Open-RUA/uni-robot-agent/blob/d5e8085cebc05e59aaf9e237e24c7a59b1a59708/uni_robot_agent/integrations/robodojo/environment/x5_grasp_site.urdf).

### Planning and executing a grasp

The [X5 grasp recipe](configs/runs/robodojo_grasp.yaml) adds two tools to the RGB-D
planner. Select a surface in the current fixed-camera image and pass its
`target_ref` and the arm name to `grasp_plan`. This read-only call returns two
geometric candidates with different approach angles. Positions refer to the
centre of the finger pads. If two opposing edge pixels are available, the
tool reports their measured 3-D span and rejects spans outside its nominal
clearance. The jaw follows the measured edge-to-edge direction, including tilts
up to 45° from horizontal. `jaw_width_m` is the requested clearance for planning. The native
boolean gripper controller issues full open and close commands.

To pick by visual description, use the [SAM3 grasp recipe](configs/runs/robodojo_grasp_sam3.yaml).
Start the [SAM3 service](README.md#alphaapollo-sam3--real-facebooksam3-service) with the
run's artifact root and set `ALPHAAPOLLO_SAM3_ENDPOINT` to its MCP endpoint.
On the latest full view, call `inspect_image` with `operation="segment"` or
`"detect_objects"` and a text `query`. Check the instance in the camera and use
its `target_ref` for `grasp_plan` when the mask contains valid metric depth.

To use the first candidate immediately, call `execute_grasp` with the same
planning arguments under `target` and supply `other_gripper_closed` alongside it.
To choose an angle yourself, run `grasp_plan` and pass its selected `candidate_id`
instead. Either form checks the observation before any motion. One model call opens the selected gripper, approaches,
descends, closes and test-lifts by 5 cm. Both attempts share the step and
time budget. Each stage reports its stop reason and acknowledged native
steps. A terminal episode, partial arrival or uncertain execution stops the
sequence. A plan expires on motion, reset, a new plan or first use.

For a rigid part explicitly identified by its opposing edges, the tool can
retry once with the other approach when a test-lift leaves at most 3 mm
between the pads **and** the original centre and both edge surfaces still have
the same fixed-camera depth. The receipt reports the gap in metres, computed from the measured travel of
both opposing slider joints and the pinned pad geometry. The normalized
policy state can carry the previous command. An older worker that supplies
only this state cannot trigger an automatic retry. Cloth,
missing depth, an ambiguous grip or a displaced surface requires planner
inspection. The fixed view and wrist view supply visual evidence of retention.
The grasp tool does not infer task success, plan collision-free travel or
measure contact force.

The [subgoal recipe](configs/runs/robodojo_grasp_subgoals.yaml) keeps the tools
and action budget fixed. Its prompt asks the planner to choose the next VLA
instruction from the current views. For the full-task control, use the grasp
recipe and pass the original instruction to each VLA call.

With the calibrated grant, `inspect_image` accepts `operation: back_project`
and a full-frame pixel on the current observation. Granting `segment` or
`detect_objects` with a configured provider also enables that visual search
operation through the inspector. Both can return a target reference on a
measured mask surface. A bounding box alone supplies image coordinates. `back_project(offset_m=[x,y,z])` computes a shifted world
point, in metres, without moving either arm.

For a calibrated RGB-only experiment, set the RoboDojo backend option
`enable_calibration: true` and grant `triangulate`. Mark the same visible point
in two or three full upright views from the current episode step. The tool
returns XYZ in world metres, the largest angle between the viewing lines and
each mark's reprojection error in pixels. It rejects a point behind a camera,
less than one degree of parallax or an error greater than three pixels.
This condition needs no depth renderer. The eight-tool RGB-D run uses its
original grants and observation settings.

## Sources and recipes

Pins are centralized in `alphaapollo/domains/robotics/runtime/versions.json`:

- Harness: `5cf77e86884d3efa2a398c55343338dd6701c748`.
- RoboDojo: `ee67a1468510da7624a089164402359f2afc72c8`.
- RoboDojo OpenPI: `432f82b1758c5b1202e42a3dfe014546dbc50871`.
- Policy config: `pi05_base_aloha_full_sim_arx-x5_seed_0`.
- Checkpoint: `RoboDojo-sim-arx_x5-joint-0/59999`, with
  `assets/arx_x5_sim/norm_stats.json`. LIBERO/RoboCasa weights are incompatible.

The `robodojo/panel60_v1` config path now resolves profile identity
`robodojo_panel60_v2`: ten task families, six rollout slots each, replanning
every ten steps, a fresh policy per episode. Its generalization tasks use three
standard and three random-variant slots. The separate `robodojo/memory60_v1`
recipe selects cover_blocks (800-step horizon), match_and_pick_from_conveyor
(700), swap_T (400) and imitate_sorting_sequence (1600), 15 slots each,
replanning every 50 steps, with one policy RNG stream and one warmup per task.
Both recipes use native environment termination.

## Preparation and launch

Keep Apollo, Isaac and policy environments separate. The client needs Apollo's
`robodojo-client` extra and pinned `openpi_client`; Parquet preparation also
needs `pyarrow`. The worker needs Apollo, SciPy, RoboDojo/Isaac and the clean
pinned harness. The policy environment needs Apollo, the same harness and the
pinned RoboDojo OpenPI dependencies. No GPT-as-Policy checkout is needed.

```bash
export APOLLO_ROBODOJO_CHECKOUT=/path/to/pinned/RoboDojo
python -m alphacore_cli.evaluation.data_robotics_prepare_robodojo \
  --native-checkout "$APOLLO_ROBODOJO_CHECKOUT" \
  --eval-seed 0 --output-root /path/to/prepared
# Add --memory for the four-task comparison.
export ALPHAAPOLLO_ROBODOJO_DATASET=/path/to/prepared/robodojo_panel60/v1
```

This writes public/private dataset splits and `private/robodojo_panel.json`.
For an explicitly longer diagnostic, add `--extra-episode-steps 1000` and use a
separate prepared directory or version. The prepared task identity and manifest
record the extension; the native panel, layouts, policy seed and success oracle
stay fixed. Set the diagnostic Profile suite ceiling to at least 2600 for this
extended ten-task panel. Each task still runs only its own native horizon plus
1000; a smaller ceiling is rejected instead of clipping that budget. Use
diagnostic coverage to select task/rollout subsets while retaining the six-slot
panel Profile contract. The memory comparison does not accept this extension.

Old prepared manifests are rejected: regenerate into a new dataset version or
directory. Remove `source_checkout` and `APOLLO_GPT_AS_POLICY_CHECKOUT` from
old environment configurations. Do not reuse old policy launchers: the client
requires the native-harness identity and warmup metadata.

Two trusted launchers select environments, allocated GPUs and container mounts,
then forward `"$@"` to these modules:

| Launcher | Module | Arguments supplied by Apollo |
|---|---|---|
| Worker | `alphaapollo.domains.robotics.runtime.backends.robodojo.worker` | task, native-checkout, eval-seed, output, port, eval-manifest, case-file |
| Policy | `alphaapollo.domains.robotics.policy.serving.robodojo_server` | checkpoint, host, port, identity-output |

Use `ALPHAAPOLLO_ROBOTICS_SOURCES` for an external source root containing a
`vla-evaluation-harness` entry. The loader checks its origin, revision and
cleanliness. Both services bind loopback; Apollo owns startup deadlines,
inference deadlines and subprocess cleanup. Allocate model and simulator to
separate GPUs when comparing continuous task streams.

Each episode's native directory contains reset identity, layout selection,
observation fingerprints, acknowledged actions and `evaluation_outcome.json`.
Apollo retains public images in its artifact store and records native evidence
paths/hashes in the shared episode result. Video is not generated by this worker.
Checkpoint hashes and server identity are diagnostic provenance, not Apollo's
certified OpenPI handshake. Fixed seeds do not guarantee bit-identical physics
across hardware.

## Claude Code planner

`configs/runs/robodojo_claude_code_agentic.yaml` runs Claude Code as the
planner with the nine-tool RoboDojo set from
[eval_setting.md](../../docs/domains/robotics/eval_setting.md#robodojo).
Claude Code is driven headlessly (`claude -p`) with no built-in tools, without
the operator's settings, hooks or MCP servers, and with only the granted Apollo
tools approved (`--permission-mode dontAsk`). The first observation's camera
images are sent as one `stream-json` user message. `effort: xhigh` maps to the
CLI's `--effort`. Temperature, top-p, seed, context size, compaction and image
retention belong to Claude Code, so these runs are not comparable with the
Pi/Qwen rows; report them separately. Launch Apollo from a clean environment so
the nested `claude` does not inherit a parent Claude Code session's variables.

### Claude Code on another machine

When the Claude Code login must stay on an operator machine, run Apollo, the
simulator and the policy on the GPU host as usual and hand only the planner to
the operator machine with
[`services/claude_code_handoff.py`](services/claude_code_handoff.py). Every
simulator step stays on the GPU host; only the planner's tool calls cross.

1. On the GPU host, add
   `runtimes.robot_agent.options.session.cli=<path>/claude_code_handoff.py`.
   Apollo runs the script in place of `claude`; it publishes the request in the
   episode workspace and replays the output that comes back.
2. On the operator machine, with Apollo installed (its MCP bridge runs there):

   ```bash
   examples/robotics/services/claude_code_handoff.py attach GPU_HOST \
       "$ALPHAAPOLLO_ROBOTICS_RUN_DIR/agent-workspaces" --model claude-opus-5-5 \
       --once --log-dir ./handoff
   ```

   It claims the waiting request over `ssh`, opens one `ssh -L` forward to the
   relay's loopback proxy for the episode's tool socket, runs the local `claude`, and appends its
   output back to the workspace. If the episode stops waiting, it stops Claude
   Code. `--model` is the only model a request may use, because the operator's
   account pays for the run.

The operator machine opens every connection, and the GPU host never runs or
reaches Claude Code. The request is treated as data: the local command is
rebuilt from a fixed allowlist that requires no built-in tools, empty setting
sources, strict MCP, `dontAsk` and approvals limited to `mcp__alphaapollo__*`,
and any other flag fails the episode. Local paths and setup in Claude Code's
init event are not sent back. The relayed output trails the
Environment's terminal step by the link latency, so keep
`post_termination_grace_s` (30 s in the recipe) above it.

For the Single Sample (T5, group 1, layout 1), prepare group 1
(`--eval-seed 1`), select `robodojo:5:classify_objects` with rollout `[1]`,
and append `--resume-layout-cursor 1` to `worker_command`. The worker records
`policy_stream_restarted=true` for that nonzero start.

## Validation boundary

The native-harness migration has a two-reset GPU integration smoke covering
three VLA actions and one dual-arm pose action per episode, continuous policy
inference IDs, task-worker reuse, incomplete-episode handling and cleanup.
These deliberately short episodes do not measure task success rates.

A complete `cover_blocks` layout-0 episode also ran through the public Apollo
workflow API: 800 native steps, completed failure, partial score 0.05, one valid
failure in Apollo's report, zero invalid/missing/rejected records, exit code 0.
Both GPUs were released. This validates the complete termination/report path,
not statistical agreement with the published success rate.

A separate unmodified-harness `cover_blocks` comparison on split GPUs completed
seven episodes before the next reset stalled with Vulkan descriptor/resource
allocation errors. Model/simulator GPU separation alone did not prevent this.
The worker now installs the bounded capture reset above. This runtime patch is
recorded as `capture_lifecycle=soft_reset_reuse_v1`; it is not an unmodified
harness runtime and does not certify a match to the published success rate.

The capture fix was exercised on RTX 3090 with 15 consecutive native
`cover_blocks` resets. All 45 RGB observations were nonblank; CameraView,
render-product and annotator-list counts stayed at three throughout. This is a
resource-lifecycle test, not 15 completed policy rollouts.

For interrupted diagnostic evaluations only, `--resume-layout-cursor N` on the
worker command allows the first selected rollout to be nonzero. Obtain N from
the last completed episode's actual layout ID plus one, not just its rollout
number (native reset can skip failed layouts). Select only the remaining
rollouts in workflow coverage and retain previous results separately. The
worker records this cursor and `policy_stream_restarted=true`. A resumed run
restarts simulator/model RNG state; combined results must not be described as
an uninterrupted reproduction. Without this explicit flag, nonzero starts
remain rejected. No completed episode is replayed to advance the cursor.

In the paired-view grasp recipe, action receipts attach JPEG previews when they
are smaller than the original PNG. Both have identical pixel dimensions. Use
`inspect_image` for the original observation or a lossless crop.

### Independent planner experiments

For external Pi runs using the RoboDojo grasp tool grant, set
`runtimes.robot_agent.options.robot_planner_experiment` to one of the
following values in a separate recipe and give each run its own ID. Keep the
layout, policy, planner sampling, original instruction and budgets fixed.

- `background` returns a submission receipt for each physical action. The
  planner can reason while the simulator advances. Call `collect_action` to
  receive the real outcome and images. Only one motion can be outstanding.
  Collect the result before requesting another read or motion.
- `policy` exposes `run_policy(program=...)` alongside the same primitive
  tools. A bounded subset of Python supports assignments, arithmetic, indexing
  and conditional calls. Each inner call executes once through the existing
  episode and spends its normal budget. The last result carries the camera
  views. This interpreter has no filesystem, network, imports or native shell.

For example, a policy can inspect a measured span before choosing a move.
`run_policy` receives the following program as a string. Substitute pixels
from the current image and pick an appropriate arm and clearance for the scene.

```python
p = back_project(camera="fixed_camera", pixel={"x": 320, "y": 240})
if p["world_xyz"][2] > 0.80:
    move_to(arm="right", target_ref=p["target_ref"], x=0, y=0, z=0.10,
            hold_gripper_closed=False, other_grippers_closed={"left": False})
```


### Fixed-layout comparisons

For a comparison whose manifest requires each requested layout exactly, set
`environment.options.backend.options.require_exact_layout: true` before starting
the batch. The default remains false, preserving the native harness stream's
ability to skip a scene build failure into a reserve layout.

When enabled, a different selected layout fails reset before the first policy or
Agent action. The setting also survives advancement of a task worker to its next
episode and applies to an external native RPC worker. It does not disable native
scene construction or rewrite its artifacts. Retain the failed requested case
and any native replacement/reset evidence; do not count the substitute as the
requested scene, drop the case, or selectively retry it. A failed task stream
can leave later declared cases unattempted, which must also remain in the ledger.
