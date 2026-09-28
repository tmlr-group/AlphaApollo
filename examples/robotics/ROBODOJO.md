# RoboDojo integration pilot

Based on `demo/robotics` at `95fa9c76ec3c63a5f917dcaa0d988323003833b2`.
This first integration runs one ordinary Apollo Workflow episode against an
externally launched RoboDojo worker. GPT can alternate `control_arm` and
`vla_act` in that episode. No simulator or paid model evaluation was launched
while implementing it; CPU tests use constructed RPC and policy responses.

## Ownership and supported path

```mermaid
flowchart TD
  GPT[GPT planner / existing Codex runtime] --> Tools[control_arm and vla_act]
  Tools --> Episode[Apollo RobotEnvironment and BackendRobotEpisode]
  Episode --> Backend[RoboDojoBackend]
  Backend --> RPC[Native GPT-as-Policy RPC worker]
  RPC --> Sim[RoboDojo / Isaac Sim / dual ARX-X5]
  Sim --> Obs[Three RGB views and measured left/right arm state]
  Obs --> Episode
  Episode --> GPT
  Tools --> Policy[RoboDojoOpenPIAdapter / native pi05 server]
  Policy --> Episode
```

`control_arm` keeps its name. On this backend its schema requires explicit
`targets.left` and `targets.right`, each containing `position`,
`quaternion_xyzw`, and `gripper_closed`. Existing single-arm backends retain
their original flat arguments. Both targets execute in one native step, with
robot-only IK recomputed each step. A call accepts 1–10 steps and each target
is limited to 0.05 m / 0.35 rad from the current measured pose.

`vla_act` runs inference immediately and executes up to 10 actions per call.
The native policy returns 50×14 actions; Apollo exposes prefixes through its
existing bounded VLA provider. State/action order is left six joint angles,
left gripper opening, right six joint angles, right gripper opening. Openings
stay continuous in [0,1], where 0 is closed. They are not metre-valued finger
positions. All motion goes through the same Episode and step budget.

The stored and displayed images remain upright, without LIBERO's flips.
`cam_high`, `cam_left_wrist`, `cam_right_wrist` become `fixed_camera`,
`left_wrist_camera`, `right_wrist_camera`. The policy receives the original
RGB in CHW order; its server owns preprocessing and normalization. Robot
poses use the native `environment_origin` frame. Apollo exposes XYZW and
converts it back to WXYZ at the native IK boundary. Neither images nor poses
are relabelled as LIBERO data.

The upstream worker owns task success, reset settling and native recording.
One acknowledged action is one budgeted native step. Observation and IK
requests do not consume steps. A lost/malformed motion ACK invalidates the
connection; Apollo never retries that action. Native success is absent until
a terminal response. An Apollo budget cutoff is not native completion.

## Fixed compatibility target

- GPT-as-Policy: [`8f3d362b`](https://github.com/anonymous-report-421/GPT-as-Policy/tree/8f3d362b077d8efb77e2a7274d5b2c20e2243846/hybrid_rollout/robodojo).
- RoboDojo revision: `ee67a1468510da7624a089164402359f2afc72c8`.
- Policy config: `pi05_base_aloha_full_sim_arx-x5_seed_0`.
- Native checkpoint: `RoboDojo-sim-arx_x5-joint-0/59999`, using its native
  `arx_x5_sim` normalization assets. A LIBERO/RoboCasa checkpoint is incompatible.
- RPC codec SHA256: `815c2ee8b6a5086825b057ddeff3261c37411eabd6a2a5541e297307cf3c4942`.

Apollo loads that exact local RPC codec from `source_checkout`, without
altering `sys.path`. This verifies the codec, **not the remote simulator
installation**. The native pi05 server reports a checkpoint digest and an
inference counter. Apollo checks both, requires an unused server, and records
`formal_provenance_verified: false`; this is not Apollo's canonical OpenPI
source/checkpoint handshake. Each episode needs a fresh simulator worker and
a fresh policy server to match the upstream policy RNG lifecycle.

`providers.vla.options.startup_timeout_s` defaults to 30 seconds and covers
connection attempts, the WebSocket handshake and the initial metadata frame
together. Startup failure closes any acquired socket. Client heartbeat timeouts
are disabled because first JAX compilation blocks the native server event loop;
Apollo still enforces the tool inference timeout and never retries failed inference.

## Preparing one run

Use the previously provisioned upstream Isaac Sim and policy environments.
Apollo itself needs `pip install -e '.[mcp,robodojo-client]'` plus the
`openpi_client` supplied by the pinned native OpenPI environment. Do not
replace the worker's Isaac dependencies with Apollo's Python environment.
The client extra requires websockets 15.x (tested with 15.0.1) for synchronous
heartbeat control and bounded metadata reception.
Keep simulator/policy processes on allocated compute resources and respect
the host's scheduling rules; the Apollo client can connect through loopback
SSH forwards. This integration does not start or stop external services.

The native modules are
`hybrid_rollout.robodojo.robodojo_server.server` (port 19113, explicit task,
`--eval-seed`, `--output`) and
`hybrid_rollout.robodojo.pi05_server.server` (port 8000, explicit checkpoint,
`--identity-output`). Launch them using upstream's provisioned environment.
The pi05 identity JSON supplies the expected `checkpoint_sha256` below.

Prepare one public JSONL row:

```json
{"task_id":"tower-layout3","instruction":"<exact native task instruction>"}
```

Prepare a separate private JSONL row:

```json
{"task_id":"tower-layout3","env_payload":{"benchmark":"robodojo","environment_version":"ee67a1468510da7624a089164402359f2afc72c8","native_task":"build_tower","initial_state_index":3,"simulator_seed":7}}
```

These are examples of the envelope, not a certified task/seed panel. Here
`initial_state_index` means the native **layout ID**, while `simulator_seed`
means the worker's **eval-seed/layout group**. They are different inputs.
The worker must actually provide that layout. Apollo validates both values
and the exact native instruction on reset; it never substitutes a guessed
instruction or silently picks a different layout.

Set:

```bash
export APOLLO_GPT_AS_POLICY_CHECKOUT=/path/to/pinned/GPT-as-Policy
export APOLLO_ROBODOJO_PUBLIC_TASK=/path/to/public.jsonl
export APOLLO_ROBODOJO_PRIVATE_TASK=/path/to/private.jsonl
export APOLLO_ROBODOJO_CHECKPOINT_SHA256='<native-server-identity-digest>'
export ALPHAAPOLLO_ROBOTICS_RUN_DIR=/path/to/fresh/apollo-output
export APOLLO_ROBODOJO_STEP_BUDGET=10
```

Ten steps is a smoke-test budget, **not a benchmark horizon**. Choose a
task-appropriate budget before a real evaluation. After services and the
existing Codex login are ready, the entry point is:

```bash
python -m alphaapollo.workflows.main \
  --config examples/robotics/configs/runs/robodojo_gpt_hybrid.yaml
```

This configuration grants only the two action tools, uses GPT-6 Astra with
low reasoning effort, and has `samples=1`, `limit=1`, `concurrency=1`,
`resume=false`. Composition rejects attempts to reuse the worker for a batch.
The model never receives the private task envelope. Apollo writes its normal
Workflow results, trajectories and content-addressed image artifacts; retain
the native worker output directory as well for native actions, video and
`evaluation_outcome.json`.

## Remaining validation and extensions

- Isaac rendering, real IK/contact, real policy inference and real GPT
  dispatch still need a live smoke test once the server environment is ready.
- The supplied path is immediate hybrid control. Apollo's existing GPT
  **proposal → review → edit** recipe is currently single-arm and is not
  enabled here. Native `fk_preview` exists, but a dual-arm proposal/edit
  contract is still needed before claiming alignment with that upstream mode.
- Formal task panels, native partial-score aggregation, verified remote
  provenance, per-episode worker launch/restart and batch orchestration remain
  outside this first pilot. There is deliberately no formal evaluation
  profile or published benchmark score for this integration.
- SAM3, depth grounding, extra embodiments and cross-episode memory are not
  enabled by this recipe.

The CPU tests cover dual-arm schema selection, three-view feedback, unflipped
policy inputs, unit/frame conversion, continuous grippers, native step
accounting, terminal stop, source switching, stale commands, reset identity,
and invalidation after uncertain motion. They do not establish simulator
correctness or benchmark reproducibility.

Run the CPU contract tests with:

```bash
python -m pytest -q tests/common/execution/robotics/test_robodojo_backend.py tests/workflows/test_robodojo.py
```

These tests do not launch Isaac Sim or a paid model. A live smoke test must
validate rendering, IK/contact and policy inference before using this pilot
for evaluation. The PR records the checks run against the current base and
any environment limitations.
