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
step path as VLA. Existing 1–10-step tool bounds and pose limits remain.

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

## Default toolset (v1.1)

The default RoboDojo Agent configurations:

- **Default (Qwen via Pi)**: `configs/runs/robodojo_default_toolset.yaml`
- **Default for GPT (GPT via Pi)**: `configs/runs/robodojo_default_toolset_gpt.yaml`

Both are **P1 (programs) on v1.2.4 with a lean image context** since 11-26 (see
[Default](#default-p1-programs-on-v124-with-a-lean-image-context)). The Qwen default follows
the GPT default until it is tuned on Qwen; the two differ only in the model settings of
their v1.2.4 base recipes. `DEFAULT_TOOLSET_ID` is `robodojo_default_v1_2_4_programs`. The
previous defaults stay available as `robodojo_default_toolset_v1_2_4_lean_gpt.yaml` and
`robodojo_default_toolset_v1_2_4_lean.yaml`.

The rest of this section describes v1.1, which v1.2.x builds on.

### What v1.1 configures by default

- **Tools (11)**: 7 robot tools (`observe`, `locate`, `move`, `grasp`, `release`,
  `wait`, `finish`; RGB and camera calibration only — simulator depth is off and
  no VLA is started) plus Pi's 4 general tools (`read`, `bash`, `edit`, `write`).
  `grep`, `find`, and `ls` are withheld (`bash` runs them).
- **Container and `robot` module**: general tools run inside a per-episode
  rootless Podman container (`--network=none`, read-only rootfs, `cap-drop=ALL`,
  `noexec` mounts, 128 PIDs / 2 GB RAM / 2 CPUs, scientific Python image
  `sha256:84fe93d4...` with `numpy`, `Pillow`, `opencv-python-headless`, `scipy`).
  Programs import `robot` to call the granted robot tools over the host Unix
  socket relay (`finish` is disallowed from programs).
- **Context and budgets**: Pi Coding Agent runtime; all images stay in context
  (no `image_history_messages` cap); Qwen uses `context_limit: 131072` with Pi
  compaction (`reserveTokens: 16384`, `keepRecentTokens: 20000`),
  `episode_timeout_s: 6000`, `tool_timeout_s: 120`, and `bash_timeout_s: 600`
  (120 s idle timeout after the last robot action).
- **v1.1 guardrails**:
  - Qwen sets `thinking_token_budget: 1536` (only sent to vLLM/Qwen, never to OpenAI).
  - The system prompt writes programs only for 3+ operations on measured `locate`
    targets and drops the `notes/` rule.
  - Relay `stop_after_failure: true` and `max_actions_per_call: 16`: after the
    first no-contact `grasp`, `unreachable` `move`, or `move` stopping > 1.5 cm
    from its target, the program gets at most 2 recovery `release`/`move`
    actions before being stopped.
- **Optional add-ons (off by default)**:
  - Skills (`pick_and_place`): `robodojo_default_toolset_v1_1_skills.yaml`
  - Single-view `locate` (MoGe-2): `robodojo_default_toolset_v1_1_single_view.yaml`
  - VLA (`vla_act`): `robodojo_default_toolset_v1_1_vla.yaml`
  - Grip watch experiment (C6, on the lean v1.2.4 GPT recipe):
    `robodojo_default_toolset_gripwatch_gpt.yaml`
    (toolset `robodojo_default_v1_2_4_gripwatch`: v1.2.4 whose results, while an arm
    holds an object, add `opening_change_since_grasp_m` and `slip_suspected` (closed
    2 mm or more since the grasp), whose move results add `position_residual_m`, and
    whose prompt names these fields in one sentence of "Work from evidence")
  - Pace note for slow models (`time_pace`), on v1.2.4 with the lean context:
    `robodojo_default_toolset_v1_2_4_time_pace.yaml` (toolset
    `robodojo_default_v1_2_4_time_pace`: tools and prompt as in v1.2.4; the state block
    says when, at the episode's own pace, the time left ends before the steps left)
  - Programs recipes (skills and programs goal, on the lean v1.2.4 GPT recipe with
    `max_actions_per_call: 32` set in the recipes; pairing the toolset IDs directly with
    the v1.2.4 base recipes keeps `16`): `robodojo_default_toolset_programs_gpt.yaml`
    (P1, the same configuration as the GPT default since 11-26 under its experiment run
    id) and `robodojo_default_toolset_programs_forced_gpt.yaml` (toolset
    `robodojo_default_v1_2_4_programs_forced`, diagnostic only: the prompt asks for every
    move, grasp, release and wait in a program; the tools stay granted)
- **General baselines** (toolset `robodojo_general_v1_2_4`, never a default): P1's seven
  robot tools, descriptions and execution, and with the general tools P1's workspace and
  relay. The prompt leaves out the method's workflow: no "Pick, carry, place" section,
  and "Workspace and programs" only says how the workspace, heredoc programs, the robot
  module and the relay's stop work. It lists no skills. AlphaDiana owns the four method
  recipes for the two modes (Vanilla model: robot tools only,
  `driver.options.workspace: null`; Pi coding agent: robot and general tools, each for Qwen
  and GPT), which inherit the default recipes and change only the toolset, `run_id` and,
  for Vanilla, the grant.

### v1.2 (recorded, not the default)

`robodojo_default_toolset_v1_2.yaml` (Qwen) and `robodojo_default_toolset_v1_2_gpt.yaml`
(GPT) are v1.1 with two task-independent changes. Evaluated with GPT-6.1 Terra low on
fast10 it did worse than v1.1 (2/10 vs 4/10), so it stays a recorded variant; its
`continue_limit` is kept by the later candidates (v1.2.1 onward, PR #818/#819):

- Toolset `robodojo_default_v1_2`: the `move` description and the pick steps keep
  profile `precision` for the last centimetres before contact and the grasp-check lift
  (descents, carries and other motion use `approach`); the `grasp` description and the
  pick steps say that `contact: false` may also mean an object thinner than the 4 mm
  contact gap, which a short lift tells apart. Only these texts differ from v1.1.
- `session.continue_limit: 1`: when the model replies without a tool call while the
  episode is still live, Pi sends one follow-up with the remaining control steps and
  seconds; a second reply without a tool call in a row ends the run. The follow-up is
  never sent after `episode_ended`, a recorded `finish`, or an exhausted step budget.

### v1.2.1 candidate (not the default)

`robodojo_default_toolset_v1_2_1.yaml` (Qwen) and `robodojo_default_toolset_v1_2_1_gpt.yaml`
(GPT) are v1.1 with execution changes that add no parameter, under evaluation. Toolset
`robodojo_default_v1_2_1`:

- `move`: without `max_steps` the step budget follows the distance and the turn (three
  times the steps the profile needs, plus 6, at most 96); profile `approach` (the
  default) switches to 0.01 m / 0.05 rad steps for the last 0.03 m / 0.15 rad and
  arrives within 5 mm. `precision` keeps small steps the whole way.
- `grasp` and `release` stop once the opening stops changing (at most 0.2 mm in one
  step, after at least 3 steps; `stop_reason: "settled"`); `steps` is the most to use.
- `locate`: a two-view mark whose epipolar suggestion moves the second line of sight by
  at most 1 cm at the point is measured with the suggestion and returned with
  `corrected: true`, `correction_m` and the `original` result.
- v1.2's `contact: false` text for thin objects is kept; v1.2's profile advice is not.
  The pick steps name no profile.
- `session.continue_limit: 2`.

### Default: P1 (programs) on v1.2.4 with a lean image context

Since 11-26 `configs/runs/robodojo_default_toolset_gpt.yaml` points to
`robodojo_default_toolset_v1_2_4_lean_gpt.yaml` and `configs/runs/robodojo_default_toolset.yaml`
to `robodojo_default_toolset_v1_2_4_lean.yaml` (v1.2.4 with the lean image context, below)
and both change two keys:

- `driver.options.toolset: robodojo_default_v1_2_4_programs` (P1): v1.2.4's tools,
  descriptions and execution. Only the prompt changes: its "Workspace and programs"
  section runs three or more operations fixed by measured points as one program (also
  for a single object), shows the `robot` module's interface inline (`from robot import
  observe, locate, move, grasp, release, wait`, result fields, `above`, `distance`,
  `top_down_pose`), runs short programs as heredocs (`python - <<'EOF'`) and ends each
  program where the model needs to look; "Pick, carry, place" adds that steps 1 to 4 fit
  one program and steps 5 and 6 another. The section is rewritten: of v1.2.4's text it
  drops "Batch changes to one file in a single call.", "Files cannot be executed
  directly.", the `python -c "import robot; help(robot)"` line, "For one or two
  operations, call the tools directly; a program costs a turn like a tool call" and "or a
  search over guessed positions"; it adds that numpy and scipy are installed and that a
  program is saved under scripts/ only when it will run again.
- `driver.options.workspace.robot_cli.max_actions_per_call: 32` (v1.2.4: 16), so a
  two-object program fits one call; `stop_after_failure` stays true.

On fast10 with GPT-6.1 Terra low (skills and programs goal, iterated on the evaluation
layouts, research diagnosis; four samples, 40 episodes per configuration) P1 against
v1.2.4 with the lean context: model turns per episode 91 -> 56, model turns per successful
transport (M-5t, one bash call counts as one turn) 6.3 -> 2.8, 70% of move, grasp, release
and wait actions run inside programs (3.4 actions per program call on average); success
12/40 against 13/40 and mean score 0.41 against 0.44, within noise; objects dropped while
carried 27/241 against 24/247.
P1 was measured on GPT only; the Qwen default follows it by rule and has not been run on
Qwen yet.

### v1.2.4 with a lean image context (default 11-25 to 11-26)

`configs/runs/robodojo_default_toolset_v1_2_4_lean_gpt.yaml` points to
`robodojo_default_toolset_v1_2_4_gpt.yaml` and
`configs/runs/robodojo_default_toolset_v1_2_4_lean.yaml` to
`robodojo_default_toolset_v1_2_4.yaml` (toolset `robodojo_default_v1_2_4`: v1.2.1's
distance-based move budget, approach slowdown, settled gripper stop, corrected locate
marks and follow-up after a text-only reply; v1.2.2's reach-limit arrival, 7-step release
and two-step grasp settle; v1.2.3's straight back-out after a release; up to four locate
mark pairs per call with an outline on request) and adds:

- `driver.options.model_image_format: jpeg`: camera and marked images reach the model as
  JPEG (quality 90); saved observations stay PNG.
- `session.image_history_messages: 2` and `session.image_history_slack: 6`: the newest 2
  image-bearing messages keep their images; the window may grow to 8 and then drops
  back to the newest 2 at once, so between drops each request only appends to the last
  one and the OpenAI prompt cache (or vLLM prefix caching) keeps hitting.

On fast10 with GPT-6.1 Terra low (iterated on the evaluation layouts, one sample per
scene) v1.2.4 against v1.1 (both full context): locate valid marks 66% -> 85% (78% with
this context), moves reaching their target on the first call 76% -> 85% (81% with this
context), success 4/10 (v1.1) against 3/10 (full context) and 4/10 (this context), within
noise. The lean context costs the same per episode as the full PNG context (about $0.37),
uploads about 70 MB instead of about 2.7 GB and takes 18 instead of 30 minutes. Use
`robodojo_default_toolset_v1_2_4_gpt.yaml` (or remove `model_image_format` and both
`image_history_*` keys, since `image_history_slack` requires `image_history_messages`) to
get the full PNG context back (`robodojo_default_toolset_v1_2_4.yaml` for Qwen).

### Debug with GPT first (Pi Coding Agent login)

Before running full Qwen batches, debug with
`configs/runs/robodojo_default_toolset_gpt.yaml` (`gpt-6.1-terra`,
`thinking: low`, `provider: openai`).

Sign in directly inside **Pi Coding Agent** on the run host:

```bash
pi
# Inside Pi, run: /login openai
# On a remote/headless host, complete OAuth in a browser and paste the redirect URL back into Pi.

# Verify login readiness:
pi auth check --provider openai --json
```

Pi stores its credentials on the host (`auth.json`), never inside the episode
container. The GPT recipe sets `sampling: null`, `context_limit: null`, and
`audit_directory: null`, so `thinking_token_budget` is omitted and Pi manages
the context window itself.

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
