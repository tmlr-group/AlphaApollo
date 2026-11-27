# Robotics demo

Use the RoboDojo default toolset as the default RoboDojo Agent setup:
`configs/runs/robodojo_default_toolset.yaml` (Qwen via Pi) and
`configs/runs/robodojo_default_toolset_gpt.yaml` (GPT via Pi). Since 11-26 both are P1
(toolset `robodojo_default_v1_2_4_programs`, 32 robot actions per bash call) on v1.2.4 with
a lean image context (pointing to `robodojo_default_toolset_v1_2_4_lean.yaml` and
`robodojo_default_toolset_v1_2_4_lean_gpt.yaml`, the defaults before 11-26); the Qwen
default follows the GPT default until it is tuned on Qwen. For faster debugging, start with the
GPT recipe by signing in to OpenAI inside Pi Coding Agent (`/login openai`).
See [the defaults](ROBODOJO.md#default-p1-programs-on-v124-with-a-lean-image-context) and
[RoboDojo default toolset (v1.1)](ROBODOJO.md#default-toolset-v11) for the
configuration summary and optional add-on recipes (`skills`, `single_view`,
`vla_act`).

For opt-in Pi/Qwen RoboDojo C0, C1 and L0-only development conditions, see
[the P0 recipes](ROBODOJO_P0.md).

For the opt-in **Apollo Agent+VLA (formerly Z-prime)** LIBERO-PRO T/S and
RoboCasa Target50 experiments, see [the experiment recipes](APOLLO_AGENT_VLA.md).
They use only `vla_act` and explicit extended budgets; existing recipes retain
their defaults.

The installed LIBERO model-service command is `alphaapollo-openpi-libero`.
See the [service support and deployment matrix](../../alphaapollo/domains/robotics/policy/serving/openpi/README.md)
for source-checkout versus wheel usage, separate simulator/model environments,
pin ownership, and the external-only RoboCasa boundary.

For one GPT planner choosing between direct arm control and VLA in the same
episode, see [GPT arm control](GPT_ARM_CONTROL.md). This extends the existing
Codex Agent preset with GPT-6-only VLA proposal review and the generic
`control_arm` correction tool; other models keep their existing behavior.

For the opt-in C2 VLA-first prompt candidate and its evaluation limitations,
see [C2 VLA-first policy](C2_VLA_FIRST.md). Existing run defaults are unchanged.

For Agent-only RoboCasa arm, mobile-base and torso control without VLA, see
[RoboCasa direct control](ROBOCASA_DIRECT.md).

For RoboCasa365 with the v24 four-tool Agent and metric-depth segmentation,
see [RoboCasa v24](ROBOCASA_V24.md) and
`configs/runs/robocasa365_openpi_pi05_v24.yaml`.

Use **DS** for LIBERO-PRO and **DSN** for RoboCasa as the default capability
sets for #613-style tool-enabled runs. Select
`liberopro_agent_ds_<family>_<task|swap>` or `robocasa365_agent_ds` (the retained
filename for DSN). Both grant VLA, observation, direct control and arm skills;
RoboCasa also grants mobile-body control and world-XY waypoint navigation.
These defaults do not claim a measured success-rate improvement. The original
all-tools recipes remain available for perception and geometry experiments.
See [configuration and launch instructions](AGENT_ALL_TOOLS.md).

For diagnostic VLABench Track 1 through the pinned harness, see
[VLABench integration](../../docs/guides/robotics/vlabench.md) and
`configs/runs/vlabench_openpi_pi0_direct.yaml`. The guide records the external
OpenPI contract, protocol differences and current validation limits.

## Canonical OpenPI evaluation runs

The run leaves under `configs/runs/` exercise the shared evaluator through its
one canonical CLI:

- `libero_openpi_pi05_direct.yaml` calls OpenPI directly and lets the evaluator
  execute five actions from every native ten-action prediction;
- `libero_openpi_pi05_agentic.yaml` uses the shared Workflow executor with one
  AlphaApollo Agent node that can use only `vla_act` and `finish`. The Agent
  attaches to the already-reset Episode and cannot reset, close, or step the raw
  Backend outside the controller ledger;
- `libero_openpi_pi05_workflow.yaml` opts into configurable planning, execution,
  review and bounded retry stages sharing that same Episode. See
  [Workflow configuration](#workflow-configuration) below.

All Agent recipes use the shared `WorkflowExecutor`, including the native,
Codex, Pi, and Agent-only control recipes. Existing single-Agent leaves keep
`workflow: null` as shorthand: composition builds one `agent` node from
`driver.options.runtime`, `driver.options.system_prompt`, and the runtime's tool
grant. Direct VLA keeps its direct-policy execution path.

For a default single-Agent Workflow, the tool grant is `runtimes.<name>.options.tools`.

For a single-Agent condition that must pass the original task verbatim, set
`driver.options.require_original_vla_instruction: true`. This optional setting
binds the episode's resolved public instruction into `vla_act`'s accepted string
values. A rewritten subinstruction is rejected before policy inference or motion;
Environment refusals consume a tool turn and wall time, with no automatic retry.
Pi SDK validation can reject arguments before the tool executor runs. For
Runtime-owned robotics Environments, the Pi bridge records those refusals through
a separate refusal-only endpoint: one tool turn, no policy inference or simulator
steps, and no automatic retry. A subsequent model correction can continue the
same valid trajectory. This endpoint never executes the refused action, even if
Apollo's validator would accept it. Tools use sequential execution so a refusal
is accounted for before a later sibling call can move the robot. Unknown/native
tools and missing bridge records still invalidate the attempt. Both
native and external Agent runtimes receive the episode's matching tool schema. The default
is false, preserving ordinary supplied-instruction behavior for explicit subgoal
conditions. Reviewed VLA tools already bind the task internally. This setting
does not change native success criteria or scoring.

Ordinary VLA Agents advertise `stop_on_gripper_change` only when the episode
declares a native single binary gripper command. Continuous opening fractions,
multiple native gripper channels, or unavailable capabilities do not provide
that handoff signal. This narrows the episode's schema for both Runtime types;
ordinary bounded VLA segments remain available. Execution still checks the
capability contract at the recorded action boundary. Reviewed VLA tools keep
their existing schema.

The native Agent leaf grants `[vla_act, finish]`; an evaluation Agent may additionally be granted
`move_to`, `set_gripper`, `retreat`, `rotate_wrist`, `view_env_state`,
`segment`, and `detect_objects`. An explicit grant may select any non-empty
subset of these supported tools; omitted tools are neither advertised nor
callable. Without `finish`, environment termination and the configured runtime
and policy budgets still end the episode. Defaults remain `[vla_act, finish]`.
Note that the primitives
execute through the same controller ledger as `vla_act`, so their steps count
against the Profile's `policy_horizon`; `view_env_state` is read-only and
consumes no step.

For example, to let the policy run without an Agent-issued stop, change the
existing run leaf (this is a fragment, not a standalone run):

```yaml
runtimes:
  robot_agent:
    options:
      tools: [vla_act, view_env_state, segment, detect_objects]
driver:
  options:
    max_vla_actions: 100
    # Also configure perception as described below for these two tools.
```

Use a prompt consistent with the grant; do not ask the Agent to call withheld
tools. Tool selection does not change the VLA deployment or benchmark profile.
The OpenPI leaves retain their configured deployment; an Agent-only recipe may
omit policy/deployment when it grants no `vla_act` and omits `max_vla_actions`.
The separately pinned Pi
`configured_default` comparison retains its exact `[vla_act, finish]` contract;
use an explicitly configured runtime for custom grants.

`segment` and `detect_objects` additionally need a perception provider, which
is configured as `driver.options.perception` because perception is a capability
of the Agent method rather than a shared evaluation service — Direct has none.
Granting either without a provider, or configuring a provider without granting
either, is a preflight error rather than a mid-Episode failure or a service
nobody can reach. Because it widens the method difference beyond the prompt, a
matched Direct-vs-Agent comparison should leave perception out of the grant.

For metric-depth grounding of `segment` results, explicitly enable the backend
depth side channel in the run leaf (LIBERO, LIBERO-Pro, and RoboCasa):

```yaml
environment:
  options:
    backend:
      options:
        enable_depth: true
```

Granting `segment` alone does not enable depth rendering. With depth disabled,
2D detections remain available but their `world_xyz` is null and
`grounding_valid` is false. Missing depth or calibration also leaves that item
ungrounded; a nonempty detection list is not proof of valid 3D localization.
The controller attachment forwards current depth grounding without advancing
the simulator. Public image coordinates are converted to stored pixels by the
Episode, while the attachment translates the backend's step count to policy
steps, excluding controller settling. Depth adds rendering cost and is recorded
in backend identity; it does not add depth to the VLA's RGB/proprio inputs.
The locked robotics environment includes `h5py`, required by robosuite's camera
utilities. Reinstall older environments with the updated lock and run the
installer’s verification; importing `robosuite` alone does not verify that its
camera utilities can load.

Standalone inspection tools (`view_camera_meta`, `back_project`) remain outside
the evaluation tool allowlist. `segment` uses the Episode's grounding capability
internally and requires no additional tool grant.

Packaged Robotics configuration is grouped under
[`alphaapollo/configs/robotics/`](../../alphaapollo/configs/robotics/README.md),
including the evaluation root, profiles, deployments, environments, and explicit
multi-stage Workflow presets. See that directory's guide for resource ownership
and migration of existing Hydra defaults lists. The run leaves here select and complete those
resources for each experiment.

Configuration has three owners. The packaged evaluation Profile owns benchmark
semantics (suite sizes, seeds, camera shape, settling, horizons, and retry
policy). The run leaf owns scope, coverage, dataset selection, method, and
output. `alphaapollo/configs/robotics/deployment/openpi/{local,remote}.yaml` owns how the
OpenPI service is reached or launched. Duplicating a Profile-owned field in a
run, deployment, runtime, or Backend config is a preflight error.

The Direct, native Agent and Workflow leaves select the managed `local` deployment. To use an
operator-owned service, copy the desired run leaf and change only its deployment
default from `local` to `remote`, then fill the host, port, and expected public
checkpoint identity in that deployment selection. The external recipe contains
no launcher, checkpoint locator, or shutdown option, so AlphaApollo never owns
or signals that service.

From the repository root, initialize only the evaluation harness and choose a
persistent container root. For OSMesa:

```bash
export MUJOCO_GL=osmesa
export PYOPENGL_PLATFORM=osmesa
export MPLBACKEND=Agg
```

For EGL on a headless NVIDIA host instead:

```bash
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export MUJOCO_EGL_DEVICE_ID=0
export MPLBACKEND=Agg
```

Build the standard LIBERO image:

```bash
git submodule update --init --depth 1 third_party/vla-evaluation-harness
export ROBOTICS_ROOT=/absolute/path/to/robotics-runtime
bash install/install.sh robotics --env libero --root "$ROBOTICS_ROOT"
```

The build derives from the pinned harness Dockerfile and installs only standard
LIBERO plus the matching lightweight OpenPI client in that image. LIBERO-Pro
uses a different image and a verified asset snapshot. The host has neither
simulator checkout nor simulator virtual environment. See
[`docs/guides/environments/robotics.md`](../../docs/guides/environments/robotics.md) for the
build, verification and execution commands.

Prepare one integrity-checked suite build first. The default Parquet build is:

```bash
python -m alphacore_cli.evaluation.data_robotics_prepare_libero \
  --suite libero_spatial \
  --output-root /absolute/path/to/prepared-data
```

The normal AlphaApollo data environment includes `pyarrow`. For a preparation
environment without it, choose a JSONL build instead:

```bash
python -m alphacore_cli.evaluation.data_robotics_prepare_libero \
  --suite libero_spatial \
  --format jsonl \
  --output-root /absolute/path/to/prepared-data
```

Choose one preparation command, not both. They produce the same build-directory
shape; only the public/private file suffix and manifest format differ.

All evaluator commands below describe the workflow arguments used inside the
selected harness image. Put the final resolved configuration and prepared data
beneath `$ROBOTICS_ROOT/data`, then invoke it through `containers exec` as shown
in the environment guide. The examples are not a host-side simulator install
procedure.

Then provide operator-owned locations and the public checkpoint label. The
dataset variable names the concrete build directory containing
`manifest.json`, not the parent output root:

```bash
export ALPHAAPOLLO_LIBERO_DATASET=/absolute/path/to/prepared-data/libero_spatial/v2
export ALPHAAPOLLO_ROBOTICS_ARTIFACT_ROOT=/absolute/path/to/run/artifacts
export ALPHAAPOLLO_OPENPI_CHECKPOINT=gs://openpi-assets/checkpoints/pi05_libero
export ALPHAAPOLLO_OPENPI_CHECKPOINT_IDENTITY=openpi-assets/pi05_libero
export ALPHAAPOLLO_ROBOTICS_RUN_DIR=/absolute/path/to/run/direct

python -m alphaapollo.workflows.robotics \
  --config examples/robotics/configs/runs/libero_openpi_pi05_direct.yaml \
  --set 'execution.coverage.tasks=["libero_spatial:3:pick_up_the_black_bowl_on_the_cookie_box_and_place_it_on_the_plate"]' \
  --set 'environment.options.backend.options.record_dir=/absolute/path/to/record/direct'
```

The two `--set` flags are optional. The first restricts the diagnostic to one
coverage task identifier, formed as `<suite>:<task_index>:<task_name>` from the
private task metadata. It is not the hashed public-row `task_uid`. The second
flag records every simulator step under a separate, initially empty directory.

If you chose the JSONL build, use this Direct invocation instead. All three
dataset overrides are required because the shipped leaf names both the Parquet
format and its two files:

```bash
python -m alphaapollo.workflows.robotics \
  --config examples/robotics/configs/runs/libero_openpi_pi05_direct.yaml \
  --set "dataset.format=jsonl" \
  --set "dataset.path=${ALPHAAPOLLO_LIBERO_DATASET}/public/test.jsonl" \
  --set "dataset.task_payload_path=${ALPHAAPOLLO_LIBERO_DATASET}/private/test.jsonl"
```

For Agentic evaluation, also point the reasoning Runtime at an
OpenAI-compatible model and use a fresh run directory:

```bash
export ALPHAAPOLLO_AGENT_BASE_URL=http://127.0.0.1:8001/v1
export ALPHAAPOLLO_AGENT_API_KEY=EMPTY
export ALPHAAPOLLO_AGENT_MODEL=served-model
export ALPHAAPOLLO_ROBOTICS_RUN_DIR=/absolute/path/to/run/agentic

python -m alphaapollo.workflows.robotics \
  --config examples/robotics/configs/runs/libero_openpi_pi05_agentic.yaml \
  --set 'execution.coverage.tasks=["libero_spatial:3:pick_up_the_black_bowl_on_the_cookie_box_and_place_it_on_the_plate"]' \
  --set 'environment.options.backend.options.record_dir=/absolute/path/to/record/agentic'
```

For a JSONL build, use the same three dataset overrides on the Agentic leaf:

```bash
python -m alphaapollo.workflows.robotics \
  --config examples/robotics/configs/runs/libero_openpi_pi05_agentic.yaml \
  --set "dataset.format=jsonl" \
  --set "dataset.path=${ALPHAAPOLLO_LIBERO_DATASET}/public/test.jsonl" \
  --set "dataset.task_payload_path=${ALPHAAPOLLO_LIBERO_DATASET}/private/test.jsonl"
```

### Workflow configuration

The default Agent Workflow has one node and preserves the existing single-Agent
contract: `finish` ends the attempt, prompts and grants come from the existing
recipe, and runtime/Agent budgets keep their existing meanings. Multi-stage
execution is an explicit configuration choice; its stage and shared-budget
semantics are described below. Both configurations use the same shared executor.

`libero_openpi_pi05_workflow.yaml` uses the same prepared dataset, OpenPI
deployment and model environment variables as the native Agent example above.
Run it through the canonical CLI, with fresh output and recording directories:

```bash
export ALPHAAPOLLO_ROBOTICS_RUN_DIR=/absolute/path/to/run/workflow
export ALPHAAPOLLO_ROBOTICS_ARTIFACT_ROOT=/absolute/path/to/run/workflow-artifacts

python -m alphaapollo.workflows.robotics \
  --config examples/robotics/configs/runs/libero_openpi_pi05_workflow.yaml \
  --set 'execution.coverage.tasks=["libero_spatial:3:pick_up_the_black_bowl_on_the_cookie_box_and_place_it_on_the_plate"]' \
  --set 'environment.options.backend.options.record_dir=/absolute/path/to/record/workflow'
```

The opt-in topology is defined in
[`plan_execute_review.yaml`](../../alphaapollo/configs/robotics/preset/plan_execute_review.yaml):

```mermaid
flowchart LR
    plan --> execute --> review
    review -->|passed| summarize
    review -->|not_passed, at most twice| revise
    revise --> execute
    review -->|retry limit reached| summarize
```

The reviewer decides whether public evidence warrants voluntarily stopping this
attempt. Its `pass` means stop, and its `fail` or `inconclusive` asks for another
bounded execution phase. These are method decisions: they do not establish
benchmark success. The example enables `verifiers.phase_reviewer.options.stop_review`
so a Robotics adapter checks the parsed `details.stop_reason` before a pass can
reach the graph. `completed` requires the controller's success signal;
`budget_exhausted` requires `budget_kind: policy_steps` and zero remaining policy
actions. `unrecoverable` requires explicit observed evidence and a reason another
phase cannot recover, but remains a fallible model judgment, not certification.
Missing or contradictory reasons cannot authorize a stop. Raw model output,
controller state and the applied guard remain in the verification evidence.

The model receives `max_episode_steps`, `episode_steps_used`, and `remaining_steps`
from the existing episode counters; settling steps are excluded. `max_turns` and
`remaining_calls` describe the RobotEnvironment structured-call budget, not the
Workflow's total Environment interactions or a per-stage model turn cap. Unknown
limits remain null. These trusted counters outrank an Agent's textual audit.

The option is Robotics-specific and defaults off. Ordinary Agent verifiers,
including plan-approval verifiers, keep their existing meaning; shared Math/Bio
verifiers and Workflow verdict routing are unchanged. This follows their existing
separation of proposals from execution evidence and acceptance rules. The example
demonstrates orchestration and makes no claim that this strategy improves the
existing Agent baseline.

All roles use the native `robot_agent` runtime; each role declares its own prompt
and tools. The runtime's shared `tools` list is empty: runtime grants are added
to each role's grant, so a shared actuator grant would also reach the planner
and reviewer. Planner, reviewer, reviser and summarizer have an empty tool grant and
finish on a text response. The executor receives `vla_act` and `finish`.
An accepted `finish` ends only its stage. Its validated `summary` becomes the
stage output even when the response includes other text; the original response
remains in the trajectory. It neither resets the simulator nor turns an Agent's
status claim into the oracle's answer. VLA calls retain the original benchmark
instruction verbatim; planning text is separate context.

| Setting | Meaning in this example |
| --- | --- |
| `driver.options.max_turns: 60` | Total Environment interactions for the whole Episode, including planning submissions, rejected calls, retries and AgentVerifier submissions. Native runtimes step once per generation; external runtimes step once per bridged action or final submission. |
| `runtimes.robot_agent.options.max_turns: 7` | Maximum generations for one stage invocation. Reaching it permits the graph to continue if the Episode and total budget remain live. |
| `transitions[].max_iterations: 2` | At most two traversals of the review-to-revise retry edge. |
| Profile `policy_horizon` | Total executed simulator actions across all stages; the controller remains its authority. |

The simulator is reset and settled once. Stages share the latest public
observation, the Episode's bounded image-observation history, VLA provider and
cumulative action budget. Each Runtime invocation starts its own conversation;
templates pass stage outputs through `{previous_output}` or `{candidate}` and
verifier feedback through `{feedback}`. Native success, exhausted Episode
budgets or fatal errors stop scheduling further stages, even before the
configured summary node. The controller decides the final Episode result.

To customize the graph, copy the topology preset and set `workflow` in the run
recipe to its path, or provide an inline `workflow` mapping. Roles own runtime
selection and prompts, so omit `driver.options.runtime` and
`driver.options.system_prompt` when `workflow` is configured. Keep an explicit
positive `driver.options.max_turns`. Keep runtime `tools: []` when grants should
be role-specific. Each stage enforces its effective grant, including the local
`inspect_image`, `review_history` and `finish` tools.

Roles may use native `alphaapollo` or existing `external` runtimes, including a
mixture in one graph. External evaluation remains diagnostic. To use Codex for
the example, change the runtime defaults entry to
`/shared/runtime@runtimes.robot_agent: external` and replace the entire `robot_agent`
runtime block with:

```yaml
robot_agent:
  type: external
  options:
    agent: codex
    model: ${oc.env:ALPHAAPOLLO_AGENT_MODEL}
    tools: []
    post_termination_grace_s: 30
    session:
      model: ${oc.env:ALPHAAPOLLO_AGENT_MODEL}
      timeout_s: 900
      sandbox: read-only
```

The installed external Agent owns its model connection and internal loop.
Its session timeout and other configured limits remain in effect. The shared
`max_turns` prevents further Environment interactions after exhaustion; it
cannot cap model calls hidden inside an external process. Evidence records
`usage.environment_turns` separately from the reconstructed trajectory's
`usage.agent_turns`. One external generation may dispatch several tools.

An `ensemble` runs replicas sequentially with separate simulators, resets,
budgets, resources and persisted Episode results. Add this to the topology:

```yaml
ensemble:
  replicas: 3
  strategy: majority_vote
  selection_key: exact_text
```

It uses the shared `first` or `majority_vote`
output-selection policy, with `exact_text` or `declared_answer` keys. Selection
does not use the benchmark oracle and does not combine actions across replicas.
All replica results remain available; the ensemble is a diagnostic method with
its total execution cost recorded separately from ordinary single-run scores.
An invalid replica fails the run. Empty answers and non-passing verifier outputs
abstain from majority voting; no eligible answer fails selection. The root
`ensemble.json` indexes all attempted replicas, including a failed replica, and
the root `report.json` summarizes selection and total attempts/actions. Each
`replicas/<index>/` directory retains its own `run_manifest.json`, report and
`episodes/*/{result,episode}.json`. Inspect these child runs using the ordinary
Episode evidence checks. Existing real-evaluation resume restrictions still apply.

Workflow memory supports the existing `robotics` and `unified` adapters and
working/persistent stores. A completed Episode contributes memory only after the
controller judges it valid and the evaluator persists it; stage `finish` never
creates an invented success or failure. For working memory, add this to the run
recipe:

```yaml
memory:
  mode: working
  adapter: robotics
```

`cross_run` requires a persistent store. As in main, enabling it deliberately
shares same-task memory across runs and ensemble replicas: later replicas may
recall earlier outcomes. Without it, replica memory is isolated by run identity.
Formal runs still reject memory.
The Direct and default single-Agent configurations retain `workflow: null`.
For Agent runs this selects the normalized single-node Workflow; for Direct VLA
it selects the unchanged direct-policy method. The GPT-6 Codex recipe below
runs its existing two-tool review and episode-history contract in that default
Agent node. Managed RoboDojo also retains its default single-node restriction;
explicit graphs remain unsupported there.

`run_libero.sh` selects its existing Direct/native-Agent/Codex/Pi leaves; all of
its Agent selections use the default single-node Workflow. It does not accept
an arbitrary graph configuration; use the CLI command above for the multi-stage
leaf.
The same three JSONL dataset overrides and `local`/`remote` deployment selection
described above also apply. Evidence contains the ordered stage invocations and
their boundaries alongside the Episode trajectory and action ledger.

### External single-Agent runtimes

The diagnostic recipes schedule one episode. Codex uses a persistent app-server
thread with `vla_act` and `control_arm`; GPT-6 selects the reviewed-proposal
contract described in [GPT arm control](GPT_ARM_CONTROL.md). Pi retains its
CLI adapter, Apollo MCP bridge, and `vla_act` / `finish` grants.

```bash
export ALPHAAPOLLO_AGENT_MODEL=<model-supported-by-your-CLI>
export ALPHAAPOLLO_ROBOTICS_RUN_DIR=/absolute/path/to/run/codex
./examples/robotics/run_libero.sh --driver agent --agent-runtime codex

export ALPHAAPOLLO_PI_PROVIDER=<pi-provider>
export ALPHAAPOLLO_ROBOTICS_RUN_DIR=/absolute/path/to/run/pi
./examples/robotics/run_libero.sh --driver agent --agent-runtime pi
```

Install the normal `codex` or `pi` executable and configure its authentication;
the Python environment also needs the `mcp` extra. Both recipes specify the
model explicitly. Pi additionally specifies its provider, including
`openai-codex`. The Codex recipe uses a fresh `workspace-write` workspace for each
episode and verifies its effective model and reasoning effort. The model comes
from `ALPHAAPOLLO_AGENT_MODEL` (the YAML fallback is `gpt-6-astra`). The older
`agent: codex` CLI adapter remains available to explicitly configured callers.

The Environment supplies the tool schemas, initial images, and tool-result
images. Codex receives them through its persistent thread and saves supplied
observations for same-episode recall. Pi receives them through the shared
extension and keeps the newest two image-bearing messages. Environment
termination ends the external session through its runtime's cleanup path.
Codex native tools may remain available: their events are recorded separately
from robot transitions. These recipes do not guarantee filesystem read
isolation or an identical tool surface across agents.

`--tools` and `--perception-*` remain fixed for the minimal external-agent shell
recipes. Use a Workflow YAML to select additional Apollo tools and their
required perception provider. The old #374 configured-default Pi contract is
still available as `libero_openpi_pi05_pi_configured_default.yaml`; it retains
its original provider, workspace, and single-episode restrictions.

Use fresh, different run and record directories for Direct and Agentic. Both
shipped configurations select the managed `local` deployment, so each run
launches and stops its own OpenPI process. Do not run
`serve_openpi_server.sh` at the same time; that manual launcher is for the GPU
smoke test or a copied configuration that selects `remote` deployment.

### `run_libero.sh`

`run_libero.sh` composes the same command from the operator-owned inputs above
and refuses to start until each one is present, so a missing dataset build or a
reused run directory fails immediately instead of after the OpenPI handshake.
It adds no evaluation semantics: the Profile still owns benchmark rules and the
controller still owns the Episode.

The shell locates the adjacent `run_libero.py` and forwards its arguments.
That standard-library-only entry locates this checkout and the adjacent
`configs/runs` recipes itself, then constructs overrides for
`python -m alphaapollo.workflows.robotics`. The Robotics CLI owns complete
configuration validation, resource construction, evaluation, and result semantics.
Run the resulting command inside the matching harness image. Dry-run loads no
optional Workflow/model dependencies and writes no temporary configuration.
You can also invoke
`python examples/robotics/run_libero.py` directly with the same options.

```bash
./examples/robotics/run_libero.sh --help
./examples/robotics/run_libero.sh --dry-run     # print the command, run nothing

# Agentic (the default), restricted to one coverage task
./examples/robotics/run_libero.sh \
  --task libero_spatial:3:pick_up_the_black_bowl_on_the_cookie_box_and_place_it_on_the_plate

# Direct, against a server already listening on 127.0.0.1:8000
./examples/robotics/run_libero.sh --driver direct --openpi remote

# Pi with an explicit provider/model
./examples/robotics/run_libero.sh --driver agent --agent-runtime pi
```

`--openpi remote` generates an exclusively owned temporary external-deployment
leaf beside the selected run recipe and removes it when the run ends, including
a failed or interrupted Workflow. Concurrent launches never share this file.
`--dataset-format jsonl` adds the three dataset overrides shown above. The API key is read from `ALPHAAPOLLO_AGENT_API_KEY`
rather than an option, so its value never reaches `argv` on a shared host.

`--tools` selects what the Agent may reach. `vla_act` and `finish` are
mandatory and are added when omitted; the primitives and `view_env_state` need
nothing further, while `segment` and `detect_objects` need a perception
service:

```bash
# Start SAM3 first; see the perception tier below
./examples/robotics/run_libero.sh \
  --tools view_env_state,segment,detect_objects \
  --perception-endpoint http://127.0.0.1:8003/mcp \
  --perception-model facebook/sam3
```

Perception is a capability of the Agent method, not a shared evaluation
service — Direct has none — so it is configured on the driver and is off by
default. A matched Direct-vs-Agent comparison should leave it off, since it
widens the method difference beyond the prompt.

`--perception-model` is required with `--perception-endpoint`. It is the public
model identity recorded in the run manifest, not an attestation derived from
the served weights. `--perception-provider` similarly records the operator's
public service name and defaults to `sam3`; provide both explicitly when a more
specific identity such as `sam3-hf` is needed.

### Against an OpenPI server you already run

The managed deployment launches the server from *this* checkout and refuses a
virtual environment whose `openpi` resolves anywhere else, so a venv built by
another checkout's `setup_openpi_server.sh` cannot be reused: the launched
server exits on its source-provenance check before readiness. When a suitable
server is already running — or when its environment belongs to a different
checkout — copy the leaf and select the external lifecycle instead. Only the
deployment changes; the evaluator, driver, and Agent paths are identical.

```bash
sed 's|@deployment: local|@deployment: remote|' \
  examples/robotics/configs/runs/libero_openpi_pi05_agentic.yaml \
  > examples/robotics/configs/runs/local_agentic.yaml

cat >> examples/robotics/configs/runs/local_agentic.yaml <<'YAML'

deployment:
  options:
    host: 127.0.0.1
    port: 8000
    expected:
      checkpoint_identity: <the label that server publishes>
YAML

python -m alphaapollo.workflows.robotics \
  --config examples/robotics/configs/runs/local_agentic.yaml
```

`checkpoint_identity` must equal the `--checkpoint-identity` the running server
was started with. The client compares the two exactly and refuses the handshake
on any difference, which is the intended failure: it is the only thing standing
between a run and a silently different checkpoint.

A finished diagnostic writes `report.md`, `report.json`, `run_manifest.json`,
and one directory per episode under the run directory. A successful episode
reads `DIAGNOSTIC_COMPLETE` with `termination_reason: task_success`, and its
`episode.json` accounts for every action by phase — the Profile's settling
steps plus the policy steps the controller executed.

Both shipped leaves are deliberately `diagnostic`. The current OpenPI server
reports the operator-provided checkpoint label but explicitly reports
`checkpoint_identity_verified: false`; asking for `formal` therefore fails
before the first simulator reset instead of silently downgrading the score.
Every accepted run writes a location- and credential-free `run_manifest.json`
after the OpenPI handshake and before constructing the LIBERO Backend. Real
runs are sequential (`concurrency: 1`), non-resumable, and abort after the first
uncertain OpenPI inference failure.

## Official OpenPI policy server

The Direct VLA policy layer is designed to use Physical Intelligence's official
WebSocket protocol. AlphaApollo pins the matching server source under
`third_party/openpi`, but deliberately keeps its Python 3.11/JAX/CUDA runtime
separate from AlphaApollo's own environment. This is the same process boundary
used for an externally launched model server; the scripts below make its source
and command reproducible from this checkout.

On the GPU host, install `uv`, Git/Git LFS, compiler headers, and the NVIDIA
runtime first. The pinned upstream release supports Ubuntu 22.04 and documents
more than 8 GB of GPU memory for inference. Then run the one-time setup from the
AlphaApollo repository root:

```bash
ALPHAAPOLLO_CORE_CLI_WHEEL=/absolute/path/to/validated/alphacore_cli-0.1.0-py3-none-any.whl \
  ./examples/robotics/services/setup_openpi_server.sh
```

The setup command initializes only the pinned top-level OpenPI submodule and
runs its locked `uv sync --frozen --no-dev`. It then installs only the explicitly
supplied local Core CLI wheel, without dependencies or an index fallback, and
checks the parser contract in that environment. Verify the wheel's SHA256
against the validated combination manifest before setup: the version alone does
not identify a compatible artifact. An already installed, compatible Core CLI
may be retained by omitting `ALPHAAPOLLO_CORE_CLI_WHEEL`; this still requires the
same artifact verification. A missing or incompatible parser fails setup with
an explicit installation instruction. It does not install OpenPI into
AlphaApollo's environment and does not initialize OpenPI's nested ALOHA or
LIBERO evaluator submodules. Set `ALPHAAPOLLO_OPENPI_VENV` to an absolute path
before setup and launch if the default `third_party/openpi/.venv` is unsuitable.
The launcher ignores ambient Python import overrides and verifies in the server
process that `openpi` resolves to this checkout's pinned source before importing
JAX or loading a checkpoint. A custom virtual environment must therefore be
created by this checkout's setup command; an environment containing another
OpenPI installation is rejected.

The harness image already pins the lightweight protocol client. Do not install
the JAX/CUDA server into that image; keep the policy server in its separate
pinned OpenPI environment.

Start the model server in a separate terminal. The foreground process refuses
to load the checkpoint unless JAX reports a GPU, owns the loaded model, and
exits on Ctrl-C:

```bash
export OPENPI_DATA_HOME=/absolute/writable/openpi-cache
./examples/robotics/services/serve_openpi_server.sh \
  --checkpoint gs://openpi-assets/checkpoints/pi05_libero \
  --checkpoint-identity openpi-assets/pi05_libero \
  --host 127.0.0.1 \
  --port 8000
```

The first remote-checkpoint launch downloads the checkpoint and tokenizer into
`OPENPI_DATA_HOME` before the port becomes ready; allow time and disk space for
that download. The launcher supports JAX checkpoints only and rejects converted
PyTorch checkpoints rather than reporting JAX provenance for a different
inference framework. Readiness is available at
`http://127.0.0.1:8000/healthz` once model loading is complete. The WebSocket
handshake reports the verified OpenPI source revision, fixed policy config,
operator-supplied public checkpoint label, inference framework, and actual JAX
backend/devices. It also reports `checkpoint_identity_verified: false` so the
label cannot be mistaken for a content attestation. The real download locator
is not included in the handshake or AlphaApollo's launch summary. Remote URIs
with embedded userinfo, query strings, or fragments are rejected, so use
ambient credentials. A remote URI is not a content fingerprint: formal runs
must use a controlled local snapshot, independently verify its fingerprint,
and record that evidence outside this runtime-only handshake.

From the Python 3.10–3.12 client environment, run the opt-in real GPU smoke. It
waits for `/healthz`, verifies the handshake provenance and GPU, sends exactly
one valid synthetic LIBERO observation, and requires finite floating actions of
shape `(10, 7)` with policy and server timings:

```bash
python examples/robotics/services/smoke_openpi_server.py \
  --host 127.0.0.1 \
  --port 8000 \
  --expected-checkpoint-identity openpi-assets/pi05_libero \
  --ready-timeout-s 1800 \
  --infer-timeout-s 600
```

Inference is never retried. A timeout, CPU-only server, provenance mismatch,
server traceback, malformed action tensor, or NaN/Inf exits non-zero. This is a
manual GPU-host check: ordinary pull-request CI remains checkpoint-free and
tests only source pinning, the lightweight client, and offline launcher/smoke
contracts.

This endpoint is WebSocket OpenPI, not MCP. It is intended for the Direct VLA
policy layer's lightweight client; it cannot be placed directly into a config
that expects an `/mcp` VLA provider. The shared evaluator still owns observation
preparation, calls to the policy, action execution, and result recording. The
launcher only owns the isolated model-serving process.

The launcher binds `127.0.0.1` by default because upstream OpenPI provides no
authentication or TLS. A client on another host requires an explicit bind such
as `--host 0.0.0.0`; expose that port only behind a firewall or on a trusted
private network.

## MCP perception tier: SAM3

Provider bindings can declare text/point and camera support through
`options.capabilities`. See the
[perception capability contract](../../docs/archive/design/robotics-perception-capabilities.md)
for configuration, compatibility defaults, and enforcement. The bundled real
SAM3 service is text-only; a point-capable service can opt in explicitly.

Two services answer the same perception wire contract. They differ in what they
need and in what they can tell you, so they are documented separately. Neither
is started by a launcher script; launch the one you want by hand.

```bash
python -m pip install -e ".[mcp]"
```

### `sam3_server.py` — protocol fixture

A dependency-free fixture: it reads no pixels and always answers with an empty
`items` list, so it exercises the transport and the response shape and nothing
else. It loads no weights and takes no required arguments; `--host` and
`--port` are optional and default to `127.0.0.1:8003`.

```bash
python examples/robotics/services/sam3_server.py
```

Because it never looks at a frame it needs no artifact store, and passing
`--model-path` or `--artifact-root` is an error. Only `--port` has to mirror
the config:

| Flag | Config key it must match | Symptom of a mismatch |
| --- | --- | --- |
| `--port` | the configured perception `endpoint` | the provider cannot connect |

Which key holds that endpoint depends on the route. A robotics evaluation reads
`driver.options.perception`; the `RobotEnvironment` route reads
`environment.options.providers.perception`. Each rejects the other's key.

### `alphaapollo-sam3` — real `facebook/sam3` service

The installed service in
`alphaapollo.domains.robotics.tools.serving.sam3` serves the same
contract through `transformers`. It requires the heavier extra, a model path,
and access to the run's artifact store.

```bash
python -m pip install -e ".[mcp,robotics-services]"

alphaapollo-sam3 \
  --host 127.0.0.1 --port 8003 \
  --model-path /path/to/facebook/sam3 \
  --artifact-root /path/to/run/artifacts \
  --device cuda
```

The module command
`python -m alphaapollo.domains.robotics.tools.serving.sam3` and the
original `python examples/robotics/services/sam3_hf_server.py` command accept
the same arguments. The example is a thin compatibility entry point; the
protocol-only `sam3_server.py` fixture remains in examples. Neither service is
started or stopped by Workflow. See the [serving package documentation](../../alphaapollo/domains/robotics/tools/serving/README.md).

Two flags must mirror the config that selects the provider:

| Flag | Config key it must match | Symptom of a mismatch |
| --- | --- | --- |
| `--port` | the configured perception `endpoint`, as above | the provider cannot connect |
| `--artifact-root` | `environment.options.artifact_root` | `artifact <id> not found under <root>` |

This service runs on the same host as the workflow and reads frames straight
out of the shared artifact store (`root/<digest[:2]>/<digest>`), so
`--artifact-root` and `artifact_root` must resolve to the same directory; run
both sides from the repository root or pass absolute paths on both sides. It
uses each public view's stored-orientation declaration to present SAM3 with the
same upright pixels shown to the planner; returned boxes and centroids are in
that planner-visible frame. Both tools accept `camera` using an existing public
view name (`fixed_camera` by default, `wrist_camera`, or `camera_view_N`). An
unavailable camera or a provider that fails to acknowledge the selected source
image is rejected instead of falling back to another view.

The HF service returns up to ten instances in score order, with `instance_id`
labels on a stored segmentation overlay. The current Agent image for the
selected camera is replaced by this already-upright overlay for that turn;
other views, raw artifacts, and VLA inputs are unchanged. The image count does
not grow. The overlay digest and source digest are recorded in the tool result,
and omitted-instance counts are explicit. The service needs write access to
the shared artifact store as well as read access.

Successful perception results have a separate 8 KiB Agent-text allowance so
the ten-instance SAM3 response can retain per-instance coordinates and grounding
diagnostics alongside its numbered image. Other tools and error fields retain
the shared 1 KiB limit. Pathologically large results still truncate explicitly:
`instances_omitted` counts detections dropped by the service, whereas
`items_truncated` counts instance details omitted from Agent text. Neither count
should be interpreted as the other. The raw trajectory record remains unchanged.

For `segment`, up to 64 distinct foreground pixels per mask are sent internally
to the Episode for depth grounding; sample arrays are removed from Agent text.
At least three valid positive-depth samples are required. The coordinate-wise
median of their world positions and median depth are reported with
`grounding_sample_count`, `grounding_valid_count`, `grounding_method`, current
policy step, timestamp, and any grounding error. These are representative
visible-surface estimates, not object centers or grasp poses. Sampling bounds
work; it does not guarantee correct segmentation or centimeter-level accuracy.
Legacy providers without mask samples retain explicitly labeled
`centroid_pixel` grounding. Restart the SAM3 service with this code to enable
mask sampling and overlays. `detect_objects` uses query-conditioned masks;
its labels echo the query and are not independently recognized categories.

It does not authenticate its callers: keep `--host`
on the loopback interface.
Requested artifact ids are accepted only in the store's own form, a lowercase
64-character sha256 digest, so a request body cannot address a file outside the
root.

## LIBERO backend

The LIBERO backend drives the pinned official simulator inside the harness
image through the shared OpenPI harness adapter from the
prepared task payload (`benchmark`, `environment_version`, `source_revision`,
and the suite/BDDL task spec produced by
`alphadiana.data_preprocess.robotics.prepare_libero`); no environment service
or RPC transport is involved. The host-side preparation reads the packaged
catalog; image verification validates the simulator checkout and import origin.

Formal runs do not fall back to a separately pip-installed LIBERO. If a prepared
row predates the `source_revision` field, rebuild it from the packaged catalog:

```bash
python -m alphacore_cli.evaluation.data_robotics_prepare_libero \
  --suite libero_spatial \
  --output-root ./data
```

The Backend verifies that the prepared `source_revision` equals the actual
runtime checkout revision. `environment_version` is derived from that pin. The evaluator-owned
Profile `simulator_seed` selects the LIBERO Simulator RNG and is independent of
`runtimes.<role>.options.sampling.seed`, which controls model generation only.
Task-stream rows cannot carry per-row seeds. Camera dimensions size the raw
offscreen render; policy-specific orientation, resize, normalization, and other
model transforms belong to the VLA adapter.


### External-agent tool smoke test

To check an installed CLI and model without loading a VLA checkpoint, put its
external runtime `options` (including `agent`, `model`, and `session`) in a local
JSON file, then run:

```bash
ALPHAAPOLLO_ROBOTICS_LIVE_CONFIG=/path/to/local-runtime-options.json \
  python -m pytest -q tests/unit/reasoning/robotics/methods/test_agentic.py::test_live_external_agent_calls_apollo_tools
```

The real CLI/model must call Apollo `vla_act` once and then `finish`. Robot
execution and VLA inference use deterministic fixtures; this verifies tool
integration, not LIBERO policy quality or a GPU benchmark score. Network proxy
settings, if required, belong to the invoking process; keep localhost in
`NO_PROXY` so the Environment bridge remains local.

## RoboCasa harness integration

RoboCasa Direct and Agent evaluation use the official task reset stream through
its harness-backed backend. See [setup and migration](../../docs/guides/environments/robotics-harness.md).
Use the `robocasa365_openpi_pi05_direct.yaml` or
`robocasa365_openpi_pi05_agentic.yaml` run leaf. Existing fixed-scene prepared
datasets must be rebuilt. Evaluation is serial; begin at rollout zero and do
not resume a partially consumed task stream.

## RoboDojo evaluation

The [RoboDojo guide](ROBODOJO.md) describes standard panel preparation and
shared Direct/Agent evaluation using `control_arm` and `vla_act`. Each episode
owns a fresh native worker and Pi0.5 server. Budget-censored short tests are
excluded from success rates; formal benchmark certification remains unsupported.

## Native Direct VLA evaluation

Use Diana as the evaluation entry point and Apollo as the native harness runtime.
See the [migration guide](../../docs/environments/direct-vla-native-harness.md).
The official RoboDojo recipe is [robodojo_official_harness.yaml](configs/runs/robodojo_official_harness.yaml); select matching official metadata and checkpoint separately.

## Shared RoboDojo policy

See [the shared-service guide](../../docs/guides/robodojo-shared-vla.md) for independent serial runs sharing an external VLA.
