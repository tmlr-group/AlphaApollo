# Robotics demo

> Simulator installation now uses harness-managed Podman/Docker images.
> Set `ROBOTICS_TMPDIR` to a data-disk directory and follow
> [the environment guide](../../docs/environments/robotics-harness.md) to build
> and start a worker. Host evaluation connects through remote protocol v2 and
> stays diagnostic. Native backend commands in this document require execution
> inside the matching simulator environment; building an image does not install
> its Python dependencies on the host. Model services remain separate.

For RoboCasa365 with the v24 four-tool Agent and metric-depth segmentation,
see [RoboCasa v24](ROBOCASA_V24.md) and
`configs/runs/robocasa365_openpi_pi05_v24.yaml`.

## Diagnostic tools

Run `python -m examples.robotics.acceptance --help` from the repository root
for run comparisons, performance measurements, planner comparisons, and RoboMME
acceptance reports. This example reads original evidence; it does not replace
canonical scoring. The [harness guide](../../docs/environments/robotics-harness.md#tool-locations)
lists the container, launch, parallel, and merge commands.

## Canonical OpenPI evaluation runs

The run leaves under `configs/runs/` exercise the shared evaluator through its
one canonical CLI:

- `libero_openpi_pi05_direct.yaml` calls OpenPI directly and lets the evaluator
  execute five actions from every native ten-action prediction;
- `libero_openpi_pi05_agentic.yaml` adds an AlphaApollo Agent that can use only
  `vla_act` and `finish`. The Agent attaches to the already-reset Episode and
  cannot reset, close, or step the raw Backend outside the controller ledger;
- `libero_openpi_pi05_workflow.yaml` opts into configurable planning, execution,
  review and bounded retry stages sharing that same Episode. See
  [Workflow configuration](#workflow-configuration) below.

For a single-Agent run, the tool grant is `runtimes.<name>.options.tools`.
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
tools. Tool selection does not change the VLA deployment or benchmark profile,
and the current evaluation composition still requires a compatible OpenPI
deployment even for a grant without `vla_act`. The separately pinned Pi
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

Configuration has three owners. The packaged evaluation Profile owns benchmark
semantics (suite sizes, seeds, camera shape, settling, horizons, and retry
policy). The run leaf owns scope, coverage, dataset selection, method, and
output. `alphaapollo/configs/deployment/openpi/{local,remote}.yaml` owns how the
OpenPI service is reached or launched. Duplicating a Profile-owned field in a
run, deployment, runtime, or Backend config is a preflight error.

The Direct, native Agent and Workflow leaves select the managed `local` deployment. To use an
operator-owned service, copy the desired run leaf and change only its deployment
default from `local` to `remote`, then fill the host, port, and expected public
checkpoint identity in that deployment selection. The external recipe contains
no launcher, checkpoint locator, or shutdown option, so AlphaApollo never owns
or signals that service.

Build the simulator image first; the installer does not create or activate a
host evaluator environment and does not automatically run a real simulator smoke:

```bash
export ROBOTICS_TMPDIR=/your/data/tmp/robotics
bash requirements/install.sh robotics --env libero --root "$ROBOTICS_TMPDIR"
```

Use the manager's explicit `exec` readiness check and `run` worker command from
[the container guide](../../docs/environments/robotics.md). Host rendering
environment variables are not implicitly forwarded into the image. The selected
container runtime owns the simulator's renderer and source configuration.

Prepare one integrity-checked suite **inside** the simulator image. No GPU is
required for this metadata preparation:

```bash
python -m alphaapollo.common.execution.robotics.containers exec \
  --env libero --root "$ROBOTICS_TMPDIR" -- \
  python -m alphaapollo.data_preprocess.robotics.prepare_libero \
    --suite libero_spatial --environment-version libero-runtime-v1 \
    --output-root "$ROBOTICS_TMPDIR/data"
```

The image includes `pyarrow`; add `--format jsonl` if JSONL is preferred. Choose
one preparation format. Both produce the same public/private build-directory
layout. The resulting host-visible build is
`$ROBOTICS_TMPDIR/data/libero_spatial/v1`.

Run the evaluator and planner in their own AlphaApollo environment, with the
lightweight OpenPI protocol client installed as described by that environment's
dependencies. Simulator image builds do not install the evaluator, model client
or JAX service on the host.

For a host run, copy a complete existing recipe and replace its entire
`environment.options.backend` mapping with the existing remote component:

```yaml
environment:
  type: robotics
  options:
    backend:
      type: remote
      options:
        endpoint: http://127.0.0.1:8766
        version: 2
execution:
  scope: diagnostic
```

This is a fragment, not a complete recipe. Keep the copied recipe's profile,
model, grants, dataset and coverage settings unchanged; do not merge native
options such as `record_dir` into the remote backend. The endpoint names a fresh
simulator worker, and its base URL does not include `/call`. Remote host runs
remain diagnostic.

The commands below document the existing native profile and deployment APIs.
Their native-backend options require an appropriately provisioned in-container
evaluator; they are not ready-to-run host remote commands. For host execution,
use the complete remote recipe described above and the host evaluator Python.

Then provide operator-owned locations and the public checkpoint label. The
dataset variable names the concrete build directory containing
`manifest.json`, not the parent output root:

```bash
export ALPHAAPOLLO_LIBERO_DATASET=/absolute/path/to/prepared-data/libero_spatial/v1
export ALPHAAPOLLO_ROBOTICS_ARTIFACT_ROOT=/absolute/path/to/run/artifacts
export ALPHAAPOLLO_OPENPI_CHECKPOINT=gs://openpi-assets/checkpoints/pi05_libero
export ALPHAAPOLLO_OPENPI_CHECKPOINT_IDENTITY=openpi-assets/pi05_libero
export ALPHAAPOLLO_ROBOTICS_RUN_DIR=/absolute/path/to/run/direct

python -m alphaapollo.workflows.main \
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
python -m alphaapollo.workflows.main \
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

python -m alphaapollo.workflows.main \
  --config examples/robotics/configs/runs/libero_openpi_pi05_agentic.yaml \
  --set 'execution.coverage.tasks=["libero_spatial:3:pick_up_the_black_bowl_on_the_cookie_box_and_place_it_on_the_plate"]' \
  --set 'environment.options.backend.options.record_dir=/absolute/path/to/record/agentic'
```

For a JSONL build, use the same three dataset overrides on the Agentic leaf:

```bash
python -m alphaapollo.workflows.main \
  --config examples/robotics/configs/runs/libero_openpi_pi05_agentic.yaml \
  --set "dataset.format=jsonl" \
  --set "dataset.path=${ALPHAAPOLLO_LIBERO_DATASET}/public/test.jsonl" \
  --set "dataset.task_payload_path=${ALPHAAPOLLO_LIBERO_DATASET}/private/test.jsonl"
```

### Workflow configuration

`libero_openpi_pi05_workflow.yaml` uses the same prepared dataset, OpenPI
deployment and model environment variables as the native Agent example above.
Run it through the canonical CLI, with fresh output and recording directories:

```bash
export ALPHAAPOLLO_ROBOTICS_RUN_DIR=/absolute/path/to/run/workflow
export ALPHAAPOLLO_ROBOTICS_ARTIFACT_ROOT=/absolute/path/to/run/workflow-artifacts

python -m alphaapollo.workflows.main \
  --config examples/robotics/configs/runs/libero_openpi_pi05_workflow.yaml \
  --set 'execution.coverage.tasks=["libero_spatial:3:pick_up_the_black_bowl_on_the_cookie_box_and_place_it_on_the_plate"]' \
  --set 'environment.options.backend.options.record_dir=/absolute/path/to/record/workflow'
```

The opt-in topology is defined in
[`plan_execute_review.yaml`](../../alphaapollo/configs/preset/robotics/plan_execute_review.yaml):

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
benchmark success. The example demonstrates orchestration and makes no claim
that this strategy improves the existing Agent baseline.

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
`runtime@runtimes.robot_agent: external` and replace the entire `robot_agent`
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
The existing Direct and single-Agent configurations retain `workflow: null`
and their existing finish, external-runtime and memory behavior.

`run_libero.sh` selects its existing Direct/native-Agent/Codex/Pi leaves and does
not accept an arbitrary Workflow config; use the CLI command above for this leaf.
The same three JSONL dataset overrides and `local`/`remote` deployment selection
described above also apply. Evidence contains the ordered stage invocations and
their boundaries alongside the Episode trajectory and action ledger.

### External single-Agent runtimes

Codex and Pi use the shared external-agent CLI adapters and Apollo MCP bridge.
The diagnostic recipes grant `vla_act` and `finish` and schedule one episode:

```bash
export ALPHAAPOLLO_AGENT_MODEL="<model-supported-by-your-CLI>"
export ALPHAAPOLLO_ROBOTICS_RUN_DIR=/absolute/path/to/run/codex
./examples/robotics/run_libero.sh --driver agent --agent-runtime codex

export ALPHAAPOLLO_PI_PROVIDER="<pi-provider>"
export ALPHAAPOLLO_ROBOTICS_RUN_DIR=/absolute/path/to/run/pi
./examples/robotics/run_libero.sh --driver agent --agent-runtime pi
```

Install the normal `codex` or `pi` executable and configure its authentication;
the Python environment also needs the `mcp` extra. Both recipes specify the
model explicitly. Pi additionally specifies its provider, including
`openai-codex`. Codex defaults to `read-only` and auto-approves only the granted
Apollo MCP tools. To use an operator's existing Codex provider configuration,
set `runtimes.robot_agent.options.session.ignore_user_config=false` in the YAML
or through the Workflow `--set` option. It defaults to true, matching main.

The Environment supplies the tool schemas, initial images, and tool-result
images. Codex receives initial images through `--image`; Pi receives them
through the shared extension and keeps the newest two image-bearing messages.
Environment termination still stops the CLI after its configured grace period.
Codex native tools may remain available: their events are recorded separately
from robot transitions. These recipes do not guarantee filesystem read
isolation or an identical tool surface across agents.

`--tools` and `--perception-*` remain fixed for the minimal external-agent shell
recipes. Use a Workflow YAML to select additional Apollo tools and their
required perception provider. The old #374 configured-default Pi contract is
still available as `libero_openpi_pi05_pi_configured_default.yaml`; it retains
its original provider, workspace, and single-episode restrictions.

Use fresh, different run and record directories for Direct and Agentic. Both
shipped configurations select the managed `local` deployment, so each Workflow
launches and stops its own OpenPI process. Do not run
`serve_openpi_server.sh` at the same time; that manual launcher is for the GPU
smoke test or a copied configuration that selects `remote` deployment.

### `run_libero.sh`

`run_libero.sh` composes the same command from the operator-owned inputs above
and refuses to start until each one is present, so a missing dataset build or a
reused run directory fails immediately instead of after the OpenPI handshake.
It adds no evaluation semantics: the Profile still owns benchmark rules and the
controller still owns the Episode.

The script defaults to `--simulator remote --adapter harness`, using the container worker at
`http://127.0.0.1:8080` with protocol v2. Start a LIBERO worker through
`python -m alphaapollo.common.execution.robotics.containers run --env libero --root "$CONTAINER_ROOT" --gpu "$SIMULATOR_GPU" --port 8080 --artifacts "$CONTAINER_ROOT/artifacts"`
in another terminal after building its image. If `run --port` publishes another
host port, pass that port with `--simulator-endpoint` below. The simulator and
OpenPI are separate services: `--openpi local|remote` controls only the model.
The LIBERO worker defaults to the domain `LiberoBackend` thin adapter in
`backends/libero/__init__.py`, which calls upstream `LIBEROBenchmark`. The shell selects diagnostic profile `harness_pi05_libero_v1`
with episode-scoped simulator seeds, and verifies the remote worker advertises
the harness adapter. All benchmarks use their own harness adapters. LIBERO
geometry uses worker `--depth`; recording uses `--record-dir` under the container
root's `outputs`. `--seed-scope task_environment --gripper-rule continuous`
retains older seed/action choices when required by the evaluation profile.
RoboCasa Direct and Agent recipes share the official OpenPI task-stream
protocol with optional depth/geometry. CALVIN still needs compatible composition; see [protocol boundaries](../../docs/environments/robotics-harness.md#robocasa-and-calvin-protocol-boundaries).

```bash
./examples/robotics/run_libero.sh --help
./examples/robotics/run_libero.sh --dry-run     # print the command, run nothing

# Agentic (the default), restricted to one coverage task
./examples/robotics/run_libero.sh \
  --task libero_spatial:3:pick_up_the_black_bowl_on_the_cookie_box_and_place_it_on_the_plate

# Direct, with external OpenPI and the container simulator
./examples/robotics/run_libero.sh --driver direct --openpi remote \
  --simulator-endpoint http://127.0.0.1:8080

# In-process harness adapter in an interpreter with simulator dependencies
./examples/robotics/run_libero.sh --simulator local --record-dir /data/run/video

# Pi with an explicit provider/model
./examples/robotics/run_libero.sh --driver agent --agent-runtime pi
```

The launcher's `--record-dir` requires `--simulator local`. Configure remote
recording when starting the worker with `containers run --record-dir`. `--simulator-endpoint` requires the remote simulator.

`--openpi remote` generates a unique external-deployment leaf under `TMPDIR`,
or under `ALPHAAPOLLO_ROBOTICS_ARTIFACT_ROOT/launcher` when `TMPDIR` is unset,
and removes it when the run ends. Choose storage outside `/tmp`. Concurrent
launches have separate configuration files and still require separate simulator
and model endpoints and fresh output directories. The Python evaluator must be
installed, while simulator dependencies stay in the container.
`--dataset-format jsonl` adds the three dataset
overrides shown above. The API key is read from `ALPHAAPOLLO_AGENT_API_KEY`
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

python -m alphaapollo.workflows.main \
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
./examples/robotics/services/setup_openpi_server.sh
```

The setup command initializes only the pinned top-level OpenPI submodule and
runs its locked `uv sync --frozen --no-dev`. It does not install OpenPI into
AlphaApollo's environment and does not initialize OpenPI's nested ALOHA or
LIBERO evaluator submodules. Set `ALPHAAPOLLO_OPENPI_VENV` to an absolute path
before setup and launch if the default `third_party/openpi/.venv` is unsuitable.
The launcher ignores ambient Python import overrides and verifies in the server
process that `openpi` resolves to this checkout's pinned source before importing
JAX or loading a checkpoint. A custom virtual environment must therefore be
created by this checkout's setup command; an environment containing another
OpenPI installation is rejected.

Use your separately provisioned AlphaApollo evaluator/client environment for
the smoke client and workflow. It needs the compatible lightweight
`openpi-client` and NumPy dependencies. The simulator container installer does
not install this host environment. Keep the JAX/CUDA server in the independent
OpenPI environment created by the setup script above.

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

### One persistent server for parallel workers

For the pinned JAX `pi05_libero` policy, enable dynamic batching when starting
one model process:

```bash
./examples/robotics/services/serve_openpi_server.sh \
  --checkpoint gs://openpi-assets/checkpoints/pi05_libero \
  --checkpoint-identity openpi-assets/pi05_libero \
  --port 8000 --batch-size 2 --max-wait-ms 5 --queue-size 64
```

Use the same model host and port in each worker configuration and set
`deployment.options.shared: true`. Keep each worker's simulator endpoint and
artifact directory separate. The parallel launcher verifies the server's
batching capability before starting workers; a legacy server cannot opt in
through configuration alone. See [shared-server configuration](../../docs/environments/robotics-harness.md).

Each connection has its own random-number state and one outstanding request.
The server combines ready requests into one model call, then returns the
original `(10, 7)` action chunk to each caller. Independent random streams do
not guarantee identical floating-point results across batch sizes; simulator
trajectories can differ. This remains diagnostic evaluation. A full batch runs immediately;
a partial batch waits at most `--max-wait-ms` after enqueueing when the model
is available. Requests also wait while a previous model call is running. The
bounded queue rejects overload rather than retrying actions. `/stats` reports
actual batch sizes, counters, and the latest 256 result records; `/healthz`
stays responsive during inference.

The process remains alive after evaluations finish and can serve subsequent
Direct or Agent jobs without reloading weights. Stop it with `SIGTERM` when it
is no longer needed; an active model call drains before shutdown. This mode
currently supports `pi05_libero` only. RoboMME history-based sessions still
require separate endpoints. The simulator containers remain managed by the
pinned VLA evaluation harness integration.

## MCP perception tier: SAM3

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

### `sam3_hf_server.py` — real `facebook/sam3` service

Serves the same contract from a real checkout through `transformers`, so it
requires the heavier extra, a model path, and access to the run's artifact
store.

```bash
python -m pip install -e ".[mcp,robotics-services]"

python examples/robotics/services/sam3_hf_server.py \
  --host 127.0.0.1 --port 8003 \
  --model-path /path/to/facebook/sam3 \
  --artifact-root /path/to/run/artifacts \
  --device cuda
```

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

## Benchmark backends

Public `backends/libero/` and `robocasa/` packages, plus `liberopro.py`,
`robomme.py` and `calvin.py`, translate the RobotBackend contract to each
benchmark's actual pinned upstream adapter. `harness.py` handles shared source
loading and session lifecycle and preserves the legacy `HarnessBackend` alias.
Public imports from `backends.libero` and `backends.robocasa` stay unchanged.

Within `libero/`, `episode.py` owns episode adaptation, `observation.py` owns
observations and geometry, `runtime.py` owns source checks and simulator
construction, and `tasks.py` owns task validation. `liberopro.py` reuses these
modules. Within `robocasa/`, `backend.py` owns the adapter, `benchmark.py`
specializes the upstream OpenPI lifecycle, and `scene.py` owns source checks and geometry.
The worker's `--backend` selects the domain and `--adapter` defaults to
`harness`. The container manager maps `--env` to the domain automatically.

LIBERO's default harness bridge uses episode-scoped seeds, preserves raw
frames for model preprocessing, and records upstream gripper sign mapping.
AlphaApollo owns settling and episode evidence. This diagnostic bridge
explicitly leaves simulator/assets certification unverified.

Prepared-task/source checks remain in the per-benchmark adapters and domain
helpers; image construction alone does not replace reset-time provenance checks.
For example, rebuild a legacy LIBERO prepared dataset in the matching image:

```bash
python -m alphaapollo.common.execution.robotics.containers exec \
  --env libero --root "$ROBOTICS_TMPDIR" -- \
  python -m alphaapollo.data_preprocess.robotics.prepare_libero \
    --suite libero_spatial --environment-version libero-runtime-v1 \
    --output-root "$ROBOTICS_TMPDIR/data"
```

RoboCasa offers `robocasa365_openpi_pi05_direct.yaml` and
`robocasa365_openpi_pi05_agentic.yaml`. Both select
`robotics/robocasa/robocasa365_v1`: 50 consecutive resets per task, seed 7,
zero settling, five actions per inference, and first-success termination.
Regenerate legacy frozen-scene data with `prepare_robocasa`; the new catalog
contains one row per task and requires no GPU to prepare. Use
`parallel` to distribute whole tasks while preserving their reset order.
See [the protocol and migration guide](../../docs/environments/robotics-harness.md#robocasa-and-calvin-protocol-boundaries).
CALVIN has no matching AlphaApollo VLA adapter or complete profile yet.

### External-agent tool smoke test

To check an installed CLI and model without loading a VLA checkpoint, put its
external runtime `options` (including `agent`, `model`, and `session`) in a local
JSON file, then run:

```bash
ALPHAAPOLLO_ROBOTICS_LIVE_CONFIG=/path/to/local-runtime-options.json \
  python -m pytest -q tests/reasoning/robotics/methods/test_agentic.py::test_live_external_agent_calls_apollo_tools
```

The real CLI/model must call Apollo `vla_act` once and then `finish`. Robot
execution and VLA inference use deterministic fixtures; this verifies tool
integration, not LIBERO policy quality or a GPU benchmark score. Network proxy
settings, if required, belong to the invoking process; keep localhost in
`NO_PROXY` so the Environment bridge remains local.
