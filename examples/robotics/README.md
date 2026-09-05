# Robotics demo

## Canonical OpenPI evaluation runs

The five leaves under `configs/runs/` exercise the shared evaluator through its
one canonical CLI:

- `libero_openpi_pi05_direct.yaml` calls OpenPI directly and lets the evaluator
  execute five actions from every native ten-action prediction;
- `libero_openpi_pi05_agentic.yaml` adds an AlphaApollo Agent that can use only
  `vla_act` and `finish`. The Agent attaches to the already-reset Episode and
  cannot reset, close, or step the raw Backend outside the controller ledger;
- `libero_openpi_pi05_codex_agentic.yaml` is the closed #421 native-Codex
  API-key condition: a reviewed MCP-only app-server release, exactly nine robot
  tools, and the fixed SAM3 provider;
- `libero_openpi_pi05_codex_agentic_subscription.yaml` is the same reviewed
  condition with explicit host-owned ChatGPT subscription auth; and
- `libero_openpi_pi05_pi_agentic.yaml` is the separate #374 Pi
  configured-default diagnostic.

The Agent's tool grant is `runtimes.<name>.options.tools`. The configurable
AlphaApollo leaf grants `[vla_act, finish]`; an evaluation Agent may additionally be granted
`move_to`, `set_gripper`, `retreat`, `rotate_wrist`, `view_env_state`,
`segment`, and `detect_objects`. `vla_act` and `finish` are mandatory — the run
measures a policy, and the method needs a typed STOP. Note that the primitives
execute through the same controller ledger as `vla_act`, so their steps count
against the Profile's `policy_horizon`; `view_env_state` is read-only and
consumes no step.

`segment` and `detect_objects` additionally need a perception provider, which
is configured as `driver.options.perception` because perception is a capability
of the Agent method rather than a shared evaluation service — Direct has none.
Granting either without a provider, or configuring a provider without granting
either, is a preflight error rather than a mid-Episode failure or a service
nobody can reach. Because it widens the method difference beyond the prompt, a
matched Direct-vs-Agent comparison should leave perception out of the grant.

The depth-based inspection tools (`view_camera_meta`, `back_project`) remain
rejected: the controller's attach-only Backend view does not expose the
inspection capability they need.

Configuration has three owners. The packaged evaluation Profile owns benchmark
semantics (suite sizes, seeds, camera shape, settling, horizons, and retry
policy). The run leaf owns scope, coverage, dataset selection, method, and
output. `alphaapollo/configs/deployment/openpi/{local,remote}.yaml` owns how the
OpenPI service is reached or launched. Duplicating a Profile-owned field in a
run, deployment, runtime, or Backend config is a preflight error.

All five leaves select the managed `local` deployment. To use an
operator-owned service, copy the desired run leaf and change only its deployment
default from `local` to `remote`, then fill the host, port, and expected public
checkpoint identity in that deployment selection. The external recipe contains
no launcher, checkpoint locator, or shutdown option, so AlphaApollo never owns
or signals that service.

From the repository root, select the rendering backend before installation;
the installer finishes with a real LIBERO simulator smoke. For OSMesa:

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

Then install and activate the locked evaluator environment:

```bash
bash requirements/install.sh robotics --env libero
source .venv-robotics/bin/activate
export LIBERO_CONFIG_PATH="$PWD/.venv-robotics/libero"
```

The installer initializes the pinned LIBERO and OpenPI client sources, writes
the venv-local LIBERO configuration, and installs the AlphaApollo data stack,
CPU-only Torch 2.5.1, and the lightweight OpenPI client. It does not download
demonstrations or checkpoints. No `PYTHONPATH`, home-directory LIBERO config,
or separate OpenPI client install is needed.

Prepare one integrity-checked suite build first. The default Parquet build is:

```bash
python -m alphaapollo.data_preprocess.robotics.prepare_libero \
  --suite libero_spatial \
  --environment-version libero-runtime-v1 \
  --output-root /absolute/path/to/prepared-data
```

The locked Robotics evaluator includes `pyarrow`. For a custom evaluator
environment without it, choose a JSONL build instead:

```bash
python -m alphaapollo.data_preprocess.robotics.prepare_libero \
  --suite libero_spatial \
  --environment-version libero-runtime-v1 \
  --format jsonl \
  --output-root /absolute/path/to/prepared-data
```

Choose one preparation command, not both. They produce the same build-directory
shape; only the public/private file suffix and manifest format differ.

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

### Reviewed native Codex condition (#421)

`libero_openpi_pi05_codex_agentic.yaml` is a closed evaluation condition, not
the portable `codex exec` adapter. It starts the reviewed native
`codex app-server` protocol through three release artifacts: Codex itself, a
minimal MCP/Responses relay, and a supervisor. The release manifest pins the
upstream repository, version, revision, and source digest; the MCP-only patch
identity and digest; the final AlphaApollo revision and reviewed entrypoint
source digests; the StaticX source, sealed-FD patch, and patched-wheel
identities; the Linux platform; every artifact's digest, mode, and sandbox
path; and the version/user-agent identities expected during the live
app-server handshake. Only manifest schema v2 has this complete source chain;
v1 is rejected. A mismatch fails before OpenPI or the robot Backend can start.

The condition has exactly these tools, in this order:

```text
vla_act, set_gripper, retreat, move_to, rotate_wrist, view_env_state,
segment, detect_objects, finish
```

`segment` and `detect_objects` use the fixed `sam3-hf` /
`facebook/sam3` perception identity. The run script therefore rejects
`--tools` and every `--perception-*` option with `--agent-runtime codex` rather
than creating a similar but unreviewed method. Only the SAM3 service address is
operator-owned, through `ALPHAAPOLLO_PERCEPTION_ENDPOINT`.

Provider access also stays outside the agent sandbox. Codex sends its unchanged
streaming Responses request to a sandbox-loopback relay; an authenticated
per-Episode Unix socket carries it to the transparent host proxy, which
enforces the fixed model and tool schema and never retries. `session.auth_mode`
is required and accepts exactly `api_key` or `subscription`; there is no
defaulting or fallback between them. `chatgptAuthTokens` is the internal App
Server protocol name, not a third public mode.

The API-key leaf uses the host-selected Responses base URL and host-only
`CODEX_API_KEY`. The subscription leaf instead uses this closed mapping:

```yaml
session:
  profile: mcp-only-app-server-v1
  auth_mode: subscription
  timeout_s: 900
  reasoning_effort: low
  release_manifest: ${oc.env:ALPHAAPOLLO_CODEX_RELEASE_MANIFEST}
  release_root: ${oc.env:ALPHAAPOLLO_CODEX_RELEASE_ROOT}
  provider:
    credential_source: codex_auth_file
    auth_file: ${oc.env:ALPHAAPOLLO_CODEX_AUTH_FILE}
    endpoint_identity: chatgpt-codex-responses-v1
    request_timeout_s: 300
```

`ALPHAAPOLLO_CODEX_AUTH_FILE` must be an absolute path to an explicitly
selected host `auth.json` containing a ChatGPT login. The source requires a
current-user, single-link regular file rather than a symlink, with no group or
world permission bits. It also requires consistent nonempty access-token,
refresh-token, account-id, and ID-token fields. Its immediate parent directory
must belong to the current user and must not be group- or world-writable. Keep
the selected file single-writer for the full Episode: do not run another Codex
or AlphaApollo process that manages the same cache concurrently. The file and
its real account/token values remain host-only: the operator's `~/.codex` is
never mounted or copied into Bubblewrap, and an OS keyring is not an implicit
fallback for this file-source profile.

Subscription traffic has one fixed host destination,
`https://chatgpt.com/backend-api/codex/responses`. App Server sees only a fresh
JWT-shaped task marker and an opaque per-Episode account marker. The relay
discards sandbox-provided `authorization`, `chatgpt-account-id`, and
`x-openai-internal-codex-responses-lite`; the host replaces them with the real
access token, fixed account id, and reviewed Responses-Lite value. FedRAMP
subscription accounts are currently rejected explicitly.

If ChatGPT returns 401, the host may satisfy App Server's refresh request only
with a rotated token for the same real account. The built-in source first adopts
an external atomic rotation; otherwise it performs Codex's fixed host-only OAuth
refresh, validates the result, atomically replaces the selected file, and
reloads it before answering App Server. An unchanged token, account drift,
malformed file, timeout, refresh failure, or second 401 fails the turn and
Episode before any further robot action. The replacement prevents partial
reads under the single-writer contract; it is not cross-process compare-and-swap.
Subscription mode never falls back to API-key auth.

The agent runs under Bubblewrap with `network: none`, a cleared environment,
and a new empty home directory at `/home/agent`. The host repository, evaluator
private data, operator home, credentials, and other Episodes are not mounted.
The one writable host-backed mount is the fresh Episode workspace at `/workspace`. Its
authenticated `.alphaapollo-task.sock` is the only MCP route back to the
Runtime-owned Environment, so the app-server can reach the nine reviewed robot
tools without receiving host networking or direct Backend access.

Set the shared evaluator/OpenPI variables above, start the fixed SAM3 service,
and add these Codex API-key host inputs:

```bash
export ALPHAAPOLLO_CODEX_RELEASE_MANIFEST=/absolute/path/to/codex-release.json
export ALPHAAPOLLO_CODEX_RELEASE_ROOT=/absolute/path/to/codex-release
export ALPHAAPOLLO_CODEX_PROVIDER_BASE_URL=http://127.0.0.1:8001/v1
export CODEX_API_KEY=replace-with-provider-credential
export ALPHAAPOLLO_PERCEPTION_ENDPOINT=http://127.0.0.1:8003/mcp
export ALPHAAPOLLO_ROBOTICS_RUN_DIR=/absolute/path/to/run/codex

./examples/robotics/run_libero.sh \
  --driver agent \
  --agent-runtime codex \
  --record-dir /absolute/path/to/record/codex
```

That `run_libero.sh` invocation selects the API-key leaf. To select
`subscription` explicitly, omit `ALPHAAPOLLO_CODEX_PROVIDER_BASE_URL` and
`CODEX_API_KEY`, use a different fresh run/record directory, and select the
subscription leaf through the same launcher:

```bash
export ALPHAAPOLLO_CODEX_RELEASE_MANIFEST=/absolute/path/to/codex-release.json
export ALPHAAPOLLO_CODEX_RELEASE_ROOT=/absolute/path/to/codex-release
export ALPHAAPOLLO_CODEX_AUTH_FILE="$HOME/.codex/auth.json"
export ALPHAAPOLLO_PERCEPTION_ENDPOINT=http://127.0.0.1:8003/mcp
export ALPHAAPOLLO_ROBOTICS_RUN_DIR=/absolute/path/to/run/codex-subscription

./examples/robotics/run_libero.sh \
  --driver agent \
  --agent-runtime codex \
  --codex-auth subscription \
  --record-dir /absolute/path/to/record/codex-subscription
```

The absolute auth-file path is read only by the trusted AlphaApollo process;
the value is not a request to mount the file or its parent directory.

Bubblewrap 0.12.0 or newer is mandatory. On A800, check the selected binary
before the run; the distribution's 0.6.1 binary is intentionally rejected, and
the isolation smoke was completed with a verified 0.12.0 build:

```bash
export ALPHAAPOLLO_BWRAP=/absolute/path/to/reviewed/bwrap  # optional when bwrap is on PATH
"${ALPHAAPOLLO_BWRAP:-bwrap}" --version
```

Install that reviewed binary at a durable operator-owned location; a temporary
experiment build is not a release artifact. The script confirms the selected
binary is executable for a real run, and composition performs the authoritative
Linux/version/isolation preflight. `--dry-run` deliberately does neither, so it
can be used to inspect configuration on a non-Linux workstation.

The required A800 acceptance diagnostics have completed. `api_key` and
`subscription` each produced one valid, successful native Codex + MCP + LIBERO
+ OpenPI + SAM3 Episode with no authentication fallback and complete cleanup.
The subscription run used the reviewed `gpt-5.6-luna`; because the API relay
did not offer Luna, its connectivity-only diagnostic used available
`gpt-5.6-terra` without changing the reviewed configuration or #375's later
scored comparison. Separate fake-credential provider-timeout and operator
`SIGINT` runs proved process-group, socket, workspace, provider-connection,
temporary-path, service, port, and GPU cleanup. Together with the accepted
Codex 0.151.0 release artifacts, these runs satisfy #421's Ready gate for the
native Codex PR.

Issue #374 adds a separate diagnostic leaf for Pi's configured default. It
uses the host `pi` executable, passes no CLI provider, model, or thinking
override, exposes exactly `vla_act` and `finish`, and schedules one Episode:

```bash
export ALPHAAPOLLO_ROBOTICS_RUN_DIR=/absolute/path/to/run/pi-configured-default

./examples/robotics/run_libero.sh \
  --driver agent \
  --agent-runtime pi \
  --record-dir /absolute/path/to/record/pi-configured-default
```

Before OpenPI or LIBERO starts, AlphaApollo asks Pi for its configured state by
RPC in an empty workspace. That state query sends no model request and rejects
an `openai-codex` default. The Episode then starts a fresh host workspace with
Pi discovery disabled and verifies that every assistant `message_end` reports
one non-empty, consistent, non-Codex provider/model pair. The logical
`pi-configured-default` selection is stored in the RunManifest; the provider
and model that actually ran remain Episode trajectory evidence. Provider
requests retain only the newest two image-bearing messages (four LIBERO camera
images: fixed and wrist views from two observations); older pixels are replaced
with a text marker while the full action and observation evidence remains in
the AlphaApollo trajectory.

This route is intentionally fixed: `--tools` and every `--perception-*`
override are rejected with `--agent-runtime pi`; custom, reused, or retained
task workspaces and the Podman launcher are also outside the #374 contract.
The Robotics environment must include AlphaApollo's `mcp` extra because the Pi
extension starts the real MCP bridge inside that environment.

The reviewed Codex migration does not delete the shared Podman launcher or
declare the separate Pi migration complete. Pi's #421 track remains a
transitional consumer until its own reviewed replacement lands; unrelated
Podman-backed external-agent configurations also remain supported. The
host-based #374 diagnostic above is a different, deliberately narrow route.

Use fresh, different run and record directories for Direct and Agentic. All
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

```bash
./examples/robotics/run_libero.sh --help
./examples/robotics/run_libero.sh --dry-run     # print the command, run nothing

# Agentic (the default), restricted to one coverage task
./examples/robotics/run_libero.sh \
  --task libero_spatial:3:pick_up_the_black_bowl_on_the_cookie_box_and_place_it_on_the_plate

# Direct, against a server already listening on 127.0.0.1:8000
./examples/robotics/run_libero.sh --driver direct --openpi remote

# Pi configured-default diagnostic (#374)
./examples/robotics/run_libero.sh --driver agent --agent-runtime pi

# Reviewed native Codex API-key diagnostic (#421)
./examples/robotics/run_libero.sh \
  --driver agent --agent-runtime codex --codex-auth api_key

# Reviewed native Codex subscription diagnostic (#421)
./examples/robotics/run_libero.sh \
  --driver agent --agent-runtime codex --codex-auth subscription
```

`--openpi remote` generates the external-deployment leaf described below and
removes it when the run ends. `--dataset-format jsonl` adds the three dataset
overrides shown above. The configurable AlphaApollo runtime reads its API key
from `ALPHAAPOLLO_AGENT_API_KEY` rather than an option. Codex API-key mode uses
host-only `CODEX_API_KEY`; subscription mode uses the host-only path in
`ALPHAAPOLLO_CODEX_AUTH_FILE`. No credential value reaches `argv` or the
Bubblewrap environment.

For the default AlphaApollo runtime, `--tools` selects what the Agent may reach.
`vla_act` and `finish` are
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

All shipped leaves are deliberately `diagnostic`. The current OpenPI server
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

The Robotics installer above already pins the lightweight protocol client and
NumPy `<2` in the Python 3.11 evaluator environment. Activate that environment
for the smoke client and evaluator; do not install the JAX/CUDA server into it:

```bash
source .venv-robotics/bin/activate
```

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
that planner-visible frame. It does not authenticate its callers: keep `--host`
on the loopback interface.
Requested artifact ids are accepted only in the store's own form, a lowercase
64-character sha256 digest, so a request body cannot address a file outside the
root.

## LIBERO backend

The LIBERO backend opens the pinned official simulator directly from the
prepared task payload (`benchmark`, `environment_version`, `source_revision`,
and the suite/BDDL task spec produced by
`alphaapollo.data_preprocess.robotics.prepare_libero`); no environment service
or RPC transport is involved. The Robotics installer initializes and validates
this checkout before preparing data or running the Backend.

Formal runs do not fall back to a separately pip-installed LIBERO. If a prepared
row predates the `source_revision` field, rebuild it from the pinned checkout:

```bash
python -m alphaapollo.data_preprocess.robotics.prepare_libero \
  --suite libero_spatial \
  --environment-version libero-runtime-v1 \
  --output-root ./data
```

The Backend verifies that the prepared `source_revision` equals the actual
`third_party/libero` Git revision. `environment_version` remains a separate
runtime-compatibility label and is not a Git revision. The evaluator-owned
`environment.options.simulator_seed` selects the LIBERO Simulator RNG and is
independent of `runtimes.<role>.options.sampling.seed`, which controls model
generation only. A prepared row may instead carry `simulator_seed`; conflicting
prepared and configured values are rejected. Camera dimensions size the raw
offscreen render; policy-specific orientation, resize, normalization, and other
model transforms belong to the VLA adapter.
