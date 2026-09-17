# Harness integration and diagnostic parallel evaluation

This integration follows Robotics issue #504. AlphaApollo owns its Agent, tools,
controller, task plan and evidence. The optional upstream dependency is
`allenai/vla-evaluation-harness` at
`5cf77e86884d3efa2a398c55343338dd6701c748`.

## Choose the entrypoint

| Entrypoint | Owner of each episode | Parallel execution |
|---|---|---|
| `python -m alphaapollo.workflows._robotics.harness` | Upstream Direct runner | Unchanged upstream launcher and sharding |
| Default LIBERO container worker and `run_libero.sh` | AlphaApollo Direct or Agent, upstream simulator adapter | One episode per worker |
| Explicit in-process `backend.type: harness` | AlphaApollo Direct or Agent | One episode per worker |
| `python -m alphaapollo.workflows._robotics.parallel` | AlphaApollo Direct or Agent | Independent processes with one config each |
| `python -m alphaapollo.workflows._robotics.merge` | No execution | Strict validation of persisted evidence |

Upstream's shell launcher hardcodes its Direct runner. It has no supported
arbitrary AlphaApollo worker hook at this revision. Its launch machinery is
reused for Direct; a small separate supervisor runs AlphaApollo workers.

## Tool locations

Robotics orchestration follows the ownership split in [#521](https://github.com/tmlr-group/AlphaApollo/issues/521)
and the harness integration in [#504](https://github.com/tmlr-group/AlphaApollo/issues/504).

The five development-only tools have moved; the former top-level module commands
are no longer available. Use these replacements:

| Former module under `alphaapollo.workflows` | Current command |
|---|---|
| `harness` | `python -m alphaapollo.workflows._robotics.harness` |
| `robotics_parallel` | `python -m alphaapollo.workflows._robotics.parallel` |
| `robotics_merge` | `python -m alphaapollo.workflows._robotics.merge` |
| `robotics_env` | `python -m alphaapollo.common.execution.robotics.containers` |
| `robotics_acceptance` | `python -m examples.robotics.acceptance` (from the repository root) |

Arguments and output formats are unchanged. Container installation also supports
`python alphaapollo/common/execution/robotics/containers.py` before the package is
installed. The established `workflows.robotics` API and shared Workflow engine
keep their existing paths.

## Container dependency and temporary files

The official source is pinned as `third_party/vla-evaluation-harness`.
Initialize the submodule. Container builds install it inside the image; the
host evaluator using a remote worker does not need the simulator package.
For the explicit in-process harness route, install it in that interpreter:

```bash
git submodule update --init third_party/vla-evaluation-harness
export HARNESS_CHECKOUT="$PWD/third_party/vla-evaluation-harness"
python -m pip install -e "$HARNESS_CHECKOUT"
export TMPDIR="$ROBOTICS_TMPDIR"
export TMP="$TMPDIR" TEMP="$TMPDIR"
mkdir -p "$TMPDIR"
```

Set `ROBOTICS_TMPDIR` to the operator's data-disk temporary directory before
running these commands. Keep model checkpoints and prepared datasets in their
existing data locations. No dependency is eagerly imported into unrelated
AlphaApollo paths. Installing the Python package alone does not install
simulators, assets, Docker images or model checkpoints.

The interpreter importing the pinned harness must use SQLite 3.38 or newer
(the upstream recording module checks this at import time). Check the selected
interpreter with `python -c "import sqlite3; print(sqlite3.sqlite_version)"`.
If it is older, use a Python runtime linked against a supported SQLite;
installing the harness package does not upgrade the system SQLite library.

All simulator environments now use the single harness container manager:

```bash
bash requirements/install.sh robotics --env libero \
  --engine podman --root "$ROBOTICS_ROOT"
```

The required root is an operator-owned absolute data-disk directory. The manager
provides `build`, `run` and `exec` for LIBERO, LIBERO-Pro, CALVIN, RoboCasa365
and RoboMME. CALVIN includes a thin remote backend, but no matching AlphaApollo VLA adapter
or complete evaluation profile is provided. The manager reuses upstream Dockerfiles with a thin compatibility layer
preserving existing AlphaApollo source pins and Python compatibility. These
are adapted images, not unmodified upstream images. See the
[container guide](robotics.md) for worker startup and explicit readiness checks.
OpenPI and MME model services keep separate runtimes. No simulator setup change
relaxes the existing diagnostic/formal evidence gates.

## Upstream Direct parallel baseline

Supply an upstream config and an exhaustive expected identity list:

```json
[
  {"benchmark": "my_libero_run", "task": "exact upstream task name", "episode": 0}
]
```

`benchmark` is the upstream config name; task names and episode indices must
match its resolved task list. These example labels are placeholders, not a
prevalidated benchmark manifest.

Use the existing container root and a built environment. Put the config, its
relative `extends` files, and expected identities under `$ROBOTICS_ROOT/data`
(or `verify`); put the fresh output under `$ROBOTICS_ROOT/outputs`:

```bash
python -m alphaapollo.workflows._robotics.harness \
  --env libero --engine podman --root "$ROBOTICS_ROOT" --gpu 7 \
  --config "$ROBOTICS_ROOT/data/direct.yaml" \
  --expected "$ROBOTICS_ROOT/data/expected.json" \
  --output-dir "$ROBOTICS_ROOT/outputs/direct" --shards 2
```

This uses `containers`'s validated build receipt, immutable image and cleanup.
It runs the unchanged upstream sharding script inside that image's conda Python
with checkout `/workspace`. Each shard receives `--no-docker`, even if the
upstream config includes `docker.image`; no nested Docker daemon or separate
upstream image is used. The merge command remains unchanged. Omit `--gpu` for
CPU-only execution; real simulator rendering must match the selected image and
upstream config. An optional `--runtime` selects the same OCI runtime as the
container manager and requires `--gpu`.

Paths stay identical inside the container, preserving relative config
inheritance. All referenced assets/configs must be in the container or existing
manager mounts; host-only paths and environment variables are not automatically
forwarded. The model server URL must be reachable from the container; host
`127.0.0.1` is not its loopback. Services remain separately provisioned.
Managed mode rejects `--python`: the image owns its interpreter.

Calls without `--env` retain the original host-native/upstream Docker behavior.
For an already provisioned environment, use `--no-docker` to force native
execution, or omit it to retain upstream selection:

```bash
python -m alphaapollo.workflows._robotics.harness \
  --checkout "$HARNESS_CHECKOUT" --no-docker \
  --config direct.yaml --expected expected.json \
  --output-dir "$ROBOTICS_OUTPUT/direct" --shards 2
```

The CLI defaults to this repository submodule and its audited revision;
`--checkout` and `--revision` are optional overrides for unmanaged execution.
Managed mode requires the image's audited revision. Add `--dry-run` to inspect
the command without starting environments; managed inspection checks the
receipt/image and may create the manager's empty cache/mount directories.

The output directory must be new. The wrapper checks native SQLite records,
merged identities, success values and aggregate scores. Missing/duplicate
episodes, worker errors or native merge failures do not become a complete run.
Ordinary policy failures remain valid failures. `alphaapollo-launch.json`
records status, revision and whether nested Docker was disabled. Its config
digest covers the top-level config bytes, not inherited configs, container
images or simulator assets.

## AlphaApollo with the upstream LIBERO adapter

Each benchmark has its own thin adapter under
`alphaapollo/common/execution/robotics/backends/`:

| Module | Actual upstream adapter |
|---|---|
| `libero/__init__.py` | `LIBEROBenchmark` |
| `liberopro.py` | `LIBEROProBenchmark` |
| `robocasa/backend.py` (exported by `robocasa/__init__.py`) | `RoboCasa365Benchmark` |
| `robomme.py` | `RoboMMEBenchmark` |
| `calvin.py` | `CALVINBenchmark` |

`harness.py` owns pinned-source loading and the single-owner session lifecycle.
It also preserves the legacy `HarnessBackend` LIBERO alias. Benchmark-specific
task, observation, action and terminal mappings stay in their domain modules;
`harness.py` is not a multi-benchmark dispatcher.

The `libero/` package groups its public entry with `episode.py`, `observation.py`,
`runtime.py` and `tasks.py`. `liberopro.py` remains a separate thin entry and
reuses that package. The `robocasa/` package exposes its public imports through
`__init__.py`; `backend.py` maps AlphaApollo contracts, `benchmark.py` specializes the upstream
OpenPI lifecycle, and `scene.py` owns source checks and geometry. Public Python imports
from `backends.libero`, `backends.robocasa` and `backends.harness` remain unchanged.
See the [Common module map](../../alphaapollo/common/README.md#robotics-benchmark-adapters)
for file ownership.

For LIBERO and LIBERO-Pro, the upstream benchmark owns reset, initial-state
application and stepping. AlphaApollo uses one simulator wrapper to capture the
original result and preserve continuous gripper control, and one observation
conversion path for both reset and transitions. Calibration and step identity
are read from that observation instead of parallel caches.

The remaining adapter support is intentional: upstream does not verify Apollo's
prepared task identities or Pro asset hashes, expose the same depth/geometry
tools, or distinguish all evidence failures. Source checks, native horizon
checks and dense Apollo traces therefore remain here. Count the entire
`libero/` package when assessing maintenance size; its public entry alone does
not represent the amount of code maintained.

The worker selects a domain with `--backend libero|liberopro|robocasa|robomme|calvin`
and defaults to `--adapter harness`. The container manager selects the
matching domain from `--env`. Actual reset and step calls reach the upstream
benchmark, while AlphaApollo retains the controller, planner, tools, model
client and evidence. These are two separate integration paths: this bridge
does not run the upstream Direct episode runner described above.

All benchmark runtimes use their public harness adapters. The retired
`--adapter native` option is rejected. Domain helpers retain task validation,
source checks, rendering and geometry without a second simulator episode loop.
An adapter alone does not establish a compatible VLA model or complete profile.

`run_libero.sh` defaults to this remote route and applies the following patch
to its complete Direct or Agent recipe:

```yaml
environment:
  options:
    backend:
      type: remote
      options:
        endpoint: http://127.0.0.1:8080
        version: 2
        adapter: harness
evaluation_profile:
  profile_id: harness_pi05_libero_v1
  simulator_seed_scope: episode
```

The remote declaration is checked against the worker's actual probe, including
LIBERO seed scope and gripper rule. This remains a diagnostic route.
Depth and recording are available on the same harness path:

```bash
python -m alphaapollo.common.execution.robotics.containers run \
  --env libero --depth --root "$ROBOTICS_ROOT" \
  --gpu "$SIMULATOR_GPU" --port 8080 --artifacts "$ROBOTICS_ROOT/artifacts" \
  --record-dir "$ROBOTICS_ROOT/outputs/video"
```

Add the explicit container `--runtime` option where required by the container
guide. The default LIBERO protocol uses episode-scoped seeds and sign-binarized
grippers. `--seed-scope task_environment --gripper-rule continuous` preserves
those older protocol choices within the same adapter; the evaluation profile
must match the worker's seed scope. `--simulator local` runs the adapter in process.

For an explicit in-process harness run, start from the existing LIBERO Direct
or Agent recipe and select:

```yaml
environment:
  type: robotics
  options:
    artifact_root: /your/artifact/store
    backend:
      type: harness
      options: {}
execution:
  mode: robotics_evaluation
  scope: diagnostic
  concurrency: 1
  resume: false
```

This is a patch to a complete recipe, not a standalone config. Give the
evaluation profile a new non-reserved `profile_id`, set
`simulator_seed_scope: episode`, and retain the remaining explicit LIBERO
conditions. A canonical profile cannot be silently overridden under its old ID.
LIBERO and LIBERO-Pro retain prepared-task identity and task-order checks.
Seed scope and action rules are explicit runtime identity fields.

AlphaApollo performs settling; the upstream adapter uses `num_steps_wait=0`.
Raw RGB frames keep AlphaApollo's existing model preprocessing. The upstream
adapter binarizes the gripper by sign, and this difference is recorded in the
backend identity and requested/executed action evidence. Do not assume score
parity with older continuous-gripper runs merely because both run LIBERO.

The Agent keeps existing VLA, state/image/history and pose-based primitive
tools. Geometry and geometry-dependent perception grants require depth-enabled
workers (or in-process `backend.options.enable_depth: true`). Source and asset
checks still run; this diagnostic route does not publish formal results. An uncertain action
failure invalidates current state and cannot be retried within the episode.

## RoboCasa and CALVIN protocol boundaries

RoboCasa uses one OpenPI protocol for Direct VLA and Agent VLA:

```text
RoboCasaBackend → robocasa.benchmark.Benchmark
               → pinned harness RoboCasa365Benchmark → official RoboCasa Gym
```

The small benchmark subclass retains upstream tasks, action decoding, observation
mapping and runner interfaces. It implements the official OpenPI evaluator's
reset and termination rules: construct one seeded Gym environment per task,
reset without reseeding for consecutive rollouts, check success after every
action, and finish at first success or the official registry horizon.
There is no settling action. RGB is already upright; the model adapter pads and
resizes the three views to 224 pixels and passes the 12-D policy action unchanged
to the official Gym converter.

Both run recipes select the same YAML authority:

```yaml
defaults:
  - override /evaluation_profile@evaluation_profile: robotics/robocasa/robocasa365_v1
```

The packaged profile specifies 50 rollouts, seed 7 with
`simulator_seed_scope: task_environment`, `initial_state_selection: task_stream`,
`settling_steps: 0`, and `replan_steps: 5`. Use
`robocasa365_openpi_pi05_direct.yaml` or
`robocasa365_openpi_pi05_agentic.yaml` under
`examples/robotics/configs/runs/`. The instruction is read from each actual
reset and delivered to both the policy and planner; prepared rows only identify
tasks and their registry horizons.

Parallel evaluation assigns whole tasks to workers; each task's rollouts remain
ordered. A partial diagnostic run may select a prefix beginning at rollout zero.
Sparse rollouts and resume are rejected because the official random stream
cannot be reconstructed from an episode index alone. After a simulator failure,
restart that task from rollout zero.

The standalone harness CLI can load
`alphaapollo.common.execution.robotics.backends.robocasa.benchmark:Benchmark`
through its YAML `benchmark` field, with `params.protocol: openpi`.
AlphaApollo's `workflows._robotics.harness` launcher detects that entry and uses an
unsharded upstream run followed by merge. Its `--shards` must be 1: upstream
episode sharding shuffles even a single shard. Use `parallel` for
Direct/Agent task-level parallelism. A separate harness-compatible model server
must also execute five actions per prediction; the normal AlphaApollo recipes
already enforce that through the shared profile.

### Migrating RoboCasa

Regenerate prepared data using `prepare_robocasa`; old fixed-scene rows and the
`harness_robocasa365_v1` contract are rejected with a migration error. The
packaged catalog contains 50 tasks and requires no simulator or GPU to prepare.
The old fixed-layout factory, duplicate reset path, signed-action conversion and
snapshot scene sweep have been removed. Existing data artifacts are not deleted.

The container and verifier now use the same RoboCasa commit as upstream
`Dockerfile.robocasa365` (`b4684e6`); rebuild an older image/receipt before
running this profile. See [data preparation](../../alphaapollo/data_preprocess/robotics/UPSTREAM.md)
and [container management](robotics.md).

Optional `--depth` / `enable_depth: true` uses the official Gym depth output.
AlphaApollo retains metric conversion, calibration and geometry tools with
upright pixel coordinates. The policy receives the same three RGB views and
state as the official OpenPI client. Planner geometry is an additional capability
of the Agent condition.

CALVIN's thin backend preserves the upstream five-subtask chain and changing
instructions. It does not supply a compatible VLA adapter or a complete
AlphaApollo evaluation profile. Building its image or starting its worker
does not make an existing LIBERO/RoboCasa model recipe applicable. Use the
explicit upstream Direct route with a suitable upstream model, or treat
backend-only checks as contract checks. Neither new bridge claims formal scores.

For the CALVIN worker, place the simulator's validation dataset at
`$ROBOTICS_ROOT/data/calvin/dataset/validation`. The manager forwards that
already-mounted path through the worker's `--dataset` argument; this is the
simulator dataset, not the prepared JSONL chain list. The manager does not
download or verify dataset assets. A standalone worker can receive an explicit
`--dataset /absolute/path/to/validation`; this option applies only to CALVIN.
Dataset availability still does not supply the missing CALVIN model adapter or
establish a successful simulator smoke run.

## AlphaApollo parallel workers

```bash
python -m alphaapollo.workflows._robotics.parallel \
  --config worker-a.yaml --config worker-b.yaml \
  --output-dir "$ROBOTICS_OUTPUT/agent-parallel"
```

Both complete configs must name the same run ID, prepared data, profile,
coverage, model and method. Each worker keeps `concurrency: 1`,
`scope: diagnostic`, `resume: false`. Real workers use operator-owned external
OpenPI endpoints. By default each worker needs its own model endpoint. To share
one resident **pi05_libero** service, set this in every worker config:

```yaml
deployment:
  type: openpi
  options:
    shared: true
    # Keep the existing external lifecycle, host/port, deadlines and expected identity.
```

`shared` defaults to `false` and requires `lifecycle: external`; it does not
enable batching on an old server. The
shared service must advertise the version-1 `alphaapollo.serving` contract:
`mode: batch`, `sessions: connection`, `rng: isolated`, integer
`max_batch_size >= 2`, and finite nonnegative `max_wait_ms`. The supervisor checks
the actual handshake once per shared endpoint before starting workers. Every
worker then opens its own connection and checks again, so a restarted or legacy
server cannot silently lose isolation. Aliases can share only when every
involved config explicitly opts in. MME and other policy adapters currently
reject this option. Model services are not stopped by client cleanup.

Each connection retains one outstanding inference and its own policy state;
the service owns dynamic batching and returns one native action chunk to each
caller. Queue time is part of the existing inference deadline. A timeout closes
that client's connection without retrying. Direct and Agent can use separate
runs against the same shared service; one merged batch still requires the same
method and grants. Session IDs are not part of the common run identity.

Remote simulator workers require explicit protocol `version: 2` and a distinct
`environment.options.backend.options.endpoint` for every worker. Use an
independent simulator service per worker; simulator addresses
that resolve to overlapping IP/port pairs (including localhost/DNS aliases) are
rejected even when URL paths differ. Simulator services remain operator-owned.
Only simulator endpoint, model host/port, and artifact root are excluded from
deployment-independent config identity; protocol versions, timeouts, benchmark,
profile, model identity, and grants must still agree. Remote results stay
diagnostic, and mismatched resolved capabilities fail strict collection.

Memory and unverified shared services are unsupported. Extra workers cannot exceed the
selected task count.

The parent freezes configs and episode conditions before starting children.
Whole tasks stay together to preserve task-environment reset order. Children
write the full parent plan but execute only their assigned episode IDs; their
individual reports therefore remain partial. Global episode indices are
preserved. The parent requires identical resolved full plans and exact assigned
coverage, then writes `index.json`. A child error stops owned worker process
groups and leaves partial evidence; there is no automatic action or episode
retry. Resolved configs and the evidence index are private local artifacts.

`index.json` is a diagnostic evidence index, not a merged formal score report.
Independent services do not alone prove RNG equivalence to a serial run.
GPU throughput, model-state reset behavior and serial/parallel score parity
still require measured validation with the selected actual deployment.

## Standalone evidence validation

Normal AlphaApollo robotics evaluation now also writes a versioned `plan.json`
sidecar without changing existing RunManifest or episode schemas.

```bash
python -m alphaapollo.workflows._robotics.merge \
  --plan run/plan.json --evidence run/episodes/*/episode.json \
  --output "$ROBOTICS_OUTPUT/evidence-index.json"
```

The command checks the exact episode set, original specification, method,
evaluator identity and canonical evidence projection. It preserves invalid
episodes as invalid and never fills missing episodes with synthetic failures.
The index is atomically created and an existing file is never overwritten.

## Validation scope

Tests exercise the real upstream launcher, two native CPU shards, WebSocket
model service, recording/merge and cancellation. Backend tests use the actual pinned benchmark classes with constructed simulator
fixtures. The LIBERO bridge additionally exercises AlphaApollo controller and
tool contracts; RoboCasa tests check official wrapper actions, first-success termination,
registry horizons, ordered task streams, depth geometry and cleanup. AlphaApollo parallel tests use independent CPU workers.
These tests do not establish real MuJoCo rendering, checkpoint quality,
full benchmark coverage, performance gains or formal score equivalence.


## Integration with the Robotics workflow refactor

Resource composition lives in `workflows/_robotics/`; the public
`workflows/robotics.py` remains the single-run/ensemble entry. Parallel workers
use the same replica runner with validated episode selections. They preserve
the parent plan and global episode positions; task-environment streams stay
together and retain their episode order.

This migration replaces the simulator-submodule and host-venv installation
approach proposed in [PR #535](https://github.com/tmlr-group/AlphaApollo/pull/535).
Apply container source pins and installers as one change; do not restore the
retired simulator gitlinks or lockfiles alongside them. The independent
[model evidence work](https://github.com/tmlr-group/AlphaApollo/pull/539)
and [VLABench integration](https://github.com/tmlr-group/AlphaApollo/pull/518)
also touch Robotics composition and should use the new module owners.

A fresh development test environment needs both AlphaApollo's development
dependencies and the pinned harness package. CI installs both together and runs
an explicit harness import and LIBERO reset/step gate before the full suite.
This lightweight gate uses constructed physics; the container smoke job is
responsible for exercising an actual simulator.
