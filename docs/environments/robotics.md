# Robotics simulator containers

All five robotics simulators use one environment manager backed by the pinned
[VLA evaluation harness](../../third_party/vla-evaluation-harness). AlphaApollo
continues to own planners, public tools, episode lifecycle and evidence.
Model services such as OpenPI and MME remain separate environments.

## Prerequisites and sources

Use Linux with a working OCI engine. Rootless Podman is the default; its user
namespace, image storage and networking prerequisites must be available to the
operator. Docker can be selected explicitly if the operator has daemon access.
GPU runs also need the host NVIDIA driver and working engine GPU/CDI support.
The CLI validates configuration and records engine failures; it does not install
system packages or grant daemon permissions.

Initialize the required pinned submodules:

```bash
git submodule update --init third_party/vla-evaluation-harness
```

The harness revision is `5cf77e86884d3efa2a398c55343338dd6701c748`.
The manager derives simulator images from its Dockerfiles and applies a thin
compatibility layer to retain AlphaApollo's existing source pins and Python
compatibility. These are **adapted harness images**, not pristine upstream images.
Source and import checks still fail when the runtime differs from the selected
benchmark contract.
The image prefers its conda environment's shared libraries while preserving
the base image library paths. This keeps SQLite/ICU and the C++ runtime
compatible when the simulator is started directly with Python.

| Manager environment | Simulator |
| --- | --- |
| `libero` | Official LIBERO |
| `liberopro` | LIBERO-Pro |
| `calvin` | CALVIN and its environment |
| `robocasa` | RoboCasa365; uses upstream `Dockerfile.robocasa365` |
| `robomme` | Official RoboMME public-test simulator |

Every environment has a benchmark-specific harness bridge. CALVIN has no
matching AlphaApollo VLA adapter or complete evaluation profile. RoboCasa uses
one official OpenPI protocol for Direct and Agent evaluation. See
[protocol boundaries](robotics-harness.md#robocasa-and-calvin-protocol-boundaries).

The installer also accepts `robocasa365` as a compatibility alias.
This does not select the older, incompatible RoboCasa API.

## Build

Choose an operator-owned absolute data-disk directory before invoking the
manager. `--root` is required for every operation; keep caches, image build
material and run artifacts there.

```bash
export ROBOTICS_ROOT=/your/data/tmp/robotics
bash requirements/install.sh robotics --env libero \
  --engine podman --root "$ROBOTICS_ROOT"
```

The wrapper needs only a bootstrap Python and invokes the manager's script
directly, avoiding an AlphaApollo dependency bootstrap just to build an image.
Use `--python PATH` if needed. With AlphaApollo already installed, the equivalent
command is:

```bash
python -m alphaapollo.common.execution.robotics.containers build \
  --env libero --engine podman --root "$ROBOTICS_ROOT"
```

Use `--engine docker` for Docker. Each environment has its own image; image
identity and command evidence are retained in the manager's receipts.
A failed build is a failed build, not proof that a simulator is ready. Five
implemented recipes do not mean five environments have passed real validation.
A successful base-image GPU preflight establishes engine/device visibility
only; each simulator still needs its own source, rendering and reset/step checks.

The former simulator `--venv`, `--source` and `--skip-verify` options are
rejected. Host simulator virtual environments and duplicated uv dependency locks
are no longer part of the supported setup. The migration leaves any existing
operator environments intact.

### Optional Git cache for slow networks

Podman builds can reuse verified local Git objects with `--mirror`. This
optional flag is accepted by `containers build` only; normal builds are
unchanged. The directory must be an absolute path at or below
`$ROBOTICS_ROOT/builds/mirrors`.

For LIBERO, start from an existing, independently verified official checkout
containing the pinned commit. The destination below must be new:

```bash
export LIBERO_CHECKOUT=/path/to/verified/libero-checkout
export ROBOTICS_MIRRORS="$ROBOTICS_ROOT/builds/mirrors"
mkdir -p "$ROBOTICS_MIRRORS"
git clone --bare --no-hardlinks "$LIBERO_CHECKOUT" "$ROBOTICS_MIRRORS/libero"
git --git-dir="$ROBOTICS_MIRRORS/libero" remote set-url origin \
  https://github.com/Lifelong-Robot-Learning/LIBERO.git
python -m alphaapollo.common.execution.robotics.containers build \
  --env libero --engine podman --root "$ROBOTICS_ROOT" --mirror "$ROBOTICS_MIRRORS"
```

Each required source has a bare repository named for that source: `libero`;
`liberopro`; `calvin` and `calvin_env`; `robocasa` and `robosuite`; or
`robomme_benchmark` and `maniskill`, depending on the selected environment.
The manager checks the exact official origin, target commit and complete
reachable objects, and rejects borrowed objects or partial/promisor repositories.

Git mirrors and transport configuration are mounted read-only during the build
only; runtime containers do not mount them. The build receipt records the
selected mirror origins and commits. This is a Git download cache, not a fully
offline build: base images, Python dependencies, assets and uncatalogued nested
repositories such as CALVIN's `tacto` can still need network access. A cached
build still requires the usual real simulator checks afterward.

## NVIDIA runtime selection

With a recent Podman installation and a working NVIDIA CDI specification, omit
`--runtime`. The manager requests the single device
`nvidia.com/gpu=$SIMULATOR_GPU`. Having Podman installed does not by itself
establish CDI availability.

Older installations, including Podman 3.4.4 without usable CDI, need the explicit
legacy NVIDIA runtime. Both `run` and GPU `exec` accept
`--runtime "$NVIDIA_RUNTIME"`. Select the installed executable and make a
task-local copy of its system configuration:

```bash
export NVIDIA_RUNTIME="$(command -v nvidia-container-runtime)"
export NVIDIA_RUNTIME_CONFIG=/path/to/system/nvidia-container-runtime/config.toml
export NVIDIA_TASK_CONFIG="$ROBOTICS_ROOT/config/nvidia-container-runtime/config.toml"
mkdir -p "$(dirname "$NVIDIA_TASK_CONFIG")"
cp -n "$NVIDIA_RUNTIME_CONFIG" "$NVIDIA_TASK_CONFIG"
```

Use the actual system config path for `NVIDIA_RUNTIME_CONFIG`. Edit only the
copied task config, preserving its other settings. Set these keys in their
existing tables; this is a fragment, not a replacement for the whole file:

```toml
[nvidia-container-cli]
no-cgroups = true

[nvidia-container-runtime]
mode = "legacy"
```

The rootless legacy runtime needs `no-cgroups = true` because it cannot manage
the host's device cgroups. The launcher passes
`XDG_CONFIG_HOME=$ROBOTICS_ROOT/config` to the engine/runtime, so NVIDIA reads
this task-local configuration. No system configuration under `/etc` is edited,
and the launcher does not create or modify the NVIDIA config automatically.
An existing task config is not overwritten by the copy command.

After building the selected image, explicitly select the same runtime for
both the worker and any GPU readiness check:

```bash
python -m alphaapollo.common.execution.robotics.containers run \
  --env libero --engine podman --root "$ROBOTICS_ROOT" \
  --runtime "$NVIDIA_RUNTIME" --gpu "$SIMULATOR_GPU" --port 8766 \
  --artifacts "$ROBOTICS_ROOT/runs/libero-001/artifacts"
```

```bash
python -m alphaapollo.common.execution.robotics.containers exec \
  --env libero --engine podman --root "$ROBOTICS_ROOT" \
  --runtime "$NVIDIA_RUNTIME" --gpu "$SIMULATOR_GPU" -- \
  python /opt/alphaapollo/requirements/robotics/verify.py
```

The manager restricts the exposed physical GPU and uses logical device 0 inside
the container. Confirm actual device visibility with the selected runtime; the
legacy configuration and a successful base-image GPU preflight do not establish
simulator rendering or reset/step success. CPU `exec` omits both `--gpu` and
`--runtime`.

## Start a worker

The commands below use the default CDI path. On legacy Podman, add the explicit
`--runtime "$NVIDIA_RUNTIME"` argument described above to every GPU run/exec.
Select one authorized physical GPU explicitly. The manager exposes that device
to the container and starts AlphaApollo's remote simulator worker:

```bash
python -m alphaapollo.common.execution.robotics.containers run \
  --env libero --engine podman --root "$ROBOTICS_ROOT" \
  --gpu "$SIMULATOR_GPU" --port 8766 \
  --artifacts "$ROBOTICS_ROOT/runs/libero-001/artifacts"
```

Every `run` defaults to `--adapter harness`. The manager passes the
benchmark domain to the worker as `--backend`
(`libero`, `liberopro`, `robocasa`, `robomme` or `calvin`).
Each domain's module or package calls its actual upstream benchmark.
`backends/harness.py` owns shared source checks and lifecycle and retains the
legacy LIBERO alias. For example, the default LIBERO path is `backends/libero/` →
`vla_eval.LIBEROBenchmark` → LIBERO. The existing image and build receipt
remain usable. This runtime selection does not change the separate
upstream Direct-runner entrypoint.

`examples/robotics/run_libero.sh` matches the default with remote
`adapter: harness`, diagnostic profile `harness_pi05_libero_v1` and
`simulator_seed_scope: episode`. It checks the worker's actual adapter.

All benchmark workers use harness adapters. The retired `--adapter native`
option is rejected. `--depth` enables LIBERO/LIBERO-Pro and RoboCasa geometry.
LIBERO recording uses `--record-dir` under the container root's `outputs`
directory. `--seed-scope task_environment --gripper-rule continuous` preserves
older LIBERO protocol choices; the profile must match the worker's seed scope.
RoboCasa uses its shared official OpenPI benchmark: task-scoped seed 7,
consecutive resets, no settling, and first-success termination. Old fixed-scene
rows require regeneration. The `backends.robocasa` and `backends.libero` class
imports remain unchanged. CALVIN still requires compatible model/profile composition.

CALVIN workers require the simulator validation dataset at
`$ROBOTICS_ROOT/data/calvin/dataset/validation`. The manager passes this mounted
directory as the CALVIN-only worker option `--dataset`; keep prepared chain
JSONL files separate. Building the image does not download or validate this
dataset, and this backend route still has no complete AlphaApollo CALVIN model
adapter/profile.

Prepared datasets, artifacts and any explicit output paths must be under the
chosen root: use its `data/` subtree for prepared data. The `data/`, `outputs/`,
`verify/`, `tmp/` and `cache/` subdirectories and the explicitly selected artifact
directory are mounted at the **same absolute paths** inside the container.
Engine storage and build receipts are not exposed to arbitrary container commands.
AlphaApollo code and verification scripts are mounted read-only;
host simulator source trees are not injected over the image's sources.
`ALPHAAPOLLO_ROBOTICS_SOURCES=/opt/alphaapollo/sources` selects canonical
container sources; an explicit source root never falls back to host checkouts.

Configure the evaluator's existing remote backend with protocol `version: 2`
and base URL `http://127.0.0.1:8766`. Host evaluation through this remote backend
remains diagnostic; a built image does not expand its formal scope.
The transport appends `/call`; do not put
`/call` in the base URL. Planners and model services retain their existing APIs.
A worker belongs to one evaluation run: run shutdown closes its backend
permanently. Start a fresh worker for the next run, even if an old HTTP listener
remains reachable. Parallel runs require independent simulator services. Shared model services
require the explicit session-isolated batch contract described in the
[harness guide](robotics-harness.md).

## Explicit readiness checks

`exec` runs a command in the selected simulator image. It does not install
planner or model packages. For example, exercise a real LIBERO reset, observe
and one action:

```bash
python -m alphaapollo.common.execution.robotics.containers exec \
  --env libero --engine podman --root "$ROBOTICS_ROOT" --gpu "$SIMULATOR_GPU" -- \
  python /opt/alphaapollo/requirements/robotics/verify.py
```

This checks the pinned Git source and import location and always closes the
backend. Installed package versions are reported from the image; no second
AlphaApollo simulator lock is maintained.

RoboCasa's `requirements/robotics-robocasa/verify.py` checks pinned sources
and imports only. Scene construction needs the official runtime assets and a
working renderer, and remains a separate test. RoboMME provides a real
reset/step check in [its setup guide](../../requirements/robotics-robomme/README.md).
Readiness checks do not load a policy, establish task success, prove throughput,
or authorize formal publication. Existing diagnostic/formal gates are unchanged.

### RoboCasa365 assets

The pinned upstream asset downloader can exhaust three download attempts, print
an error and return with exit status zero. Therefore a successful Docker build
or download command does **not** establish that the kitchen assets are present
and usable. The image receipt remains `runtime_verified: false`.

To reuse an already downloaded RoboCasa asset tree, pass `--assets` to a
Podman build:

```bash
python alphaapollo/common/execution/robotics/containers.py build \
  --env robocasa --engine podman --root "$ROBOTICS_ROOT" \
  --assets /absolute/path/to/robocasa/models/assets
```

This build-only option requires nonempty `textures/`, `fixtures/`, `objects/`
and `generative_textures/` directories. Symlinks, special files and embedded
Git metadata are rejected. The cache is mounted read-only; Git-tracked files
in the pinned simulator checkout are preserved. Every cache file's name and
content contributes to the build-cache digest, and copied payload bytes are
checked against that digest during the build. The receipt records the supplied
path, digest, file count and byte count under `assets`. Keep the cache unchanged
until the build finishes. Without `--assets`, the upstream downloader runs as
usual. This option is independent of `--mirror`, which supplies Git objects.

A content digest identifies the supplied cache; it does not certify its origin
or completeness. The image still needs the real reset/step check below, and
its receipt remains `runtime_verified: false`.

After building RoboCasa365, run the source/import verifier and then exercise a
real scene reset and at least one action through the RoboCasa harness worker
using a task from the new OpenPI catalog and rollout zero. Inspect the resulting canonical evidence and rendered
artifacts. `requirements/robotics-robocasa/verify.py` alone does not perform
that scene check. Until the real reset/step succeeds, report asset/rendering
readiness as unverified; do not infer readiness from downloader logs or exit
status.

## Model services and evaluation

OpenPI uses its pinned model runtime and checkpoint setup from
[the example guide](../../examples/robotics/README.md). MME uses the policy branch
of the [RoboMME installer](../../requirements/robotics-robomme/README.md).
Neither service is folded into simulator containers.

Continue using the existing prepared datasets, complete evaluation configs,
Agent/Pi integrations and canonical evidence readers. See
[the harness integration guide](robotics-harness.md) for Direct reuse, explicit
parallel workers and strict result collection, and
[RoboMME evaluation](robotics-robomme.md) for its history and action protocol.

## Workflow and ensemble evaluation

The canonical evaluation entry supports staged workflows and ensembles after
the container migration. Configure the dataset, model service and matching
simulator worker as described in the
[example guide](../../examples/robotics/README.md#workflow-configuration).
The `libero_openpi_pi05_workflow.yaml` leaf supplies planning, execution,
AgentVerifier review and bounded retries.

Stages share one reset/settling operation, current observations and the
controller's cumulative action budget. `finish` ends only the current stage;
the backend oracle remains the sole success authority. The driver's explicit
`max_turns` caps actual Environment interactions across all stages, including
verifier submissions. Native runtimes step once per generation; external runtimes
step once per bridged action or final submission. External internal model calls
remain under that session's own controls and timeout. Evidence distinguishes
`environment_turns` from reconstructed trajectory `agent_turns`.

Native and external runtimes can be mixed in one graph. Ensembles execute
sequential replicas with separate simulators and persisted evidence, selecting outputs using the
shared Workflow voting rules, without voting on oracle outcomes. External and
ensemble evaluation remain diagnostic. Episode memory writes only after the
controller's final valid outcome has been persisted, including normal completion
and shared-budget stops. Existing memory store and cross-run rules apply:
enabling persistent `cross_run` also shares same-task memory across replicas;
formal evaluation still rejects memory. Existing `workflow: null` Direct and
single-Agent recipes are unchanged.

See [Workflow configuration](../../examples/robotics/README.md#workflow-configuration)
for role/tool boundaries, topology editing, retry semantics and evidence. Use
the canonical CLI directly; `run_libero.sh` currently selects only the existing
Direct and single-Agent leaves.

## Acceptance evidence

For each valid, completed one-Episode diagnostic, the fresh run directory
contains:

```text
<run-dir>/run_manifest.json
<run-dir>/report.json
<run-dir>/episodes/*/result.json
<run-dir>/episodes/*/episode.json
```

For an ensemble, each replica owns this layout under `<run-dir>/replicas/<index>/`.
The parent `ensemble.json` indexes every attempted replica and the parent report
records the selected real Episodes and total attempts/actions. Apply the checks
below to each replica directory; the parent report has type `robotics_ensemble`.

The parent report uses `ensemble_schema_version: 2`. A valid Episode can finish
through tool calls without producing text eligible for `majority_vote`. If all
replicas abstain for a scheduled Episode, the report records that Episode in
`abstentions` with `problem_index`, `task_uid`, `rollout_index`,
`initial_state_index`, and `reason: "no_eligible_candidates"`. `selections` contains
only actual selected Episodes; replica outcomes, oracle verdicts, evidence, and
total attempts/actions remain available.

| Parent status | Meaning | CLI exit code |
| --- | --- | --- |
| `COMPLETE` | Every scheduled Episode has a selection. | `0`, including measured oracle failures |
| `PARTIAL_SELECTION` | Some scheduled Episodes have selections and others have only abstentions. | `1` |
| `NO_SELECTION` | All scheduled Episodes have only abstentions. | `1` |

`selected_successes` counts successful selected Episodes and is `null` when none
were selected. `selected_success_rate` is `null` whenever any scheduled Episode
has no selection, so a partial result cannot appear to be a complete measurement.
Expected abstentions still write `ensemble.json`, `report.json`, and `report.md`;
the programmatic API returns the report without raising. Execution or evidence
errors retain the existing `FAILED` behavior. The `first` strategy continues to
select the first replica's actual Episode, including an empty-text output. No
strategy synthesizes a textual vote or selects a fallback using the oracle.
