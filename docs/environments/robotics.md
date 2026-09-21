# Robotics environment installation

AlphaApollo installs each domain through `requirements/install.sh`, while the
domain directory owns its manifest, lockfile, and verification. Robotics is the
first implementation of that contract.

This document covers the complete diagnostic path: install the evaluator,
prepare LIBERO data, validate the isolated OpenPI server, run one Direct and one
Agentic Episode, and inspect their evidence.

For the Workflow refactor's current ownership boundaries and regression map,
see the [C boundary checkpoint](../design/robotics-workflow-c-checkpoint.md).

## Supported target

```text
Operating system: Ubuntu 22.04, Linux x86_64
Python:           3.11
Domain:           robotics
Environment:      libero
Virtual env:      .venv-robotics
```

The supported command is:

```bash
bash requirements/install.sh robotics --env libero
```

`--env` selects a simulator/runtime compatibility target. It does not select or
download a dataset. Any other value, `all` included, fails explicitly until its Python,
robosuite, MuJoCo, and rendering stacks have independent compatibility
evidence.

## System prerequisites

Install Git, Python 3.11, [uv](https://docs.astral.sh/uv/), a compiler toolchain,
FFmpeg, and the native libraries required by the selected MuJoCo rendering
backend before running the repository installer. These packages are
administrator-owned; the installer never invokes `sudo`.

For an Ubuntu OSMesa host, the CI profile uses:

```bash
sudo apt-get update
sudo apt-get install -y \
  build-essential \
  ffmpeg \
  libgl1-mesa-dev \
  libglew-dev \
  libglfw3-dev \
  libosmesa6-dev \
  patchelf
```

The installation itself does not require an NVIDIA GPU. A host using NVIDIA
EGL can set `MUJOCO_GL=egl` and `PYOPENGL_PLATFORM=egl` for verification.

## Clean installation

Set the rendering backend before installation because verification opens a real
simulator. From the AlphaApollo repository root, an OSMesa host can run:

```bash
bash requirements/install.sh robotics --env libero
```

On an NVIDIA EGL host, run the same installer with the GPU selection exported:

```bash
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export MUJOCO_EGL_DEVICE_ID=0
export MPLBACKEND=Agg
bash requirements/install.sh robotics --env libero
```

The installer performs the following bounded operations:

```text
validate domain and --env before side effects
        │
initialize pinned third_party/libero and third_party/openpi sources
        │
verify source revisions, sentinel files, and clean worktrees
        │
sync requirements/robotics/uv.lock into .venv-robotics
        │
write .venv-robotics/libero/config.yaml
        │
register the pinned LIBERO source in the venv's site-packages
        │
create Robosuite's venv-local private macros before its first import
        │
run uv dependency checks
        │
verify package origins and one LIBERO reset/observe/step
```

The private macros match Robosuite's own setup mechanism and prevent its first
import from contending for the shared `/tmp/robosuite.log` on multi-user hosts.

The two Python environments stay separate:

```text
.venv-robotics
└── AlphaApollo + LIBERO evaluator + CPU Torch 2.5.1 + OpenPI client

third_party/openpi/.venv
└── pinned OpenPI model server + JAX + CUDA
```

The OpenPI submodule is initialized only because its lightweight client is a
local pinned dependency. The installer does not initialize OpenPI's nested
training/evaluator submodules and does not create `third_party/openpi/.venv`.
The pinned LIBERO release has a nested source tree that its package metadata
does not expose, so the installer writes one environment-local `.pth` file. The
verifier requires that file to contain only this checkout's pinned LIBERO path.

Use a different environment path or Python executable when needed:

```bash
bash requirements/install.sh robotics --env libero \
  --venv /absolute/path/to/robotics-venv \
  --python /absolute/path/to/python3.11
```

An existing directory without AlphaApollo's environment marker is never
overwritten. Re-running against an environment created for the same repository
and target is idempotent. `--skip-verify` skips dependency and simulator checks;
it is intended only for diagnosing a host that cannot render yet.

## Activate and re-verify

The LIBERO configuration is stored inside the selected virtual environment, not
under `~/.libero`. Set its location before importing LIBERO:

```bash
source .venv-robotics/bin/activate
export LIBERO_CONFIG_PATH="$PWD/.venv-robotics/libero"
export MUJOCO_GL=osmesa
export PYOPENGL_PLATFORM=osmesa
export MPLBACKEND=Agg

python -I requirements/robotics/verify.py
```

On an NVIDIA EGL host, replace the two `osmesa` values with `egl`.

The verification refuses:

- Python or compatibility-defining package version drift;
- a GPU-enabled Torch build in the evaluator environment;
- LIBERO, AlphaApollo, or OpenPI client imports from foreign sources;
- changed or incorrectly pinned submodule checkouts;
- a home-directory or foreign LIBERO configuration;
- a simulator that cannot reset, publish an observation, execute one action,
  and close cleanly.

## Prepare LIBERO data

Environment installation does not download or prepare any of the following:

```text
LIBERO demonstration datasets
OpenPI checkpoints
model or dataset caches
```

Create the integrity-checked evaluator inputs in the Robotics environment:

```bash
source .venv-robotics/bin/activate
export LIBERO_CONFIG_PATH="$PWD/.venv-robotics/libero"
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export MUJOCO_EGL_DEVICE_ID=0
export MPLBACKEND=Agg

python -m alphaapollo.data_preprocess.robotics.prepare_libero \
  --suite libero_spatial \
  --environment-version libero-runtime-v1 \
  --output-root /absolute/path/to/prepared-data
```

Use OSMesa instead of EGL on a CPU host. The resulting dataset root for the
commands below is `/absolute/path/to/prepared-data/libero_spatial/v1`.

## Validate the OpenPI server on NVIDIA

The real OpenPI server continues to use its independent upstream environment:

```bash
./examples/robotics/services/setup_openpi_server.sh
```

That command resolves `third_party/openpi/uv.lock` into
`third_party/openpi/.venv`. JAX, CUDA, checkpoint loading, and real policy
inference do not enter `.venv-robotics` or `requirements/robotics/uv.lock`.

For the manual GPU smoke, start the server in one terminal:

```bash
export OPENPI_DATA_HOME=/absolute/writable/openpi-cache
./examples/robotics/services/serve_openpi_server.sh \
  --checkpoint gs://openpi-assets/checkpoints/pi05_libero \
  --checkpoint-identity openpi-assets/pi05_libero \
  --host 127.0.0.1 \
  --port 8000
```

After `/healthz` is ready, run one real inference from another terminal:

```bash
source .venv-robotics/bin/activate
python examples/robotics/services/smoke_openpi_server.py \
  --host 127.0.0.1 \
  --port 8000 \
  --expected-checkpoint-identity openpi-assets/pi05_libero \
  --ready-timeout-s 1800 \
  --infer-timeout-s 600
```

Stop this manual server with Ctrl-C before starting a canonical run. The
shipped run leaves select the managed `local` deployment and therefore launch
and stop OpenPI themselves. See
[`examples/robotics/README.md`](../../examples/robotics/README.md#official-openpi-policy-server)
for server security, provenance, and remote-deployment details.

## Run one Direct Episode

Set the common inputs once. The dataset path is the concrete build containing
`manifest.json`, not its parent output directory:

```bash
source .venv-robotics/bin/activate
export LIBERO_CONFIG_PATH="$PWD/.venv-robotics/libero"
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export MUJOCO_EGL_DEVICE_ID=0
export MPLBACKEND=Agg

export ALPHAAPOLLO_LIBERO_DATASET=/absolute/path/to/prepared-data/libero_spatial/v1
export ALPHAAPOLLO_ROBOTICS_ARTIFACT_ROOT=/absolute/path/to/run/artifacts
export ALPHAAPOLLO_OPENPI_CHECKPOINT=gs://openpi-assets/checkpoints/pi05_libero
export ALPHAAPOLLO_OPENPI_CHECKPOINT_IDENTITY=openpi-assets/pi05_libero
export OPENPI_DATA_HOME=/absolute/writable/openpi-cache

export ALPHAAPOLLO_ROBOTICS_RUN_DIR=/absolute/path/to/run/direct
python -m alphaapollo.workflows.main \
  --config examples/robotics/configs/runs/libero_openpi_pi05_direct.yaml \
  --set 'execution.coverage.tasks=["libero_spatial:3:pick_up_the_black_bowl_on_the_cookie_box_and_place_it_on_the_plate"]' \
  --set 'environment.options.backend.options.record_dir=/absolute/path/to/record/direct'
```

Coverage uses `<suite>:<task_index>:<task_name>` from the private task metadata,
not the hashed `task_uid` in the public dataset. The command above selects the
same official task used by the installation smoke. Omit the `record_dir`
override only when dense step traces and video are not required.

## Run one Agentic Episode

Agentic evaluation additionally requires an OpenAI-compatible reasoning
endpoint. Use new run and record directories:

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

## Run a configured Workflow in one Episode

The opt-in `libero_openpi_pi05_workflow.yaml` leaf runs planning, execution,
AgentVerifier review and bounded retries through the shared Workflow executor.
Use the same dataset, deployment and model variables as above:

```bash
export ALPHAAPOLLO_ROBOTICS_RUN_DIR=/absolute/path/to/run/workflow
export ALPHAAPOLLO_ROBOTICS_ARTIFACT_ROOT=/absolute/path/to/run/workflow-artifacts

python -m alphaapollo.workflows.main \
  --config examples/robotics/configs/runs/libero_openpi_pi05_workflow.yaml \
  --set 'execution.coverage.tasks=["libero_spatial:3:pick_up_the_black_bowl_on_the_cookie_box_and_place_it_on_the_plate"]' \
  --set 'environment.options.backend.options.record_dir=/absolute/path/to/record/workflow'
```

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
single-Agent recipe syntax is unchanged. Both single-Agent and configured
Workflow evaluation now remember the accepted controller outcome, including a
valid task failure. Per-Episode recall and settlement diagnostics share
`workflow-memory.jsonl`; see the [memory handoff](../design/robotics-episode-memory-handoff.md)
for their meaning and the distinction between a completed and unconfirmed write.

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

When recording is enabled, its initially empty directory contains:

```text
<record-dir>/episode-*/episode.json
<record-dir>/episode-*/trace.jsonl
<record-dir>/episode-*/episode.mp4
```

Validate each pair of directories rather than relying only on a zero process
exit code. Recorder flush errors are recorded in metadata and do not replace an
otherwise authoritative simulator transition:

```bash
export ALPHAAPOLLO_ACCEPTANCE_RUN_DIR=/absolute/path/to/run/direct
export ALPHAAPOLLO_ACCEPTANCE_RECORD_DIR=/absolute/path/to/record/direct

python - <<'PY'
import hashlib
import json
import os
from pathlib import Path

run_dir = Path(os.environ["ALPHAAPOLLO_ACCEPTANCE_RUN_DIR"]).resolve()
record_dir = Path(os.environ["ALPHAAPOLLO_ACCEPTANCE_RECORD_DIR"]).resolve()

def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))

def exactly_one(root: Path, pattern: str) -> Path:
    paths = sorted(root.glob(pattern))
    if len(paths) != 1:
        raise SystemExit(f"expected one {pattern} under {root}, found {len(paths)}")
    return paths[0]

load(run_dir / "run_manifest.json")
report = load(run_dir / "report.json")
if report.get("status") != "DIAGNOSTIC_COMPLETE":
    raise SystemExit(f"run is not complete: {report.get('status')!r}")

result_path = exactly_one(run_dir, "episodes/*/result.json")
evidence_path = exactly_one(run_dir, "episodes/*/episode.json")
result = load(result_path)
load(evidence_path)
evaluation = result.get("evaluation", {})
if evaluation.get("validity") != "VALID":
    raise SystemExit(f"Episode is not valid: {evaluation.get('validity')!r}")
if Path(result["trajectory_location"]).resolve() != evidence_path.resolve():
    raise SystemExit("result trajectory_location does not identify Episode evidence")
digest = hashlib.sha256(evidence_path.read_bytes()).hexdigest()
if evaluation.get("evidence_digest") != digest:
    raise SystemExit("Episode evidence digest does not match result.json")

record_episode = exactly_one(record_dir, "episode-*")
metadata = load(record_episode / "episode.json")
summary = metadata.get("summary", {})
if summary.get("video_error"):
    raise SystemExit(f"video flush failed: {summary['video_error']}")
if int(summary.get("frames_recorded", 0)) < 1:
    raise SystemExit("recorder wrote no frames")
for name in ("trace.jsonl", "episode.mp4"):
    path = record_episode / name
    if not path.is_file() or path.stat().st_size < 1:
        raise SystemExit(f"recording output is missing or empty: {path}")
print("diagnostic Episode evidence is complete")
PY
```

Repeat the validator with the Agentic directories. Direct and Agentic must not
share run or record directories. The Workflow rejects stale evidence in its
run directory before acquiring simulator or model resources; the recorder does
not reject stale files, so the operator must provide an absent or empty record
directory. These recipes are diagnostic only: the OpenPI handshake reports the
public checkpoint label with `checkpoint_identity_verified: false`, so a
`formal` scope is rejected rather than silently treated as verified. A valid
diagnostic Episode may still have `task_success: false`; installation acceptance
checks execution integrity, not model quality.

## RoboCasa installation

RoboCasa uses a separate harness-derived container. See
[RoboCasa through the harness](robotics-harness.md) for installation, official
protocol alignment and migration from fixed-scene datasets. The LIBERO commands
above retain their existing environment.
