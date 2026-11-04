# RoboCasa, LIBERO and LIBERO-Pro through vla-evaluation-harness

These integrations use the pinned harness benchmark as the simulator protocol
boundary. LIBERO and LIBERO-Pro share one adapter contract but run in separate
images because both upstream projects own the same `libero` import namespace.

See [LIBERO/LIBERO-Pro evaluation evidence](../research/libero-harness-evaluation-20260927/README.md)
for measured results, their code/configuration provenance, and reproducible run templates.

## Call path

```text
AlphaApollo robotics evaluation
  -> RoboCasaBackend | LiberoBackend
  -> benchmark protocol adapter
  -> pinned vla_eval benchmark
  -> official benchmark wrapper
  -> robosuite / MuJoCo
```

The harness supplies task registration, reset/action semantics, observation extraction
and the simulator dependency recipe. AlphaApollo supplies its RobotBackend
contract, artifact storage, depth geometry and source verification. The small
LIBERO Benchmark subclass aligns reset and termination with the official OpenPI
client: seed once per task, contiguous resets, evaluator-owned settling, and
stop at first success. LIBERO passes nonzero gripper commands through the harness
discretization and preserves zero as native neutral input, including the lifelong
profile's five zero settling actions. The protocol boundary retains recorder
hooks for neutral steps; reset metadata reports `harness_discretized_pm1_zero_neutral`.
RoboCasa passes the official 12-D action format. Policy-facing
image orientation remains owned by the existing model adapter.

With `enable_depth=true`, the LIBERO observation adapter fills missing depth
buffers by rendering each observed camera from the current simulator state. The
pinned harness has no camera-depth constructor option. This optional extra render
uses the public `sim.render` API and robosuite's image convention, adds no physics
steps, and preserves the harness RGB observations. Existing depth buffers are reused;
render/conversion failures leave that camera's grounding unavailable and are recorded
in observation warnings. Depth remains disabled by default.

### LIBERO interface and upstream compatibility

`backends/libero/contracts.py` declares the benchmark session consumed by Apollo:
task identity/list, initial-state count, async episode start, synchronous action/result,
step/horizon queries, native-environment access, and cleanup. Both production and
injected factories are checked for callable methods and compatible signatures before
episode reset. These checks establish interface shape; native tests establish behavior.

The pinned LIBERO harness exposes no public task-suite or native-environment accessor.
`backends/libero/protocol.py` therefore retains exactly two upstream private fields:
it initializes `_task_suite` once from the official registry and reads `_env` through
Apollo's `native_env()` boundary. Initializing the suite prevents the upstream lazy
initializer from permanently replacing `torch.load`; initial-state reads use the
shared scoped NumPy allowlist. Constructor field shape and public method signatures
are checked before a simulator is created.

Apollo neither calls nor overrides upstream private methods. Episode recording uses
the public `start_episode(task, recorder=...)` interface and Apollo retains that same
recorder for neutral-gripper steps; it does not read the upstream `_recorder` field.
The neutral branch preserves the pinned recorder's 180-degree raw-frame orientation,
verified against actual reset/step frames. Nonzero steps and reset continue through
the upstream public methods, which manage their own internal state.

Removing the final two field dependencies requires public upstream suite injection
and native-environment accessors. A harness revision update must rerun constructor,
reset reuse, scoped state loading, neutral/nonzero physics, recorder, oracle, horizon
and cleanup contract tests on both LIBERO and Pro. The fixed revision remains the
authority; field-name checks alone do not make arbitrary harness versions compatible.

`backends/robocasa/control.py` preserves `control_arm` and read-only action previews
through that same benchmark path. It translates world-frame arm targets into the
wrapper's 12-D order, including its 0.5 gripper/mode thresholds, and holds base and
torso commands at zero. These operations require the official PandaOmron
`HYBRID_MOBILE_BASE` layout; legacy BASIC layouts are rejected before stepping
because the official wrapper cannot represent them. World-frame EEF observations
are reconstructed from the measured base and relative poses, while the relative
policy inputs remain unchanged.

The CPU test matrix initializes and installs the lightweight harness package on
both Python versions and verifies its pinned checkout before running tests.
Simulator dependencies and assets are only needed for container/GPU checks.

## Sources and installation

The harness submodule is pinned at
`5cf77e86884d3efa2a398c55343338dd6701c748`; its working tree must stay clean.
The shared version manifest is
`alphaapollo/common/execution/robotics/versions.json`. Build, runtime
and installation checks read that same manifest. Simulator packages stay
inside each image; the host's existing robotics environments are unchanged.

The host bootstrap needs the approved Core CLI wheel installed in the selected
Python environment (see [installation](../../INSTALL.md)). Simulator images also
need the independent Core, Core CLI and Diana providers; mounting Apollo source
alone does not supply them. Obtain the approved Core tool, combination manifest
and wheels using the [package-combination procedure](package-combinations.md)
and the canonical [pre-server validation record](https://github.com/tmlr-group/AlphaCore/blob/main/docs/refactor/pre-server-validation.md).

The common manifest uses a `packages` mapping. The container reader deliberately
uses a smaller `components` selection. Export that selection with the approved
Core tool; do not pass the common manifest directly or hand-copy old example
hashes. For the selected [training-cleanup combination](https://github.com/tmlr-group/AlphaCore/blob/main/combinations/626-training-cleanup.json), set `ALPHA_MANIFEST`,
`ALPHA_WHEELHOUSE`, and `CORE_CHECKOUT` to the approved local artifacts, then:

```bash
python "$CORE_CHECKOUT/scripts/package_combination.py" export "$ALPHA_MANIFEST" \
  --wheelhouse "$ALPHA_WHEELHOUSE" --format robotics \
  --output robotics-providers.json --report robotics-providers-validation.json
export ALPHAAPOLLO_ROBOTICS_PROVIDER_MANIFEST="$PWD/robotics-providers.json"
```

The exporter selects exactly Core, Core CLI and Diana and verifies their approved
wheel bytes, metadata and RECORD using the common validator. It retains the
manifest's full source revisions and hashes, plus the source-manifest identity.
The exported local wheel paths are absolute: regenerate the selection after
moving the wheelhouse, and use new output filenames to preserve earlier receipts.
The separate runtime image receipt still identifies the installed providers.

The container builder rechecks wheel SHA256, distribution metadata and source
revisions before invoking Docker or Podman. Its existing `components` input
format remains supported for independently approved historical selections.
Copying or exporting a manifest does not itself establish approval. The three
Alpha packages are installed in one resolution with the simulator's NumPy pin,
and reinstalled even if the base image has packages with the same versions.
Ordinary dependencies may use the configured index; selected Alpha providers
are explicit local artifacts and cannot fall back to index resolution.

From the repository root, choose a persistent disk directory for container
storage, build files, temporary files, datasets and outputs:

```bash
export ROBOTICS_ROOT=/path/to/robotics-runtime
export ALPHAAPOLLO_ROBOTICS_PROVIDER_MANIFEST=/path/to/robotics-providers.json
git submodule update --init third_party/vla-evaluation-harness
bash requirements/robotics-robocasa/install.sh --root "$ROBOTICS_ROOT"
```

Podman is the default engine; `--engine docker` selects Docker. Builds need
network access and the upstream RoboCasa assets. For Podman, an existing
complete asset tree can be supplied using `--assets /absolute/path/to/assets`.
It is mounted read-only, content-hashed, and copied without replacing tracked
source files. Version-2 build receipts bind the immutable image ID to its recipe,
sources, assets and provider wheel identities. The image contains the selected
wheels plus `providers.json` under `/opt/alphaapollo/provider-wheels`, and the
`org.alphaapollo.providers.sha256` label binds the provider records. `exec`
checks that label against the receipt before starting a container. Original host
wheel files are not needed for `exec`.

Existing receipts remain historical evidence. Receipts without approved providers,
or images whose provider labels disagree, are rejected with rebuild instructions;
rebuild using the manifest above before resuming container execution. This check
establishes provider packaging, not simulator reset/step or GPU qualification.

Run a command in the image using an explicit physical GPU selection:

```bash
python -m alphaapollo.common.execution.robotics.containers exec \
  --env robocasa --root "$ROBOTICS_ROOT" --gpu "$ROBOTICS_GPU" -- \
  python /opt/alphaapollo/requirements/robotics-robocasa/verify.py
```

Use `--env libero` for standard LIBERO. LIBERO-Pro additionally requires the
published snapshot prepared by `prepare_liberopro --prepare-assets` at build
time:

```bash
python -m alphaapollo.common.execution.robotics.containers build \
  --env liberopro --root "$ROBOTICS_ROOT" \
  --assets "$LIBEROPRO_ASSET_ROOT"
```

The Pro build verifies every asset against the pinned HF tree, stores the snapshot
and offline tree cache in the image, and exposes its root to runtime provenance
checks. Standard and Pro prepared
datasets contain one row per Task; the Profile/evaluator expands its configured
contiguous rollout prefix (50 for matched OpenPI and Pro, 20 for the lifelong
profile) and owns settling and policy horizons.

For a Podman installation requiring an explicit NVIDIA OCI runtime, add
`--runtime /absolute/path/to/nvidia-container-runtime`. Without `--gpu`, exec
does not request GPU access. The command's exit status is preserved and the
owned container is removed on exit.

## Prepare and evaluate

The packaged target50 catalog contains one row per task. It can be prepared on
the host without importing the simulator:

```bash
python -m alphaapollo.data_preprocess.robotics.prepare_robocasa \
  --environment-version robocasa-b4684e6ee37d377cc392e98302a6b916d588b415+robosuite-5ce6643f3092639d08f7b0f90ed1c6a84f50552c \
  --source-revision b4684e6ee37d377cc392e98302a6b916d588b415 \
  --suite all --splits test --output-root "$ROBOTICS_ROOT/data"
```

See [source provenance and catalog migration](../../alphaapollo/data_preprocess/robotics/UPSTREAM.md#robocasa365-official-openpi-protocol)
for catalog generation and validation. Old fixed-scene snapshots and prepared
datasets must be regenerated.

The existing evaluation CLI is `python -m alphaapollo.workflows.robotics`.
Run it inside the image with your resolved YAML configuration and an external
RoboCasa OpenPI service. This integration supports the Direct and Agent drivers
of the robotics evaluation workflow. Ordinary `execution.mode: workflow` with
the built-in `backend.type: robocasa` is retired: validation rejects it before
resource acquisition because this route cannot bind instructions sampled at
reset. Use the version-2 Robotics configuration without `execution.mode` and the supported prepared
OpenPI task streams. The Direct and Agent recipe leaves are:

- `examples/robotics/configs/runs/robocasa365_openpi_pi05_direct.yaml`
- `examples/robotics/configs/runs/robocasa365_openpi_pi05_agentic.yaml`

Keep `execution.concurrency: 1` and `resume: false`. Task streams must start at
rollout zero and use contiguous rollouts. The evaluator replaces the catalog's
task-name placeholder with the actual instruction sampled by Gym for each
episode. Replanning uses five actions per policy query.

The container mounts the Apollo package and verifier scripts read-only, plus
the data/output/cache directories under the runtime root. Resolve environment
variables and place the final configuration, datasets and outputs within these
mounted paths. The inference endpoint must be reachable from the container. Add
`--network host` to `containers exec` when using a service listening on the
host loopback address; container networking otherwise retains its default isolation.
Model serving and planner credentials use the existing deployment mechanism.

## Scope and validation boundary

### LIBERO adapter ownership

LIBERO and LIBERO-Pro share `backends/libero/`:

- `adapter.py` owns task binding, reset/step orchestration, episode state transitions
  and recorder lifecycle. Its
  `harness.Session` base owns the executor thread, lock and episode status.
- `validation.py` owns prepared-task metadata and registry identity checks, along
  with the shared protocol/action constants. Existing validation imports from
  `libero` and `libero.adapter` re-export this single implementation.
- `recording.py` projects each measured step into the shared EpisodeRecorder's
  trace/video format. It receives recorder and episode status explicitly; reset-time
  recording failures propagate, while step-time failures retain simulator outcomes.
- `injected.py` implements the explicit diagnostic suite/environment factory seam.
  Production execution uses `protocol.Benchmark`; the adapter composes the selected
  factory and does not implement a second environment lifecycle.
- `observation.py` is a composed converter that owns image encoders and camera/depth
  caches. The adapter supplies the native environment and episode metadata explicitly.
- `control.py` contains stateless continuous-action validation, pose conversion and
  preview functions. The adapter
  supplies the environment and measured observation and validates lifecycle access.
- `protocol.py` owns contiguous task rollouts and the Apollo step result, count,
  task identity and horizon. Only `_HarnessBenchmark` accesses the upstream `_env`
  and `_task_suite` fields. It uses public methods without overriding an upstream
  private initialization hook. A missing field fails during
  construction; a harness revision update must revalidate this boundary.
- Pro's policy instruction comes from its hash-verified published BDDL. Its
  registry derives language from filenames, so that label is retained separately
  as `registry_language`; preparation and runtime share one instruction parser.
  The parser matches the native PDDL scanner's lowercase and whitespace handling.
  Pro builder version 4 requires regenerating prepared data from those assets;
  runtime verification rejects earlier rows with differently cased instructions.
- `imaging.py` owns shared robosuite RGB/depth/camera primitives, while
  `schemas.simulator_json_value` owns array/scalar projection into JSON records.

Run the native stream and Workflow lifecycle checks in the configured LIBERO
runtime with `ALPHAAPOLLO_RUN_LIBERO_WORKFLOW_SMOKE=1` and the renderer selected:

```bash
python -m pytest -q tests/common/execution/robotics/test_libero_protocol.py \
  tests/workflows/test_robotics_workflow_libero.py
```

These checks use real LIBERO reset/step/render/cleanup with scripted actions.
They do not measure policy performance or validate the separate Pro asset runtime.

In the separate LIBERO-Pro runtime, set `ALPHAAPOLLO_LIBEROPRO_ASSETS` to its
verified published snapshot and enable the Pro checks:

```bash
ALPHAAPOLLO_RUN_LIBEROPRO_SMOKE=1 python -m pytest -q \
  tests/common/execution/robotics/test_liberopro_runtime.py
```

The Pro checks prepare each of the 16 published cells from real assets, then
exercise its first task's RGB rendering, observation projection, action preview,
step, contiguous reset, forged-instruction rejection and cleanup. A separate policy evaluation is still
required to measure performance.

This boundary covers RoboCasa, LIBERO and the 16 published LIBERO-Pro cells.
Parallel launching, remote workers, shared inference batching, CALVIN and
RoboMME remain separate work.

Source/import checks do not prove that every asset or task can load. Runtime
smokes should exercise reset, observation, step and cleanup. Mock-based contract
tests do not establish policy performance; historical image smokes must be
rerun after changing the container recipe. Formal LIBERO/Pro runs additionally
require content-verified source, assets, prepared-task and reset provenance.


## Updating pinned sources

Edit the shared versions.json manifest after reviewing the upstream changes.
The source locator resolves ALPHAAPOLLO_ROBOTICS_SOURCES at each verification;
importing the runtime does not freeze the source directory.

Evaluation YAML and task-catalog metadata retain explicit version provenance.
Update the selected profile/environment configuration and regenerate the catalog
when simulator versions change; do not relabel old prepared datasets. The
consistency tests detect mismatches between those artifacts, the manifest and
the pinned harness Dockerfile. Rebuild the image and repeat runtime smokes.
