# RoboCasa through vla-evaluation-harness

This integration replaces RoboCasa's direct simulator construction with the
pinned harness benchmark. Other benchmarks retain their existing installers.

## Call path

```text
AlphaApollo robotics evaluation
  -> RoboCasaBackend
  -> RoboCasa Benchmark adapter
  -> vla_eval.benchmarks.robocasa365.RoboCasa365Benchmark
  -> official RoboCasa Gym wrapper
  -> robosuite / MuJoCo
```

The harness supplies task registration, action decoding, observation extraction
and the simulator dependency recipe. AlphaApollo supplies its RobotBackend
contract, artifact storage, depth geometry and source verification. The small
Benchmark subclass aligns reset and termination with the official OpenPI
client: seed once per task, contiguous unseeded resets, zero settling, and stop
at first success. The model adapter passes 12-D actions to the official wrapper
and consumes its upright images.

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
inside the image; the host's existing LIBERO environment is unchanged.

From the repository root, choose a persistent disk directory for container
storage, build files, temporary files, datasets and outputs:

```bash
export ROBOTICS_ROOT=/path/to/robotics-runtime
git submodule update --init third_party/vla-evaluation-harness
bash requirements/robotics-robocasa/install.sh --root "$ROBOTICS_ROOT"
```

Podman is the default engine; `--engine docker` selects Docker. Builds need
network access and the upstream RoboCasa assets. For Podman, an existing
complete asset tree can be supplied using `--assets /absolute/path/to/assets`.
It is mounted read-only, content-hashed, and copied without replacing tracked
source files. Build receipts bind the image to its recipe, sources and assets.

Run a command in the image using an explicit physical GPU selection:

```bash
python -m alphaapollo.common.execution.robotics.containers exec \
  --env robocasa --root "$ROBOTICS_ROOT" --gpu "$ROBOTICS_GPU" -- \
  python /opt/alphaapollo/requirements/robotics-robocasa/verify.py
```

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

The existing evaluation CLI is `python -m alphaapollo.workflows.main`.
Run it inside the image with your resolved YAML configuration and an external
RoboCasa OpenPI service. This integration supports the Direct and Agent drivers
of the robotics evaluation workflow. Ordinary `execution.mode: workflow` with
the built-in `backend.type: robocasa` is retired: validation rejects it before
resource acquisition because this route cannot bind instructions sampled at
reset. Use `execution.mode: robotics_evaluation` and the supported prepared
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

This change includes RoboCasa, its harness image, preparation, the model
boundary and the minimal evaluator changes required by the official protocol.
Parallel launching, remote workers, shared inference batching, CALVIN,
LIBERO-Pro migration and RoboMME are deferred.

Source/import checks do not prove that every asset or task can load. Runtime
smokes should exercise reset, observation, step and cleanup. Mock-based contract
tests do not establish policy performance; historical image smokes must be
rerun after changing the container recipe. Runs remain diagnostic: this
integration does not certify official benchmark scores.


## Updating pinned sources

Edit the shared versions.json manifest after reviewing the upstream changes.
The source locator resolves ALPHAAPOLLO_ROBOTICS_SOURCES at each verification;
importing the runtime does not freeze the source directory.

Evaluation YAML and task-catalog metadata retain explicit version provenance.
Update the selected profile/environment configuration and regenerate the catalog
when simulator versions change; do not relabel old prepared datasets. The
consistency tests detect mismatches between those artifacts, the manifest and
the pinned harness Dockerfile. Rebuild the image and repeat runtime smokes.
