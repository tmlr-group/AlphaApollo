# VLABench through the VLA evaluation harness

VLABench follows the LIBERO/RoboCasa composition path:

```text
robotics_evaluation → Direct/Agent driver → public VLA adapter
                   → VLABenchBackend → pinned harness Benchmark → VLABench
```

## Ownership

| Module | Responsibility |
| --- | --- |
| `backends/vlabench/adapter.py` | Bind prepared tasks and reset contexts; project results into RobotBackend records |
| `contracts.py` | Task validation, absolute 7-D ActionLayout, public benchmark seam |
| `protocol.py` | Public harness lifecycle, official environment reset, IK action conversion, native terminal flag and metrics |
| `observation.py` | Three camera roles, PNG artifacts, public proprioception |
| `recording.py` | Four-camera video and trace projection over the shared EpisodeRecorder |
| `runtime.py` | Verify source identity and read official episode configs/horizons |
| `generation/vla/adapters/vlabench_openpi.py` | Policy inputs, identity validation and action output validation |

The adapter reuses `harness.Session` for serialized operations on one simulator
thread. The protocol subclasses the pinned `VLABenchBenchmark` and uses its public
`start_episode`, reset/step and recorder contracts. It does not call harness private
functions or read its private environment/result fields. No per-step event loop is
created. Simulator imports are delayed until activation.

### Integration boundaries

```text
Workflow config / profile / prepared Track 1 rows
  → robotics evaluator + Direct VLA driver
  → VLABenchOpenPIAdapter.infer (policy input conversion)
  → OpenPIClientPolicy / public WebSocket transport → external π0 model
  → validate the 50-action prediction; execute 5 actions before replanning
  → VLABenchBackend.execute
  → BenchmarkSession.step (synchronous, on the simulator owner thread)
  → VLABenchBenchmark subclass → native IK and environment.step
  → RobotTransition → controller outcome and persisted evidence
```

The pinned harness's default VLABench implementation is a delta-action demo.
Our `protocol.Benchmark` subclasses it through public lifecycle methods and
implements the model-card OpenPI evaluation protocol: configured resets, absolute
end-effector actions, native `last()` scoring and terminal metrics. This is a
harness integration with an explicit benchmark protocol, rather than running the
default demo unchanged.

| Boundary | Contract and owner |
| --- | --- |
| Adapter → protocol | `BenchmarkSession`: `start_episode`, `result`, `step`, `steps_used`, `cleanup`; declared in `contracts.py` |
| Thread and shutdown lifecycle | Shared local `backends/harness.py::Session`; LIBERO, RoboCasa and VLABench use the same owner-thread disposal and executor shutdown |
| Recorder lifecycle | Benchmark-specific adapter hooks; LIBERO preserves its caller-thread flush contract |
| Upstream harness | Public methods and `StepResult`; no access to upstream `_env`, `_last_result`, `_steps` or other private state |
| Headless native environment | `load_environment` temporarily bypasses public PCD registration during RGB-only construction and restores it in `finally`; this compatibility workaround still needs review when upgrading VLABench |
| Diagnostic controls | MSAA synchronization and fixed XLA caches belong to separate diagnostic scripts and run records; they are not production adapter defaults |

The leading-underscore fields in `VLABenchBackend` belong to this repository's
`Session` extension contract, not to the external harness. Result conversion,
policy input conversion and native simulation each have a separate owner.

Current execution accepts `last()` as success and a correctly aligned native
horizon as failure. The obsolete `environment_last_without_success` execution
exception has been removed. The evidence reader retains support for that reason
only to read historical records; historical experiment files are unchanged.

## Reference and differences

Pins are owned by `common/execution/robotics/versions.json`:

- Harness: `5cf77e86884d3efa2a398c55343338dd6701c748`.
- [VLABench evaluator](https://github.com/OpenMOSS/VLABench/blob/cf588fe60c0c7282174fe979f5913170cfe69017/VLABench/evaluation/evaluator/base.py): `cf588fe60c0c7282174fe979f5913170cfe69017`.
- [Shiduo OpenPI model-card `main` client](https://github.com/Shiduo-zh/VLABench-openpi/blob/4483d1da6332da44115fe530e4e6fdd89bd57b13/examples/vlabench/eval.py): `4483d1da6332da44115fe530e4e6fdd89bd57b13`.

| Setting | This integration | Reference / limitation |
| --- | --- | --- |
| Coverage | Track 1, 10 tasks × 50 configs | Other tracks are unsupported |
| Reset | Official config, no random initialization, new environment per episode; load_env reset plus evaluator reset | Same two resets as the pinned evaluator |
| Settling | Native reset_wait_step=10; evaluator adds zero actions | Native reset performs both gravity-disabled and restored settling phases |
| Horizon | Per-task config, default 200, ceiling 300 | Same evaluator lookup |
| Policy | `pi0_ft_vlabench_primitive`, chunk 50, execute 5 before replanning | Pinned Shiduo client/config |
| Images | Front, right, wrist; upright 480×480; server owns resizing | Original VLABench OpenPiPolicy omits the required second image |
| State | Position minus training offset (0,-0.4,0.78), XYZ Euler, binary gripper signal | Shiduo reference |
| Public gripper observation | `gripper_closed` boolean; no inferred finger positions in metres | The pinned Franka `get_ee_open_state` returns true when both fingers are below 0.035 m despite its name; the model receives the original 0/1 value |
| Action | Absolute pose; add fixed training origin (0,-0.4,0.78); IK once; gripper >=0.1 opens | Model-card `main` client; layout v2 and adapter v3 distinguish the former live-base interpretation |
| Instruction | Live `task.get_instruction()` from the selected official episode | No replacement by a task-name placeholder |
| Success | Native `timestep.last()` after each policy action | Same as the pinned reference evaluator; no additional task-condition query |
| Terminal metrics | Native intention score at threshold 0.1 and task progress | Computed even for success-rate evaluation, matching the reference; metric exceptions invalidate the episode |
| Randomness | Configured episodes are not reseeded at reset; reset evidence says so | The reference's seed argument is not applied for configured episodes; cross-process equality additionally requires controlled model RNG and compilation |
| Process NumPy RNG | VLABench profile uses `numpy_seed: null`, so no extra seeding | The reference declares `Args.seed=7` but does not apply it; LIBERO/RoboCasa profile defaults are unchanged |
| Model transport | Official MessagePack codec and frames; public WebSocket connect/close API, heartbeat disabled | Application inference deadline remains enforced; cold JAX compilation can exceed the upstream client's default heartbeat timeout |
| Production scheduling | One client and episode at a time (`concurrency=1`, no resume) | Public `multi_run_vlabench.sh` launches parallel task processes; serial runs use a different shared model-RNG call order |
| Headless | Scoped PCD-registration bypass; RGB-only observations | Same motivation as harness workaround; no point-cloud capability is advertised |
| Errors | Invalidate episode and retain failure evidence; release resources | Reference catches errors and can omit them from the denominator |
| Reporting | Report valid-only and all-requested success rates, invalid episodes and model-call receipts | Historical results below identify their source snapshots; reruns must use a separate output tree and fresh model services |

The [seed-4 fixed-cache diagnostic](vlabench/results/painting-seed4-fixed-cache.json)
measured 50/50 paired episode outcomes and all 962 model-call inputs, RNG states
and action hashes equal between unchanged native and harness. Both scored 14/50.
This establishes agreement under those recorded controls; it is not a claim that
uncontrolled cold model compilations or the author's published run are identical.

## Run on a server

Build through the existing container entry point. The image is derived from the
pinned harness Dockerfile, retains source Git identities, and fails if the asset
download fails. It does not install a simulator in the host environment.

Before these commands, install the approved host Core CLI and export the approved
Core/CLI/Diana selection using [the shared image prerequisites](../environments/robotics-harness.md#sources-and-installation).
Keep `ALPHAAPOLLO_ROBOTICS_PROVIDER_MANIFEST` set to that generated file in the
same shell; the common `packages` manifest cannot be passed directly.

The pinned OpenPI fork references a LIBERO submodule commit that its remote no
longer serves. Client installation skips the unused ALOHA/LIBERO submodules using
Git configuration scoped to that command. The OpenPI commit remains pinned, and
the image verifier checks the installed client's VCS provenance.

```bash
bash requirements/install.sh robotics --env vlabench --root /path/to/vla-runtime
python -m alphaapollo.common.execution.robotics.containers exec \
  --env vlabench --root /path/to/vla-runtime -- \
  python /opt/alphaapollo/requirements/robotics-vlabench/verify.py
python -m alphaapollo.common.execution.robotics.containers exec \
  --env vlabench --root /path/to/vla-runtime --gpu 0 -- \
  python /opt/alphaapollo/requirements/robotics-vlabench/verify.py \
  --smoke --artifacts /path/to/vla-runtime/outputs/smoke
python -m alphaapollo.common.execution.robotics.containers exec \
  --env vlabench --root /path/to/vla-runtime -- \
  python -m alphaapollo.data_preprocess.robotics.prepare_vlabench \
  --output-root /path/to/vla-runtime/data
```

Use `examples/robotics/configs/runs/vlabench_openpi_pi0_direct.yaml` with the Robotics CLI:

```bash
python -m alphaapollo.workflows.robotics \
  --config examples/robotics/configs/runs/vlabench_openpi_pi0_direct.yaml \
  --set execution.coverage.rollouts=all
```

Set `ALPHAAPOLLO_VLABENCH_DATASET`, `ALPHAAPOLLO_ROBOTICS_ARTIFACT_ROOT`,
`ALPHAAPOLLO_ROBOTICS_RUN_DIR`, `ALPHAAPOLLO_OPENPI_HOST`, `ALPHAAPOLLO_OPENPI_PORT`
and `ALPHAAPOLLO_OPENPI_CHECKPOINT_ID`. The external server must report the selected
fork/config/checkpoint through the existing OpenPI identity handshake. Raw upstream
servers without this metadata are intentionally rejected; managed serving currently
supports the existing LIBERO deployment only.

The model server uses a separate Python 3.11 environment created from the pinned
OpenPI checkout with `uv sync --frozen --no-dev`. Retain that checkout's `uv.lock`:
it selects JAX/JAXlib 0.5.0, Flax 0.10.2, Orbax 0.11.1 and NumPy 2.0.2. The
simulator stays in the harness image with MuJoCo 3.2.2, dm-control 1.0.22 and
NumPy 1.25.0; do not install the model server's NumPy into that image. Historical
measurements in the results directory retain their original code and environment identities.

The diagnostic example selects the first rollout of each task. A GPU smoke is not
a Direct VLA result, and constructed-physics contract tests are not simulator or
image-build evidence. Do not compare these checks to a leaderboard success rate.

## Results and current validation

See the [latest experiment tables and protocol boundaries](vlabench/results/README.md)
and [PR validation record](vlabench/validation.md). Historical results retain their
original source identities; they are not reruns of the later main-branch adaptation.
