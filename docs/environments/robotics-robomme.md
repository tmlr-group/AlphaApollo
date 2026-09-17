# RoboMME evaluation

RoboMME uses the existing AlphaApollo episode controller, planner runtime, tool
registry, artifact store and evidence reader. Direct, AlphaApollo Agent and Pi
share the same public observations and MME policy. The shipped recipes request
**diagnostic** scope; completing 800 episodes does not certify a formal score.

Related work: [#526](https://github.com/tmlr-group/AlphaApollo/issues/526).

## Simulator adapter

The single public `backends/robomme.py` adapter calls the pinned upstream
`RoboMMEBenchmark.reset`, `step` and `cleanup` methods and uses the shared
harness session lifecycle. It preserves AlphaApollo history and evidence;
it does not invoke simulator reset or step alongside upstream. There is no
separate native RoboMME runtime or fallback.

Upstream's model-facing `make_obs` drops historical joint/gripper states and
sends the video only once, so the adapter consumes raw reset/step observations.
Every aligned reset frame, including the execution start frame, remains in the
MME conditioning history. A pin-bound, instance-local observer preserves reset
info and the separate terminated/truncated flags that upstream's return schema
otherwise omits. It also propagates cleanup failures that upstream suppresses.
Subgoals and oracle fields remain outside public observations.

CPU contract tests exercise the actual pinned benchmark methods with a
constructed physics scene, including the 20-action prediction/16-action prefix
controller. Those tests and earlier native simulator/model runs are not a real
physics or model smoke result for this new default route.

## Dependencies

Initialize the pinned harness and policy sources from the repository root.
The simulator checkout is provided by its container image:

```bash
git submodule update --init third_party/vla-evaluation-harness \
  third_party/robomme_policy_learning
```

| Source | Revision | Role |
| --- | --- | --- |
| `vla-evaluation-harness` | `5cf77e86884d3efa2a398c55343338dd6701c748` | Default RoboMMEBenchmark simulator lifecycle |
| Container `robomme_benchmark` | `856bc3a189d4172f3f47dbee4424d585f8d78db3` | Official simulator, public-test episode metadata and wrapper |
| `robomme_policy_learning` | `ecf086c3be7c2223167d9bb2f6ef1f0a6e24353b` | Official MME-VLA policy and history implementation |

Keep the evaluator and MME policy in separate Python environments; manage the
RoboMME simulator through the shared harness container manager. The thin image
compatibility layer retains the existing simulator pin and Python 3.11
compatibility; these are adapted images, not pristine upstream Docker images.
The policy retains its own official frozen lock.

```bash
bash requirements/install.sh robotics --env robomme \
  --engine podman --root "$ROBOTICS_ROOT"
bash requirements/install.sh robotics --env robomme --component policy \
  --venv "$POLICY_ENV" --python python3.11
```

Set `ROBOTICS_ROOT` to an operator-owned absolute data-disk directory; it is
required by every container operation. Model caches and temporary files also
belong in operator-owned storage. See [the setup guide](../../requirements/robotics-robomme/README.md)
for policy caches, compatibility requirements and explicit real reset/step
verification. Existing formal publication gates are unchanged.

## Prepare the public test split

```bash
export DATA="$ROBOTICS_ROOT/data"
python -m alphaapollo.common.execution.robotics.containers exec \
  --env robomme --root "$ROBOTICS_ROOT" -- \
  python -m alphaapollo.data_preprocess.robotics.prepare_robomme \
    --output-root "$DATA"
```

The resulting `robomme_public_test/v1` build contains 16 tasks and 50 fixed
episodes per task. The preparer verifies metadata against the pinned Git tree.
It separates public statements from private simulator payloads. Seeds,
difficulty and episode indices come from official test records.

Official task language is generated during reset. The prepared statement is
therefore an explicit placeholder. Before the first policy or planner call,
the controller replaces it with `task_goal[0]` from that episode's actual reset.
The resolved instruction is retained in episode evidence.

## Start the two services

Run the worker in the simulator container with one explicitly selected GPU:

```bash
python -m alphaapollo.common.execution.robotics.containers run \
  --env robomme --engine podman --root "$ROBOTICS_ROOT" \
  --gpu "$SIMULATOR_GPU" --port 8766 \
  --artifacts "$ROBOTICS_ROOT/runs/robomme-001/artifacts"
export ALPHAAPOLLO_ROBOMME_ENDPOINT=http://127.0.0.1:8766
```

Use a new worker for each run. The evaluator uses the base URL with protocol
version 2; its transport appends `/call`. Put prepared data under `$ROBOTICS_ROOT/data` and artifacts in the explicit
artifact directory; these are mounted at the same absolute paths.

Run MME with the **policy** Python, explicitly selecting an available GPU:

```bash
CUDA_VISIBLE_DEVICES="$POLICY_GPU" OPENPI_DATA_HOME="$MODEL_CACHE" \
python -m alphaapollo.common.generation.vla.mme \
  --checkout third_party/robomme_policy_learning \
  --checkpoint "$CHECKPOINT/79999" --archive "$CHECKPOINT/79999.zip"
```

Use the official `Yinpei/perceptual-framesamp-modul` release at revision
`c0f565dd40082f32863b3ee9db99de5ed5d3d4e0`. The archive SHA256 is
`2bfde48a0e9c616c87afcac5359b69f281689765e1af3fecbbec5c918e6faa62`.
The service verifies the archive and every loaded params/assets file. The
checkpoint parent must contain the official `history_config.txt` with exactly
`perceptual-framesamp-modul.yaml`; the cache must already contain
`big_vision/paligemma_tokenizer.model`. Loading does not download missing assets.
It requires a JAX GPU runtime. One policy service admits one active episode
connection and resets both memory and the policy RNG between episodes.

## Run Direct, AlphaApollo or Pi

Use the **evaluator** Python and fresh output directories:

```bash
export ALPHAAPOLLO_ROBOMME_DATASET="$DATA/robomme_public_test/v1"
export ALPHAAPOLLO_ROBOTICS_ARTIFACT_ROOT="$RUN/artifacts"
export ALPHAAPOLLO_ROBOTICS_RUN_DIR="$RUN/direct"
./examples/robotics/run_robomme.sh --driver direct \
  --task counting:0:PickXtimes --rollout 0
```

Omitting task/suite/rollout filters selects all 800 public-test episodes.
`--dry-run` checks inputs and prints the command without contacting services.
For AlphaApollo, choose `--driver alphaapollo` and set
`ALPHAAPOLLO_AGENT_BASE_URL` and `ALPHAAPOLLO_AGENT_MODEL`. An optional API key
comes from `ALPHAAPOLLO_AGENT_API_KEY`. For Pi, choose `--driver pi`, set
`ALPHAAPOLLO_AGENT_MODEL` and `ALPHAAPOLLO_PI_PROVIDER`, and configure its CLI.
Pi results remain diagnostic. Each concurrent worker needs an exclusive
simulator lease and a separate MME service; a shared stateful policy is rejected.
The simulator worker belongs to one evaluation run. Multiple episodes in that run
use reset; finishing the run closes the backend permanently. Start a fresh worker
process before the next run, even if the old HTTP listener is still reachable.
The MME service can accept the next run after the previous connection releases
its exclusive session.

## Public protocol and evidence

- Reset retains every aligned conditioning frame, including the initialization
  frame and `exec_start_idx`; there is no extra LIBERO settling phase.
- The policy predicts 20 eight-dimensional absolute joint actions; the
  controller executes prefixes of at most 16. The official wrapper owns Stick
  action handling. No LIBERO image rotation or gripper conversion is applied.
- Both agents can use `vla_act`, `finish`, `view_env_state`, `review_history`
  and `inspect_image`. Complete conditioning and execution history remains
  accessible beyond 32 frames. Observation tools do not advance physics.
- Oracle subgoals, hidden state, depth and geometry tools are excluded from the
  selected public protocol. Language or `finish` cannot assert success.
- The episode counter records external action calls. Demonstration,
  initialization and terminal native counters are audited separately when
  available; unknown counters stay unknown. External action 1301 takes timeout
  priority over success, matching the official evaluation loop.
- Reset/model errors invalidate an episode. An uncertain remote action is
  never resent. Normal native failure or timeout is a valid failed episode.
- RoboMME writes evidence schema v6; existing benchmarks continue to write v5.
  Version 6 stores each history frame and artifact record once, with counts
  and digests identifying observation prefixes. Readers verify history alignment,
  resolved instruction, action prefixes, terminal evidence, task identity and
  seed consistency. Images remain separate content-addressed artifacts.

Use `python -m examples.robotics.acceptance --help` for the
comparison, planner and full RoboMME gates. Mock tests and incomplete telemetry
cannot certify a real run. Runtime/asset verification and the required real
evaluations remain separate acceptance requirements.
