# RoboDojo in AlphaApollo

How AlphaApollo prepares RoboDojo datasets, wires the simulator worker and policy server, and launches evaluation runs. For tool contracts, default-toolset variants, and limitations, see [robodojo-default-toolset.md](../../docs/domains/robotics/robodojo-default-toolset.md). Full documentation index: [docs/domains/robotics/README.md](../../docs/domains/robotics/README.md).

## Runtime Layout

AlphaApollo drives the pinned `vla-evaluation-harness` RoboDojo benchmark inside an isolated task worker process (one per native task):

```mermaid
flowchart TD
  Dataset[Prepared tasks and frozen asset manifest] --> Evaluator[Apollo evaluator]
  Evaluator --> Method[Direct VLA or Agent]
  Method --> Tools[Default toolset / vla_act / control_arm]
  Tools --> Backend[Apollo RobotBackend]
  Backend --> RPC[Serial loopback RPC]
  RPC --> Worker[Isolated task worker]
  Worker --> Benchmark[Native RoboDojoBenchmark]
  Benchmark --> Isaac[RoboDojo / Isaac Sim]
  Tools --> Policy[Native RoboDojoPi05ModelServer]
  Policy --> OpenPI[OpenPI checkpoint and normalization]
  Worker --> Evidence[Actual layout / success / partial score / actions]
  Evidence --> Report[Apollo episode and aggregate report]
```

Environment creation, `reset`, `make_obs`, `step`, reward evaluation, and termination stay inside the native benchmark. Consecutive episodes of the same task reuse the worker and layout cursor; switching tasks starts a new worker.

The worker runs synchronously on its main thread, serves serial loopback RPC, records per-episode evidence, provides robot-only IK (`control_arm` / `move`), enables Isaac's conveyor extension when required, and reuses camera views across soft resets (`capture_lifecycle=soft_reset_reuse_v1`) to avoid Vulkan descriptor/VRAM growth. Agents only see three upright `640x480` RGB cameras (`fixed_camera`, `left_wrist_camera`, `right_wrist_camera`), measured dual-arm state, and camera calibration when enabled. Ground-truth object poses, layouts, and scorer internals are never exposed.

## Prerequisites

Pinned upstream revisions live in `alphaapollo/domains/robotics/runtime/versions.json`:

- `vla-evaluation-harness`: `5cf77e86884d3efa2a398c55343338dd6701c748`
- `robodojo`: `ee67a1468510da7624a089164402359f2afc72c8`
- `robodojo-openpi`: `432f82b1758c5b1202e42a3dfe014546dbc50871`
- OpenPI checkpoint: `pi05_base_aloha_full_sim_arx-x5_seed_0`, `RoboDojo-sim-arx_x5-joint-0/59999` with `assets/arx_x5_sim/norm_stats.json`

Keep three Python environments separate: the Apollo client (`robodojo-client` extra plus `openpi_client` and `pyarrow`), the RoboDojo/Isaac Sim worker environment, and the OpenPI policy environment. Set `ALPHACORE_ROBOTICS_SOURCES` to a directory containing a clean `vla-evaluation-harness` checkout at the pinned revision.

For GPT configs via Pi Coding Agent, sign in on the host before launching (credentials stay in host `auth.json` and are never mounted into episode containers):

```bash
pi
# Inside Pi: /login openai
pi auth check --provider openai --json
```

## Preparation and Launch

### 1. Prepare the dataset

Generate public/private Parquet splits and the frozen `private/robodojo_panel.json` manifest from a clean RoboDojo checkout:

```bash
export APOLLO_ROBODOJO_CHECKOUT=/path/to/clean/RoboDojo
python -m alphacore_cli.evaluation.data_robotics_prepare_robodojo \
  --native-checkout "$APOLLO_ROBODOJO_CHECKOUT" \
  --eval-seed 0 \
  --output-root /path/to/prepared
# Optional: --memory (4-task memory60 panel)
# Optional: --extra-episode-steps 1000 (write to a separate output version/dir)
export ALPHAAPOLLO_ROBODOJO_DATASET=/path/to/prepared/robodojo_panel60/v1
```

`simulator_seed` selects layout group `0`, `1`, or `2` (physics startup always uses seed `0`). Coverage runs consecutively from layout slot `0`; reset failures advance to the next reserve layout unless `environment.options.backend.options.require_exact_layout: true` is set. For interrupted diagnostic runs, `--resume-layout-cursor N` starts at layout `N` (`last_actual_layout_id + 1`) and marks `policy_stream_restarted=true`.

### 2. Start optional sidecars

Default `P1` runs need no external services. To run `P1 + MoGe-2 + VLA` (`robodojo_default_toolset_programs_single_view_vla_gpt.yaml`), start both sidecars first:

- MoGe-2 single-view `locate` service (`http://127.0.0.1:18990`): see [robodojo-default-toolset.md](../../docs/domains/robotics/robodojo-default-toolset.md#sidecar-services).
- Shared π0.5 VLA server (`127.0.0.1:18830`): see [robodojo-shared-vla.md](../../docs/guides/robodojo-shared-vla.md).

### 3. Launch a run

Apollo invokes two loopback modules through your configured worker/policy launcher commands:

| Role | Module | Arguments supplied by Apollo |
|---|---|---|
| Worker | `alphaapollo.domains.robotics.runtime.backends.robodojo.worker` | task, native-checkout, eval-seed, output, port, eval-manifest, case-file |
| Policy | `alphaapollo.domains.robotics.policy.serving.robodojo_server` | checkpoint, host, port, identity-output |

Run an evaluation with `alphaapollo.workflows.robotics`:

```bash
export ALPHAAPOLLO_ROBOTICS_RUN_DIR=/path/to/run-out
export ALPHAAPOLLO_ROBOTICS_ARTIFACT_ROOT=/path/to/run-artifacts

# Baseline (P1, GPT)
python -m alphaapollo.workflows.robotics \
  --config examples/robotics/configs/runs/robodojo_default_toolset_gpt.yaml

# P1 + MoGe-2 + VLA (GPT)
python -m alphaapollo.workflows.robotics \
  --config examples/robotics/configs/runs/robodojo_default_toolset_programs_single_view_vla_gpt.yaml
```

## Run Configs

All RoboDojo configs live under `examples/robotics/configs/runs/`:

- Default-toolset agent configs (`robodojo_default_toolset*.yaml`, 9 files): documented in [robodojo-default-toolset.md](../../docs/domains/robotics/robodojo-default-toolset.md#run-configs). Primary entry points are `robodojo_default_toolset_gpt.yaml` (GPT `P1`), `robodojo_default_toolset.yaml` (Qwen `P1`), and `robodojo_default_toolset_programs_single_view_vla_gpt.yaml` (`P1 + MoGe-2 + VLA`).
- Fast-10 / official-loop / general baselines: `robodojo_fast10_agentic.yaml`, `robodojo_fast10_direct.yaml`, `robodojo_fast5x50_direct_officialloop.yaml`, `robodojo_general_served.yaml`.
- Direct & agentic π0.5 panels: `robodojo_pi05_direct.yaml`, `robodojo_pi05_harness.yaml`, `robodojo_pi05_agentic.yaml`, `robodojo_pi05_agentic_shared.yaml`, `robodojo_pi05_parallel.yaml`, `robodojo_memory_direct.yaml`, `robodojo_memory_harness.yaml`, `robodojo_official_harness.yaml`.
- Offline replay diagnostic: `robodojo_replay.yaml` (see [replay-equivalence.md](../../docs/domains/robotics/evaluation/replay-equivalence.md)).

## Action Contracts & Evidence

- `vla_act` executes 50×14 action chunks (left 6 joints + opening, right 6 joints + opening) with gripper openings clipped to `[0, 1]` (`0` = closed).
- Direct arm/primitive tools (`control_arm`, `move_to`, `retreat`, `rotate_wrist`, `set_gripper`) work in `environment_origin` using robot-only DLS IK and preserve boolean gripper intent (pass `hold_gripper_closed` / `other_grippers_closed` after a continuous VLA call).
- Each episode writes reset metadata, actual layout ID, observation fingerprints, executed actions, and `evaluation_outcome.json` (binary success and tiered `native_score`). Use [robodojo-inspector](../../docs/domains/robotics/robodojo-inspector/README.md) to browse trajectories and [tool-metrics](../../docs/domains/robotics/evaluation/tool-metrics/README.md) for batch diagnostics.
- Smoke runs and fixed-seed replays verify runtime wiring, reset stability, and accounting, not statistical equivalence to published success rates. Compare methods paired on identical scenes and simulator pins (see [eval_setting.md](../../docs/domains/robotics/eval_setting.md)).
