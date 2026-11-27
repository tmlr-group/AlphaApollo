# RoboDojo in AlphaApollo — Quickstart

Hands-on guide for preparing RoboDojo datasets, selecting run configurations, and launching RoboDojo agent or Direct-VLA evaluations in AlphaApollo.

For full reference documentation, see:
- **Default toolset architecture, tool contracts, and known limitations**: [robodojo-default-toolset.md](../../docs/domains/robotics/robodojo-default-toolset.md)
- **Unified rootless simulation environment (`rd-sim`, `rd-setup`, GPU sizing)**: [robodojo-sim-env.md](../../docs/domains/robotics/robodojo-sim-env.md)
- **Evaluation tiers, metrics, and protocol rules**: [eval_setting.md](../../docs/domains/robotics/eval_setting.md)
- **Shared π0.5 VLA policy server**: [robodojo-shared-vla.md](../../docs/guides/robodojo-shared-vla.md)
- **Complete public RoboDojo doc index**: [docs/domains/robotics/README.md](../../docs/domains/robotics/README.md)

## 1. Architecture & Ownership

Apollo drives the pinned `vla-evaluation-harness` RoboDojo benchmark directly in an isolated task worker process (one per native task):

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

- **Native benchmark ownership**: Environment construction, `reset`, `make_obs`, `step`, reward registration, termination, and partial scoring stay inside the native benchmark. Consecutive episodes on the same task reuse the benchmark worker and layout cursor; switching tasks starts a new worker.
- **Worker isolation & capture fix**: The worker runs synchronously on its process's main thread, adds serial loopback RPC, per-episode evidence, and robot-only IK (`control_arm` / default-toolset `move`), enables Isaac's conveyor extension when needed, and applies a soft-reset camera-view reuse fix (`capture_lifecycle=soft_reset_reuse_v1`) to prevent Vulkan descriptor/VRAM exhaustion across resets.
- **Public observations**: Three upright `640x480` RGB views (`fixed_camera`, `left_wrist_camera`, `right_wrist_camera`) and measured dual-arm state (plus camera calibration when enabled). No ground-truth object coordinates, layouts, or reward internals are exposed to the agent.

## 2. Run Config Catalog

All RoboDojo run configs live in `examples/robotics/configs/runs/`.

### Primary Default-Toolset Agent Recipes

| Role | Config | Toolset ID | Requirements |
|---|---|---|---|
| **Baseline (`P1`, GPT)** | `configs/runs/robodojo_default_toolset_gpt.yaml` | `robodojo_default_v1_2_4_programs` | Pi Coding Agent (OpenAI login) + Podman workspace image; RGB + calibration only |
| **Baseline (`P1`, Qwen)** | `configs/runs/robodojo_default_toolset.yaml` | `robodojo_default_v1_2_4_programs` | Pi Coding Agent (Qwen endpoint) + Podman workspace image; RGB + calibration only |
| **Recommended (`P1 + MoGe-2 + VLA`)** | `configs/runs/robodojo_default_toolset_programs_single_view_vla_gpt.yaml` | `robodojo_default_v1_2_4_programs_single_view_vla` | Same as `P1` + MoGe-2 single-view `locate` sidecar + shared π0.5 VLA server |

### Additional Default-Toolset Variants

| Config | Purpose |
|---|---|
| `configs/runs/robodojo_default_toolset_programs_gpt.yaml` | `P1` GPT recipe under a dedicated `run_id` (`robodojo-default-toolset-programs-gpt`). |
| `configs/runs/robodojo_default_toolset_programs_single_view_gpt.yaml` | `P1` + MoGe-2 single-view `locate` (no VLA). |
| `configs/runs/robodojo_default_toolset_programs_vla_gpt.yaml` | `P1` + gated `vla_act` (two-view `locate` only). |
| `configs/runs/robodojo_default_toolset_v1_2_4_lean_gpt.yaml` | Base `v1.2.4` lean-context control recipe (GPT, `max_actions_per_call: 16`). |
| `configs/runs/robodojo_default_toolset_v1_2_4_lean.yaml` | Base `v1.2.4` lean-context control recipe (Qwen, `max_actions_per_call: 16`). |
| `configs/runs/robodojo_default_toolset_workflow_gpt.yaml` | **Optional/experimental compatibility recipe** (not default/promoted): enables `workflow_control` and `physical_form_routing` (`mode: advisory`) on top of `P1`. |

### Other Supported RoboDojo Configs

| Config | Purpose |
|---|---|
| `configs/runs/robodojo_fast10_agentic.yaml` | Fast-10 agentic evaluation with the 9-tool surface and VLA. |
| `configs/runs/robodojo_fast10_direct.yaml` | Direct π0.5 VLA baseline on the Fast-10 profile. |
| `configs/runs/robodojo_fast5x50_direct_officialloop.yaml` | Direct π0.5 VLA on the 5×50 official-loop profile. |
| `configs/runs/robodojo_general_served.yaml` | Served outside-agent template on Fast-10 (minimal generic tool surface). |
| `configs/runs/robodojo_pi05_direct.yaml` / `robodojo_pi05_harness.yaml` | Direct π0.5 on `panel60_v1` (Apollo loop / pinned harness executor). |
| `configs/runs/robodojo_pi05_agentic.yaml` / `robodojo_pi05_agentic_shared.yaml` | Agentic π0.5 on `panel60_v1` (managed or shared external policy server). |
| `configs/runs/robodojo_pi05_parallel.yaml` | Parallel π0.5 evaluation recipe. |
| `configs/runs/robodojo_memory_direct.yaml` / `robodojo_memory_harness.yaml` | Direct π0.5 on the 4-task `memory60_v1` profile. |
| `configs/runs/robodojo_official_harness.yaml` | Direct π0.5 on the `official_v1` profile. |
| `configs/runs/robodojo_replay.yaml` | Model-free deterministic trace replay diagnostic (see [replay-equivalence.md](../../docs/domains/robotics/evaluation/replay-equivalence.md)). |

For full toolset details and known limitations, see [robodojo-default-toolset.md](../../docs/domains/robotics/robodojo-default-toolset.md).

## 3. Prerequisites & Environment Setup

1. **Unified simulation environment (recommended)**: Verify the host and export a clean read-only RoboDojo checkout via `rd-setup` (see [robodojo-sim-env.md](../../docs/domains/robotics/robodojo-sim-env.md) and [components/rdsim-worker.md](../../docs/domains/robotics/components/rdsim-worker.md)).
2. **Pinned versions**: Centralized in `alphaapollo/domains/robotics/runtime/versions.json`:
   - `vla-evaluation-harness`: `5cf77e86884d3efa2a398c55343338dd6701c748`
   - `robodojo` (reference pin): `ee67a1468510da7624a089164402359f2afc72c8` (or `fbfbbcb3801397fa00dcffaef3ca64d97c3fe76f` via `RDSIM_HOST_ROBODOJO` when launching through `rd-sim`)
   - `robodojo-openpi`: `432f82b1758c5b1202e42a3dfe014546dbc50871`
   - Policy config & checkpoint: `pi05_base_aloha_full_sim_arx-x5_seed_0`, `RoboDojo-sim-arx_x5-joint-0/59999` with `assets/arx_x5_sim/norm_stats.json`
3. **Separate runtime environments**: Keep Apollo client (`robodojo-client` extra + `openpi_client` + `pyarrow`), RoboDojo/Isaac worker, and OpenPI policy environments isolated.
4. **Pi Coding Agent login (for GPT recipes)**: Sign in on the host before running GPT configs:
   ```bash
   pi
   # Inside Pi: /login openai
   # Verify login readiness:
   pi auth check --provider openai --json
   ```
   Pi keeps credentials on the host (`auth.json`); credentials never enter the episode container.

## 4. Dataset Preparation

Prepare the public/private Parquet splits and frozen `private/robodojo_panel.json` manifest from a clean RoboDojo checkout (for `rd-sim` hosts, point `APOLLO_ROBODOJO_CHECKOUT` at `$RD_ROBODOJO_SRC`):

```bash
export APOLLO_ROBODOJO_CHECKOUT=/path/to/clean/RoboDojo
python -m alphacore_cli.evaluation.data_robotics_prepare_robodojo \
  --native-checkout "$APOLLO_ROBODOJO_CHECKOUT" \
  --eval-seed 0 \
  --output-root /path/to/prepared
# Add --memory for the four-task memory60 comparison.
# Add --extra-episode-steps 1000 into a separate version/directory for extended diagnostics.
export ALPHAAPOLLO_ROBODOJO_DATASET=/path/to/prepared/robodojo_panel60/v1
```

Key layout & seed rules:
- `simulator_seed` selects layout group `0`, `1`, or `2` (physics startup always uses seed `0`).
- Coverage starts at layout slot `0` and proceeds consecutively per task; reset failures skip to the next reserve layout unless `environment.options.backend.options.require_exact_layout: true` is set for strict fixed-layout comparisons.
- For interrupted diagnostic resumes only, `--resume-layout-cursor N` on the worker command starts at layout `N` (`last_actual_layout_id + 1`) and marks `policy_stream_restarted=true`.

## 5. Launching an Evaluation

### Optional Sidecars (for `P1 + MoGe-2 + VLA`)

1. **MoGe-2 single-view `locate` service** (default `http://127.0.0.1:18990`):
   ```bash
   python examples/robotics/services/single_view_locate.py \
     --moge-code /path/to/MoGe \
     --weights /path/to/moge-2-vitl/model.pt \
     --port 18990
   ```
2. **Shared RoboDojo π0.5 VLA server** (default port `18830`): follow [docs/guides/robodojo-shared-vla.md](../../docs/guides/robodojo-shared-vla.md).

### Worker & Policy Launchers

Apollo forwards arguments to two loopback-bound modules:

| Role | Module | Key Arguments Supplied by Apollo |
|---|---|---|
| Worker | `alphaapollo.domains.robotics.runtime.backends.robodojo.worker` | task, native-checkout, eval-seed, output, port, eval-manifest, case-file |
| Policy | `alphaapollo.domains.robotics.policy.serving.robodojo_server` | checkpoint, host, port, identity-output |

Set `ALPHACORE_ROBOTICS_SOURCES` to an external source root containing `vla-evaluation-harness` (checked for origin, revision, and clean tree). For `rd-sim` worker execution, configure `worker_command` with `rdsim_launch.py` as documented in [components/rdsim-worker.md](../../docs/domains/robotics/components/rdsim-worker.md).

### Running a Config

```bash
export ALPHAAPOLLO_ROBOTICS_RUN_DIR=/path/to/run-out
export ALPHAAPOLLO_ROBOTICS_ARTIFACT_ROOT=/path/to/run-artifacts

# Baseline (P1, GPT)
python -m alphaapollo.workflows.robotics \
  --config examples/robotics/configs/runs/robodojo_default_toolset_gpt.yaml

# Recommended (P1 + MoGe-2 + VLA, GPT)
python -m alphaapollo.workflows.robotics \
  --config examples/robotics/configs/runs/robodojo_default_toolset_programs_single_view_vla_gpt.yaml
```

## 6. Low-Level Action Contracts & Evidence

- **Direct VLA (`vla_act`)**: 50×14 proposals (left 6 joints + opening, right 6 joints + opening); gripper openings are clipped to `[0, 1]` (`0` = closed).
- **Direct arm/primitive tools (`control_arm`, `move_to`, `retreat`, `rotate_wrist`, `set_gripper`)**: Use the measured `environment_origin` frame and robot-only DLS IK; motion preserves validated boolean gripper intent (pass `hold_gripper_closed` / `other_grippers_closed` after a continuous VLA action).
- **Evidence & inspection**: Each episode records reset identity, layout selection, observation fingerprints, acknowledged actions, and `evaluation_outcome.json` (official binary success + tiered `native_score`). Inspect live or archived batches with [robodojo-inspector](../../docs/domains/robotics/robodojo-inspector/README.md) and compute per-tool diagnostics with [tool-metrics](../../docs/domains/robotics/evaluation/tool-metrics/README.md).
- **Validation boundary**: Passing integration smokes or fixed-seed replays validates runtime wiring, reset stability, and termination accounting — not statistical equivalence to published benchmark success rates. Compare methods paired on identical scenes and simulator versions (see [eval_setting.md](../../docs/domains/robotics/eval_setting.md)).
