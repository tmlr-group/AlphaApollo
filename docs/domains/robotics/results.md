# Robotics Results (RoboDojo)

Benchmark results for AlphaApollo on a 5-task subset of RoboDojo, evaluated with **GPT-6.1 Terra (low)** and **Qwen3.8-27B-FP8 (medium)**. See [ROBODOJO.md](../../../examples/robotics/ROBODOJO.md) for setup and [eval_setting.md](eval_setting.md) for full protocol details.

## Tasks and Splits

We evaluate five tasks from RoboDojo layout group `1` covering all four non-Open dimensions of the Agent Track (four rigid-object tasks plus one cloth-folding task):

| Task | Dimension | Type | Step Limit |
|---|---|---|---:|
| `arrange_largest_number` (`T3`) | Generalization | Rigid objects | 1,050 |
| `classify_objects` (`T5`) | Long-Horizon | Rigid objects | 1,100 |
| `build_tower` (`T6`) | Precision | Rigid objects | 1,050 |
| `fold_clothes` (`T8`) | Generalization | Deformable cloth | 500 |
| `cover_blocks` (`T10`) | Memory | Rigid objects | 800 |

`cover_blocks` (`T10`) replaces `classify_objects_by_language` (`T1`), which belongs to the Open dimension excluded from official Agent Track averages. These results cover this 5-task subset, not the full 42-task RoboDojo benchmark.

We report two splits:

- **Fast-50 (`layouts 0–9`)**: 5 tasks × 10 layouts = 50 episodes per method. Used for baseline comparisons across models.
- **Held-out layouts (`layouts 10–19`)**: 50 unseen layouts not used during development. All comparisons on this split run candidate and control head-to-head on the exact same layouts and GPUs, tested with exact two-sided McNemar p-values.

Metrics: **Success** (official 0/1 completion), **Score** (official tiered score in `[0, 1]`), **Turns** (mean LLM turns per episode), and **Tokens** (mean total tokens per episode).

## Methods

Each method builds on the previous layer. Recipes live in `examples/robotics/configs/runs/` (or AlphaDiana's `general_baselines/` for the two general baselines):

| Method | What It Uses | Recipe |
|---|---|---|
| **Direct VLA** | π0.5 policy only (no LLM; predicts 50 steps, executes 10 per call) | [`robodojo_fast10_direct.yaml`](../../../examples/robotics/configs/runs/robodojo_fast10_direct.yaml) |
| **Vanilla Model** | LLM with the 7 robot tools (`observe`, `locate`, `move`, `grasp`, `release`, `wait`, `finish`); no sandbox or code execution | AlphaDiana `general_baselines/` |
| **Pi Coding Agent** | LLM with the 7 robot tools plus a sandboxed shell (`read`, `bash`, `edit`, `write`) | AlphaDiana `general_baselines/` |
| **Default Tools** | Calibrated 7 robot tools + sandboxed Python relay (up to 32 robot actions per script call, stops on failure) | [`robodojo_default_toolset_gpt.yaml`](../../../examples/robotics/configs/runs/robodojo_default_toolset_gpt.yaml) / [`robodojo_default_toolset.yaml`](../../../examples/robotics/configs/runs/robodojo_default_toolset.yaml) |
| **AlphaApollo (no skills/workflow)** | Default Tools + single-view depth (`MoGe-2`) + callable π0.5 policy (`vla_act`) | [`robodojo_default_toolset_programs_single_view_vla_gpt.yaml`](../../../examples/robotics/configs/runs/robodojo_default_toolset_programs_single_view_vla_gpt.yaml) |
| **AlphaApollo (+ skills)** | Adds reusable rigid-object pick/place skills | [`robodojo_default_toolset_programs_single_view_vla_skill_v2_gpt.yaml`](../../../examples/robotics/configs/runs/robodojo_default_toolset_programs_single_view_vla_skill_v2_gpt.yaml) |
| **AlphaApollo (+ workflow)** | Adds closed-loop workflow control (automatic handoff to VLA when stuck and object-type routing) | [`robodojo_default_toolset_programs_single_view_vla_workflow_v4_gpt.yaml`](../../../examples/robotics/configs/runs/robodojo_default_toolset_programs_single_view_vla_workflow_v4_gpt.yaml) |
| **AlphaApollo (full)** | Default Tools + single-view depth + VLA + skills + workflow | [`robodojo_default_toolset_programs_single_view_vla_skill_v2_workflow_v4_gpt.yaml`](../../../examples/robotics/configs/runs/robodojo_default_toolset_programs_single_view_vla_skill_v2_workflow_v4_gpt.yaml) |

## Main Results

### Fast-50 (`layouts 0–9`, 50 Episodes per Method)

#### GPT-6.1 Terra (low, RTX 3090)

| Method | Success | Score | Turns | Tokens / Ep |
|---|---:|---:|---:|---:|
| Direct VLA (`replan=10`) \* | 28.0% (14/50) | 0.358 | — | 0 |
| Vanilla Model | 24.0% (12/50) | 0.366 | 90.4 | 1.79M |
| Pi Coding Agent | 30.0% (15/50) | 0.430 | 85.7 | 1.72M |
| Default Tools † | 28.0%–36.0% (14–18/50) | 0.423–0.481 | 54.4–57.3 | — |
| **AlphaApollo (no skills/workflow)** | **54.0% (27/50)** | **0.643** | **35.9** | **0.66M** |

- \* Direct VLA uses `replan_steps=10` to match `vla_act`. Running the official `replan_steps=50` loop gives `20.0% (10/50)` success and `0.292` score.
- † Range across two RTX 3090 runs (`14/50` and `18/50`). The full stack with skills and workflow was evaluated on held-out layouts `10–19` below to avoid overfitting to `0–9`.

#### Qwen3.8-27B-FP8 (medium, A100-80G / A800-80G, 350 Episodes Across 7 Arms)

| Method | Success | Score | Partial+ | Turns | Tokens / Ep |
|---|---:|---:|---:|---:|---:|
| Direct VLA (`replan=10`, RTX 3090 ref.) | 28.0% (14/50) | 0.358 | — | — | 0 |
| Vanilla Model | 0.0% (0/50) | 0.010 | 4/50 | 50.7 | 2.03M |
| Pi Coding Agent | 0.0% (0/50) | 0.001 | 1/50 | 44.4 | 1.72M |
| Default Tools | 2.0% (1/50) | 0.032 | 4/50 | 56.7 | 2.78M |
| **AlphaApollo (no skills/workflow)** | **18.0% (9/50)** | **0.190** | 15/50 | 45.1 | 2.22M |
| AlphaApollo (+ skills) | 10.0% (5/50) | 0.134 | 18/50 | 40.1 | 1.93M |
| AlphaApollo (full) | 8.0% (4/50) | 0.139 | **22/50** | **36.7** | **1.83M** |
| Ablation: AlphaApollo (full, without VLA) | 0.0% (0/50) | 0.018 | 7/50 | 55.1 | 2.79M |

*Partial+* counts episodes that earned a non-zero tiered score.

### Held-out Unseen Layouts (`layouts 10–19`, Paired Head-to-Head, GPT-6.1 Terra low)

Every row runs two methods side-by-side on the same unseen layouts and the same GPUs (balanced across RTX 3090, RTX 4090, A100-80G, A800-80G, and L40S-48G).

| Comparison | Pairs | Left (Success / Score / Turns / Tokens) | Right (Success / Score / Turns / Tokens) | Δ Success (`p`) | 4 Rigid Tasks | Δ Turns / Δ Tokens |
|---|---:|---|---|---|---|---|
| **Full vs. no skills/workflow** *(5 GPUs, `l10–19`)* | 250 | **51.2% (128/250)** / **0.604** / **29.7** / **0.44M** | 43.2% (108/250) / 0.548 / 39.7 / 0.62M | **+8.0 pp** (`p=0.033`) | **45.5%** vs 34.5% (**+11.0 pp**, `p=0.010`) | **-25.2%** / **-30.0%** |
| ↳ *`l15–19` subset* | 125 | **54.4% (68/125)** / **0.630** / **29.7** / **0.47M** | 41.6% (52/125) / 0.527 / 41.2 / 0.69M | **+12.8 pp** (`p=0.020`) | **48.0%** vs 33.0% (**+15.0 pp**, `p=0.020`) | **-28.0%** / **-32.1%** |
| ↳ *`l10–14` subset* | 125 | **48.0% (60/125)** / **0.578** / **29.7** / **0.40M** | 44.8% (56/125) / 0.569 / 38.2 / 0.54M | +3.2 pp (`p=0.627`) | **43.0%** vs 36.0% (+7.0 pp, `p=0.281`) | **-22.1%** / **-25.2%** |
| **Full vs. Default Tools** *(3 GPUs, `l10–19`)* | 125 | **44.8% (56/125)** / **0.567** / **29.9** / **0.50M** | 33.6% (42/125) / 0.456 / 58.4 / 1.14M | **+11.2 pp** (`p=0.060`) | **37.0%** vs 35.0% (+2.0 pp) | **-48.8%** / **-55.9%** |
| **+ skills vs. no skills/workflow** *(3 GPUs)* | 125 | **46.4% (58/125)** / **0.565** / **35.7** / — | 41.6% (52/125) / 0.522 / 40.0 / — | +4.8 pp (`p=0.461`) | **40.0%** vs 35.0% (+5.0 pp) | -10.7% / — |
| **+ workflow vs. no skills/workflow** *(4 GPUs)* | 150 | 42.0% (63/150) / 0.534 / **34.3** / **0.50M** | 42.0% (63/150) / 0.541 / 41.5 / 0.71M | +0.0 pp (`p=1.000`) | 32.5% vs 32.5% (+0.0 pp) | **-17.3%** / **-30.6%** |

Token averages in the paired table come from the archived token logs (`n=215` for the 250-pair matrix, `n=138` vs. Default Tools, `n=136` for the workflow ablation); restricting to strictly paired archived episodes gives the same reductions (`-25.3%`, `-54.5%`, `-31.1%`).

### Per-Task Breakdown

#### Fast-50 (`layouts 0–9`, GPT-6.1 Terra low, RTX 3090, 10 Episodes per Task)

| Method | `arrange_largest_number` | `classify_objects` | `build_tower` | `fold_clothes` | `cover_blocks` | 4 Rigid Tasks |
|---|---:|---:|---:|---:|---:|---:|
| Direct VLA (`replan=50`) | 0/10 (0.05) | 2/10 (0.38) | 4/10 (0.46) | 3/10 (0.40) | 1/10 (0.18) | 7/40 (17.5%) |
| Direct VLA (`replan=10`) | 1/10 (0.15) | 3/10 (0.46) | **5/10 (0.58)** | 5/10 (0.58) | 0/10 (0.03) | 9/40 (22.5%) |
| Vanilla Model | 4/10 | 1/10 | 1/10 | 1/10 | 5/10 | 11/40 (27.5%) |
| Pi Coding Agent | 2/10 | 4/10 | 0/10 | 1/10 | 8/10 | 14/40 (35.0%) |
| Default Tools (run 1 / run 2) | 4/10 / 3/10 | 3/10 / 4/10 | 1/10 / 0/10 | 0/10 / 0/10 | **10/10** / 7/10 | 18/40 / 14/40 |
| **AlphaApollo (no skills/workflow)** | 4/10 (0.58) | **5/10 (0.65)** | 0/10 (0.17) | **9/10 (0.90)** | 9/10 (0.92) | **18/40 (45.0%)** |

#### Held-out Paired Matrix (`layouts 10–19`, GPT-6.1 Terra low, 50 Episodes per Task)

Format: `success (mean score, avg turns)`.

| Method | `arrange_largest_number` | `classify_objects` | `build_tower` | `fold_clothes` | `cover_blocks` |
|---|---|---|---|---|---|
| **AlphaApollo (full)** | **26/50 (0.653, 33.7)** | **22/50 (0.555, 60.2)** | **8/50 (0.294, 23.1)** | 37/50 (0.776, 6.0) | 35/50 (0.741, 25.5) |
| AlphaApollo (no skills/workflow) | 13/50 (0.464, 46.7) | 18/50 (0.539, 59.3) | 2/50 (0.188, 58.6) | 39/50 (0.804, 5.4) | 36/50 (0.745, 28.4) |

#### Fast-50 (`layouts 0–9`, Qwen3.8-27B-FP8 medium, 10 Episodes per Task)

Format: `success / partial+ (mean score)`.

| Method | `arrange_largest_number` | `classify_objects` | `build_tower` | `fold_clothes` | `cover_blocks` |
|---|---|---|---|---|---|
| Vanilla Model | 0 / 3 (0.035) | 0 / 1 (0.015) | 0 / 0 (0.000) | 0 / 0 (0.000) | 0 / 0 (0.000) |
| Pi Coding Agent | 0 / 0 (0.000) | 0 / 0 (0.000) | 0 / 0 (0.000) | 0 / 0 (0.000) | 0 / 1 (0.005) |
| Default Tools | 0 / 0 (0.000) | 0 / 0 (0.000) | 0 / 0 (0.000) | 0 / 3 (0.060) | **1 / 1 (0.100)** |
| **AlphaApollo (no skills/workflow)** | 0 / 3 (0.015) | 0 / 1 (0.015) | 0 / 2 (0.020) | **9 / 9 (0.900)** | 0 / 0 (0.000) |
| AlphaApollo (+ skills) | 0 / 5 (0.045) | 0 / 2 (0.030) | 0 / 1 (0.010) | 5 / 9 (0.580) | 0 / 1 (0.005) |
| AlphaApollo (full) | 0 / 3 (0.050) | 0 / 1 (0.015) | 0 / **9 (0.130)** | 4 / 9 (0.500) | 0 / 0 (0.000) |
| Ablation: full without VLA | 0 / **5 (0.070)** | 0 / 1 (0.015) | 0 / 0 (0.000) | 0 / 0 (0.000) | 0 / 1 (0.005) |

## Key Takeaways and Limitations

- **VLA matters for cloth folding and fine stacking.** Adding `vla_act` lifts `fold_clothes` from `0/10` to `9/10` on both GPT and Qwen in roughly 5–6 turns. Removing VLA on Qwen drops `build_tower` (`0.130 → 0.000`) and `fold_clothes` (`0.500 → 0.000`) to zero while inflating total tokens by 52% (`1.83M → 2.79M / ep`).
- **Skills and workflow work better together.** On unseen GPT layouts, skills alone add `+4.8 pp` and workflow alone mainly cuts turns (`-17.3%`) and tokens (`-30.6%`). Together they add **`+8.0 pp`** overall (`+11.0 pp` on the 4 rigid tasks: `arrange_largest_number` doubles to `26/50` and `build_tower` quadruples to `8/50` with `60.6%` fewer turns) while cutting turns by `25.2%` and tokens by `30.0%`.
- **Small-model trade-off (Qwen 27B).** On Qwen3.8-27B-FP8, the full stack raises the 4-rigid-task mean score **`3.9×`** (`0.049` vs `0.013`), reaches the highest partial-progress count (`22/50`), and uses the fewest turns (`36.7`) and tokens (`1.83M / ep`). However, binary success drops (`18.0% → 8.0%`) because the smaller model stops too early on `fold_clothes` (`9/10 → 4/10` complete, even though `9/10` reach partial progress).
- **Run-to-run variance.** RoboDojo renders with 1-spp ray tracing, so repeated runs of the same config vary (`±6–12 pp` on a single 50-episode batch; a 200-episode identical-config check showed a `9.0 pp` difference, `p=0.108`). Compare methods in paired runs on the same layouts and same GPU class.

## Reproducing

Stack: Isaac Sim `5.1.0`, IsaacLab `0.54.3`, RoboDojo `ee67a146`, OpenPI π0.5 checkpoint `59999`, Pi `1.5.0` (full pins in `alphaapollo/domains/robotics/runtime/versions.json`). Note that RTX GPUs and datacenter GPUs (A100/A800) differ in ray-traced rendering; do not pool unpaired runs across them.

After preparing the group-1 dataset and starting the optional MoGe-2 and shared π0.5 sidecars ([ROBODOJO.md](../../../examples/robotics/ROBODOJO.md#preparation-and-launch)):

```bash
# Default Tools (GPT) on Fast-50
python -m alphaapollo.workflows.robotics \
  --config examples/robotics/configs/runs/robodojo_default_toolset_gpt.yaml \
  --set evaluation_profile.profile_id=robodojo_fast50_v1 \
  --set evaluation_profile.rollouts_per_task=10

# AlphaApollo (no skills/workflow, GPT) on Fast-50
python -m alphaapollo.workflows.robotics \
  --config examples/robotics/configs/runs/robodojo_default_toolset_programs_single_view_vla_gpt.yaml \
  --set evaluation_profile.profile_id=robodojo_fast50_v1 \
  --set evaluation_profile.rollouts_per_task=10

# AlphaApollo (full, GPT) on Fast-100 (layouts 0..19)
python -m alphaapollo.workflows.robotics \
  --config examples/robotics/configs/runs/robodojo_default_toolset_programs_single_view_vla_skill_v2_workflow_v4_gpt.yaml \
  --set evaluation_profile.profile_id=robodojo_fast100_v1 \
  --set evaluation_profile.rollouts_per_task=20
```
