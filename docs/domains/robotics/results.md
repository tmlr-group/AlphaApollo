# Robotics Results (RoboDojo)

Benchmark results for AlphaApollo on a 5-task subset of RoboDojo, evaluated with **GPT-6.1 Terra (low)** and **Qwen3.8-27B-FP8 (medium)**. See [ROBODOJO.md](../../../examples/robotics/ROBODOJO.md) for setup and [eval_setting.md](eval_setting.md) for full protocol details.

## Tasks and Splits

We evaluate five tasks from RoboDojo layout group `1` covering all four scored dimensions of the Agent Track (four rigid-object tasks plus one cloth-folding task):

| Task | Dimension | Type | Step Limit |
|---|---|---|---:|
| `arrange_largest_number` (`T3`) | Generalization | Rigid objects | 1,050 |
| `classify_objects` (`T5`) | Long-Horizon | Rigid objects | 1,100 |
| `build_tower` (`T6`) | Precision | Rigid objects | 1,050 |
| `fold_clothes` (`T8`) | Generalization | Deformable cloth | 500 |
| `cover_blocks` (`T10`) | Memory | Rigid objects | 800 |

These results cover this 5-task subset, not the full 42-task RoboDojo benchmark. We report two splits:

- **Fast-50 (`layouts 0–9`)**: 5 tasks × 10 layouts = 50 episodes per method, used to compare baselines across models.
- **Held-out layouts (`layouts 10–19`)**: 50 unseen layouts not used during development. Every held-out comparison runs two methods head-to-head on the exact same layouts and GPUs, tested with exact two-sided McNemar p-values.

Metrics: **Success** (official 0/1 completion), **Score** (official tiered score in `[0, 1]`), **Turns** (mean LLM turns per episode), and **Tokens / Ep** (mean total tokens per episode).

## Methods

| Method | What It Uses | Recipe |
|---|---|---|
| **Direct VLA** | π0.5 policy only (no LLM; predicts 50 steps, executes 10 per call) | [`robodojo_fast10_direct.yaml`](../../../examples/robotics/configs/runs/robodojo_fast10_direct.yaml) |
| **Vanilla Model** | LLM with the 7 robot tools (`observe`, `locate`, `move`, `grasp`, `release`, `wait`, `finish`); no code execution | AlphaDiana `general_baselines/` |
| **Pi Coding Agent** | LLM with the 7 robot tools plus a sandboxed shell (`read`, `bash`, `edit`, `write`) | AlphaDiana `general_baselines/` |
| **AlphaApollo (base)** | Calibrated 7 robot tools + sandboxed Python relay + single-view depth (`MoGe-2`) + callable π0.5 policy (`vla_act`) | [`robodojo_default_toolset_programs_single_view_vla_gpt.yaml`](../../../examples/robotics/configs/runs/robodojo_default_toolset_programs_single_view_vla_gpt.yaml) |
| **AlphaApollo (+ skills)** | Base + reusable rigid-object pick/place skills | [`robodojo_default_toolset_programs_single_view_vla_skill_v2_gpt.yaml`](../../../examples/robotics/configs/runs/robodojo_default_toolset_programs_single_view_vla_skill_v2_gpt.yaml) |
| **AlphaApollo (+ workflow)** | Base + closed-loop workflow control (automatic VLA handoff when stuck and object-type routing) | [`robodojo_default_toolset_programs_single_view_vla_workflow_v4_gpt.yaml`](../../../examples/robotics/configs/runs/robodojo_default_toolset_programs_single_view_vla_workflow_v4_gpt.yaml) |
| **AlphaApollo (full)** | Base + skills + workflow | [`robodojo_default_toolset_programs_single_view_vla_skill_v2_workflow_v4_gpt.yaml`](../../../examples/robotics/configs/runs/robodojo_default_toolset_programs_single_view_vla_skill_v2_workflow_v4_gpt.yaml) |

## Fast-50 Baseline Comparison (`layouts 0–9`)

### GPT-6.1 Terra (low, RTX 3090, 50 Episodes per Method)

| Method | Success | Score | Turns | Tokens / Ep |
|---|---:|---:|---:|---:|
| Direct VLA (`replan=10`) \* | 28.0% (14/50) | 0.358 | — | 0 |
| Vanilla Model | 24.0% (12/50) | 0.366 | 90.4 | 1.79M |
| Pi Coding Agent | 30.0% (15/50) | 0.430 | 85.7 | 1.72M |
| **AlphaApollo (base)** | **54.0% (27/50)** | **0.643** | **35.9** | **0.66M** |

\* Direct VLA uses `replan_steps=10` to match `vla_act`. Running the official `replan_steps=50` loop gives `20.0% (10/50)` success and `0.292` score.

**What this shows:** Compared with Pi Coding Agent, AlphaApollo (base) lifts success from `30.0%` to `54.0%` (`+24 pp`) while cutting turns by `58%` (`85.7 → 35.9`) and tokens by `62%` (`1.72M → 0.66M`). Skills and workflow were evaluated on unseen layouts `10–19` below so they are not overfit to `0–9`.

#### Per-Task Success (GPT-6.1 Terra, 10 Episodes per Task)

| Method | `arrange_largest_number` | `classify_objects` | `build_tower` | `fold_clothes` | `cover_blocks` | 4 Rigid Tasks |
|---|---:|---:|---:|---:|---:|---:|
| Direct VLA (`replan=50`) | 0/10 | 2/10 | 4/10 | 3/10 | 1/10 | 7/40 (17.5%) |
| Direct VLA (`replan=10`) | 1/10 | 3/10 | **5/10** | 5/10 | 0/10 | 9/40 (22.5%) |
| Vanilla Model | 4/10 | 1/10 | 1/10 | 1/10 | 5/10 | 11/40 (27.5%) |
| Pi Coding Agent | 2/10 | 4/10 | 0/10 | 1/10 | 8/10 | 14/40 (35.0%) |
| **AlphaApollo (base)** | **4/10** | **5/10** | 0/10 | **9/10** | **9/10** | **18/40 (45.0%)** |

## Held-Out Unseen Layouts (`layouts 10–19`, GPT-6.1 Terra low)

### Main Comparison: AlphaApollo (base) vs. AlphaApollo (full)

250 paired episodes per method across 5 GPU classes (RTX 3090, RTX 4090, A100-80G, A800-80G, L40S-48G; 50 episodes per task):

| Method | Success | 4 Rigid Tasks | Score | Turns | Tokens / Ep \* |
|---|---:|---:|---:|---:|---:|
| AlphaApollo (base) | 43.2% (108/250) | 34.5% (69/200) | 0.548 | 39.7 | 0.62M |
| **AlphaApollo (full)** | **51.2% (128/250)** | **45.5% (91/200)** | **0.604** | **29.7** | **0.44M** |
| **Change** | **+8.0 pp** (`p=0.033`) | **+11.0 pp** (`p=0.010`) | **+0.056** | **−25.2%** | **−30.0%** |

\* Token averages come from `n=215` archived token logs; restricting to strictly paired logs gives `-25.3%`. The gain holds on both halves of the split (`+3.2 pp` on `l10–14` and `+12.8 pp`, `p=0.020`, on `l15–19`).

#### Per-Task Breakdown (50 Paired Episodes per Task)

| Task | Base Success | Full Success | Δ Success | Turns (Base → Full) |
|---|---:|---:|---:|---:|
| `arrange_largest_number` | 13/50 (26%) | **26/50 (52%)** | **+26 pp** | 46.7 → **33.7** |
| `classify_objects` | 18/50 (36%) | **22/50 (44%)** | +8 pp | 59.3 → 60.2 |
| `build_tower` | 2/50 (4%) | **8/50 (16%)** | **+12 pp** | 58.6 → **23.1** |
| `fold_clothes` | 39/50 (78%) | 37/50 (74%) | −4 pp | 5.4 → 6.0 |
| `cover_blocks` | 36/50 (72%) | 35/50 (70%) | −2 pp | 28.4 → **25.5** |

### Component Ablations (Paired vs. Base on `layouts 10–19`)

Each row runs the added component head-to-head against AlphaApollo (base) on the same unseen layouts and GPUs:

| Variant | Pairs | Base Success | Variant Success | Δ Success (`p`) | Δ Turns | Δ Tokens |
|---|---:|---:|---:|---:|---:|---:|
| + Skills only *(3 GPUs)* | 125 | 41.6% (52/125) | 46.4% (58/125) | +4.8 pp (`0.461`) | −10.7% | — |
| + Workflow only *(4 GPUs)* | 150 | 42.0% (63/150) | 42.0% (63/150) | 0.0 pp (`1.000`) | −17.3% | −30.6% |
| **+ Skills + Workflow (full)** *(5 GPUs)* | **250** | **43.2% (108/250)** | **51.2% (128/250)** | **+8.0 pp (`0.033`)** | **−25.2%** | **−30.0%** |

**What this shows:** Skills alone add `+4.8 pp` and workflow alone cuts turns (`−17.3%`) and tokens (`−30.6%`) without changing success. Combining them produces a statistically significant **`+8.0 pp`** gain overall (`+11.0 pp` on the 4 rigid tasks: `arrange_largest_number` doubles to `52%` and `build_tower` quadruples to `16%` with `60.6%` fewer turns) while cutting turns by `25.2%` and tokens by `30.0%`.

## Small-Model Evaluation: Qwen3.8-27B-FP8 (Fast-50, `layouts 0–9`)

Evaluated at `medium` reasoning on A100-80G / A800-80G (50 episodes per method). **Non-Zero** counts episodes that achieved at least partial tiered progress (`score > 0`).

| Method | Success | Score | Non-Zero | Turns | Tokens / Ep |
|---|---:|---:|---:|---:|---:|
| Direct VLA (`replan=10`, RTX 3090 ref.) | 28.0% (14/50) | 0.358 | — | — | 0 |
| Vanilla Model | 0.0% (0/50) | 0.010 | 4/50 | 50.7 | 2.03M |
| Pi Coding Agent | 0.0% (0/50) | 0.001 | 1/50 | 44.4 | 1.72M |
| **AlphaApollo (base)** | **18.0% (9/50)** | **0.190** | 15/50 | 45.1 | 2.22M |
| AlphaApollo (+ skills) | 10.0% (5/50) | 0.134 | 18/50 | 40.1 | 1.93M |
| AlphaApollo (full) | 8.0% (4/50) | 0.139 | **22/50** | **36.7** | **1.83M** |
| Ablation: AlphaApollo (full, without VLA) | 0.0% (0/50) | 0.018 | 7/50 | 55.1 | 2.79M |

#### Per-Task Mean Score (Qwen3.8-27B-FP8, 10 Episodes per Task)

| Method | `arrange_largest_number` | `classify_objects` | `build_tower` | `fold_clothes` | `cover_blocks` |
|---|---:|---:|---:|---:|---:|
| Vanilla Model | 0.035 | 0.015 | 0.000 | 0.000 | 0.000 |
| Pi Coding Agent | 0.000 | 0.000 | 0.000 | 0.000 | 0.005 |
| **AlphaApollo (base)** | 0.015 | 0.015 | 0.020 | **0.900** *(9/10)* | 0.000 |
| AlphaApollo (+ skills) | 0.045 | **0.030** | 0.010 | 0.580 *(5/10)* | 0.005 |
| AlphaApollo (full) | 0.050 | 0.015 | **0.130** | 0.500 *(4/10)* | 0.000 |
| Ablation: full without VLA | **0.070** | 0.015 | 0.000 | 0.000 | 0.005 |

*(Parentheses on `fold_clothes` show full completions out of 10; all other tasks had 0/10 full completions on Qwen 27B.)*

**What this shows (and doesn't):** Vanilla Model and Pi Coding Agent complete `0/50` episodes on the 27B model, while adding `vla_act` in AlphaApollo (base) lifts `fold_clothes` to `9/10` (`18.0%` overall). Adding skills and workflow raises the 4-rigid-task mean score **`3.9×`** (`0.013 → 0.049`, reaching `9/10` partial progress on `build_tower`), hits the highest non-zero count (`22/50`), and uses the fewest turns (`36.7`) and tokens (`1.83M`), but binary success drops (`18.0% → 8.0%`) because the smaller model stops too early on `fold_clothes`. Removing VLA drops `build_tower` and `fold_clothes` to `0.000` while increasing token usage by `52%` (`1.83M → 2.79M`).

## Limitations and Run-to-Run Variance

- **Rendering noise:** RoboDojo uses 1-spp ray tracing, so repeated runs of the same config vary by roughly `±6–12 pp` on a single 50-episode batch (a 200-episode identical-config check showed a `9.0 pp` gap, `p=0.108`). Always compare methods in paired runs on the same layouts and the same GPU class.
- **GPU differences:** RTX GPUs (3090/4090) and datacenter GPUs (A100/A800) differ slightly in ray-traced rendering; do not pool unpaired runs across them.

## Reproducing

Stack: Isaac Sim `5.1.0`, IsaacLab `0.54.3`, RoboDojo `ee67a146`, OpenPI π0.5 checkpoint `59999`, Pi `1.5.0` (exact pins in `alphaapollo/domains/robotics/runtime/versions.json`).

After preparing the group-1 dataset and starting the optional MoGe-2 and shared π0.5 sidecars ([ROBODOJO.md](../../../examples/robotics/ROBODOJO.md#preparation-and-launch)):

```bash
# AlphaApollo (base, GPT) on Fast-50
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
