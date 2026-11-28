# Robotics Results (RoboDojo)

Benchmark results for AlphaApollo on a 5-task subset of RoboDojo, evaluated with **GPT-6.1 Terra (low)** and **Qwen3.8-27B-FP8 (medium)**. See [ROBODOJO.md](../../../examples/robotics/ROBODOJO.md) for setup and [eval_setting.md](eval_setting.md) for full protocol details.

## Updating this record

Append dated results using the [shared entry format](../README.md#add-or-update-a-result).
Retain existing tables, their settings and unsuccessful outcomes. Use the same
run ID for corresponding Diana evaluations, and link scored coverage and
artifacts that the intended readers can access.

## Tasks and Splits

We evaluate five tasks from RoboDojo layout group `1` covering all four scored dimensions of the Agent Track (four rigid-object tasks plus one cloth-folding task):

| Task | Dimension | Type | Step Limit |
|---|---|---|---:|
| `arrange_largest_number` (`T3`) | Generalization | Rigid objects | 1,050 |
| `classify_objects` (`T5`) | Long-Horizon | Rigid objects | 1,100 |
| `build_tower` (`T6`) | Precision | Rigid objects | 1,050 |
| `fold_clothes` (`T8`) | Generalization | Deformable cloth | 500 |
| `cover_blocks` (`T10`) | Memory | Rigid objects | 800 |

These results cover this 5-task subset, not the full 42-task RoboDojo benchmark. We evaluate two splits:

- **`l0–9` (Fast-50)**: 5 tasks × 10 layouts = 50 episodes per method, used for side-by-side baseline comparisons on identical hardware.
- **`l10–19` (Held-out)**: 50 unseen layouts not used during development, used for paired head-to-head generalization checks and component ablations across 5 GPU classes (exact two-sided McNemar p-values).

Metrics: **Success** (official 0/1 completion), **Score** (official tiered score in `[0, 1]`), **Turns** (mean LLM turns per episode), and **Tokens / Ep** (mean total tokens per episode).

## Methods

| Method | What It Uses | Recipe |
|---|---|---|
| **Direct VLA** | π0.5 policy only (no LLM; predicts 50 steps, executes 10 per call) | [`robodojo_fast10_direct.yaml`](../../../examples/robotics/configs/runs/robodojo_fast10_direct.yaml) |
| **Vanilla Model** | LLM with the 7 robot tools (`observe`, `locate`, `move`, `grasp`, `release`, `wait`, `finish`); no code execution | AlphaDiana `general_baselines/` |
| **Pi Coding Agent** | LLM with the 7 robot tools plus a sandboxed shell (`read`, `bash`, `edit`, `write`) | AlphaDiana `general_baselines/` |
| **AlphaApollo (w/o skills & workflow)** | Calibrated 7 robot tools + sandboxed Python relay + single-view depth (`MoGe-2`) + callable π0.5 policy (`vla_act`) | [`robodojo_default_toolset_programs_single_view_vla_gpt.yaml`](../../../examples/robotics/configs/runs/robodojo_default_toolset_programs_single_view_vla_gpt.yaml) |
| **AlphaApollo** | Adds reusable rigid-object pick/place **skills** and closed-loop **workflow** control (automatic VLA handoff when stuck + object-type routing) | [`robodojo_default_toolset_programs_single_view_vla_skill_v2_workflow_v4_gpt.yaml`](../../../examples/robotics/configs/runs/robodojo_default_toolset_programs_single_view_vla_skill_v2_workflow_v4_gpt.yaml) |

## Main Results (`l0–9`, 50 Episodes per Method)

### GPT-6.1 Terra (low, RTX 3090)

| Method | Success | 4 Rigid Tasks | Score | Turns | Tokens / Ep |
|---|---:|---:|---:|---:|---:|
| Direct VLA (`replan=10`) \* | 28.0% (14/50) | 22.5% (9/40) | 0.358 | — | 0 |
| Vanilla Model | 24.0% (12/50) | 27.5% (11/40) | 0.366 | 90.4 | 1.79M |
| Pi Coding Agent | 30.0% (15/50) | 35.0% (14/40) | 0.430 | 85.7 | 1.72M |
| AlphaApollo (w/o skills & workflow) | 54.0% (27/50) | 45.0% (18/40) | 0.643 | 35.9 | 0.66M |
| **AlphaApollo** | **58.0% (29/50)** | **57.5% (23/40)** | **0.647** | **25.9** | **0.42M** |

\* Direct VLA uses `replan_steps=10` to match `vla_act`. The official `replan_steps=50` loop gives `20.0% (10/50)` success (`17.5%` on 4 rigid tasks) and `0.292` score.

**What this shows:** On identical `l0–9` layouts and RTX 3090 hardware, **AlphaApollo** nearly doubles Pi Coding Agent's success rate (`30.0% → 58.0%`, **`+28.0 pp`**; **`+22.5 pp`** on the 4 rigid tasks) while cutting turns by **`70%`** (`85.7 → 25.9`) and tokens by **`76%`** (`1.72M → 0.42M`). Adding skills and workflow over `AlphaApollo (w/o skills & workflow)` lifts rigid-object success by **`+12.5 pp`** (`45.0% → 57.5%`) while cutting turns by `27.9%` and tokens by `36.4%`.

### Qwen3.8-27B-FP8 (medium, A100-80G / A800-80G)

**Non-Zero** counts episodes that achieved at least partial tiered progress (`score > 0`).

| Method | Success | Score | Non-Zero | Turns | Tokens / Ep |
|---|---:|---:|---:|---:|---:|
| Direct VLA (`replan=10`, RTX 3090 ref.) | 28.0% (14/50) | 0.358 | — | — | 0 |
| Vanilla Model | 0.0% (0/50) | 0.010 | 4/50 | 50.7 | 2.03M |
| Pi Coding Agent | 0.0% (0/50) | 0.001 | 1/50 | 44.4 | 1.72M |
| **AlphaApollo (w/o skills & workflow)** | **18.0% (9/50)** | **0.190** | 15/50 | 45.1 | 2.22M |
| AlphaApollo (w/o workflow) | 10.0% (5/50) | 0.134 | 18/50 | 40.1 | 1.93M |
| **AlphaApollo** | 8.0% (4/50) | 0.139 | **22/50** | **36.7** | **1.83M** |
| Ablation: AlphaApollo (w/o VLA) | 0.0% (0/50) | 0.018 | 7/50 | 55.1 | 2.79M |

**What this shows (and doesn't):** Vanilla Model and Pi Coding Agent complete `0/50` episodes on the 27B model, while `AlphaApollo (w/o skills & workflow)` reaches `18.0%` (`9/10` on `fold_clothes`). Full **AlphaApollo** raises the 4-rigid-task mean score **`3.9×`** (`0.013 → 0.049`), reaches the highest non-zero progress (`22/50`), and uses the fewest turns (`36.7`) and tokens (`1.83M`), but binary success drops (`18.0% → 8.0%`) because the smaller model stops too early on `fold_clothes`. Removing VLA drops `build_tower` and `fold_clothes` to `0.000` and increases tokens by `52%` (`1.83M → 2.79M`).

## Held-Out Generalization & Ablations (`l10–19`, GPT-6.1 Terra low)

Because `l0–9` was used during development, we also verified **AlphaApollo** and its individual components head-to-head against **AlphaApollo (w/o skills & workflow)** on **50 unseen layouts (`l10–19`)**, paired on the exact same layouts and GPUs across 5 GPU classes (RTX 3090, RTX 4090, A100-80G, A800-80G, L40S-48G):

| Variant | Pairs | w/o Skills & Workflow | Variant Success | Δ Success (`p`) | Δ Turns | Δ Tokens |
|---|---:|---:|---:|---:|---:|---:|
| + Skills only *(3 GPUs)* | 125 | 41.6% (52/125) | 46.4% (58/125) | +4.8 pp (`0.461`) | −10.7% | — |
| + Workflow only *(4 GPUs)* | 150 | 42.0% (63/150) | 42.0% (63/150) | 0.0 pp (`1.000`) | −17.3% | −30.6% |
| **+ Skills + Workflow (AlphaApollo)** *(5 GPUs)* | **250** | **43.2% (108/250)** | **51.2% (128/250)** | **+8.0 pp (`0.033`)** | **−25.2%** | **−30.0%** |

**What this shows:** On unseen `l10–19`, skills alone add `+4.8 pp` and workflow alone cuts turns (`−17.3%`) and tokens (`−30.6%`) without changing success. Together in **AlphaApollo**, they deliver a statistically significant **`+8.0 pp`** gain overall (`43.2% → 51.2%`, `p=0.033`; **`+11.0 pp`** on the 4 rigid tasks, `34.5% → 45.5%`, `p=0.010`), raising score (`0.548 → 0.604`) while cutting turns (`39.7 → 29.7`, `−25.2%`) and tokens (`0.62M → 0.44M`, `−30.0%` across `n=215` archived logs; `−25.3%` strictly paired).

## Per-Task Breakdown

### GPT-6.1 Terra — `l0–9` (RTX 3090, 10 Episodes per Task)

| Method | `arrange_largest_number` | `classify_objects` | `build_tower` | `fold_clothes` | `cover_blocks` | 4 Rigid Tasks |
|---|---:|---:|---:|---:|---:|---:|
| Direct VLA (`replan=50`) | 0/10 | 2/10 | 4/10 | 3/10 | 1/10 | 7/40 (17.5%) |
| Direct VLA (`replan=10`) | 1/10 | 3/10 | **5/10** | 5/10 | 0/10 | 9/40 (22.5%) |
| Vanilla Model | 4/10 | 1/10 | 1/10 | 1/10 | 5/10 | 11/40 (27.5%) |
| Pi Coding Agent | 2/10 | 4/10 | 0/10 | 1/10 | 8/10 | 14/40 (35.0%) |
| AlphaApollo (w/o skills & workflow) | 4/10 | 5/10 | 0/10 | **9/10** | **9/10** | 18/40 (45.0%) |
| **AlphaApollo** | **6/10** | **6/10** | 2/10 | 6/10 | **9/10** | **23/40 (57.5%)** |

### GPT-6.1 Terra — Unseen `l10–19` Paired Comparison (50 Episodes per Task)

| Task | w/o Skills & Workflow | **AlphaApollo** | Δ Success | Turns |
|---|---:|---:|---:|---:|
| `arrange_largest_number` | 13/50 (26%) | **26/50 (52%)** | **+26 pp** | 46.7 → **33.7** |
| `classify_objects` | 18/50 (36%) | **22/50 (44%)** | +8 pp | 59.3 → 60.2 |
| `build_tower` | 2/50 (4%) | **8/50 (16%)** | **+12 pp** | 58.6 → **23.1** |
| `fold_clothes` | 39/50 (78%) | 37/50 (74%) | −4 pp | 5.4 → 6.0 |
| `cover_blocks` | 36/50 (72%) | 35/50 (70%) | −2 pp | 28.4 → **25.5** |

### Qwen3.8-27B-FP8 — `l0–9` Mean Score (10 Episodes per Task)

| Method | `arrange_largest_number` | `classify_objects` | `build_tower` | `fold_clothes` | `cover_blocks` |
|---|---:|---:|---:|---:|---:|
| Vanilla Model | 0.035 | 0.015 | 0.000 | 0.000 | 0.000 |
| Pi Coding Agent | 0.000 | 0.000 | 0.000 | 0.000 | 0.005 |
| **AlphaApollo (w/o skills & workflow)** | 0.015 | 0.015 | 0.020 | **0.900** *(9/10)* | 0.000 |
| AlphaApollo (w/o workflow) | 0.045 | **0.030** | 0.010 | 0.580 *(5/10)* | 0.005 |
| **AlphaApollo** | 0.050 | 0.015 | **0.130** | 0.500 *(4/10)* | 0.000 |
| Ablation: AlphaApollo (w/o VLA) | **0.070** | 0.015 | 0.000 | 0.000 | 0.005 |

*(Parentheses on `fold_clothes` show full completions out of 10; all other tasks had 0/10 full completions on Qwen 27B.)*

## Limitations and Run-to-Run Variance

- **Rendering noise:** RoboDojo uses 1-spp ray tracing, so repeated runs of the same config vary by roughly `±6–12 pp` on a single 50-episode batch (a 200-episode identical-config check showed a `9.0 pp` gap, `p=0.108`). Compare methods in paired runs on the same layouts and the same GPU class.
- **GPU differences:** RTX GPUs (3090/4090) and datacenter GPUs (A100/A800) differ slightly in ray-traced rendering; do not pool unpaired runs across them.

## Reproducing

Stack: Isaac Sim `5.1.0`, IsaacLab `0.54.3`, RoboDojo `ee67a146`, OpenPI π0.5 checkpoint `59999`, Pi `1.5.0` (exact pins in `alphaapollo/domains/robotics/runtime/versions.json`).

After preparing the group-1 dataset and starting the optional MoGe-2 and shared π0.5 sidecars ([ROBODOJO.md](../../../examples/robotics/ROBODOJO.md#preparation-and-launch)):

```bash
# AlphaApollo (w/o skills & workflow, GPT) on l0–9
python -m alphaapollo.workflows.robotics \
  --config examples/robotics/configs/runs/robodojo_default_toolset_programs_single_view_vla_gpt.yaml \
  --set evaluation_profile.profile_id=robodojo_fast50_v1 \
  --set evaluation_profile.rollouts_per_task=10

# AlphaApollo (GPT) on l0–9
python -m alphaapollo.workflows.robotics \
  --config examples/robotics/configs/runs/robodojo_default_toolset_programs_single_view_vla_skill_v2_workflow_v4_gpt.yaml \
  --set evaluation_profile.profile_id=robodojo_fast50_v1 \
  --set evaluation_profile.rollouts_per_task=10

# AlphaApollo (GPT) on l0–19
python -m alphaapollo.workflows.robotics \
  --config examples/robotics/configs/runs/robodojo_default_toolset_programs_single_view_vla_skill_v2_workflow_v4_gpt.yaml \
  --set evaluation_profile.profile_id=robodojo_fast100_v1 \
  --set evaluation_profile.rollouts_per_task=20
```
