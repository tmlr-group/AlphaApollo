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

These results cover this 5-task subset, not the full 42-task RoboDojo benchmark. We evaluate two splits:

- **`l0–9` (Fast-50)**: 5 tasks × 10 layouts = 50 episodes per method, used for baseline comparisons.
- **`l10–19` (Held-out)**: 50 unseen layouts not used during development. On GPT-6.1 Terra, **AlphaApollo** was evaluated head-to-head against **AlphaApollo (w/o skills & workflow)** on `l10–19`, so skills and workflow were never tuned on the test layouts. Each GPU class ran the same 50 episodes (5 tasks × layouts `10–19`), giving 250 paired episodes per method.

Metrics: **Success** (official 0/1 completion), **Score** (official tiered score in `[0, 1]`), **Turns** (mean LLM turns per episode), and **Tokens / Ep** (mean total tokens per episode).

## Methods

| Method | What It Uses | Recipe |
|---|---|---|
| **Direct VLA** | π0.5 policy only (no LLM; predicts 50 steps, executes 10 per call) | [`robodojo_fast10_direct.yaml`](../../../examples/robotics/configs/runs/robodojo_fast10_direct.yaml) |
| **Vanilla Model** | LLM with the 7 robot tools (`observe`, `locate`, `move`, `grasp`, `release`, `wait`, `finish`); no code execution | AlphaDiana `robodojo_general_vanilla_gpt.yaml` ([baselines](#baselines)) |
| **Pi Coding Agent** | LLM with the 7 robot tools plus a sandboxed shell (`read`, `bash`, `edit`, `write`) | AlphaDiana `robodojo_general_pi_coding_gpt.yaml` ([baselines](#baselines)) |
| **AlphaApollo (w/o skills & workflow)** | Calibrated 7 robot tools + sandboxed Python relay + single-view depth (`MoGe-2`) + callable π0.5 policy (`vla_act`) | [`robodojo_default_toolset_programs_single_view_vla_gpt.yaml`](../../../examples/robotics/configs/runs/robodojo_default_toolset_programs_single_view_vla_gpt.yaml) |
| **AlphaApollo** | Adds reusable rigid-object pick/place **skills** and closed-loop **workflow** control (automatic VLA handoff when stuck + object-type routing) | [`robodojo_default_toolset_programs_single_view_vla_skill_v2_workflow_v4_gpt.yaml`](../../../examples/robotics/configs/runs/robodojo_default_toolset_programs_single_view_vla_skill_v2_workflow_v4_gpt.yaml) |

## Main Results

### GPT-6.1 Terra (low)

`l0–9` runs on RTX 3090 (50 episodes per method); `l10–19` runs paired across 5 GPU classes (RTX 3090, RTX 4090, A100-80G, A800-80G, L40S-48G; 250 episodes per method).

| Method | Split | Success | Score | Turns | Tokens / Ep |
|---|---|---:|---:|---:|---:|
| Direct VLA (`replan=10`) \* | `l0–9` (50 ep) | 28.0% (14/50) | 0.358 | — | 0 |
| Vanilla Model | `l0–9` (50 ep) | 24.0% (12/50) | 0.366 | 90.4 | 1.79M |
| Pi Coding Agent | `l0–9` (50 ep) | 30.0% (15/50) | 0.430 | 85.7 | 1.72M |
| AlphaApollo (w/o skills & workflow) | `l0–9` (50 ep) | **54.0% (27/50)** | **0.643** | 35.9 | 0.66M |
| AlphaApollo (w/o skills & workflow) | `l10–19` (250 ep, paired) | 43.2% (108/250) | 0.548 | 39.7 | 0.62M † |
| **AlphaApollo** | `l10–19` (250 ep, paired) | **51.2% (128/250)** | **0.604** | **29.7** | **0.44M** † |

- \* Direct VLA uses `replan_steps=10` to match `vla_act`. The official `replan_steps=50` loop gives `20.0% (10/50)` success and `0.292` score.
- † Token means use the 215 of 250 episodes with complete token logs (`-30.0%`; `-25.3%` on the strictly paired subset).

**What this shows:** On `l0–9`, AlphaApollo (w/o skills & workflow) improves over Pi Coding Agent by **`+24.0 pp`** (`30.0% → 54.0%`) while cutting turns by `58%` (`85.7 → 35.9`) and tokens by `62%` (`1.72M → 0.66M`). On unseen `l10–19`, adding skills and workflow in **AlphaApollo** adds another **`+8.0 pp`** (`43.2% → 51.2%`, exact McNemar `p=0.033`; **`+11.0 pp`** on the 4 rigid tasks, `34.5% → 45.5%`, `p=0.010`) and cuts turns by `25.2%` (`39.7 → 29.7`) and tokens by `30.0%` (`0.62M → 0.44M`).

### Qwen3.8-27B-FP8 (medium, `l0–9`, A100-80G / A800-80G)

50 episodes per method. **Non-Zero** counts episodes that achieved at least partial tiered progress (`score > 0`).

| Method | Success | Score | Non-Zero | Turns | Tokens / Ep |
|---|---:|---:|---:|---:|---:|
| Direct VLA (`replan=10`, RTX 3090 ref.) | 28.0% (14/50) | 0.358 | — | — | 0 |
| Vanilla Model | 0.0% (0/50) | 0.010 | 4/50 | 50.7 | 2.03M |
| Pi Coding Agent | 0.0% (0/50) | 0.001 | 1/50 | 44.4 | 1.72M |
| **AlphaApollo (w/o skills & workflow)** | **18.0% (9/50)** | **0.190** | 15/50 | 45.1 | 2.22M |
| AlphaApollo (w/o workflow) | 10.0% (5/50) | 0.134 | 18/50 | 40.1 | 1.93M |
| **AlphaApollo** | 8.0% (4/50) | 0.139 | **22/50** | **36.7** | **1.83M** |
| Ablation: AlphaApollo (w/o VLA) | 0.0% (0/50) | 0.018 | 7/50 | 55.1 | 2.79M |

**What this shows (and doesn't):** Vanilla Model and Pi Coding Agent complete `0/50` episodes on the 27B model, while AlphaApollo (w/o skills & workflow) reaches `18.0%` (`9/10` on `fold_clothes`). Full **AlphaApollo** raises the 4-rigid-task mean score **`3.9×`** (`0.013 → 0.049`), reaches the highest non-zero progress (`22/50`), and uses the fewest turns (`36.7`) and tokens (`1.83M`), but binary success drops (`18.0% → 8.0%`) because the smaller model stops too early on `fold_clothes`. Removing VLA drops `build_tower` and `fold_clothes` to `0.000` and increases tokens by `52%` (`1.83M → 2.79M`).

## Component Ablations (GPT-6.1 Terra, Unseen `l10–19`)

Each row compares adding a component head-to-head against **AlphaApollo (w/o skills & workflow)** on the exact same unseen layouts and GPUs:

| Variant | Pairs | w/o Skills & Workflow | Variant Success | Δ Success (`p`) | Δ Turns | Δ Tokens |
|---|---:|---:|---:|---:|---:|---:|
| + Skills only *(3 GPUs)* | 125 | 41.6% (52/125) | 46.4% (58/125) | +4.8 pp (`0.461`) | −10.7% | — |
| + Workflow only *(4 GPUs)* | 150 | 42.0% (63/150) | 42.0% (63/150) | 0.0 pp (`1.000`) | −17.3% | −30.6% |
| **+ Skills + Workflow (AlphaApollo)** *(5 GPUs)* | **250** | **43.2% (108/250)** | **51.2% (128/250)** | **+8.0 pp (`0.033`)** | **−25.2%** | **−30.0%** |

**What this shows:** Skills alone add `+4.8 pp` and workflow alone cuts turns (`−17.3%`) and tokens (`−30.6%`) without changing success. Together they deliver both the accuracy gain (`+8.0 pp`, `p=0.033`) and the full efficiency reduction.

## Per-Task Breakdown

### GPT-6.1 Terra — `l0–9` Baselines (10 Episodes per Task)

| Method | `arrange_largest_number` | `classify_objects` | `build_tower` | `fold_clothes` | `cover_blocks` | 4 Rigid Tasks |
|---|---:|---:|---:|---:|---:|---:|
| Direct VLA (`replan=50`) | 0/10 | 2/10 | 4/10 | 3/10 | 1/10 | 7/40 (17.5%) |
| Direct VLA (`replan=10`) | 1/10 | 3/10 | **5/10** | 5/10 | 0/10 | 9/40 (22.5%) |
| Vanilla Model | 4/10 | 1/10 | 1/10 | 1/10 | 5/10 | 11/40 (27.5%) |
| Pi Coding Agent | 2/10 | 4/10 | 0/10 | 1/10 | 8/10 | 14/40 (35.0%) |
| **AlphaApollo (w/o skills & workflow)** | **4/10** | **5/10** | 0/10 | **9/10** | **9/10** | **18/40 (45.0%)** |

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

Stack: Isaac Sim `5.1.0`, IsaacLab `0.54.3` (RoboDojo's own install pins, see [eval_setting.md](eval_setting.md#simulator-version-and-hardware-variation)), RoboDojo `ee67a146`, OpenPI π0.5 checkpoint `59999`, Pi Coding Agent `1.5.0`. AlphaCore pins the upstream revisions ([ROBODOJO.md](../../../examples/robotics/ROBODOJO.md#prerequisites)).

Prepare the group-1 Fast 5×50 dataset (`official_loop=True`, see [ROBODOJO.md](../../../examples/robotics/ROBODOJO.md#1-prepare-the-dataset)), point `ALPHAAPOLLO_ROBODOJO_DATASET` at it, and start the MoGe-2 and shared π0.5 sidecars:

```bash
# AlphaApollo (w/o skills & workflow, GPT) on l0–9
python -m alphaapollo.workflows.robotics \
  --config examples/robotics/configs/runs/robodojo_default_toolset_programs_single_view_vla_gpt.yaml \
  --set evaluation_profile.profile_id=robodojo_fast50_v1 \
  --set evaluation_profile.rollouts_per_task=10 \
  --set environment.options.backend.options.require_exact_layout=true

# AlphaApollo (GPT) on l0–19
python -m alphaapollo.workflows.robotics \
  --config examples/robotics/configs/runs/robodojo_default_toolset_programs_single_view_vla_skill_v2_workflow_v4_gpt.yaml \
  --set evaluation_profile.profile_id=robodojo_fast100_v1 \
  --set evaluation_profile.rollouts_per_task=20 \
  --set environment.options.backend.options.require_exact_layout=true
```

The `l10–19` rows report layouts `10–19` of the Fast-100 run; repeat it once per GPU class, with both methods in the same batch, to reproduce the paired comparison.

### Baselines

- **Direct VLA**: `robodojo_fast10_direct.yaml` with the same `--set` profile overrides; the official `replan_steps=50` loop is the separate `robodojo_fast5x50_officialloop_v1` diagnostic.
- **Vanilla Model** and **Pi Coding Agent**: AlphaDiana's general-baseline recipes (`robodojo_general_vanilla_gpt.yaml`, `robodojo_general_pi_coding_gpt.yaml`) inherit `robodojo_default_toolset_gpt.yaml` and change only the toolset (`robodojo_general_v1_2_4`, no pick/carry/place procedure) and, for Vanilla, drop the workspace. See [AlphaDiana's general baselines guide](https://github.com/tmlr-group/AlphaDiana/blob/main/extensions/robotics/docs/benchmarks/robotics-general-baselines.md) for the recipes and the campaign launcher.
- **Qwen rows**: the general-baseline recipes without `_gpt` select the Qwen model side of `robodojo_default_toolset_v1_2_4_lean.yaml` (thinking `medium`, `thinking_token_budget` 1536, 131,072-token context).
