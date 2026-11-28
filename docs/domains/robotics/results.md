# RoboDojo Evaluation Results

Verified evaluation results for AlphaApollo on a 5-task RoboDojo benchmark subset across **GPT-6.1 Terra (low)** and **Qwen3.8-27B-FP8 (medium)**. For setup, sidecars, and launch instructions, see [ROBODOJO.md](../../../examples/robotics/ROBODOJO.md); for protocol rules, tiers, and metrics, see [eval_setting.md](eval_setting.md).

---

## 1. Evaluation Scope & Selected Tasks

### Selected 5-Task Subset

The evaluation covers five RoboDojo tasks spanning all four non-Open dimensions of the official Agent Track protocol (four rigid-body tasks, **Rigid-4**, plus one deformable cloth manipulation task):

| ID | Task | Dimension | Manipulation Class | Native Steps |
|---|---|---|---|---:|
| `T3` | `arrange_largest_number` | Generalization | Rigid-4 | 1,050 |
| `T5` | `classify_objects` | Long-Horizon | Rigid-4 | 1,100 |
| `T6` | `build_tower` | Precision | Rigid-4 | 1,050 |
| `T8` | `fold_clothes` | Generalization | Deformable cloth | 500 |
| `T10` | `cover_blocks` | Memory | Rigid-4 | 800 |

`T10` (`cover_blocks`, Memory) replaces `T1` (`classify_objects_by_language`, Open), because the Open dimension is excluded from official Agent Track averages (**Avg. (w/o Open)**; see [eval_setting.md](eval_setting.md#robodojo)).

> **Scope disclaimer**: All results on this page evaluate this **5-task subset** (`T3`, `T5`, `T6`, `T8`, `T10`) on layout group `1`. They are **not** full 42-task RoboDojo official leaderboard averages (`6,300` episodes across groups `0`, `1`, and `2`).

### Evaluation Splits & Statistical Accounting

- **Fast-50 (`robodojo_fast50_v1`)**: Layout group `1`, layouts `0–9` (`5` tasks × `10` layouts = `50` episodes per arm). Used for primary 50-scene baseline and cross-model comparisons. Because layouts `0–1` serve as Fast-10 development scenes and layouts `2–9` were used for earlier component selection (MoGe-2 and VLA integration), final composed-stack claims are validated on held-out layouts rather than `0–9`.
- **Held-out / Unseen Confirmation (`robodojo_fast100_v1`, layouts `10–19`)**: Layout group `1`, untouched layouts `10–19` (`50` unseen scenes, split into `10–14` and `15–19`), evaluated in multi-repeat, same-batch **paired head-to-head** comparisons on identical layouts and identical GPU classes. Pairwise significance uses exact two-sided McNemar tests on binary episode success (`W/T/L` = candidate wins / ties / losses).
- **Metrics**:
  - **Success Rate**: Official binary `0/1` task completion (`native_success`).
  - **Mean Score**: Official tiered graded reward (`native_score` in `[0, 1]`).
  - **Avg Turns**: Mean LLM turns per episode (`—` for policy-only Direct VLA).
  - **Mean Tokens / Episode**: Strictly deduplicated (`1x`) total token usage per episode (`driver_attempts[*].decision.usage` for GPT; `pi-audit` `message_end` for Qwen).

---

## 2. Methods & Public Recipes

All AlphaApollo robotics recipes live under `examples/robotics/configs/runs/` and build incrementally on the calibrated `v1.2.4` default toolset (see [robodojo-default-toolset.md](robodojo-default-toolset.md)).

| Method | Public Recipe / Harness | Capabilities Added |
|---|---|---|
| **Direct VLA (`replan=10`)** | [`robodojo_fast10_direct.yaml`](../../../examples/robotics/configs/runs/robodojo_fast10_direct.yaml) *(with `robodojo_fast50_v1` profile)* | Pure π0.5 policy (`prediction_horizon=50`, `replan_steps=10`, `num_envs=1`), matching the `vla_act` control loop with zero LLM calls. |
| **Vanilla Model** | AlphaDiana `general_baselines/` *(no workspace)* | Base LLM with built-in robot tools only; no code execution container or structured script relay. |
| **Pi Coding Agent** | AlphaDiana `general_baselines/` *(Pi baseline)* | General Pi Coding Agent with shell access, without the `P1` `robot` relay module, `P1` prompt, or robotics orchestration layers. |
| **Default Toolset (`P1`)** | [`robodojo_default_toolset_gpt.yaml`](../../../examples/robotics/configs/runs/robodojo_default_toolset_gpt.yaml) (GPT) / [`robodojo_default_toolset.yaml`](../../../examples/robotics/configs/runs/robodojo_default_toolset.yaml) (Qwen) | Calibrated 7-tool robot surface (`observe`, two-view `locate`, `move`, `grasp`, `release`, `wait`, `finish`) + rootless Podman workspace (`read`, `bash`, `edit`, `write`) + `robot` Python relay (`max_actions_per_call=32`, `stop_after_failure=true`). |
| **AlphaApollo (w/o skill & workflow)** | [`robodojo_default_toolset_programs_single_view_vla_gpt.yaml`](../../../examples/robotics/configs/runs/robodojo_default_toolset_programs_single_view_vla_gpt.yaml) | Adds MoGe-2 table-anchored single-view `locate` sidecar and shared π0.5 `vla_act` (`P1 + MoGe-2 + VLA`). |
| **AlphaApollo (+ skill, w/o workflow)** | [`robodojo_default_toolset_programs_single_view_vla_skill_v2_gpt.yaml`](../../../examples/robotics/configs/runs/robodojo_default_toolset_programs_single_view_vla_skill_v2_gpt.yaml) | Adds opt-in inline `rigid_skills` (Skill V2: `pick`, `place`, `pick_and_place` with precision contact profiles and measured `bottom_offset` tracking). |
| **AlphaApollo (+ workflow, w/o skill)** | [`robodojo_default_toolset_programs_single_view_vla_workflow_v4_gpt.yaml`](../../../examples/robotics/configs/runs/robodojo_default_toolset_programs_single_view_vla_workflow_v4_gpt.yaml) | Adds opt-in Workflow V4.3 (`WorkflowV4Environment` capability-level closed-loop `vla_act` escalation, `vla_chunk_actions=100`, `max_escalations=1`, progress-gated handback, advisory `physical_form_routing`). |
| **AlphaApollo (w/ skill & workflow)** | [`robodojo_default_toolset_programs_single_view_vla_skill_v2_workflow_v4_gpt.yaml`](../../../examples/robotics/configs/runs/robodojo_default_toolset_programs_single_view_vla_skill_v2_workflow_v4_gpt.yaml) | Full composed stack: `P1` + MoGe-2 single-view `locate` + shared π0.5 `vla_act` + inline `rigid_skills` (Skill V2) + Workflow V4.3. |

> For Qwen3.8-27B-FP8 runs of the single-view VLA, Skill V2, and Workflow V4.3 stacks, override the GPT provider/model settings with the Qwen Pi provider settings from [`robodojo_default_toolset.yaml`](../../../examples/robotics/configs/runs/robodojo_default_toolset.yaml) and [shared_setting.md](../shared_setting.md). The `w/o VLA` ablation disables `vla_act` on top of [`robodojo_default_toolset_programs_single_view_gpt.yaml`](../../../examples/robotics/configs/runs/robodojo_default_toolset_programs_single_view_gpt.yaml) plus Skill V2 and Workflow V4.3 (`0` VLA calls).

---

## 3. Main Results

Do not subtract absolute success rates across `Fast-50` (`layouts 0–9`) and held-out unseen confirmation (`layouts 10–19`), as the two layout ranges differ in scene composition and hardware mix. All component-gain claims come from same-batch paired evaluations (Table 2).

### Table 1 — Fast-50 (`group 1, layouts 0–9`, 50 Episodes per Arm)

#### Table 1a — GPT-6.1 Terra (low) on Fast-50 (RTX 3090)

| Method | Success Rate | Mean Score | Avg Turns | Mean Tokens / Episode |
|---|---:|---:|---:|---:|
| **Direct VLA (`replan=10`)** \* | 28.0% (14/50) | 0.358 | — | 0 (no LLM) |
| **Vanilla Model** | 24.0% (12/50) | 0.366 | 90.4 | 1.79M |
| **Pi Coding Agent** | 30.0% (15/50) | 0.430 | 85.7 | 1.72M |
| **Default Toolset (`P1`)** † | 28.0%–36.0% (14/50–18/50) | 0.423–0.481 | 54.4–57.3 | — |
| **AlphaApollo (w/o skill & workflow)** | **54.0% (27/50)** | **0.643** | **35.9** | **0.66M** |
| **AlphaApollo (w/ skill & workflow)** | *Evaluated on held-out `l10–19` (see Table 2)* | — | — | — |

- \* **Direct VLA loop note**: `Direct VLA (replan=10)` matches the `replan_steps=10` control cadence used by `vla_act`. Under the official `replan_steps=50` diagnostic loop (executing all 50 predicted actions per policy query), Direct VLA achieves `20.0% (10/50)` success and `0.292` mean score on the same 50 scenes.
- † Two independent `P1` control arms on RTX 3090 (`14/50 [28.0%], 0.423, 57.3 turns` and `18/50 [36.0%], 0.481, 54.4 turns`). Unseen-layout `1x`-audited token usage for `P1` is reported in Table 2 (`1.14M / ep`).

#### Table 1b — Qwen3.8-27B-FP8 (medium) on Fast-50 (A100-80G / A800-80G, 350/350 Episodes Across 7 Arms)

| Method | Success Rate | Mean Score | Non-Zero Episodes | Avg Turns | Mean Tokens / Episode |
|---|---:|---:|---:|---:|---:|
| **Direct VLA (`replan=10`)** \* | 28.0% (14/50) | 0.358 | — | — | 0 (no LLM) |
| **Vanilla Model** | 0.0% (0/50) | 0.010 | 4/50 (8.0%) | 50.7 | 2.03M |
| **Pi Coding Agent** | 0.0% (0/50) | 0.001 | 1/50 (2.0%) | 44.4 | 1.72M |
| **Default Toolset (`P1`)** | 2.0% (1/50) | 0.032 | 4/50 (8.0%) | 56.7 | 2.78M |
| **AlphaApollo (w/o skill & workflow)** | **18.0% (9/50)** | **0.190** | 15/50 (30.0%) | 45.1 | 2.22M |
| **AlphaApollo (+ skill, w/o workflow)** | 10.0% (5/50) | 0.134 | 18/50 (36.0%) | 40.1 | 1.93M |
| **AlphaApollo (w/ skill & workflow)** ‡ | 8.0% (4/50) | 0.139 | **22/50 (44.0%)** | **36.7** | **1.83M** |
| **Ablation: AlphaApollo (w/ skill & workflow, w/o VLA)** | 0.0% (0/50) | 0.018 | 7/50 (14.0%) | 55.1 | 2.79M |

- \* Same policy-only RTX 3090 reference shown for context (zero LLM calls). All 7 Qwen arms (`350/350` episodes) ran with identical inference settings (`thinking=medium`, `thinking_token_budget=1536`, `episode_timeout_s=6000`) and `100%` `1x`-deduplicated token verification.
- ‡ On Qwen3.8-27B-FP8, `AlphaApollo (w/ skill & workflow)` raises Rigid-4 mean score **`3.9x`** over `w/o skill & workflow` (`0.049` [`0.0488`] vs `0.013` [`0.0125`]), reaches the 7-arm high in non-zero episodes (`22/50`), and achieves the lowest turns and token usage, while binary success drops (`18.0% → 8.0%`) due to `fold_clothes` early-stop regression (see Section 4).

---

### Table 2 — Held-out Unseen Layouts (`group 1, layouts 10–19`, Head-to-Head Paired, GPT-6.1 Terra low)

Every row compares a candidate arm against a same-batch control arm on identical unseen scenes and identical GPU classes.

| Paired Comparison (Unseen Layouts & GPUs) | Pairs (Episodes) | Candidate (SR / Score / Turns / Tokens) | Control (SR / Score / Turns / Tokens) | Overall ΔSR (`W/T/L`, McNemar `p`) | Rigid-4 (Cand vs Ctrl) | ΔTurns / ΔTokens |
|---|---:|---|---|---|---|---|
| **Full (`w/ skill & workflow`) vs `w/o skill & workflow`** *(5-GPU balanced `l10–19`)* | **250 (500)** | **51.2% (128/250)** / **0.604** / **29.7** / **0.44M** ¹ | 43.2% (108/250) / 0.548 / 39.7 / 0.62M ¹ | **`+8.0 pp`** (`50/170/30`, **`p = 0.0330`**) | **45.5% (91/200, 0.561)** vs 34.5% (69/200, 0.484) (**`+11.0 pp`**, **`p = 0.0103`**) | **`-25.2%`** / **`-30.0%`** ¹ |
| ↳ *`l15–19` balanced 5-GPU sub-split* | 125 (250) | **54.4% (68/125)** / **0.630** / **29.7** / **0.47M** ² | 41.6% (52/125) / 0.527 / 41.2 / 0.69M ² | **`+12.8 pp`** (`29/83/13`, **`p = 0.0195`**) | **48.0% (48/100, 0.582)** vs 33.0% (33/100, 0.465) (**`+15.0 pp`**, **`p = 0.0201`**) | **`-28.0%`** / **`-32.1%`** ² |
| ↳ *`l10–14` balanced 5-GPU sub-split* | 125 (250) | **48.0% (60/125)** / **0.578** / **29.7** / **0.40M** ³ | 44.8% (56/125) / 0.569 / 38.2 / 0.54M ³ | `+3.2 pp` (`21/87/17`, `p = 0.6271`) | **43.0% (43/100, 0.540)** vs 36.0% (36/100, 0.503) (`+7.0 pp`, `p = 0.2810`) | **`-22.1%`** / **`-25.2%`** ³ |
| **Full (`w/ skill & workflow`) vs Default Toolset (`P1`)** *(3-GPU `l10–19`)* | **125 (250)** | **44.8% (56/125)** / **0.567** / **29.9** / **0.50M** ⁴ | 33.6% (42/125) / 0.456 / 58.4 / 1.14M ⁴ | **`+11.2 pp`** (`31/77/17`, `p = 0.0595`) | **37.0% (37/100, 0.509)** vs 35.0% (35/100, 0.484) (`+2.0 pp`) | **`-48.8%`** / **`-55.9%`** ⁴ |
| **Ablation: `+ skill` (w/o workflow) vs `w/o skill & workflow`** *(3-GPU `l10–19`)* | 125 (250) | **46.4% (58/125)** / **0.565** / **35.7** / — | 41.6% (52/125) / 0.522 / 40.0 / — | `+4.8 pp` (`26/79/20`, `p = 0.4614`) | **40.0% (40/100, 0.514)** vs 35.0% (35/100, 0.474) (`+5.0 pp`) | `-10.7%` / — |
| **Ablation: `+ workflow` (w/o skill) vs `w/o skill & workflow`** *(4-GPU `l10–19`)* | **150 (300)** | 42.0% (63/150) / 0.534 / **34.3** / **0.50M** ⁵ | 42.0% (63/150) / 0.541 / 41.5 / 0.71M ⁵ | `+0.0 pp` (`23/104/23`, `p = 1.0000`) | 32.5% (39/120, 0.459) vs 32.5% (39/120, 0.469) (`+0.0 pp`) | **`-17.3%`** / **`-30.6%`** ⁵ |

GPU coverage: **5-GPU** = RTX 3090, RTX 4090, A100-80G, A800-80G, L40S-48G; **4-GPU** = RTX 3090, RTX 4090, A100-80G, L40S-48G; **3-GPU** = RTX 3090, RTX 4090, A100-80G.

Audited `1x`-deduplicated token subsets:

- ¹ `n = 215` archived episodes (`122` cand `0.435M` vs `93` ctrl `0.621M`, `-30.0%`); across `64` strictly paired archived pairs (`128` episodes): `0.417M` vs `0.558M` (`-25.3%`).
- ² `n = 110` archived episodes (`59` cand `0.468M` vs `51` ctrl `0.689M`, `-32.1%`); `33` strictly paired pairs: `0.448M` vs `0.638M` (`-29.8%`).
- ³ `n = 105` archived episodes (`63` cand `0.404M` vs `42` ctrl `0.540M`, `-25.2%`); `31` strictly paired pairs: `0.383M` vs `0.472M` (`-18.9%`).
- ⁴ `n = 138` archived episodes (`72` cand `0.501M` vs `66` ctrl `1.137M`, `-55.9%`); `50` strictly paired pairs: `0.514M` vs `1.130M` (`-54.5%`).
- ⁵ `n = 136` archived episodes (`66` cand `0.495M` vs `70` ctrl `0.713M`, `-30.6%`); `43` strictly paired pairs: `0.462M` vs `0.670M` (`-31.1%`).

---

### Table 3 — Per-Task Breakdown (`T3` / `T5` / `T6` / `T8` / `T10`)

#### Table 3a — Fast-50 (`group 1, layouts 0–9`, GPT-6.1 Terra low, RTX 3090, `N = 10` per Task)

Format: `success (mean score)` where per-task graded scores are recorded.

| Method | `T3` `arrange_largest_number` | `T5` `classify_objects` | `T6` `build_tower` | `T8` `fold_clothes` *(deformable)* | `T10` `cover_blocks` | Rigid-4 Total (`N = 40`) |
|---|---:|---:|---:|---:|---:|---:|
| Direct VLA (`replan=50`, official loop) \* | 0/10 (0.05) | 2/10 (0.38) | 4/10 (0.46) | 3/10 (0.40) | 1/10 (0.18) | 7/40 (17.5%) |
| Direct VLA (`replan=10`) | 1/10 (0.15) | 3/10 (0.46) | **5/10 (0.58)** | 5/10 (0.58) | 0/10 (0.03) | 9/40 (22.5%) |
| Vanilla Model | 4/10 | 1/10 | 1/10 | 1/10 | 5/10 | 11/40 (27.5%) |
| Pi Coding Agent | 2/10 | 4/10 | 0/10 | 1/10 | 8/10 | 14/40 (35.0%) |
| Default Toolset (`P1`, Control Arm B) | 3/10 (0.51) | 4/10 (0.58) | 0/10 (0.16) | 0/10 (0.12) | 7/10 (0.75) | 14/40 (35.0%) |
| Default Toolset (`P1`, Control Arm A) | 4/10 (0.56) | 3/10 (0.51) | 1/10 (0.16) | 0/10 (0.18) | **10/10 (1.00)** | 18/40 (45.0%) |
| AlphaApollo (`P1 + VLA`) | 3/10 (0.46) | 3/10 (0.53) | 0/10 (0.18) | **9/10 (0.90)** | 8/10 (0.83) | 14/40 (35.0%) |
| **AlphaApollo (w/o skill & workflow)** | 4/10 (0.58) | **5/10 (0.65)** | 0/10 (0.17) | **9/10 (0.90)** | 9/10 (0.92) | **18/40 (45.0%)** |

\* Official diagnostic loop (`replan_steps=50`); see Table 1a footnote.

#### Table 3b — Held-out Unseen Layouts (`group 1, layouts 10–19`, Paired Head-to-Head, GPT-6.1 Terra low)

Format: `candidate` vs `control` with `(mean score, avg turns)` in parentheses.

| Paired Matrix | `T3` `arrange_largest_number` | `T5` `classify_objects` | `T6` `build_tower` | `T8` `fold_clothes` *(deformable)* | `T10` `cover_blocks` |
|---|---|---|---|---|---|
| **Full vs `w/o skill & workflow`** *(5-GPU `l10–19`, 500 eps)* | **26/50 (0.653, 33.7)** vs 13/50 (0.464, 46.7) | **22/50 (0.555, 60.2)** vs 18/50 (0.539, 59.3) | **8/50 (0.294, 23.1)** vs 2/50 (0.188, 58.6) | 37/50 (0.776, 6.0) vs 39/50 (0.804, 5.4) | 35/50 (0.741, 25.5) vs 36/50 (0.745, 28.4) |
| **Full vs Default Toolset (`P1`)** *(3-GPU `l10–19`, 250 eps)* | **10/25 (0.572, 32.8)** vs 7/25 (0.480, 56.5) | **9/25 (0.550, 58.8)** vs 7/25 (0.496, 76.8) | **3/25 (0.252, 21.2)** vs 0/25 (0.108, 80.9) | **19/25 (0.800, 6.2)** vs 7/25 (0.344, 43.5) | 15/25 (0.660, 30.2) vs 21/25 (0.852, 34.0) |
| **`+ skill` vs `w/o skill & workflow`** *(3-GPU `l10–19`, 250 eps)* | **11/25 (0.57, 33)** vs 9/25 (0.51, 47) | 10/25 (0.55, 58) vs 10/25 (0.56, 58) | 1/25 (0.18, 54) vs 1/25 (0.19, 57) | **18/25 (0.77, 6)** vs 17/25 (0.71, 6) | **18/25 (0.76, 28)** vs 15/25 (0.64, 33) |
| **`+ workflow` vs `w/o skill & workflow`** *(4-GPU `l10–19`, 300 eps)* | **9/30 (0.480, 46.6)** vs 7/30 (0.412, 45.7) | **11/30 (0.535, 64.0)** vs 10/30 (0.540, 66.1) | 1/30 (0.203, **26.0**) vs 1/30 (0.190, 63.0) | 24/30 (0.833, 5.6) vs 24/30 (0.827, 5.6) | 18/30 (0.618, 29.4) vs 21/30 (0.735, 27.0) |

#### Table 3c — Fast-50 (`group 1, layouts 0–9`, Qwen3.8-27B-FP8 medium, 7-Arm Per-Task Breakdown, `N = 10` per Task)

Format: `success · non-zero (mean score)`.

| Method (`50/50` each) | `T3` `arrange_largest_number` | `T5` `classify_objects` | `T6` `build_tower` | `T8` `fold_clothes` *(deformable)* | `T10` `cover_blocks` |
|---|---|---|---|---|---|
| Vanilla Model | 0/10 ok · 3/10 nz (0.035) | 0/10 ok · 1/10 nz (0.015) | 0/10 (0.000) | 0/10 (0.000) | 0/10 (0.000) |
| Pi Coding Agent | 0/10 (0.000) | 0/10 (0.000) | 0/10 (0.000) | 0/10 (0.000) | 0/10 ok · 1/10 nz (0.005) |
| Default Toolset (`P1`) | 0/10 (0.000) | 0/10 (0.000) | 0/10 (0.000) | 0/10 ok · 3/10 nz (0.060) | **1/10 ok (0.100)** |
| **AlphaApollo (w/o skill & workflow)** | 0/10 ok · 3/10 nz (0.015) | 0/10 ok · 1/10 nz (0.015) | 0/10 ok · 2/10 nz (0.020) | **9/10 ok (0.900)** | 0/10 (0.000) |
| **AlphaApollo (+ skill, w/o workflow)** | 0/10 ok · 5/10 nz (0.045) | 0/10 ok · **2/10 nz (0.030)** | 0/10 ok · 1/10 nz (0.010) | 5/10 ok · 9/10 nz (0.580) | 0/10 ok · 1/10 nz (0.005) |
| **AlphaApollo (w/ skill & workflow)** | 0/10 ok · 3/10 nz (0.050) | 0/10 ok · 1/10 nz (0.015) | 0/10 ok · **9/10 nz (0.130)** | 4/10 ok · 9/10 nz (0.500) | 0/10 (0.000) |
| **Ablation: w/ skill & workflow, w/o VLA** | 0/10 ok · **5/10 nz (0.070)** | 0/10 ok · 1/10 nz (0.015) | 0/10 (0.000) | 0/10 (0.000) | 0/10 ok · 1/10 nz (0.005) |

---

## 4. Ablations & Honest Observations

1. **Causal contribution of VLA routing (`vla_act`)**:
   - **Deformable manipulation (`T8 fold_clothes`)**: Adding `vla_act` on top of `P1` resolves deformable cloth folding across both strong and smaller models — raising `T8` from `0/10` (`P1` Fast-50) to `9/10 (90.0%)` on both GPT-6.1 Terra (low) and Qwen3.8-27B-FP8 (medium) in roughly `5–6` turns, and from `7/25 (28.0%)` to `19/25 (76.0%)` on unseen GPT layouts. Across a 3-GPU `Fast-50` paired ablation (`150` pairs), `P1 + VLA` outperforms `P1` by `+10.7 pp` (`42.0%` vs `31.3%`, `p = 0.0479`, `T8 22/30` vs `3/30`) without degrading Rigid-4.
   - **Direct `w/o VLA` ablation on Qwen**: Removing `vla_act` from the full Qwen stack (`0` VLA calls across `50/50` episodes) collapses `T6 build_tower` (`9/10` non-zero, `0.130` mean score, `1.47M` total task tokens → `0/10` non-zero, `0.000`, `36.78M` tokens, a **`25x`** token blowup) and `T8 fold_clothes` (`4/10`, `0.500`, `0.66M` → `0/10`, `0.000`, `17.39M`), inflating total 50-episode tokens from `91.46M` (`1.83M / ep`) to `139.35M` (`2.79M / ep`). Meanwhile, pure programmatic control lifts `T3 arrange_largest_number` to a 7-arm high (`5/10` non-zero, `0.070`), directly confirming the complementary division of labor between geometric skills and VLA routing.

2. **Positive synergy between Skill V2 and Workflow V4.3**:
   - Evaluated individually on unseen layouts (`l10–19`, GPT-6.1 Terra low), Skill V2 adds `+4.8 pp` (`p = 0.4614`) with `-10.7%` turns, while Workflow V4.3 alone matches the control in success rate (`42.0%` vs `42.0%`, `p = 1.0000`) while cutting turns by `-17.3%` and tokens by `-30.6%` (cutting `T6` turns from `63.0` to `26.0`).
   - Composing both layers produces a larger, statistically significant gain: **`+8.0 pp`** overall (`51.2%` vs `43.2%`, `p = 0.0330`), **`+11.0 pp`** on Rigid-4 (`45.5%` vs `34.5%`, `p = 0.0103`), **`-25.2%`** turns, and **`-30.0%`** tokens. Per task across `500` balanced unseen episodes, `T3` doubles (`26/50` vs `13/50`), `T6` quadruples while cutting turns by `60.6%` (`8/50, 23.1 turns` vs `2/50, 58.6 turns`), `T5` improves `+8.0 pp` (`22/50` vs `18/50`), and `T8`/`T10` stay on par.

3. **Honest small-model trade-off (Qwen3.8-27B-FP8) & open limitations**:
   - On Qwen3.8-27B-FP8 (medium), the full composed stack (`w/ skill & workflow`) achieves the highest non-zero episode count across all 7 arms (`22/50 = 44.0%`), improves Rigid-4 mean score **`3.9x`** over `w/o skill & workflow` (`0.049` [`0.0488`] vs `0.013` [`0.0125`], driven by `T6` reaching `9/10` non-zero and `0.130`), and uses the fewest turns (`36.7`) and tokens (`1.83M / ep`).
   - However, overall binary success drops from `18.0% (9/50)` to `8.0% (4/50)` entirely because the smaller 27B model experiences routing and early-stop regressions on deformable `T8 fold_clothes` (`9/10 → 4/10` binary success, even though `9/10` episodes achieve non-zero partial progress). Adding a lightweight early-stop guard for smaller models and evaluating out-of-distribution routing generalization beyond the 5-task subset remain open items.
   - **Stochastic variance baseline**: A `200`-episode identical-config calibration (`P1` vs `P1` on `l0–9` across RTX 3090 and A100-80G) observed a `-9.0 pp` arm-to-arm swing (`33.0%` vs `42.0%`, `p = 0.1078`). Single 50-episode batches carry roughly `±6–12 pp` sampling noise; multi-repeat paired testing across hardware classes is therefore required for reliable method comparisons.

---

## 5. Reproducibility & Protocol Notes

### Pinned Stack & Protocol

- **Simulator & dependencies**: Isaac Sim `5.1.0`, IsaacLab `0.54.3`, cuRobo, `torch 2.7.0+cu128`, `numpy 1.26.0` (see [eval_setting.md](eval_setting.md#simulator-version-and-hardware-variation)).
- **Pinned upstream revisions** (`alphaapollo/domains/robotics/runtime/versions.json`):
  - `robodojo`: `ee67a1468510da7624a089164402359f2afc72c8`
  - `vla-evaluation-harness`: `5cf77e86884d3efa2a398c55343338dd6701c748`
  - `robodojo-openpi`: `432f82b1758c5b1202e42a3dfe014546dbc50871`
- **VLA checkpoint**: Official RoboDojo π0.5 (`pi05_base_aloha_full_sim_arx-x5_seed_0`, checkpoint `RoboDojo-sim-arx_x5-joint-0/59999`), running with `prediction_horizon=50` and `replan_steps=10`.
- **Shared agent & Qwen serving settings**: Pi Coding Agent `1.5.0`, `context_limit: 131072`, compaction `{reserveTokens: 16384, keepRecentTokens: 20000}`, JPEG quality `90` model images with sliding window `image_history_messages: 2` / `image_history_slack: 6`, and vLLM `0.23.0` serving for `qwen3.8-27b-fp8` (`medium`, `thinking_token_budget: 1536`); see [shared_setting.md](../shared_setting.md) and [eval_setting.md](eval_setting.md).

### Hardware & Rendering Notes

- RoboDojo renders with stochastic RTX ray tracing at 1 sample per pixel, so camera frames and downstream model/policy actions vary across repeats even on identical layouts.
- RTX GPUs (`RTX 3090`, `RTX 4090`, `L40S-48G`) and non-RTX datacenter GPUs (`A100-80G`, `A800-80G`) have different rendering and throughput characteristics. Always compare methods in same-batch paired designs on identical layouts and the same GPU class rather than pooling unpaired rows across RTX and non-RTX hardware.

### Quick Reproduction Commands

After preparing the group-1 dataset and starting the optional MoGe-2 and shared π0.5 sidecars (full instructions in [ROBODOJO.md](../../../examples/robotics/ROBODOJO.md#preparation-and-launch)):

```bash
# 1. Default Toolset (P1, GPT) on Fast-50 (group 1, layouts 0..9)
python -m alphaapollo.workflows.robotics \
  --config examples/robotics/configs/runs/robodojo_default_toolset_gpt.yaml \
  --set evaluation_profile.profile_id=robodojo_fast50_v1 \
  --set evaluation_profile.rollouts_per_task=10

# 2. AlphaApollo (w/o skill & workflow: P1 + MoGe-2 + VLA, GPT) on Fast-50
python -m alphaapollo.workflows.robotics \
  --config examples/robotics/configs/runs/robodojo_default_toolset_programs_single_view_vla_gpt.yaml \
  --set evaluation_profile.profile_id=robodojo_fast50_v1 \
  --set evaluation_profile.rollouts_per_task=10

# 3. AlphaApollo (w/ skill & workflow: Full composed recipe, GPT) on Fast-100 confirmation (layouts 0..19)
python -m alphaapollo.workflows.robotics \
  --config examples/robotics/configs/runs/robodojo_default_toolset_programs_single_view_vla_skill_v2_workflow_v4_gpt.yaml \
  --set evaluation_profile.profile_id=robodojo_fast100_v1 \
  --set evaluation_profile.rollouts_per_task=20
```

See [ROBODOJO.md](../../../examples/robotics/ROBODOJO.md) for environment variables, worker/policy launchers, and sidecar commands, and [eval_setting.md](eval_setting.md) for full protocol compliance rules.
