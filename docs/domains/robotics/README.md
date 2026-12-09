# Robokit

> **Bringing general-purpose agents from the digital world into the physical world.**

This directory documents **Robokit**, a minimal, modular, model-agnostic harness for running, evaluating, and inspecting general-purpose agents on robotic manipulation tasks. It is currently benchmarked on [RoboDojo](https://robodojo-benchmark.com/).

> **Status:** Early technical preview, released ahead of the paper. The architecture is still changing. Setup instructions, the technical reference, the evaluation protocol, and full results are in the pages linked below.

---

## The Problem

Recent frontier models (e.g., Claude Fable 5.2, which scores 64.9 on the [RoboDojo leaderboard](https://robodojo-benchmark.com/leaderboard)) and existing robotics frameworks have shown that general-purpose foundation models *can* control robots. Yet most approaches still treat physical manipulation as a **digital-world problem**: they rely on dozens of trial-and-error turns within an episode, millions of tokens per episode, or exploration with simulator resets and memory carried across episodes.

This overlooks a fundamental difference between **digital agents** and **physical agents**:

- **In digital domains (science, math, coding)**, hard problems do require exploring several hypotheses, extensive trial and error, and more tokens. A failed attempt can be rolled back at no cost (`git reset`).
- **In the physical world**, everyday manipulation tasks (sorting, stacking, classifying, folding) are cognitively simple: a young child can complete them on the first try. But physical interaction comes with three hard constraints that break trial-and-error loops:
  1. **Irreversibility → First-attempt reliability:** Once a scene is disturbed (a knocked-over stack, a dropped object, tangled cloth), it does not reset itself. A physical agent should aim to **succeed on the first try** instead of working through dozens of retries or memorizing scenes over repeated resets.
  2. **Real-time latency:** Physical tasks cannot wait. Spending 80–90 sequential LLM turns over several minutes on a short tabletop maneuver is not acceptable in a real environment.
  3. **Cost & RSI scalability:** Millions of tokens per episode are already expensive at deployment. They become prohibitive for future **Recursive Self-Improvement (RSI)**, where large-scale autonomous rollouts multiply per-episode token and time costs by orders of magnitude.

![Digital Agents vs. Physical Agents](assets/robokit-paradigm.svg)

**Core Question:**
> *Under realistic physical constraints (RGB-only sensing without depth, no privileged state, no simulator resets, and no cross-episode memory), how can general-purpose agents reach human-like **first-attempt physical reliability** at **low latency and low token cost**, so that they scale to real-world deployment and future RSI?*

---

## Positioning

**Robokit** is a minimal, modular, model-agnostic harness that brings general-purpose agents into the physical world. It is designed for three goals: **first-attempt reliability**, **low latency**, and **low cost**.

- **Real-robot constraints:** Observations are RGB images with camera calibration and measured proprioception only. There is no simulator depth, no ground-truth poses, no exploration resets, no task-ID branching, and no cross-episode memory.
- **Standalone & modular:** Robokit works out of the box with a foundation model alone (**no VLA or depth model required**). Perception, skills, optional policies, and orchestration plug in as independent layers.
- **Built to evolve:** It gives a controlled, reproducible baseline today and leaves room for new methods on the way to real-world deployment and RSI.

---

## Design Principles & Architecture

Robokit follows two core design principles:

### 1. Minimal, General, and Extensible (in the spirit of Pi Coding Agent)
Pi Coding Agent achieves broad generality in software with a tiny core (`read`, `write`, `edit`, `bash`) and composable extensions instead of task-specific scaffolding. Robokit applies the same idea to robots and keeps its core small, task-agnostic, and model-agnostic:

- **Minimal core:** A small, standard set of robot primitives (`observe`, `locate`, `move`, `grasp`, `release`, `wait`, `finish`), an isolated, ephemeral per-episode Podman workspace (`read`, `write`, `edit`, `bash`), and a Python `robot` relay ([guide.md](guide.md#3-episode-workspace--programmatic-relay)).
- **Opt-in extensions:** The core harness (`robodojo_programs`) runs standalone with no external models. Further capabilities plug in behind stable contracts without changing the core loop: single-view 3D perception (`MoGe-2`), reusable rigid-object skills (`rigid_skills`), optional continuous policies (`vla_act`, e.g., `π0.5`), and task-agnostic closed-loop workflow coordination ([guide.md](guide.md#4-opt-in-modular-layers)).

### 2. Minimize Real-World Trial-and-Error — Aim for First-Attempt Success
Real physical actions are irreversible, slow, and expensive, so every physical action should be grounded and verified before it is executed.

**Implemented today:**
- **Ground before acting:** Before the arms move, calibrated 3D `locate` turns 2D RGB pixels into metric world coordinates, so targets are measured rather than guessed. It uses native two-view triangulation with epipolar auto-correction and top-face outline fitting, or optionally table-anchored single-view `MoGe-2`.
- **Pre-validated, fail-fast macro execution:** Batched Python programs (through the `robot` relay) and invariant-checked `rigid_skills` (`pick`, `place`, `pick_and_place`) check reach and action budgets up front and stop at the first failed action (`stop_after_failure`), replacing 85–90 micro-turns per episode with compact, pre-checked macros.
- **Clean delegation when optional policies are attached:** When a continuous policy (`vla_act`) is enabled, a task-agnostic closed-loop controller estimates, from the instruction text alone, how much of a task is symbolic reasoning and memory and how much is continuous contact. It hands deformable or tight-tolerance contact phases to the policy instead of retrying them with primitives.

**Exploring next:**
- **Sim-before-real testing:** Move the exploration and trial and error that a task does need out of the irreversible physical world and into simulation, so that each real action is executed once and decisively.
- **Model-adaptive & self-evolving skills (toward RSI):** Go beyond static, hand-tuned skills so that Robokit adapts across model scales and improves autonomously at a low per-episode rollout cost.

![Robokit Architecture](assets/robokit-architecture.svg)

<details>
<summary>Runtime &amp; process deployment layout (loopback RPC &amp; optional GPU sidecars)</summary>

![RoboDojo runtime layout: client evaluator and robot tools talk over serial loopback RPC to an isolated RoboDojo/Isaac Sim worker, and optionally call shared pi0.5 VLA and MoGe-2 locate sidecars.](assets/robodojo-runtime.svg)

All runs go through a synchronous, process-isolated simulator worker (`num_envs=1`) with RGB-only observation boundaries (no simulator depth) and full trajectory and evidence logging for [robodojo-inspector](robodojo-inspector/README.md).

</details>

---

## Key Results

We evaluate on a 5-task RoboDojo subset (layout group `1`) that covers all four scored dimensions of the official Agent Track: `arrange_largest_number` (Generalization, rigid), `classify_objects` (Long-Horizon, rigid), `build_tower` (Precision, rigid), `fold_clothes` (Generalization, deformable), and `cover_blocks` (Memory, rigid). All comparisons use RGB observations with camera calibration and no simulator depth, no cross-episode memory, and paired runs on identical layouts and GPU classes ([eval_setting.md](eval_setting.md); full tables and reproduction commands are in [results.md](results.md)).

![Robokit Results](assets/robokit-results.svg)

### Main Comparison (`l0–9`, 50 episodes, GPT-6.1 Terra low, RTX 3090)

| Method | Success | Score | Turns | Tokens / Ep |
|---|---:|---:|---:|---:|
| Direct VLA (`π0.5`, `replan=10`) \* | 28.0% (14/50) | 0.358 | — | 0 |
| Vanilla Model (7 robot tools, no code) | 24.0% (12/50) | 0.366 | 90.4 | 1.79M |
| Pi Coding Agent (7 tools + sandboxed shell) | 30.0% (15/50) | 0.430 | 85.7 | 1.72M |
| Robokit (Base, w/o skills & workflow) | 54.0% (27/50) | 0.643 | 35.9 | 0.66M |
| **Robokit (Full)** | **58.0% (29/50)** | **0.647** | **25.9** | **0.42M** |

\* The official `replan=50` Direct VLA loop gives `20.0% (10/50)` (score `0.292`).

`Robokit (Base)` is the core harness plus single-view `MoGe-2` and `vla_act`; `Robokit (Full)` adds `rigid_skills` and the closed-loop workflow. Layouts `l0–9` are the selection range used during development; the next section reports the unseen layouts `l10–19`.

With the same model, layouts, and hardware, **Robokit (Full) nearly doubles the success rate of Pi Coding Agent** (`30.0% → 58.0%`, `+28.0 pp`) while cutting turns by **`70%`** (`85.7 → 25.9`) and tokens by **`76%`** (`1.72M → 0.42M`).

### Unseen Layouts & Component Ablations (`l10–19`, 5 GPU classes, GPT-6.1 Terra low)

Paired head-to-head comparisons against `Robokit (Base)` on 50 unseen scenes (5 tasks × layouts `l10–19`) across RTX 3090, RTX 4090, A100-80G, A800-80G, and L40S-48G (exact two-sided McNemar test):

| Variant | Pairs | Base Success | Variant Success | Δ Success (`p`) | Δ Turns | Δ Tokens |
|---|---:|---:|---:|---:|---:|---:|
| + Skills only *(3 GPUs)* | 125 | 41.6% | 46.4% | +4.8 pp (`0.461`) | −10.7% | — |
| + Workflow only *(4 GPUs)* | 150 | 42.0% | 42.0% | 0.0 pp (`1.000`) | −17.3% | −30.6% |
| **+ Skills + Workflow (Full)** *(5 GPUs)* | **250** | **43.2%** | **51.2%** | **+8.0 pp (`0.033`)** | **−25.2%** | **−30.0%** |

Neither component changes success significantly on its own. Together, skills and the closed-loop workflow add **`8.0 pp`** (`43.2% → 51.2%`, `p = 0.033`) and raise the score (`0.548 → 0.604`), while cutting turns by **`25.2%`** and tokens by **`30.0%`** (per-task breakdowns are in [results.md](results.md)).

### Smaller Open-Weight Model (`Qwen3.8-27B-FP8`, `l0–9`, A100 / A800)

- **Vanilla Model** (`0/50`) and **Pi Coding Agent** (`0/50`) do not complete a single episode with the 27B model.
- `Robokit (Base)` raises completion to **`18.0%` (`9/50`)**, with `9/10` on `fold_clothes` and a score of `0.190`.
- `Robokit (Full)` completes `8.0%` (`4/50`), because the smaller model still stops early on `fold_clothes` (`4/10`). Skills and workflow do raise the rigid-task mean score **`3.9×`** (`0.013 → 0.049`) and give the most episodes with a non-zero score (`22/50`), the fewest turns (`36.7`), and the fewest tokens among Robokit variants (`1.83M`). Removing `vla_act` brings completion back to `0/50` and raises token usage by `52%`.

---

## Current Scope & Limitations

- **Coverage:** Results cover the 5-task Fast subset (`l0–9` and unseen `l10–19`), not yet the full 42-task RoboDojo benchmark.
- **Rendering variance:** RoboDojo renders with 1-spp ray tracing, so repeated runs of the same layout differ. A single batch varies by `±6–12 pp`, and results also differ across GPU models. Always compare methods through paired runs on identical layouts and GPU classes.
- **Control & perception bounds:** `move` has no active collision avoidance and relies on lift clearance. Single-view `MoGe-2` needs a visible table plane to scale depth; use two-view `locate` for close wrist views or thin objects.
- **Model tuning:** The current prompts and `rigid_skills` are static and were tuned mainly with GPT-6.1 Terra. Smaller open-weight models use the same defaults without separate tuning.

---

## Getting Started

1. Install the robotics extras ([INSTALL.md](../../INSTALL.md)).
2. Set up RoboDojo, launchers, datasets, and optional sidecars ([setup.md](setup.md)).
3. Verify the simulator and policy wiring with `robodojo_fast10_direct.yaml`.
4. Run the standalone core agent (`robodojo_default_toolset_gpt.yaml`, no VLA or depth model needed) or the full Robokit recipe:
   ```bash
   python -m alphaapollo.workflows.robotics \
     --config examples/robotics/configs/runs/robodojo_default_toolset_programs_single_view_vla_skills_workflow_gpt.yaml
   ```
5. Inspect trajectories with [robodojo-inspector](robodojo-inspector/README.md) and compare your numbers with [results.md](results.md).

## Documentation

| Page | What it covers |
|---|---|
| [setup.md](setup.md) | Installation, environments, launchers, datasets, sidecars, canonical recipes, and launch commands |
| [guide.md](guide.md) | Coordinates, robot primitives, toolset IDs, Podman episode workspace, `robot` module, skills, workflow, and limits |
| [eval_setting.md](eval_setting.md) | Evaluation tiers, layout/seed splits, protocol rules, and metrics |
| [results.md](results.md) | Full results on five RoboDojo tasks, ablations, per-task breakdowns, and reproduction commands |
| [robodojo-inspector/README.md](robodojo-inspector/README.md) | Local read-only web viewer for run and episode directories |
| [evaluation/representative-subset](evaluation/representative-subset/README.md) | A 68-episode subset of all 34 scored tasks (two layouts each) that estimates the official RoboDojo average, a 136-episode version, and the evidence for them |

<details>
<summary>Developer codebase module maps (for contributors)</summary>

- [alphaapollo/domains/robotics/tools/README.md](../../../alphaapollo/domains/robotics/tools/README.md)
- [alphaapollo/domains/robotics/environment/README.md](../../../alphaapollo/domains/robotics/environment/README.md)
- [alphaapollo/domains/robotics/planning/README.md](../../../alphaapollo/domains/robotics/planning/README.md)
- [alphaapollo/domains/robotics/runtime/backends/README.md](../../../alphaapollo/domains/robotics/runtime/backends/README.md)
- [alphaapollo/configs/domains/robotics/README.md](../../../alphaapollo/configs/domains/robotics/README.md)

</details>
