# Robotics evaluation settings

This page defines how we evaluate agents on RoboDojo: scenes, budgets, protocol rules and metrics. Read it before you compare a method with [results.md](results.md).

## Agent and model

[shared_setting.md](../shared_setting.md) gives the shared agent settings. RoboDojo adds:

| Setting | Value |
|---|---|
| GPT recipes (`*_gpt.yaml`) | GPT-6.1 Terra through Pi, thinking `low`. Pi manages the context window. |
| Qwen recipes | Qwen3.8-27B-FP8, thinking `medium`, `thinking_token_budget: 1536`, 131,072-token context. |
| Model override | `ALPHAAPOLLO_AGENT_MODEL` sets the model. `ALPHAAPOLLO_AGENT_EFFORT` sets the GPT thinking level. |
| Images | JPEG quality 90; archives stay PNG. The model keeps the last 2 image messages, cut back once 8 build up. |
| Memory | Each episode starts a new conversation and a new [episode workspace](episode-workspace.md). |

<a id="robodojo"></a>

## Tiers

All Fast tiers use layout group 1 and the five tasks below. Each episode has its own wall clock.

| Tier | Profile | Scenes per task | Episodes | Wall clock | Use |
|---|---|---|---:|---|---|
| Single sample | `robodojo_fast10_v1`, one case (T5) | layout 1 | 1 | 100 min | Debug one episode |
| Fast-10 | `robodojo_fast10_v1` | layouts 0–1 | 10 | 100 min | Smoke test, quick iteration |
| Fast-50 | `robodojo_fast50_v1` | layouts 0–9 | 50 | 100 min | Main comparison |
| Fast-100 | `robodojo_fast100_v1` | layouts 0–19 | 100 | 100 min | Adds unseen layouts 10–19 |
| Formal subset | `robodojo_fast10_v1` in groups 0, 1, 2 | layouts 0–1 per group | 30 | 180 min | Check across layout groups |
| Full set | `robodojo_official_v1` | 50 per group, groups 0, 1, 2 | 6,300 (42 tasks) | 180 min | Full benchmark |

| ID | Task | Dimension | Native steps |
|---|---|---|---:|
| T3 | `arrange_largest_number` | Generalization | 1,050 |
| T5 | `classify_objects` | Long-Horizon | 1,100 |
| T6 | `build_tower` | Precision | 1,050 |
| T8 | `fold_clothes` | Generalization | 500 |
| T10 | `cover_blocks` | Memory | 800 |

T10 replaces T1 (`classify_objects_by_language`). T1 belongs to the Open dimension, which Agent Track averages leave out. Dimensions follow `DIMENSIONS` in RoboDojo's [`summarize_result.py`](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/fbfbbcb3801397fa00dcffaef3ca64d97c3fe76f/scripts/internal/summarize_result.py).

All tiers use the native step limit. The formal subset may also report native +1,000 steps separately.

The wall clock starts before environment setup and covers model queueing, compaction, tools and retries. An episode ends on:

- native termination,
- an accepted `finish`, or
- an exhausted budget, which counts as a failure.

Record infrastructure errors separately.

## Layouts and seeds

RoboDojo has 42 tasks in 5 dimensions. A full group is 2,100 episodes: 50 for each of the 30 regular tasks, and 25 + 25 for each Generalization task and its `_random` variant ([official coverage](https://robodojo-benchmark.com/doc/usage/quick-evaluation/#complete-evaluation)).

Layouts are pre-generated files in `Assets/Eval_Layout/RoboDojo/arx_x5/<group>/`, 2,690 per group. Spare layouts replace physically unstable ones in order, unless `require_exact_layout: true` is set. The layout files fix all randomness:

| Seed | Meaning | Value |
|---|---|---|
| Eval seed (`simulator_seed`) | Layout group. Must equal `eval_seed`; the official CLI also uses it as the policy seed. | 0, 1 or 2 |
| Episode (reset) seed | Layout ID, taken in order 0, 1, 2, … | Per tier |
| Physics and NumPy seed | Startup RNG | 0 |

Parallel environments:

- Agent runs use `num_envs=1` so the simulator pauses while the model thinks; otherwise conveyors and other timed tasks keep moving. Scale agents across processes instead.
- The official VLA client uses `num_envs=10`, so compare agents with a VLA-only run through our harness at `num_envs=1`, not with official numbers.
- A process needs about 6.5 GB of GPU memory at `num_envs=1` and 16–18 GB at `num_envs=10`, plus the policy server.

## Simulator and hardware

RoboDojo pins Isaac Sim 5.1.0, IsaacLab 0.54.3, cuRobo, `torch 2.7.0+cu128` and `numpy 1.26.0` ([`scripts/install.sh`](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/fbfbbcb3801397fa00dcffaef3ca64d97c3fe76f/scripts/install.sh)). Leaderboard-comparable results must use this stack. Label results from other versions as development-only. Isaac Sim 6, for example, cannot run `fold_clothes`.

RoboDojo renders with ray tracing at 1 sample per pixel, so frames and actions vary between runs of the same layout. Replaying the same joint actions gives the same physics. Compare methods in paired runs on the same layouts and GPU class, and do not pool RTX and A100/A800 runs.

## Protocol rules

We follow the [official RoboDojo Agent Track protocol](https://robodojo-benchmark.com/leaderboard/protocol):

| Rule | Setting |
|---|---|
| Task text | Only the official Detail Description, verbatim. The system prompt and tools are the same for every task. |
| Privileged information | No simulator ground truth or scorer output reaches the agent. |
| Observations | State the modality with every result: RGB, RGB + calibration, or diagnostic RGB-D. Simulator depth is off by default. |
| Memory | No memory across episodes in reported results. |
| Task identity | No branching on task name, seed or layout. |
| Splits | Select on one layout range, confirm the frozen candidate on an unused one, and report both. We use group 1 layouts 0–9 and 10–19. |
| Failures | Record every invalid or failed episode with its reason. Never drop or rerun one silently. |

Agent Track averages leave out the Open dimension. Report "Avg. (w/o Open)" when you compare with the leaderboard.

## Metrics

| Metric | Definition | Per-episode field |
|---|---|---|
| Success rate | Official 0/1 success over valid episodes | `native_success` in `worker/evaluation_outcome.json` |
| Score | Official tiered score from the task's `get_score()`: 1.0 on success, otherwise the gated reward divided by 100 | `native_score` (0–1) and `native_score_raw` (0–100) |
| Process metrics | Steps, stop reason, time, turns, tokens, tool calls | `execution.boundaries.robodojo.process_metrics` in `episode.json` |

The worker reads the score once, at episode end; the agent never sees it. An episode killed before then stays unscored.

## VLA policy

`vla_act` and the direct VLA baseline use the official RoboDojo [π0.5 checkpoint 59999](https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo/tree/63fcc045f2e974902eb7800d29de48004cf86016/ckpt/RoboDojo/Pi_05/RoboDojo-sim-arx_x5-joint-0/59999). In Fast profiles the policy predicts 50 actions and executes 10 before it looks again (`prediction_horizon: 50`, `replan_steps: 10`). The official loop (`robodojo_fast5x50_officialloop_v1`) executes all 50; report it separately.
