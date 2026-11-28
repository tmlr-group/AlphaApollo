# Robotics Evaluation Settings

RoboDojo is the robotics benchmark evaluated in AlphaApollo.

## Shared settings

Agent, LLM, context, compaction, and Qwen serving follow [shared_setting.md](../shared_setting.md), with these RoboDojo settings:

| Setting | RoboDojo default |
|---|---|
| Models | GPT recipes (`*_gpt.yaml`): GPT-6.1 Terra via Pi (`provider: openai`, thinking `low`, Pi manages the context window). Qwen recipes: Qwen3.8-27B-FP8 (thinking `medium`, `thinking_token_budget` 1536, 131,072-token context). `ALPHAAPOLLO_AGENT_MODEL` and, for GPT, `ALPHAAPOLLO_AGENT_EFFORT` override the model and thinking level |
| Images | JPEG quality 90 for model input (`model_image_format: jpeg`; archived frames stay PNG), sliding window `image_history_messages: 2` with `image_history_slack: 6` (compacts back to 2 once 8 image messages accumulate) |
| Memory | Fresh conversation and episode workspace per episode |
| Turns | Bounded by native step horizon and per-episode wall-clock limit |

Episode wall time starts before per-episode environment initialization/reset and includes model queueing, compaction, tools, and retries. Shared service startup and post-episode cleanup are separate. Episodes stop on native termination, accepted `finish`, or budget exhaustion. Budget exhaustion counts as a failure; record infrastructure errors separately.

Compare methods under identical settings and record code, model, and config revisions. Counts below are per method, per tier; overlapping scenes are not summed across tiers.

### Choosing a tier

| Tier | Use |
|---|---|
| Single Sample | Debug tool calls, feedback, and termination on one episode |
| Fast-10 (`robodojo_fast10_v1`) | Quick smoke and iteration on 10 fixed scenes |
| Fast-50 (`robodojo_fast50_v1`) | Primary 50-scene comparison across 5 tasks × 10 layouts |
| Fast-100 (`robodojo_fast100_v1`) | Fast-50 plus layouts `10–19` as an unseen confirmation split |
| Formal Subset | Multi-group check across groups 0, 1, and 2 |
| Full Set (`robodojo_official_v1`) | Full benchmark evaluation across all 42 tasks |

Keep held-out layouts separate from development layouts when reporting generalization.

## RoboDojo

| Setting | Single Sample | Fast-10 | Fast-50 | Fast-100 | Formal Subset | Full Set |
|---|---|---|---|---|---|---|
| Profile | `robodojo_fast10_v1` (1 case) | `robodojo_fast10_v1` | `robodojo_fast50_v1` | `robodojo_fast100_v1` | `robodojo_fast10_v1` × 3 groups | `robodojo_official_v1` |
| Tasks | T5 | Five tasks below | Five tasks below | Five tasks below | Five tasks below | 42 tasks |
| Scenes per task | Group 1 / layout 1 | Group 1 / layouts 0–1 | Group 1 / layouts 0–9 | Group 1 / layouts 0–19 | Groups 0, 1, 2 / layouts 0–1 | Groups 0, 1, 2 / 50 per group |
| Episodes | 1 | 10 | 50 | 100 | 30 | 6,300 |
| Wall-clock limit | 100 min (`6,000 s`) | 100 min (`6,000 s`) | 100 min (`6,000 s`) | 100 min (`6,000 s`) | 180 min | 180 min |
| Step budget | Native | Native | Native | Native | Native (or native +1,000, reported separately) | Native |

| ID | Task | Dimension | Native steps |
|---|---|---|---:|
| T3 | `arrange_largest_number` | Generalization | 1,050 |
| T5 | `classify_objects` | Long-Horizon | 1,100 |
| T6 | `build_tower` | Precision | 1,050 |
| T8 | `fold_clothes` | Generalization | 500 |
| T10 | `cover_blocks` | Memory | 800 |

T10 replaces T1 (`classify_objects_by_language`, Open), which is excluded from Agent Track averages. Dimensions follow `DIMENSIONS` in [`summarize_result.py`](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/fbfbbcb3801397fa00dcffaef3ca64d97c3fe76f/scripts/internal/summarize_result.py).

Each Fast-10 / Fast-50 / Fast-100 episode has its own 100-minute wall clock starting before environment initialization. Concurrency does not share or pause episode clocks. If a layout range has been used for candidate selection (for example, layouts `0–9`), validate final frozen candidates on an untouched layout range (such as `10–19`) or held-out group 2.

### Layouts, seeds, and `num_envs`

- **Tasks and configs.** 42 tasks across 5 dimensions; 54 configs = 30 regular tasks + 12 Generalization tasks + their 12 `_random` variants. Full Set per group = 30 × 50 + 12 × (25 + 25) = 2,100 episodes; × 3 groups = 6,300 ([official coverage](https://robodojo-benchmark.com/doc/usage/quick-evaluation/#complete-evaluation)).
- **Layouts.** Pre-generated JSON files at `Assets/Eval_Layout/RoboDojo/arx_x5/<group>/<config>_<id>.json`: 3 groups (0, 1, 2), 2,690 per group, 8,070 total. Layouts beyond the episode count are spares that replace physically unstable layouts in order unless `require_exact_layout: true` is set.
- **Seeds.** Randomness is fixed in the layout files:

  | Seed | Meaning | Setting |
  |---|---|---|
  | Eval seed (`simulator_seed`) | Layout group (also sets policy seed in official CLI) | 0, 1, or 2 |
  | Episode (reset) seed | Layout ID, taken in order 0, 1, 2, … | Per tier |
  | Physics / NumPy seed | Startup RNG | 0 |

- **`num_envs`.** Direct VLA defaults to `num_envs=10` in the official batched client, whereas agent runs use `num_envs=1` so the simulator stays paused while the model plans (otherwise time-dependent tasks such as conveyors advance during LLM latency). Agents scale across processes instead. Compare agents against a VLA-only baseline run through the same harness at `num_envs=1` with matching replan cadence, not against official 10-env numbers. Approximate GPU memory per process (excluding policy server): ~6.5 GB at `num_envs=1` vs. ~16–18 GB at `num_envs=10`.
- **Scoring.** Agent Track averages exclude the Open dimension ([protocol](https://robodojo-benchmark.com/leaderboard/protocol)). Always report **Avg. (w/o Open)** when comparing with the leaderboard.

### Reported metrics

Report three metric classes. AlphaDiana's `robotics_summary(records)` computes all three per run (`primary`, `replacements`) and per native task (`per_task`).

| Class | Definition | Per-episode record |
|---|---|---|
| Success rate | Official 0/1 success over valid episodes | `native_success` in `worker/evaluation_outcome.json`; AlphaDiana `correct` |
| Graded score | Official tiered score from each task's `get_score()`: 1.0 on success, otherwise gated reward / 100 | `native_score` (0–1), `native_score_raw` (0–100), `score_tiers_completed`, `score_tiers`, `native_score_error`; AlphaDiana `score` |
| Process metrics | Diagnostics derived from run records | `execution.boundaries.robodojo.process_metrics` in `episode.json`; AlphaDiana `score_metadata.process_metrics` |

The worker reads `env.reward_manager` once at episode end (native termination, accepted `finish`, turn budget, or wall clock while the worker is alive). It never appears in step replies, tool results, workspace files, or prompts. Episodes killed before the worker finishes remain unscored.

Process metrics record `env_steps`, `env_step_limit`, `stop_reason`, `wall_time_s`, `model_time_s`, `model_turns`, `input_tokens` (including cached reads), `cached_input_tokens`, `output_tokens`, `tool_calls`, `tool_calls_by_tool`, `tool_calls_by_disposition` (`ok`, `rejected`, `error`), and `invalid_call_rate`.

### Simulator version and hardware variation

RoboDojo pins Isaac Sim 5.1.0, IsaacLab 0.54.3 (`third_party/IsaacLab`), cuRobo, `torch 2.7.0+cu128`, and `numpy 1.26.0` ([`scripts/install.sh`](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/fbfbbcb3801397fa00dcffaef3ca64d97c3fe76f/scripts/install.sh)).

- Leaderboard-comparable results must use this stack. Results from other simulator versions (such as Isaac Sim 6, which removes `SingleClothPrim` and cannot run `fold_clothes`) are development-only and must be labeled separately.
- RoboDojo renders with stochastic RTX ray tracing at 1 sample per pixel, so camera frames and downstream policy/VLM actions vary across runs even on identical layouts (replaying a fixed joint-action sequence reproduces the same physics).
- Because single-run outcomes fluctuate across repeats, compare methods in same-batch paired designs on identical layouts and the same GPU class (do not pool RTX 3090, RTX 4090, and A100/A800 rows into one unpaired average).

### Protocol rules

Follows the [official RoboDojo Agent Track protocol](https://robodojo-benchmark.com/leaderboard/protocol):

| Rule | Setting |
|---|---|
| Episode budget | 6,000 s wall clock (Fast profiles), measured from before environment init; native success criteria unchanged |
| Task text | Planner receives only the official Detail Description verbatim; system prompt and tool descriptions are identical across tasks |
| Privileged info | No simulator ground truth or scorer output reaches the agent during an episode |
| Observations | Declare modality with every result (RGB, RGB + calibration, or diagnostic RGB-D); simulator depth (`enable_depth`) defaults to `false` |
| Memory | No cross-episode memory in reported results |
| Task identity | No branching on task name, seed, or layout |
| Splits | Select candidates on one layout range and confirm frozen candidates on an untouched one; state both. The published results develop on group 1 layouts `0–9` and confirm on group 1 layouts `10–19`; groups 0 and 2 stay available as further held-out checks |
| Seeds | `simulator_seed` names the layout group and must equal `eval_seed` |
| Failures | Record every invalid or failed episode with its reason; never silently drop or rerun |

### Toolsets and VLA

Default agent runs use the `v1.2.4` default toolset (`robodojo_default_v1_2_4_programs*`, see [robodojo-default-toolset.md](robodojo-default-toolset.md)):

- Robot tools: `observe`, `locate`, `move`, `grasp`, `release`, `wait`, `finish`, plus opt-in `vla_act` in VLA variants.
- Workspace tools: `read`, `bash`, `edit`, `write` inside the per-episode Podman container with the `robot` relay module (`max_actions_per_call: 32`).

VLA checkpoint: [Official RoboDojo π0.5, checkpoint 59999](https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo/tree/63fcc045f2e974902eb7800d29de48004cf86016/ckpt/RoboDojo/Pi_05/RoboDojo-sim-arx_x5-joint-0/59999). In Fast profiles (`prediction_horizon: 50`, `replan_steps: 10`), the policy predicts 50 actions and executes 10 before re-observing; each `vla_act` call runs up to 50 steps by default (max 100) before returning to the planner. Note that the official Direct-VLA diagnostic loop (`robodojo_fast5x50_officialloop_v1`) executes all 50 predicted steps per call (`replan_steps: 50`) and must be reported separately from 10-step replanning.
