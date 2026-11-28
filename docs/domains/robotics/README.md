# Robotics Documentation

Documentation for running, evaluating, and inspecting RoboDojo agents and policies in AlphaApollo.

| Document | Contents |
|---|---|
| [ROBODOJO.md](../../../examples/robotics/ROBODOJO.md) | Setup, dataset preparation, sidecar servers (MoGe-2 and shared π0.5), launch commands, and run configs |
| [robodojo-default-toolset.md](robodojo-default-toolset.md) | Default toolset (`observe`, `locate`, `move`, `grasp`, `release`, `wait`, `finish`, opt-in `vla_act`), `P1` container relay, run configs, and limitations |
| [eval_setting.md](eval_setting.md) | Evaluation tiers (Fast-10, Fast-50, Formal, Full), layout/seed rules, metrics, protocol rules, and simulator pins; shared agent/model settings are in [shared_setting.md](../shared_setting.md) |
| [robodojo-results-summary.md](robodojo-results-summary.md) | Compact shareable results summary (GPT-6.1 Terra low & Qwen3.8-27B-FP8: success rate, mean score, avg turns, token usage) |
| [robotics-experiment-results.md](robotics-experiment-results.md) | Consolidated experiment tables: baseline comparisons, component-wise ablations, per-task breakdowns, cross-GPU robustness & noise floor, and cross-model results (GPT vs Qwen) |
| [episode-workspace.md](episode-workspace.md) | Opt-in per-episode Podman workspace, isolation, file/shell tools, memory aids, `robot` relay module, and skills |

## Tools

| Document | Contents |
|---|---|
| [tool-metrics/README.md](evaluation/tool-metrics/README.md) | Offline per-tool and program-relay metrics (`tool_metrics.py`, `compare_metrics.py`) |
| [robodojo-inspector/README.md](robodojo-inspector/README.md) | Local read-only web UI for inspecting run and batch trajectories |
