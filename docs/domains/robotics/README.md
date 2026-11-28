# Robotics Documentation

Documentation for running, evaluating, and inspecting RoboDojo agents and policies in AlphaApollo.

**Start here:** install the robotics extras ([INSTALL.md](../../INSTALL.md)) → set up RoboDojo, the launchers and a dataset ([ROBODOJO.md](../../../examples/robotics/ROBODOJO.md)) → smoke-test with `robodojo_fast10_direct.yaml` → run the default agent `robodojo_default_toolset_gpt.yaml` → compare with [results.md](results.md).

| Document | Contents |
|---|---|
| [ROBODOJO.md](../../../examples/robotics/ROBODOJO.md) | Setup, dataset preparation, sidecar servers (MoGe-2 and shared π0.5), launch commands, and run configs |
| [robodojo-default-toolset.md](robodojo-default-toolset.md) | Default toolset (`observe`, `locate`, `move`, `grasp`, `release`, `wait`, `finish`, opt-in `vla_act`), container workspace relay, run configs, and limitations |
| [eval_setting.md](eval_setting.md) | Evaluation tiers (Fast-10, Fast-50, Formal, Full), layout/seed rules, metrics, protocol rules, and simulator pins; shared agent/model settings are in [shared_setting.md](../shared_setting.md) |
| [results.md](results.md) | Verified RoboDojo 5-task evaluation results (Fast-50 and held-out unseen layouts `10–19`), per-task breakdowns, ablations, and reproducibility notes |
| [episode-workspace.md](episode-workspace.md) | Opt-in per-episode Podman workspace, isolation, file/shell tools, memory aids, `robot` relay module, and skills |

## Tools

| Document | Contents |
|---|---|
| [robodojo-inspector/README.md](robodojo-inspector/README.md) | Local read-only web UI for inspecting run and batch trajectories |
