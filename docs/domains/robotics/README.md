# Robotics documentation

These pages cover running, evaluating and inspecting RoboDojo agents in AlphaApollo. Start here if you want to reproduce our results or run your own agent.

## Getting started

1. Install the robotics extras ([INSTALL.md](../../INSTALL.md)).
2. Set up RoboDojo, the launchers and a dataset ([ROBODOJO.md](../../../examples/robotics/ROBODOJO.md)).
3. Check the setup with `robodojo_fast10_direct.yaml`.
4. Run the default agent with `robodojo_default_toolset_gpt.yaml`.
5. Compare your numbers with [results.md](results.md).

## Pages

| Page | What it covers |
|---|---|
| [ROBODOJO.md](../../../examples/robotics/ROBODOJO.md) | Setup, datasets, sidecar services and launch commands |
| [robodojo-default-toolset.md](robodojo-default-toolset.md) | Robot tools, toolset IDs, optional layers and recipes |
| [episode-workspace.md](episode-workspace.md) | The per-episode container, its files, limits and the `robot` module |
| [eval_setting.md](eval_setting.md) | Evaluation tiers, protocol rules and metrics |
| [results.md](results.md) | Results on five RoboDojo tasks |
| [robodojo-inspector/README.md](robodojo-inspector/README.md) | A local web viewer for run and episode directories |
