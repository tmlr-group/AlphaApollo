# Robotics documentation

| Document | Purpose |
|---|---|
| [eval_setting.md](eval_setting.md) | Evaluation settings for RoboDojo, LIBERO-Pro and RoboCasa: budgets, tiers, tools, VLA, simulator version and protocol rules; agent and model settings are in [shared_setting.md](../shared_setting.md) |
| [robotics-default-toolset-fixed-system.md](robotics-default-toolset-fixed-system.md) | RoboDojo default toolset (Chinese): update log (versions, default, what is being validated or not merged), design of the default system (v0.1 → v1.x; the GPT default is v1.2.4 with a lean image context, and the Qwen default follows it once #827 is merged), components on top of it, round-2 results and the GPT harness debugging |
| [robotics-default-toolset-metrics.md](robotics-default-toolset-metrics.md) | RoboDojo default toolset (Chinese): per-tool evaluation metrics (observe, locate, move, grasp/release, episode end) and their values for each version |

## evaluation/

| Document | Purpose |
|---|---|
| [robodojo-agent-track-compliance.md](evaluation/robodojo-agent-track-compliance.md) | RoboDojo Agent Track protocol summary, our compliance audit and external baseline review |

## design/

| Document | Purpose |
|---|---|
| [robotics-harness-design.md](design/robotics-harness-design.md) | Research notes: what RoboDojo provides natively, what a harness can add, and how open-source agents compare |
| [robotics-memory-design.md](design/robotics-memory-design.md) | Context and memory design draft: layers, directories, read/write flow and experiment conditions |
| [robotics-memory-architecture.png](design/robotics-memory-architecture.png) | Memory architecture diagram; editable source is `robotics-memory-architecture.drawio` |

## components/

| Document | Purpose |
|---|---|
| [readonly-workspace.md](components/readonly-workspace.md) | Optional read-only Podman episode workspace (`read`, `ls`, `grep`, `find`) |
| [bounded-workspace-write.md](components/bounded-workspace-write.md) | Opt-in bounded text writes and script-request routing on top of the read-only workspace |
| [rdsim-worker.md](components/rdsim-worker.md) | Opt-in RoboDojo worker launch in the verified rd-sim image: config, harness host env recipe and preflight, Qwen endpoint per host class |

## plans/

| Document | Purpose |
|---|---|
| [robotics-harness-optimization-plan.md](plans/robotics-harness-optimization-plan.md) | Harness optimization plan: current status, priorities, experiment matrix and milestones |

## robodojo-inspector/

| Document | Purpose |
|---|---|
| [robodojo-inspector/README.md](robodojo-inspector/README.md) | Zero-dependency read-only web inspector for live RoboDojo run/batch directories: planner context & input images, calibrated camera projections, 3D dual-arm kinematics and harness diagnostics |
