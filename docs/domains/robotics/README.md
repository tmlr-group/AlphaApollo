# Robotics Documentation

Documentation for running, evaluating, and inspecting RoboDojo agents and policies in AlphaApollo.

| Document | Contents |
|---|---|
| [ROBODOJO.md](../../../examples/robotics/ROBODOJO.md) | Setup, dataset preparation, worker/policy wiring, and launch commands |
| [robodojo-default-toolset.md](robodojo-default-toolset.md) | Default toolset (`observe`, `locate`, `move`, `grasp`, `release`, `wait`, `finish`, opt-in `vla_act`), `P1` container relay, run configs, and limitations |
| [eval_setting.md](eval_setting.md) | Evaluation tiers, layout and seed rules, metrics, and simulator pins; shared agent/model settings are in [shared_setting.md](../shared_setting.md) |
| [robodojo-shared-vla.md](../../guides/robodojo-shared-vla.md) | Running a shared external π0.5 policy server across serial runs |
| [episode-workspace.md](episode-workspace.md) | Opt-in per-episode Podman workspace, file/shell tools, `robot` relay module, and skills |

## Components

| Document | Contents |
|---|---|
| [readonly-workspace.md](components/readonly-workspace.md) | Read-only Podman episode workspace (`read`, `ls`, `grep`, `find`) and isolation checks |
| [bounded-workspace-write.md](components/bounded-workspace-write.md) | Bounded writes (`notes/`, `scripts/`) and typed script-request routing |

## Evaluation & Inspection

| Document | Contents |
|---|---|
| [robodojo-agent-track-compliance.md](evaluation/robodojo-agent-track-compliance.md) | RoboDojo Agent Track rules, AlphaApollo compliance audit, and external baseline notes |
| [replay-equivalence.md](evaluation/replay-equivalence.md) | Deterministic trace replay verification across launch paths |
| [tool-metrics/README.md](evaluation/tool-metrics/README.md) | Offline per-tool and program-relay metrics (`tool_metrics.py`, `compare_metrics.py`) |
| [robodojo-inspector/README.md](robodojo-inspector/README.md) | Local read-only web UI for inspecting run and batch trajectories |
