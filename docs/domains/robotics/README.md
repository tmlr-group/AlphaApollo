# RoboDojo Documentation

Public documentation for running, configuring, evaluating, and inspecting **RoboDojo** agents and policies in AlphaApollo.

## Recommended Reading Path

### 1. Quickstart
- [ROBODOJO.md](../../../examples/robotics/ROBODOJO.md) — Hands-on quickstart: architecture overview, dataset preparation, promoted run configs, and launcher usage.

### 2. Default Toolset & Recipes
- [robodojo-default-toolset.md](robodojo-default-toolset.md) — Core default toolset architecture (`observe`, `locate`, `move`, `grasp`, `release`, `wait`, `finish`, opt-in `vla_act`), container workspace helpers, promoted and optional run recipes, and known limitations.

### 3. Simulation Environment & Installation
- [robodojo-sim-env.md](robodojo-sim-env.md) — Unified rootless Apptainer simulation environment (`rd-sim`, `rd-setup`, `rd-slots`, `rd-sync`), GPU capacity sizing, and cross-GPU validation.
- [install/robotics-robodojo/README.md](../../../install/robotics-robodojo/README.md) — Verification toolkit (`rd-verify` L0–L3), `rd-setup`, `rd-sync`, and `rd-slots` CLI reference.
- [install/robotics-robodojo/RD_SIM_INTERFACE.md](../../../install/robotics-robodojo/RD_SIM_INTERFACE.md) — `rd-sim` CLI and manifest contract.
- [components/rdsim-worker.md](components/rdsim-worker.md) — Opt-in RoboDojo worker launch inside the verified `rd-sim` image, host environment setup, and preflight checks.
- [robodojo-shared-vla.md](../../guides/robodojo-shared-vla.md) — Running an operator-owned shared RoboDojo π0.5 VLA policy server across serial evaluation runs.

### 4. Evaluation Settings & Compliance
- [eval_setting.md](eval_setting.md) — Evaluation tiers (Single, Fast, Formal, Full), layout/seed conventions, reported metrics, simulator pins, and protocol rules.
- [evaluation/robodojo-agent-track-compliance.md](evaluation/robodojo-agent-track-compliance.md) — RoboDojo Agent Track protocol summary, compliance checklist, and external baseline audit.
- [evaluation/replay-equivalence.md](evaluation/replay-equivalence.md) — Deterministic trace replay verification (`replay` driver and `replay_compare`) across launch paths.
- [evaluation/tool-metrics/README.md](evaluation/tool-metrics/README.md) — Offline read-only per-tool and program-relay metrics scripts (`tool_metrics.py`, `compare_metrics.py`).

### 5. Episode Workspace
- [episode-workspace.md](episode-workspace.md) — Opt-in per-episode rootless Podman workspace: layout, file tools, bounded shell (`bash`/`edit`), `robot` relay module, memory aids, and skills.
- [components/readonly-workspace.md](components/readonly-workspace.md) — Foundational read-only Podman episode workspace (`read`, `ls`, `grep`, `find`) and kernel isolation checks.
- [components/bounded-workspace-write.md](components/bounded-workspace-write.md) — Bounded text writes (`notes/`, `scripts/`) and `ScriptRequestBroker` typed request routing.

### 6. Inspection Tooling
- [robodojo-inspector/README.md](robodojo-inspector/README.md) — Zero-dependency read-only web UI for inspecting live RoboDojo run/batch directories: dual timelines, calibrated camera overlays, 3D dual-arm kinematics, planner context, and program telemetry.
