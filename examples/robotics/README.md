# Robotics Examples

Runnable Hydra configs, optional sidecar services, and Vulkan helpers for **Robokit** on RoboDojo.

## Documentation

All documentation lives under [`docs/domains/robotics/`](../../docs/domains/robotics/README.md):

- [Overview & Design Principles](../../docs/domains/robotics/README.md)
- [Setup, Datasets, Sidecars & Recipes](../../docs/domains/robotics/setup.md)
- [Technical Guide (Primitives, Workspace, Skills & Workflow)](../../docs/domains/robotics/guide.md)
- [Evaluation Protocol](../../docs/domains/robotics/eval_setting.md) · [Results](../../docs/domains/robotics/results.md)

## Quick Launch

```bash
python -m alphaapollo.workflows.robotics \
  --config examples/robotics/configs/runs/robodojo_default_toolset_programs_single_view_vla_skills_workflow_gpt.yaml
```

See [setup.md](../../docs/domains/robotics/setup.md#start-here--canonical-recipes) for the full recipe matrix, environment variables, and optional sidecar setup.

## Directory Layout

- `configs/runs/`: runnable YAML recipes (smoke tests, standalone core, ablations, full Robokit).
- `configs/pi/`: Pi Coding Agent settings matching compaction defaults.
- `services/single_view_locate.py`: optional MoGe-2 single-view 3D `locate` sidecar.
- `vulkan_clamp_layer/`: optional per-user Vulkan layer for Isaac Sim 5.1 driver compatibility.
