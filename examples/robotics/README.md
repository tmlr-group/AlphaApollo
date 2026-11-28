# Robotics Examples

Run configs and guides for RoboDojo evaluation in AlphaApollo.

## Documentation

- [ROBODOJO.md](ROBODOJO.md): prerequisites, required environment variables, worker and policy launchers, workspace image, dataset preparation, sidecar servers (MoGe-2 and shared π0.5), and launch commands.
- [docs/domains/robotics/README.md](../../docs/domains/robotics/README.md): RoboDojo documentation index (default toolset, evaluation settings, episode workspace, and web inspector).
- [docs/domains/robotics/eval_setting.md](../../docs/domains/robotics/eval_setting.md) and [docs/domains/shared_setting.md](../../docs/domains/shared_setting.md): tiers, budgets, models, and protocol rules.

## Start Here

Run configs live under `examples/robotics/configs/runs/`. [ROBODOJO.md](ROBODOJO.md#start-here) lists each recipe with what it needs; the main ones are:

- `robodojo_fast10_direct.yaml`: smoke test, Direct π0.5 on the 10 Fast-10 scenes (no LLM).
- `robodojo_default_toolset_gpt.yaml` / `robodojo_default_toolset.yaml`: the default agent (GPT or self-hosted Qwen via Pi Coding Agent).
- `robodojo_default_toolset_programs_single_view_vla_gpt.yaml`: AlphaApollo without skills and workflow (adds MoGe-2 single-view `locate` and π0.5 `vla_act`).
- `robodojo_default_toolset_programs_single_view_vla_skill_v2_workflow_v4_gpt.yaml`: full AlphaApollo (adds `rigid_skills` and the closed-loop workflow).

Launch any config with:

```bash
python -m alphaapollo.workflows.robotics \
  --config examples/robotics/configs/runs/robodojo_default_toolset_gpt.yaml
```

See [ROBODOJO.md](ROBODOJO.md#preparation-and-launch) for dataset preparation, environment variables, and Pi login checks.

## Configuration Layout

Packaged Hydra defaults live under [alphaapollo/configs/domains/robotics/](../../alphaapollo/configs/domains/robotics/README.md):

- `profiles/robodojo/` defines benchmark semantics (panel, seeds, camera shape, horizons, retry rules).
- `examples/robotics/configs/runs/` defines scope, coverage, dataset path, method, and output directories.
- `deployment/openpi/` defines how the RoboDojo π0.5 policy server is launched or attached (`robodojo_native`, `robodojo_shared`).

Agent configs run through `WorkflowExecutor`: `workflow: null` creates a single-node agent workflow from `driver.options`. Direct VLA configs run the policy loop directly without an agent runtime.

Module READMEs:

- [alphaapollo/domains/robotics/tools/README.md](../../alphaapollo/domains/robotics/tools/README.md)
- [alphaapollo/domains/robotics/environment/README.md](../../alphaapollo/domains/robotics/environment/README.md)
- [alphaapollo/domains/robotics/planning/README.md](../../alphaapollo/domains/robotics/planning/README.md)
- [alphaapollo/domains/robotics/runtime/backends/README.md](../../alphaapollo/domains/robotics/runtime/backends/README.md)

## Model Services

| Component | Entry Point | Docs |
| --- | --- | --- |
| MoGe-2 single-view `locate` | `examples/robotics/services/single_view_locate.py` | [ROBODOJO.md](ROBODOJO.md#2-start-optional-sidecars) |
| Shared RoboDojo π0.5 policy server | `alphaapollo.domains.robotics.policy.serving.robodojo_server` | [ROBODOJO.md](ROBODOJO.md#2-start-optional-sidecars) |
