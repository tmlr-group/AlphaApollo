# Robotics Examples

Run configs and guides for RoboDojo evaluation in AlphaApollo.

## Documentation

- [ROBODOJO.md](ROBODOJO.md): prerequisites, required environment variables, worker and policy launchers, workspace image, dataset preparation, sidecar servers (MoGe-2 and shared π0.5), and launch commands.
- [docs/domains/robotics/README.md](../../docs/domains/robotics/README.md): RoboDojo documentation index (default toolset, evaluation settings, episode workspace, and web inspector).
- [docs/domains/robotics/eval_setting.md](../../docs/domains/robotics/eval_setting.md) and [docs/domains/shared_setting.md](../../docs/domains/shared_setting.md): tiers, budgets, models, and protocol rules.

## Start Here

Run configs live under `examples/robotics/configs/runs/`:

| Config | Description |
| --- | --- |
| `robodojo_default_toolset_gpt.yaml` | Default agent: GPT via Pi with the `P1` toolset (`robodojo_default_v1_2_4_programs`, lean JPEG context, up to 32 robot actions per `bash` call) |
| `robodojo_default_toolset.yaml` | Same `P1` toolset with a self-hosted Qwen model via Pi |
| `robodojo_default_toolset_programs_single_view_vla_gpt.yaml` | `P1 + MoGe-2` single-view `locate` + shared π0.5 `vla_act` (needs both sidecars) |
| `robodojo_default_toolset_v1_2_4_lean_gpt.yaml`, `robodojo_default_toolset_v1_2_4_lean.yaml` | Base `v1.2.4` controls (16-action relay cap, pre-`P1` prompt); the default recipes inherit from them |
| `robodojo_pi05_direct.yaml` | Direct π0.5 VLA baseline on the 60-episode panel (no LLM) |
| `robodojo_pi05_agentic.yaml` | Agentic π0.5 baseline with the native AlphaApollo runtime and an OpenAI-compatible endpoint |
| `robodojo_official_harness.yaml` | Direct π0.5 under the official RoboDojo protocol, through the pinned harness executor (`robodojo_pi05_harness.yaml`) |
| `robodojo_fast10_direct.yaml` | Quick smoke: Direct π0.5 on the 10-episode Fast subset (no LLM, no workspace container) |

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

Other robotics benchmarks (LIBERO, LIBERO-Pro, RoboCasa365, VLABench) are maintained only on the AlphaApollo development branch, where `examples/robotics/OTHER_BENCHMARKS.md` indexes them; they are not part of the RoboDojo release.
