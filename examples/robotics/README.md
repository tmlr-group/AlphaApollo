# Robotics Examples

Run configs and guides for robotics evaluation in AlphaApollo.

## RoboDojo

RoboDojo is the main robotics benchmark and release target:

- [ROBODOJO.md](ROBODOJO.md): setup, dataset preparation, worker/policy wiring, and launch commands.
- [docs/domains/robotics/README.md](../../docs/domains/robotics/README.md): full RoboDojo documentation index (default toolset, evaluation settings, workspace container, compliance, metrics, and web inspector).
- [docs/guides/robodojo-shared-vla.md](../../docs/guides/robodojo-shared-vla.md): running serial evaluations against a shared external π0.5 server.
- [docs/domains/robotics/eval_setting.md](../../docs/domains/robotics/eval_setting.md) and [docs/domains/shared_setting.md](../../docs/domains/shared_setting.md): tiers, budgets, models, and protocol rules.

Primary run configs under `examples/robotics/configs/runs/`:

| Config | Description |
| --- | --- |
| `robodojo_default_toolset_gpt.yaml` | GPT `P1` baseline (`robodojo_default_v1_2_4_programs`, lean JPEG context, up to 32 robot actions per bash call) |
| `robodojo_default_toolset.yaml` | Qwen `P1` baseline (same toolset and lean image context) |
| `robodojo_default_toolset_programs_single_view_vla_gpt.yaml` | GPT `P1 + MoGe-2` single-view `locate` + shared π0.5 `vla_act` |

Other RoboDojo configs in `configs/runs/`:

- Default-toolset variants: `robodojo_default_toolset_v1_2_4_lean.yaml`, `robodojo_default_toolset_v1_2_4_lean_gpt.yaml`, `robodojo_default_toolset_programs_gpt.yaml`, `robodojo_default_toolset_programs_single_view_gpt.yaml`, `robodojo_default_toolset_programs_vla_gpt.yaml`, `robodojo_default_toolset_workflow_gpt.yaml`.
- Direct VLA, served, and panel configs: `robodojo_pi05_direct.yaml`, `robodojo_pi05_agentic.yaml`, `robodojo_pi05_agentic_shared.yaml`, `robodojo_pi05_harness.yaml`, `robodojo_pi05_parallel.yaml`, `robodojo_fast10_direct.yaml`, `robodojo_fast10_agentic.yaml`, `robodojo_fast5x50_direct_officialloop.yaml`, `robodojo_memory_direct.yaml`, `robodojo_memory_harness.yaml`, `robodojo_official_harness.yaml`, `robodojo_general_served.yaml`, `robodojo_replay.yaml`.

Launch any config with:

```bash
python -m alphaapollo.workflows.robotics \
  --config examples/robotics/configs/runs/robodojo_default_toolset_gpt.yaml
```

See [ROBODOJO.md](ROBODOJO.md#preparation-and-launch) for dataset preparation, environment variables, and Pi login checks.

## Configuration Layout

Packaged Hydra defaults live under [alphaapollo/configs/domains/robotics/](../../alphaapollo/configs/domains/robotics/README.md):

- `profiles/` defines benchmark semantics (suites, seeds, camera shape, settling, horizons, retry rules).
- `examples/robotics/configs/runs/` defines scope, coverage, dataset path, method, and output directories.
- `deployment/openpi/` defines how OpenPI policy servers are launched or addressed (`local`, `remote`, `robodojo_native`, `robodojo_shared`, `robocasa365_external`, `vlabench_external`).

Agent configs run through `WorkflowExecutor`: `workflow: null` creates a single-node agent workflow from `driver.options`, while a named `workflow` preset enables multi-stage topologies (`plan_execute_review`, `plan_execute_self_revise`). Direct VLA configs run the policy loop directly without an agent runtime.

Module READMEs:

- [alphaapollo/domains/robotics/tools/README.md](../../alphaapollo/domains/robotics/tools/README.md)
- [alphaapollo/domains/robotics/environment/README.md](../../alphaapollo/domains/robotics/environment/README.md)
- [alphaapollo/domains/robotics/planning/README.md](../../alphaapollo/domains/robotics/planning/README.md)
- [alphaapollo/domains/robotics/runtime/backends/README.md](../../alphaapollo/domains/robotics/runtime/backends/README.md)

## Other Robotics Benchmarks (Non-RoboDojo)

Kept on `main` for multi-benchmark development, outside the RoboDojo release scope.

### LIBERO and LIBERO-Pro

- Setup: [docs/guides/environments/robotics.md](../../docs/guides/environments/robotics.md) and [docs/guides/environments/robotics-harness.md](../../docs/guides/environments/robotics-harness.md).
- Method guides: [GPT_ARM_CONTROL.md](GPT_ARM_CONTROL.md), [APOLLO_AGENT_VLA.md](APOLLO_AGENT_VLA.md), [AGENT_ALL_TOOLS.md](AGENT_ALL_TOOLS.md), [C2_VLA_FIRST.md](C2_VLA_FIRST.md).
- Helper script: `./examples/robotics/run_libero.sh` (wraps `examples/robotics/run_libero.py`).
- Run configs (`configs/runs/`): `libero_openpi_pi05_direct.yaml`, `libero_openpi_pi05_agentic.yaml`, `libero_openpi_pi05_parallel.yaml`, `libero_openpi_pi05_episode_parallel.yaml`, `libero_openpi_pi05_workflow.yaml`, `libero_openpi_pi05_self_revise.yaml`, `libero_openpi_pi05_codex_agentic.yaml`, `libero_openpi_pi05_pi_agentic.yaml`, `libero_openpi_pi05_pi_reviewed.yaml`, `libero_openpi_pi05_pi_configured_default.yaml`, `libero_openpi_pi05_external_agentic.yaml`, `robotics_vla_review.yaml`, `liberopro_gpt_direct.yaml`.

### RoboCasa365

- Setup: [docs/guides/environments/robotics-harness.md](../../docs/guides/environments/robotics-harness.md).
- Method guides: [ROBOCASA_DIRECT.md](ROBOCASA_DIRECT.md), [AGENT_ALL_TOOLS.md](AGENT_ALL_TOOLS.md), [APOLLO_AGENT_VLA.md](APOLLO_AGENT_VLA.md).
- Run configs (`configs/runs/`): `robocasa365_openpi_pi05_direct.yaml`, `robocasa365_openpi_pi05_agentic.yaml`, `robocasa365_openpi_pi05_harness.yaml`, `robocasa365_agent_direct.yaml`, `robocasa365_agent_ds.yaml`, `robocasa365_agent_all_tools.yaml`, `robocasa365_agent_reviewed.yaml`, `robocasa365_agent_skills_vla.yaml`, `robocasa365_agent_vla.yaml`.

### VLABench

- Setup: [docs/guides/robotics/vlabench.md](../../docs/guides/robotics/vlabench.md).
- Run config (`configs/runs/`): `vlabench_openpi_pi0_direct.yaml`.

### Native Direct VLA Harness (Diana Entry)

- [docs/environments/direct-vla-native-harness.md](../../docs/environments/direct-vla-native-harness.md)
- [docs/guides/robotics/resident-openpi.md](../../docs/guides/robotics/resident-openpi.md)
- [docs/guides/robotics/native-entry-validation.md](../../docs/guides/robotics/native-entry-validation.md)

## Model Services & Diagnostics

| Component | Entry Point | Docs |
| --- | --- | --- |
| OpenPI policy server (LIBERO) | `alphaapollo-openpi-libero`, `services/setup_openpi_server.sh`, `services/smoke_openpi_server.py` | [openpi/README.md](../../alphaapollo/domains/robotics/policy/serving/openpi/README.md) |
| MoGe-2 single-view `locate` | `examples/robotics/services/single_view_locate.py` | [ROBODOJO.md](ROBODOJO.md) |
| SAM3 MCP perception server | `alphaapollo-sam3` (`python -m alphaapollo.domains.robotics.tools.serving.sam3`) | [tools/serving/README.md](../../alphaapollo/domains/robotics/tools/serving/README.md) |
| Diagnostics | `examples/robotics/diagnostics/gpt6_review_smoke.py`, `examples/robotics/diagnostics/primitive_smoke.py` | [GPT_ARM_CONTROL.md](GPT_ARM_CONTROL.md) |
