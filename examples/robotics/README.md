# Robotics Examples

Runnable recipes and guides for robotics evaluation in AlphaApollo.

## RoboDojo (Primary)

RoboDojo is the primary robotics benchmark and release target. Start here:

- [RoboDojo in Apollo](ROBODOJO.md) — runtime ownership, default toolset, preparation, and launch commands.
- [Robotics domain documentation](../../docs/domains/robotics/README.md) — evaluation settings, design notes, workspace components, `rd-sim` worker launch, and the live web inspector.
- [Shared RoboDojo policy service](../../docs/guides/robodojo-shared-vla.md) — running independent serial evaluations against a shared external VLA service.
- [Evaluation settings](../../docs/domains/robotics/eval_setting.md) and [shared agent settings](../../docs/domains/shared_setting.md) — budgets, tiers, models, and protocol rules.

### Primary RoboDojo Run Configs

| Config (`configs/runs/`) | Method / Description |
| --- | --- |
| `robodojo_default_toolset_gpt.yaml` | Default GPT via Pi Coding Agent: P1 programs (`robodojo_default_v1_2_4_programs`) on v1.2.4 with lean image context and up to 32 robot actions per bash call. Recommended starting point for fast debugging (`/login openai` inside Pi). |
| `robodojo_default_toolset.yaml` | Default Qwen via Pi Coding Agent: same P1 programs on v1.2.4 with lean image context. |
| `robodojo_default_toolset_programs_single_view_vla_gpt.yaml` | Composed P1 programs + single-view MoGe-2 `locate` service + shared OpenPI `vla_act` (GPT via Pi). |

Additional RoboDojo run configs under `configs/runs/`:

- **Default toolset variants**: `robodojo_default_toolset_v1_2_4_lean.yaml`, `robodojo_default_toolset_v1_2_4_lean_gpt.yaml`, `robodojo_default_toolset_programs_gpt.yaml`, `robodojo_default_toolset_programs_single_view_gpt.yaml`, `robodojo_default_toolset_programs_vla_gpt.yaml`, `robodojo_default_toolset_workflow_gpt.yaml`.
- **Direct VLA, served, and parallel/harness recipes**: `robodojo_pi05_direct.yaml`, `robodojo_pi05_agentic.yaml`, `robodojo_pi05_agentic_shared.yaml`, `robodojo_pi05_harness.yaml`, `robodojo_pi05_parallel.yaml`, `robodojo_fast10_direct.yaml`, `robodojo_fast10_agentic.yaml`, `robodojo_fast5x50_direct_officialloop.yaml`, `robodojo_memory_direct.yaml`, `robodojo_memory_harness.yaml`, `robodojo_official_harness.yaml`, `robodojo_general_served.yaml`, `robodojo_replay.yaml`.

### Launching a Run

All robotics run configs execute through the canonical CLI:

```bash
python -m alphaapollo.workflows.robotics \
  --config examples/robotics/configs/runs/robodojo_default_toolset_gpt.yaml
```

See [ROBODOJO.md](ROBODOJO.md#preparation-and-launch) for dataset preparation, environment variables, container/worker launch, and GPT login verification.

## Configuration and Architecture

Packaged Hydra configuration lives under [`alphaapollo/configs/domains/robotics/`](../../alphaapollo/configs/domains/robotics/README.md):

- **Profile** (`profiles/`) owns benchmark semantics (suites, seeds, camera shape, settling, horizons, and retry rules).
- **Run leaf** (`examples/robotics/configs/runs/`) owns scope, coverage, dataset selection, method, and output paths.
- **Deployment** (`deployment/openpi/`) owns how OpenPI policy services are launched or reached (`local`, `remote`, `robodojo_native`, `robodojo_shared`, `robocasa365_external`, `vlabench_external`).

All Agent recipes run on the shared `WorkflowExecutor`; `workflow: null` builds a single-node Agent workflow from `driver.options`, while an explicit `workflow` preset enables multi-stage topologies (e.g., `plan_execute_review`, `plan_execute_self_revise`). Direct VLA recipes run the direct policy loop without an Agent runtime.

Code-adjacent module maps:

- [Robotics tools](../../alphaapollo/domains/robotics/tools/README.md) (`default_toolset`, shared tools, primitives, perception)
- [Robotics environment](../../alphaapollo/domains/robotics/environment/README.md) (`RobotEnvironment`, projection, observation tools, action receipts)
- [Robotics planning & controller](../../alphaapollo/domains/robotics/planning/README.md) (`controller`, `evaluator`, `manifests`, `methods`)
- [Robotics runtime backends](../../alphaapollo/domains/robotics/runtime/backends/README.md) (`robodojo`, `libero`, `robocasa`, `vlabench`, container tooling)

---

## Other Robotics Benchmarks (Development / Non-RoboDojo)

The benchmarks below remain active on `main` for multi-benchmark research and development, separate from the RoboDojo release scope.

### LIBERO and LIBERO-Pro

- **Environment & harness setup**: [LIBERO environments](../../docs/guides/environments/robotics.md) and [shared robotics harness](../../docs/guides/environments/robotics-harness.md).
- **Method guides**:
  - [GPT arm control & VLA proposal review](GPT_ARM_CONTROL.md) — `vla_review` (`propose` / `execute` / `edit` / `eef`) across Codex and Pi runtimes.
  - [Apollo Agent+VLA recipes](APOLLO_AGENT_VLA.md) — extended-budget `vla_act`-only experiments.
  - [Tool-enabled recipes (DS/DSN and full-tool)](AGENT_ALL_TOOLS.md) — capability-set experiments combining VLA, direct control, primitives, and perception.
  - [C2 VLA-first prompt policy](C2_VLA_FIRST.md) — opt-in experimental prompt resource (`roles.robotics_c2`).
- **Helper launcher**: `./examples/robotics/run_libero.sh` (wraps `examples/robotics/run_libero.py`; supports `--dry-run`, `--driver direct|agent`, `--agent-runtime codex|pi`, `--openpi remote`, `--dataset-format jsonl`, and `--tools`).
- **Run configs (`configs/runs/`)**:
  - Direct & native Agent: `libero_openpi_pi05_direct.yaml`, `libero_openpi_pi05_agentic.yaml`, `libero_openpi_pi05_parallel.yaml`, `libero_openpi_pi05_episode_parallel.yaml`
  - Multi-stage workflows: `libero_openpi_pi05_workflow.yaml`, `libero_openpi_pi05_self_revise.yaml`
  - External agents & reviewed VLA: `libero_openpi_pi05_codex_agentic.yaml`, `libero_openpi_pi05_pi_agentic.yaml`, `libero_openpi_pi05_pi_reviewed.yaml`, `libero_openpi_pi05_pi_configured_default.yaml`, `libero_openpi_pi05_external_agentic.yaml`, `robotics_vla_review.yaml`
  - LIBERO-Pro direct: `liberopro_gpt_direct.yaml`

### RoboCasa365

- **Environment & harness setup**: [Shared robotics harness](../../docs/guides/environments/robotics-harness.md).
- **Method guides**:
  - [Agent-only RoboCasa arm and body control](ROBOCASA_DIRECT.md) — `control_arm`, `control_body`, `navigate_to`, primitives, and reviewed mobile control.
  - [Tool-enabled recipes (DS/DSN and full-tool)](AGENT_ALL_TOOLS.md) — `robocasa365_agent_ds.yaml` (DSN) and `robocasa365_agent_all_tools.yaml`.
  - [Apollo Agent+VLA recipes](APOLLO_AGENT_VLA.md) — `robocasa365_agent_vla.yaml`.
- **Run configs (`configs/runs/`)**:
  - OpenPI harness: `robocasa365_openpi_pi05_direct.yaml`, `robocasa365_openpi_pi05_agentic.yaml`, `robocasa365_openpi_pi05_harness.yaml`
  - Agent & tool recipes: `robocasa365_agent_direct.yaml`, `robocasa365_agent_ds.yaml`, `robocasa365_agent_all_tools.yaml`, `robocasa365_agent_reviewed.yaml`, `robocasa365_agent_skills_vla.yaml`, `robocasa365_agent_vla.yaml`

### VLABench

- **Guide**: [VLABench integration](../../docs/guides/robotics/vlabench.md) (Track 1 external OpenPI contract, container build, and validation notes).
- **Run config (`configs/runs/`)**: `vlabench_openpi_pi0_direct.yaml`.

### Native Direct VLA Harness (Diana Entry)

For running Direct VLA through Diana's native harness entry point and resident OpenPI serving:

- [Direct VLA on the native harness](../../docs/environments/direct-vla-native-harness.md)
- [Start Direct VLA from Diana / resident OpenPI](../../docs/guides/robotics/resident-openpi.md)
- [Diana native entry qualification](../../docs/guides/robotics/native-entry-validation.md)

## Model Services and Diagnostics

| Component | Entry Point | Documentation |
| --- | --- | --- |
| OpenPI policy server (LIBERO) | `alphaapollo-openpi-libero`, `services/setup_openpi_server.sh`, `services/smoke_openpi_server.py` | [OpenPI serving](../../alphaapollo/domains/robotics/policy/serving/openpi/README.md) |
| Single-view locate service (MoGe-2) | `examples/robotics/services/single_view_locate.py` | [ROBODOJO.md](ROBODOJO.md) |
| SAM3 MCP perception server | `alphaapollo-sam3` (`python -m alphaapollo.domains.robotics.tools.serving.sam3`) | [Perception serving](../../alphaapollo/domains/robotics/tools/serving/README.md) |
| Robotics diagnostics | `examples/robotics/diagnostics/gpt6_review_smoke.py`, `examples/robotics/diagnostics/primitive_smoke.py` | [GPT arm control](GPT_ARM_CONTROL.md) |
