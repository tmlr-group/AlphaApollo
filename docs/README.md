# AlphaApollo documentation

Start with the [project overview](../README.md#how-it-fits-together), then
[install AlphaApollo](INSTALL.md) and [run one offline task](guides/quickstart.md).
Use this index for configuration, runtime contracts, and domain guides.

[Start](#install-and-run) · [Workbench](#operate-the-workbench) · [Runtime](#runtime-and-workflow-reference) · [Domains](#domain-guides) · [Integrations](#provider-integrations) · [Develop](#develop-and-test)

## Install and run

| Guide | What it gives you |
| --- | --- |
| [Installation](INSTALL.md) | Installing AlphaApollo and its sibling packages from GitHub source; base, CLI, Workbench, benchmark, development, Learning, and Robotics profiles. |
| [Local development](guides/environments/mac-local-development.md) | Lightweight setup, machine and import diagnostics, and local Qwen2.5-0.5B and Qwen3-4B model profiles. |
| [Offline Quickstart](guides/quickstart.md) | Run a scripted task offline and inspect the result, trajectory, and completed-step checkpoint. |
| [Basic examples](../examples/basic/README.md), [local inference](../examples/basic/local_inference/README.md) | Minimal workflows, single-task and batch local inference, and trajectory verification scripts. |
| [Runnable example catalog](../examples/README.md) | Domain examples, search, MCP, and optional providers. |
| [Recorded-run replay](../examples/basic/replay/README.md) | Inspect a recorded run in the AlphaCore browser without live model requests. |

## Operate the workbench

- [Alpha local workbench](guides/environments/alpha-workbench.md) covers
  installing and launching the browser UI, chat history and branching, bounded
  conversation context and project notes, opt-in per-program Docker Python
  execution, managed local model controls, durable storage migration, and the
  loopback HTTP API v1 contract.
- [Local development and model profiles](guides/environments/mac-local-development.md)
  covers the lightweight developer environment, local `llama.cpp` server setups
  for Qwen2.5-0.5B and Qwen3-4B, and diagnostics.

## Runtime and workflow reference

| Topic | Reference |
| --- | --- |
| Cross-repository integration with AlphaCore, AlphaDiana, and AlphaHebe | [Cross-repository interfaces](architecture/interfaces.md) |
| Public execution, native runtime, and package ownership | [Implementation ownership](architecture/layout.md), [single-task API](../alphaapollo/execution.py), [native runtime API](../alphaapollo/native_runtime.py) |
| Parallel roles, tool calls, scheduling, and model resource binding | [Execution and scheduling](architecture/execution-and-scheduling.md) |
| Workflow configuration and solver/verifier presets | [Workflow configuration and execution](../alphaapollo/workflows/README.md), [packaged Hydra groups](../alphaapollo/configs/) |
| AIME dataset prep, scored matrix runs, and math data flow | [AIME workflow guide](../alphaapollo/workflows/README.md#aime-2026-scored-runs), [Math tools and information flow](guides/reasoning/math-tools.md#math-benchmark-information-flow) |
| Native and external agent loops | [Runtime and workflows](guides/reasoning/runtime-and-workflows.md), [reasoning contract](../alphaapollo/reasoning/README.md) |
| Tool surfaces and bridges | [Math tool setup](guides/reasoning/math-tools.md), [external-agent tool bridge](guides/reasoning/external-agent-tool-bridge.md), [Python tool error feedback](guides/reasoning/runtime-and-workflows.md#python-tool-error-feedback) |
| Environment-owned tasks | [Software recipes](../examples/software/README.md) |

Before interpreting aggregate metrics from a failed or incomplete run, inspect
the terminal status, trajectory, and completed-step evidence. Check the
configured output path and existing journal before starting a second attempt.
Workflow resume and task-service recovery have distinct entry points.

## Domain guides

- [Domain result collection](domains/README.md) links all four result pages and
  the shared format for contributors.
- [Shared evaluation settings](domains/shared_setting.md) document the agent,
  model, sampling, context, and serving settings shared across domains.

### Math

- [Math examples and native evaluation](../examples/math/README.md) cover
  standard tool use, iterative search, and ALE-Bench, HorizonMath, and AlgoTune
  recipes and official result fields.
- [ALE-Bench evaluation](domains/math/ale.md) documents the ALE-Bench math
  domain setup and contract.
- [Math tool surface](../examples/math/TOOLS.md) covers Python, CGAL, MATLAB,
  SageMath, and Regina prerequisites and tool results.
- [Math results](domains/math/results.md) summarize verified ALE-Bench, Circle
  Packing, iterative workflow replay, and evaluator probe outcomes.

### Bio

- [Bio documentation overview](guides/bio/README.md) and
  [Bio evaluation settings](domains/bio/eval_setting.md) cover scientific
  workflows, datasets, scoring, and operating prerequisites.
- [Bio examples](../examples/bio/README.md) provide runnable scientific tasks
  and reusable tool setups.
- [Bio results](domains/bio/results.md) summarize verified Mini_Cell replay and
  baseline scores, recorded replay showcases, and integration validations.

### Robotics

- [Robotics domain documentation](domains/robotics/README.md) and the
  [RoboDojo guide](../examples/robotics/ROBODOJO.md) cover the RoboDojo default
  toolset, evaluation settings, workspace components, and run recipes.
- [Robotics results](domains/robotics/results.md) summarize verified RoboDojo
  evaluation outcomes.

### Software

- [Software evaluation settings](domains/software/eval_setting.md) describe
  task sets, feedback revisions, and evaluation reporting.
- [Software examples](../examples/software/README.md) cover workspace and
  application tasks.
- [Software results](domains/software/results.md) summarize FlashInfer-Bench
  evaluation scope, bounded GPU pilot measurements, and protocol validations.

## Provider integrations

| Integration | Start here |
| --- | --- |
| AlphaDiana dataset and evaluation providers | [Installation profiles](INSTALL.md), [workflow data and scoring](../alphaapollo/workflows/README.md) |
| AlphaHebe prompt and workflow improvement | [Integration examples](../examples/integrations/README.md), [Hebe composition](guides/integrations/hebe/architecture.md) |
| GEPA + ComBEE | [Integration guide and Circle Packing protocol](guides/integrations/hebe/gepa_combee.md) |
| Capture, scoring, and training handoff | [Trajectory to SFT](guides/integrations/hebe/trajectory-to-sft.md), [training export example](../examples/training_export/README.md) |
| Learning environment | [Learning environment](INSTALL.md#learning) |

## Develop and test

- [Contributing](../CONTRIBUTING.md), [development guide](DEVELOPMENT.md),
  [development skills](SKILLS.md),
  [CPU development and tests](INSTALL.md#cpu-development-and-tests), and the
  [test map](../tests/README.md).
- [Third-party dependencies](../third_party/README.md) records upstream pins
  and attribution.
