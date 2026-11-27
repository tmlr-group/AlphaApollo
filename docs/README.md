# AlphaApollo documentation

Start with the [three system flows](../README.md#how-it-fits-together) for an
[individual question](../README.md#answer-one-question), a
[scored benchmark](../README.md#run-a-benchmark), or
[harness and model improvement](../README.md#improve-a-harness-or-model).
Then [run one offline task](../README.md#quickstart) or use this index for
installation, configuration, runtime contracts, and domain guides.

[Start](#install-and-run) · [Workbench](#operate-the-workbench) · [Runtime](#runtime-and-workflow-reference) · [Domains](#domain-guides) · [Integrations](#provider-integrations) · [Develop](#develop-and-test)

## Install and run

| Guide | What it gives you |
| --- | --- |
| [Installation](INSTALL.md), [package combinations](guides/environments/package-combinations.md) | Verified first-party wheels, base/CLI/GUI profiles, and separate CPU, Learning, and Robotics environments. |
| [Local development](guides/environments/mac-local-development.md) | Reproducible lightweight setup, machine/import diagnostics, local Qwen2.5-0.5B and Qwen3-4B profiles, and wheel validation. |
| [Offline Quickstart](guides/quickstart.md) | Run a scripted task in a clean CLI environment and inspect the result, trajectory, and completed-step checkpoint. |
| [Basic examples](../examples/basic/README.md), [local inference](../examples/basic/local_inference/README.md) | Minimal workflows, single-task and batch local inference, and trajectory verification scripts. |
| [Runnable example catalog](../examples/README.md) | Domain examples, search, MCP, standalone tasks, and optional providers. |
| [Standalone domain recipes](../examples/basic/standalone_domains/README.md) | Bounded installed checks for Math, Bio, Robotics, and Software with separate prerequisites by task. |
| [Recorded-run replay](../examples/basic/replay/README.md) | Inspect a checked-in run in the AlphaCore browser without live model requests. |

## Operate the workbench

- [Alpha local workbench](guides/environments/alpha-workbench.md) covers
  installing and launching the browser UI, chat history and branching, bounded
  conversation context and project notes, opt-in per-program Docker Python
  execution, managed local model controls, durable storage migration, and the
  loopback HTTP API v1 contract.
- [Local development and model profiles](guides/environments/mac-local-development.md)
  covers the lightweight developer environment, local `llama.cpp` server setups
  for Qwen2.5-0.5B and Qwen3-4B, diagnostics, and isolated wheel checks.

## Runtime and workflow reference

| Topic | Reference |
| --- | --- |
| Cross-repository integration with AlphaCore, AlphaDiana, and AlphaHebe | [Cross-repository interfaces](architecture/interfaces.md) |
| Public execution, native runtime, and package ownership | [Implementation ownership](architecture/layout.md), [single-task API](../alphaapollo/execution.py), [native runtime API](../alphaapollo/native_runtime.py) |
| Parallel roles, tool calls, scheduling, and model resource binding | [Parallel workflow roles](architecture/parallel-workflow-roles.md), [native parallel tools](architecture/native-parallel-tools.md), [independent scheduling](architecture/native-independent-scheduling.md), [generation resource binding](architecture/generation-resource-binding.md) |
| Workflow configuration and solver/verifier presets | [Workflow configuration and execution](../alphaapollo/workflows/README.md), [packaged Hydra groups](../alphaapollo/configs/) |
| AIME dataset prep, scored matrix runs, and math data flow | [AIME workflow guide](../alphaapollo/workflows/README.md#aime-2026-scored-runs), [Math information flow](guides/reasoning/math-information-flow.md) |
| Native and external agent loops | [Runtime and workflows](guides/reasoning/runtime-and-workflows.md), [reasoning contract](../alphaapollo/reasoning/README.md) |
| Approved tool surfaces and bridges | [Math tool setup](guides/reasoning/math-tools.md), [external-agent tool bridge](guides/reasoning/external-agent-tool-bridge.md), [Python tool error feedback](guides/reasoning/python_tool_error_feedback.md) |
| Environment-owned tasks | [Search](guides/environments/search.md), [software recipes](../examples/software/README.md), [standalone domain recipes](../examples/basic/standalone_domains/README.md) |

Before interpreting aggregate metrics from a failed or incomplete run, inspect
the terminal status, trajectory, and completed-step evidence. Check the
configured output path and existing journal before starting a second attempt.
Workflow resume and task-service recovery have distinct entry points.

## Domain guides

- [Shared evaluation settings](domains/shared_setting.md) document the Pi Coding
  Agent version, Qwen sampling, context, compaction, and Qwen server shared
  across domains.

### Math

- [Math examples](../examples/math/README.md) cover standard tool use and
  iterative search, including exact program checks and replayable certificates.
- [ALE-Bench evaluation](domains/math/ale.md) documents the ALE-Bench math
  domain setup and contract.
- [Native evaluation](../examples/math/EVALUATION.md) covers ALE-Bench,
  HorizonMath, and AlgoTune recipes, limits, and official result fields.
- [Math tool surface](../examples/math/TOOLS.md) covers Python, CGAL, MATLAB,
  SageMath, and Regina prerequisites and tool results.

### Bio

- [Bio documentation overview](guides/bio/README.md) and
  [Bio evaluation settings](domains/bio/eval_setting.md) cover scientific
  workflows, datasets, scoring, and operating prerequisites.
- [Bio examples](../examples/bio/README.md) provide runnable scientific tasks
  and reusable tool setups.

### Robotics

- [Robotics domain documentation](domains/robotics/README.md) and the
  [RoboDojo guide](../examples/robotics/ROBODOJO.md) cover the RoboDojo default
  toolset, evaluation settings, workspace components, and run recipes.

### Software

- [Software domain documentation](domains/software/README.md) and
  [Software evaluation settings](domains/software/eval_setting.md) describe
  task sets, feedback revisions, and evaluation reporting.
- [Software examples](../examples/software/README.md) cover workspace and
  application tasks; [standalone recipes](../examples/basic/standalone_domains/README.md)
  include executable repair and its evidence boundary.

## Provider integrations

| Integration | Start here |
| --- | --- |
| AlphaDiana dataset and evaluation providers | [Installation profiles](INSTALL.md), [workflow data and scoring](../alphaapollo/workflows/README.md) |
| AlphaHebe prompt and workflow improvement | [Integration examples](../examples/integrations/README.md), [Hebe composition](guides/integrations/hebe/architecture.md) |
| GEPA + ComBEE | [Integration guide](guides/integrations/hebe/gepa_combee.md), [Circle Packing protocol](guides/integrations/hebe/gepa_combee_circle_packing_protocol.md) |
| Capture, scoring, and training handoff | [Trajectory to SFT](guides/integrations/hebe/trajectory-to-sft.md), [training export example](../examples/training_export/README.md) |
| Optional pretraining | [Pretraining runbook](guides/runbooks/pretrain-usage.md) and [Learning environment](INSTALL.md#learning) |

## Develop and test

- [Development policy](DEVELOPMENT.md), [development skills](SKILLS.md),
  [installation and validation](INSTALL.md#cpu-development-and-validation), and
  [test ownership](../tests/README.md) give the source and installed
  verification paths.
- [Third-party dependencies](../third_party/README.md) records upstream pins
  and attribution.

### Retired environments

The older grouped training guides for [Sokoban](guides/environments/sokoban.md)
and [ALFWorld](guides/environments/alfworld.md) document the retired
`make_envs` interface, and the [WebShop guide](guides/environments/webshop.md)
documents WebShop retirement. The
[sequential rollout contract](guides/integrations/hebe/rollout-sequential-contract.md)
records the retired Apollo-native training path. Use the current software and
integration guides above for new work.
