# AlphaApollo documentation

Start with the [three system flows](../README.md#how-it-fits-together) for an
[individual question](../README.md#answer-one-question), a
[scored benchmark](../README.md#run-a-benchmark), or
[harness and model improvement](../README.md#improve-a-harness-or-model).
Then [run one offline task](../README.md#quickstart) or use this index for
installation, configuration, domain contracts, and validation records.

[Start](#install-and-run) · [Operate](#operate-the-workbench) · [Compose](#runtime-and-workflow-reference) · [Domains](#domain-guides) · [Integrate](#provider-integrations) · [Develop](#develop-and-migrate) · [Evidence](#validation-and-historical-records)

## Install and run

| Guide | What it gives you |
| --- | --- |
| [Installation](INSTALL.md), [package combinations](guides/environments/package-combinations.md) | Verified first-party wheels, base/CLI/GUI profiles and separate CPU, Learning and Robotics environments. |
| [Local development](guides/environments/mac-local-development.md), [local model profiles](guides/environments/mac-local-profiles.md) | A reproducible small local setup, diagnostics and a bounded inference run. |
| [Offline Quickstart](guides/quickstart.md) | Run a scripted task in a clean CLI environment and inspect the result, trajectory and completed-step checkpoint. |
| [Small local inference](../examples/basic/local_inference/README.md) | One explicit task and a small batch, plus a script for checking the model output and trajectory evidence. |
| [Runnable example catalog](../examples/README.md) | Domain examples, search, MCP, standalone tasks and optional providers. |
| [Standalone domain recipes](../examples/basic/standalone_domains/README.md) | Bounded installed checks for Math, Bio, Robotics and Software, with separate prerequisites by task. |
| [Recorded-run replay](../examples/basic/replay/README.md) | Inspect a checked-in run in the AlphaCore browser, with no live model requests. |

## Operate the workbench

- [Alpha workbench](guides/environments/alpha-workbench.md) covers installing the
  compatible app, registering a project/profile and opening the local UI.
- [Daily workbench](guides/environments/mac-daily-workbench.md),
  [conversations](guides/environments/mac-conversations.md) and
  [streaming tools](guides/environments/workbench-streaming-tools.md) cover task
  submission, state, visible tool output and approval decisions.
- [Model management](guides/environments/mac-model-management.md),
  [context and memory](guides/environments/mac-context-memory.md) and
  [approved Python](guides/environments/approved-python-chat.md) describe how the
  selected model, workspace and tools are bound to a conversation.
- [Stop and permissions](guides/environments/mac-stop-permissions.md) and
  [recovery and resume](guides/environments/mac-recovery-resume.md) explain what
  a stop, restart or outstanding tool operation means for the stored task.
- [Artifact assertions](acceptance/artifact-assertions-mac.md) covers the public
  verification API and current, stale or invalid receipts for text assertions.

## Runtime and workflow reference

| Topic | Reference |
| --- | --- |
| Use Apollo with AlphaCore applications, Diana evaluation or Hebe training | [Cross-repository interfaces](architecture/interfaces.md) |
| Trace the public execution and native API boundaries | [Implementation ownership](architecture/layout.md), [single-task API](../alphaapollo/execution.py), [native runtime API](../alphaapollo/native_runtime.py) |
| Configure a workflow and choose solver/verifier presets | [Workflow configuration and execution](../alphaapollo/workflows/README.md), [packaged Hydra groups](../alphaapollo/configs/) |
| Prepare AIME data, run a scored matrix and interpret output | [AIME workflow guide](../alphaapollo/workflows/README.md#aime-2026-scored-runs), [Math information flow](guides/reasoning/math-information-flow.md) |
| Understand a native or external agent loop | [Runtime and workflows](guides/reasoning/runtime-and-workflows.md), [reasoning contract](../alphaapollo/reasoning/README.md) |
| Give a native agent an approved tool surface | [Math tool setup](guides/reasoning/math-tools.md), [external-agent tool bridge](guides/reasoning/external-agent-tool-bridge.md), [Python tool error feedback](guides/reasoning/python_tool_error_feedback.md) |
| Run an environment-owned task | [Search](guides/environments/search.md), [software and application recipes](../examples/software/README.md), [standalone domain examples](../examples/basic/standalone_domains/README.md) |

For a failed or incomplete run, check the terminal status, trajectory and
completed-step evidence before interpreting aggregate metrics. Check the
configured output path and the existing journal before starting a second
attempt. Workflow resume and task-service recovery have distinct entry points.

## Domain guides

### Math

- [Math examples](../examples/math/README.md) covers standard tool use and
  iterative search, including exact program checks and replayable certificates.
- [Native evaluation](../examples/math/EVALUATION.md) covers ALE-Bench,
  HorizonMath and AlgoTune recipes, limits and official result fields.
- [Math tool surface](../examples/math/TOOLS.md) covers Python, CGAL, MATLAB,
  SageMath and Regina prerequisites and tool results.

### Bio

- [Bio examples](../examples/bio/README.md), the [tool catalog](guides/bio/tool-catalog.md)
  and [biomedical database catalog](guides/bio/biomedical-database-catalog.md)
  cover scientific inputs and reusable tools.
- [PerturbHD](guides/bio/perturbhd.md), [STATE runtime](guides/bio/state-resident-runtime.md),
  [STATE eligibility](guides/bio/state-eligibility.md) and
  [Bio evaluation settings](domains/bio/eval_setting.md) cover model, dataset,
  scoring and operating prerequisites.

### Robotics and Software

- [Shared evaluation settings](domains/shared_setting.md) give the Pi Coding
  Agent version, Qwen sampling, context, compaction and Qwen server used by every
  domain.
- [Robotics domain documentation](domains/robotics/README.md),
  [RoboDojo guide](../examples/robotics/ROBODOJO.md) and
  [Robotics examples](../examples/robotics/README.md) cover the primary
  RoboDojo default toolset, evaluation settings, workspace components and
  run recipes.
- [Simulator setup](guides/environments/robotics.md),
  [shared robotics harness](guides/environments/robotics-harness.md) and
  [VLABench](guides/robotics/vlabench.md) cover non-RoboDojo benchmark
  environments, images and policy servers.
- [Software examples](../examples/software/README.md) cover workspace and
  application tasks. The [standalone recipes](../examples/basic/standalone_domains/README.md)
  include executable repair and its evidence boundary.
- [Software evaluation settings](domains/software/eval_setting.md) describe
  FlashInfer-Bench task sets, Pi feedback revisions and evaluation reporting.

## Provider integrations

| Integration | Start here |
| --- | --- |
| AlphaDiana dataset and evaluation providers | [Installation profiles](INSTALL.md), [workflow data and scoring](../alphaapollo/workflows/README.md) |
| AlphaHebe prompt and workflow improvement | [Integration examples](../examples/integrations/README.md), [composition](guides/integrations/hebe/architecture.md) |
| GEPA + ComBEE | [Integration guide](guides/integrations/hebe/gepa_combee.md), [Circle Packing protocol](guides/integrations/hebe/gepa_combee_circle_packing_protocol.md) |
| Debug AlphaApollo capture → AlphaDiana scoring → AlphaHebe training | [Step-by-step handoff](guides/integrations/hebe/trajectory-to-sft.md), [training export example](../examples/training_export/README.md), [recorded Mac evidence](validation/2026-11-14-authorized-sft-export.md) |
| Optional pretraining | [Pretraining runbook](guides/runbooks/pretrain-usage.md) and [Learning environment](INSTALL.md#learning) |

## Develop and migrate

- [Development policy](DEVELOPMENT.md), [development skills](SKILLS.md),
  [test ownership](../tests/README.md) and [validation commands](development/validation.md)
  give the source and installed verification paths.
- [AlphaApollo 4.0 migration](migrations/canonical-only-4.0.md) lists removed imports
  and command paths. [Issue 652 final layout](migrations/652-final-layout.md)
  maps the earlier owner moves.
- [Compatibility](development/compatibility.md) points to the AlphaCore register for
  measured package combinations. [Third-party dependencies](../third_party/README.md)
  records upstream pins and attribution.

## Validation and historical records

The older grouped training guides for [Sokoban](guides/environments/sokoban.md)
and [ALFWorld](guides/environments/alfworld.md) document the retired
`make_envs` interface. The [WebShop retirement guide](guides/environments/webshop.md)
links to the historical simulator and training recipe. Use the software and
application recipes above for current entry points.

| Record | Scope |
| --- | --- |
| [Cross-system Mac matrix](validation/2026-11-14-cross-system-mac.md) and [extended evidence](validation/cross-system-mac/README.md) | Recorded outcomes and limits for a specific set of integrated scenarios. |
| [First-task and recovery evidence](validation/first-task-mac-20261114/README.md), [macOS FP8 measurements](macos-fp8-validation.md) | Local task, restart and model-profile evidence. |
| [Linux checkpoint](refactor/server-acceptance-20261105.md), [issue 652 ledger](refactor/652/README.md) | Historical refactor delivery and server qualification at their recorded revisions. |
| [Sequential rollout baseline](guides/integrations/hebe/rollout-sequential-contract.md) | Recorded contract for the retired Apollo-native training path. |
| [Archived designs and research](archive/README.md), [earlier Bio plan](guides/bio/README.md) | Original designs, earlier package paths and experiment handoffs. |

Confirm a report's source, wheel, platform and workload before citing its
result. Use the current installation and migration guides for new work.
