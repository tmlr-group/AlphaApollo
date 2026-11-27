# Workflows

Explicit [parallel role DAGs and named joins](../../docs/architecture/execution-and-scheduling.md#parallel-workflow-roles-and-named-joins)
are available through `workflow.parallel` with a shared generation/role binding.
Ordinary ordered workflows keep their existing defaults and execution path.

This package owns configuration-driven orchestration above Reasoning. A
`WorkflowConfig` defines roles, steps, and transitions; a `RunConfig` binds that
preset to prepared data, runtimes, verifiers, an Environment, and persistence.

## Package layout

```text
alphaapollo/workflows/
├── __init__.py       # Public workflow API
├── main.py           # General workflow command
├── run.py            # Single-run and resumable scored-cell orchestration
├── prepare_math.py   # Math recipe preparation
├── robotics.py       # Robotics evaluation API/command
├── config.py         # Configuration facade (implementations in _config/)
├── _config/          # Split workflow/run schema, loading, parsing, and digest helpers
├── graph.py          # Route conditions and graph validation
├── plans.py          # Immutable execution topology and indexes
├── generation_binding.py # Explicit Native model-resource binding to Core
├── setup/
│   ├── composition.py # General resource composition
│   ├── runtime.py    # Runtime and backend facade (implementations in setup/_runtime/)
│   ├── _runtime/     # Split runtime specs, transport, backends, validation, external sessions, and builders
│   ├── verifier.py   # Verifier construction
│   ├── environment.py # Environment factories and response adaptation
│   ├── lifecycle.py  # Ordered resource cleanup
│   ├── domains/      # Domain workflow entry points and admission
│   ├── math/         # Math-specific resource wiring
│   └── robotics/     # Robotics resources, deployment and evaluation wiring
├── data.py           # Prepared input and private-gold facade (implementations in _data/)
├── _data/            # Split dataset readers, private-gold alignment, trajectory projection, and tool events
├── executor.py       # Workflow graph executor facade (implementations in _executor/)
├── _executor/        # Split slot state, prompt/request assembly, recovery/transitions, and batched engine
├── memory/           # Apollo memory-use policy and domain projections
├── scoring.py        # Out-of-loop evaluation orchestration
├── selection.py      # Answer and ensemble selection
└── report.py         # Ordinary workflow report aggregation
```

Execution records live in `alphaapollo.records.workflow`: `models.py` defines
steps and selected outputs, `summary.py` defines report rows, `storage.py` reads
and writes results, and `checkpoints.py` saves completed steps for recovery.
`data.py` retains the public writer and recorder entry points. Generic memory
storage lives in Core. Historical forwarding modules under `workflows` remain
removed; import the canonical owners directly.

Reusable topology presets live in `alphaapollo/configs/shared/preset/` beside the
other shared Hydra config groups.

`config.py` is the stable facade over `_config/` (`primitives.py`, `schema.py`,
`run_schema.py`, `loading.py`, `parsing.py`, `identity.py`) for configuration
models, loading, parsing, and digest compatibility. `setup/runtime.py` is the
stable facade over `setup/_runtime/` (`specs.py`, `transport.py`, `backends.py`,
`validation.py`, `external_session.py`, `builder.py`) for runtime validation,
external session options, and backend construction. `graph.py`
owns route semantics consumed by both config validation and the executor.
`plans.py` owns the immutable execution topology; `alphaapollo.records.workflow`
owns its record models, storage and recovery checkpoints.
`data.py` is the stable facade over `_data/` (`loaders.py`, `gold.py`,
`projection.py`, `tool_events.py`) for prepared dataset loading, public/private
projection, cell expansion, and trajectory metrics projection, while retaining
the persistence entry points as facades. `executor.py` is the stable facade over
`_executor/` (`state.py`, `prompts.py`, `recovery.py`, `engine.py`) for slot
state, prompt/request assembly, memory recovery/transitions, and batched
Workflow execution. Each resource family keeps
its validation beside construction, so an accepted option has one owner.

### Resource ownership

Import general `ExecutionResources` and `compose_resources` from `setup`.
`WorkflowGenerationBinding` explicitly maps Native runtime names to a borrowed
Core resource owner. Composition validates the mapping before acquiring a model
client and owns the bound client's cancellation and cleanup. See
[generation resource binding](../../docs/architecture/execution-and-scheduling.md#explicit-generation-resource-binding)
for the programmatic API and supported backends.
Robotics owns `compose_robotics_evaluation_resources` in `setup/robotics/resources.py`,
exposed by the public `robotics` API. It validates and resolves runtime/verifier
bindings before acquiring policy, method and backend resources. Shared builders
in `setup` hold the explicit composition bindings; removed `_resources` aliases
are not supported.

Math owns memory-composition validation, Circle Packing option validation and
construction, and SEARCH/REPLACE adaptation under `setup/math/resources.py`.
The general composer explicitly dispatches to these domain entry points and
retains runtime/verifier binding and lifecycle ownership. Its owned-Environment
wrapper closes the Math adapter, which delegates to the underlying evaluator.
Domain workflow entry points live under `setup/domains`; domain implementations
do not import orchestration.

The Robotics controller owns each physical episode. Direct VLA keeps its
existing policy method. All Agent methods use the shared Workflow executor and
runtimes, with one Agent node by default or an explicitly configured graph.
`workflow: null` plus the driver's runtime/prompt options is normalized to that
single-node graph before resources are built; it is not a Runtime-only bypass.
Stage transitions do not reset or close shared resources. MCP
policy/perception, provider-free Workflow and remote diagnostic backends are
composed through the independent application. Partial construction unwinds
resources in reverse order; ensemble replicas own separate resources.
The resource owner names its executable `evaluation_method` and its manifest
description `method_identity`; `driver` and `method` remain read aliases for
existing consumers. Operator-owned and deployed policies converge on one method
construction and cleanup path, while fake resources keep their separate fixture
lifecycle. A RoboDojo connection exposes native `infer` directly to the run's
quarantine adapter; only the episode provider applies replanning and records
action exposure. Its `AgentEpisodeSession` is referenced as `_session`, distinct
from the run-scoped resource owner. All robotics execution modes share this
application boundary.

This adapts the shared workflow resource interfaces while preserving Robotics's
external Runtime and Pi configured-default behavior. The optional
`ExecutionResources.environment_factory` field follows the main interface after
the original positional fields. MathMemory and Robotics memory retain their domain-specific adapters and
share the same Runtime and resource interfaces. General Workflow defaults stay unchanged. `memory/robotics.py` and `setup/robotics/memory.py`
retain memory ownership. Source identity continues to cover the entire installed
package. The standalone LIBERO OpenPI service ships in
`alphaapollo.domains.robotics.policy.serving.openpi`; `setup/robotics/deployment.py` consumes its
resources and owns the process lifecycle for managed evaluation. The operator's
separate model checkout is selected by `deployment.options.source_checkout`.
See `alphaapollo/domains/robotics/policy/serving/openpi/README.md` (on `main`)
for wheel and source-checkout entry points and the scope of the LIBERO dependency
pins.

Tests that patch implementation details must target their actual `setup`
module. Shared resource interface changes should stay coordinated with the
general workflow setup layer; Robotics-specific changes belong in this package. Public Robotics
entry points delegate run, Workflow, and ensemble implementation to this package.

### Reserved fields

`RunRecord.retries_exhausted` is written by nothing today. The reader in
`report.py` renders "answers produced without ever passing a verifier are not
clean solves"; the producer was the retired legacy DAG engine, and the
canonical `WorkflowExecutor` has not been given a replacement even though
`_select_transition` is exactly where a `not_passed` budget runs out. It is kept
rather than deleted so restoring the signal does not also have to restore the
reader, and both halves are pinned by
`tests/integration/workflows/test_report.py::test_the_retries_exhausted_section_has_a_reader_but_no_producer`.

The main dependency paths are:

- CLI: `main.main()` → `run.main()` → the one-run or repeated-run path.
- One execution: `run_workflow()` → `compose_resources()` → `WorkflowExecutor`
  → `persist_results()`.
- Repeated or scored execution: `run()` → `run_batch()` → `scoring.run_cell()`
  → `run_workflow()` → post-execution grading → `report.build_report()`.
- Generic execution rejects the Bio-specific `grading` field before loading inputs
  or constructing resources. Its parser and digest remain compatible. Use
  `python -m examples.bio.run_gene_discovery` for the supported Bio grading path;
  generic prepared-answer scoring continues to use `scoring`.
- Robotics evaluation: `robotics.run_robotics_evaluation()` validates and routes
  to `setup.robotics.run` for a single run or `setup.robotics.ensemble` for independent
  replicas. Each replica calls the same package-internal single-run implementation.
  `setup.robotics.run` adapts the Profile and prepared rows, composes the run-scoped
  Backend/policy/runtime, and owns manifest/cache/report I/O. It calls
  `reasoning.robotics.RoboticsEvaluator`, which owns ordered Episode execution,
  retries, fatal quarantine, evidence semantics, and metric aggregation.

Every Robotics Agent Workflow uses `setup.robotics.workflow` to borrow the
Controller-owned Episode. The default single node preserves episode-ending
`finish` and the existing Agent budget; explicit graphs retain stage-ending
`finish` and the shared Environment-interaction budget. A stage does not reset the simulator
or close the Episode or policy. An ensemble acquires and releases resources for
each replica separately; selection refers to one actual Episode's output and
does not alter its oracle verdict. Reporting imports the ensemble formatter only
when rendering an ensemble report, so the run/report/ensemble path has no import
cycle.

Use the public `setup` and `robotics.py` APIs. The former `resources.py` forwarding
module is removed. This refactor
removes `robotics_workflow.py` and `robotics_ensemble.py` without compatibility
re-exports or a deprecation window. Callers using those module paths must migrate:

| Removed module | Implementation owner |
| --- | --- |
| `alphaapollo.workflows.robotics_workflow` | `alphaapollo.workflows.setup.robotics.workflow` |
| `alphaapollo.workflows.robotics_ensemble` | `alphaapollo.workflows.setup.robotics.ensemble` |

Use `robotics.run_robotics_evaluation()` for public single-run and ensemble
execution. Repository consumers and test patches target the implementation
owners; run orchestration lives in `setup.robotics.run`.

Evaluator identity still hashes the entire installed `alphaapollo` package,
including shared resources, Robotics implementations, and non-Python assets;
moving a module changes the digest without narrowing its source coverage.

Robotics uses the independent `python -m alphaapollo.workflows.robotics --config ...`
entry point. Its configuration is intentionally split across the packaged
evaluation Profile, a run leaf, and an OpenPI deployment resource. The resolved
manifest derives method identity from the Profile, prepared dataset, adapter,
deployment handshake, Backend, and method/runtime settings; user labels,
credentials, endpoints, and local paths are not treated as evidence. The
current OpenPI handshake cannot content-attest a checkpoint, so real example
runs are diagnostic and a formal request fails before reset.

Render one or more completed or in-flight run directories as a self-contained
HTML trajectory viewer with the Core CLI entry point:

```bash
python -m alphacore_cli.trajectory_viewer RUN_DIR [RUN_DIR ...] -o OUT.html
```

The viewer reads each cell's canonical trajectory, workflow-step results, and
scored result when present. Missing or malformed cell artifacts are shown as
visible notices so one bad or still-running cell does not hide the rest of the
run.

Private gold used for scored evaluation is joined in the repeated-run data layer
and consumed by `scoring.py` only after `run_workflow()` returns; `report.py`
only reads the resulting `RunRecord` values.

An opt-in, separate channel exists for state that a Runtime-owned Environment
must consume during an episode. `dataset.task_payload_path` names one concrete
private split file, such as `private/test.parquet`; it is never filtered with
the public `dataset.split`, because canonical private rows have no `split`
column. Its format inherits `dataset.format` unless `task_payload_format` is set.
Rows join to public inputs by `id_key`. Under the `direct`
`task_payload_envelope`, `task_payload_key` must contain an object or a
JSON-encoded object, and the loader passes that object through unchanged; the
`robot_task` envelope decodes the same wire shape and then reshapes it into the
canonical robotics payload. The discriminator remains explicit so a further
envelope transforms at this one audited loader boundary instead of guessing from
private record shape.
The resulting payload uses dedicated `WorkflowInput`, `AgentTask`, and
`EnvironmentContext` fields; it is excluded from prompts, attribution, reprs,
and persisted Workflow results.

## AIME 2026 scored runs

Run the no-tool AIME 2026 baseline from the repository root:

```bash
bash examples/math/aime/run_aime26_vanilla.sh --set execution.limit=1
```

The launcher prepares the dataset before running the Workflow. If the dataset
is already prepared, invoke the canonical entry point directly:

```bash
python -m alphaapollo.workflows.main \
  --config examples/math/aime/configs/aime26_vanilla.yaml \
  --set execution.limit=1
```

Two real-endpoint variants exercise the canonical tool-capable Environment. They
keep the vanilla solver-and-verifier topology and select the preset whose solver
prompts state the tool they grant, because a grant alone does not reach the
model's instructions and a solver that is not told does not call:

```bash
# Text-protocol <python_code> compatibility path.
bash examples/math/aime/run_aime26_tool.sh \
  --set runtimes.solver.options.backend.options.base_url=http://127.0.0.1:8000/v1 \
  --set runtimes.solver.options.model=served-model

# Native OpenAI-compatible bash command-line tool.
bash examples/math/aime/run_aime26_cli.sh \
  --set runtimes.solver.options.backend.options.base_url=http://127.0.0.1:8000/v1 \
  --set runtimes.solver.options.model=served-model
```

The CLI endpoint must expose OpenAI-compatible tool calls and use the model's
matching tool-call parser. The CLI variant grants `bash` through the solver
Runtime options and selects `preset/bash_reasoning.yaml`; the tool variant
enables `<python_code>` in the Environment and selects
`preset/python_code_reasoning.yaml`. Both retain tool exchanges in the Workflow
trajectory.

Robotics-specific resources live together under
[`alphaapollo/configs/domains/robotics/`](../configs/domains/robotics/README.md). That guide maps
the evaluation root, profiles, deployments, environments, and Workflow presets,
and documents migration of older Hydra defaults lists.

The packaged Hydra root `alphaapollo/configs/shared/workflow.yaml` composes the generic
dataset, runtime, verifier, Environment, and Workflow preset groups. Each runnable
config under `examples/math/aime/configs/` inherits that root and directly overrides
only its dataset, runtime, tool, scoring, and output differences; examples do not
add task-specific config groups or intermediate inheritance files. Composition
is resolved before strict `RunConfig` validation, and standalone JSON/YAML
recipes remain supported.

The launchers build the prepared dataset before invoking the Workflow. The
unified runner executes a Workflow once by default; `execution` adds repeated
samples, concurrency, limits, and resume policy, while optional `scoring` joins
private gold only after execution. Repeated runs write isolated per-cell
trajectories/results plus aggregate JSON and Markdown reports.

The AIME launcher prepares `data/aime2026_30/v1/` with model-visible
`public/train.parquet`, private answers and grader configuration in
`private/train.parquet`, and source and build digests in `manifest.json`.
`alphacore_cli.evaluation.data_prepare_aime` applies the AIME row conventions.
For a different task family, `alphacore_cli.evaluation.data_prepare_custom_data`
takes explicit question, answer and grader fields. The `data` and `cli` extras
supply the Diana and Core CLI dependencies for these commands.

The dataset's `grader_id` selects the offline grader. An extracted answer and
its correctness are separate fields. A missing answer is recorded as absent
and contributes conservatively to the aggregate. In the AIME presets, the
LLM-verifier verdict guides the workflow and is retained in the trajectory.
A scored row carries a verdict only when it binds to that row's exact output.
Check evidence completeness before interpreting token totals or any paired
comparison in the aggregate. See the [reasoning contracts](../reasoning/README.md)
for the witness requirement for certification.

If a later Workflow step fails, the cell recovers token and tool counts from
validated completed-step checkpoints in its current `canonical/` directory.
The failed result reports `metrics_evidence_status: partial` and identifies
in-flight activity as unknown. A retry archives the previous attempt before
execution; recovery reads only the new attempt. A failure with no usable model
turns reports accounting as `unavailable`. Failed cells always rerun on resume.

Optional `memory: {adapter: verification, mode: working, profile: full,
top_k: 3}` stores entries projected by a Workflow memory adapter and injects
same-input, same-branch recalls into later agent steps. `verification` is the
default and stores normalized verifier judgments. Robotics workflows can use
`adapter: robotics`; that adapter accepts only a terminal
`EnvironmentTransition` with an explicit boolean `success`, while any
model-authored summary is retained as untrusted context. `adapter: unified`
selects one class that dispatches on the output's own type and delegates to
the single-domain projections (verifier verdicts, terminal environment
results, and — when constructed directly with a discovery budget —
coordinator-verified Bio evaluations); its entries live under the
workflow-generic `workflow:<name>` namespace, and everything unrecognized
fails closed. `cross_run: true` (valid only with `mode: persistent`) turns the
built-in projections into explicit per-run evidence that outlives the run:
entries become `PERSISTENT`, the task id drops its branch suffix so every run
of the same input shares one scope, and a later run recalls earlier runs'
outcomes through the persistent channel — each run's outcome remains a
distinct attributed record, bounded at recall by `top_k`. Applications with a
domain-specific adapter can pass it directly to
`run_workflow(..., memory_adapter=adapter)`, keeping memory independent from
the verifier interface. Memory is agent-facing only: the runtime preserves the
unaugmented public instruction for Environment initialization, so Robotics'
task-payload consistency check remains intact. Profiles independently enable semantic recall, lexical
grep recall, and the per-branch scratchpad; `semantic` preserves the original
thin-memory path. Omitting the block preserves the existing execution and
config digest. The memory journal, adapters, and recall channels live under
`alphaapollo/workflows/memory/`.

MathMemory (`adapter: math`) uses SkyDiscover's per-run search population for
context selection and does not recall earlier runs. It rejects `cross_run: true`
before constructing resources. Keep `cross_run: false` to use same-run
checkpoints and resume, persistent evidence writes, and scratchpad hooks.
The [candidate lifecycle](memory/math.py) and [checkpoint record codec](memory/_math_records.py)
have separate owners; the shared [journal reader](memory/_journal.py) handles
JSONL framing and crash-tail recovery.

The dedicated Robotics application runs an episode loop and reaches memory through `setup/robotics/memory.py` instead of the
Workflow executor: one session per run, scoped to the benchmark task
(`suite:task_index:task_name`) under an `evaluation:<profile_id>` namespace, so
a new benchmark authority retires outcomes that described a different task. The
agent driver's runner recalls before each episode and offers the finished
trajectory after it; recall travels in `agent_memory_context` metadata so the
Environment still authors and validates the first model message from the public
instruction. A declared block is honored or refused, never ignored: `memory`
under a non-agent driver and under `execution.scope: formal` are both rejected
at configuration time. Without `cross_run` the evidence carried is between the
rollouts of one invocation; with it, between invocations — this route cannot
use journal recovery for that, because a real evaluation refuses to resume and
refuses a non-empty output directory, so every invocation starts from a fresh
journal and only the persistent channel crosses.

Role prompts are referenced by stable IDs such as `roles.proposer` and resolved
from `alphaapollo.prompts`. Inline `system_prompt` and `input_template`
remain supported for compatibility, but a role cannot combine them with
`prompt_ref`, and a step cannot override a referenced role's user template. Use
`roles.model_default` to send no system message; it does not guarantee that the
provider supplies a semantic default instruction. Native tool descriptions
remain separate structured schemas under `alphaapollo.tool_execution.tools`.

## Persistent external-agent workspaces

External runtimes create a separate workspace for each invocation by default.
Set `reuse_workspace: true` when later Workflow steps must revise files created
by an earlier step:

```yaml
runtimes:
  solver:
    type: external
    options:
      agent: codex
      model: Codex CLI default
      workspace_root: runs/workspaces
      reuse_workspace: true
      keep_workspaces: false
```

Reuse is scoped to one Workflow name, input ID, and ensemble branch. Different
inputs and branches never share a directory, and concurrent use of the same
branch is rejected. `reuse_workspace` controls reuse during the run;
`keep_workspaces` independently controls whether those directories remain after
the Runtime closes. Both options default to `false`.

## Application-registered Verifiers

`type: custom` lets an application select a Verifier factory it registered in
Python before composing resources:

```python
from alphaapollo.reasoning.verification import register_custom_verifier

register_custom_verifier("my.project.score", create_project_verifier)
```

```yaml
verifiers:
  project_verifier:
    type: custom
    options:
      name: my.project.score
      config:
        threshold: 0.95
```

The `config` mapping is passed to the factory, which must return a fresh
`Verifier`. Names must already be registered: YAML cannot import a module or
execute a Python path. This keeps executable-code selection at the application
boundary while allowing a complete `RunConfig` to configure the registered
implementation.

Robotics evaluation memory configuration is handled by `setup/robotics/memory.py`
and the `memory` block in the run config.

Robotics offline reporting is available through
`python -m alphaapollo.workflows.robotics report RUN_DIRECTORY --output REPORT_DIRECTORY`.
`setup/robotics/report.py` owns online/offline Robotics report assembly and rendering.
`setup/robotics/records.py` owns saved-plan I/O and the single verified reader used by both
cache loading and Episode readback. It reads each file once and hashes the same
evidence bytes it validates. Cache loading retains strict path checks and returns
`None` for rejected records; report/exporter readback explicitly permits relocation
and retains structured rejection details. `setup/robotics/memory.py` interprets journal
diagnostics without constructing a session or recovering writes. Offline readback
verifies record hashes before reporting and surfaces rejected records explicitly.

## Jev decisions

Use `python -m alphaapollo.workflows.decisions` to select a finite ordinary
Workflow from public task text and a host resource/menu manifest. Each decision
request, response and resulting YAML is retained before optional execution.
See [the runnable example](../../examples/jev/README.md).
