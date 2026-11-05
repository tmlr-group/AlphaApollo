# Workflows

This package owns configuration-driven orchestration above Reasoning. A
`WorkflowConfig` defines roles, steps, and transitions; a `RunConfig` binds that
preset to prepared data, runtimes, verifiers, an Environment, and persistence.

## Package layout

```text
alphaapollo/workflows/
├── __init__.py       # Small public API: config, records, executor, and run_workflow.
├── main.py           # General Workflow CLI shim; delegates parsing and execution to run.py.
├── prepare_math.py   # Math recipe preparation: config, graph and prepared-data binding.
├── run.py            # Application runner: one run or repeated/resumable scored cells.
├── robotics.py       # Independent Robotics CLI/API, planning and execution.
├── config.py         # Immutable config models, Hydra composition, and parser facade.
├── graph.py          # Shared route conditions, reachability, and graph validation.
├── plans.py          # Immutable WorkflowPlan topology and lookup indexes.
├── resources.py      # Compatibility facade for setup/composition.py.
├── _math/
│   └── resources.py  # Math memory validation, Circle Packing construction, mutation adaptation.
├── setup/            # Canonical shared validation/construction and lifecycle.
│   ├── runtime.py    # Runtime validation, construction, tool grants, model backends.
│   ├── verifier.py   # Verifier validation, role bindings, construction.
│   ├── environment.py # Generic Environment factories and response adaptation.
│   └── lifecycle.py  # ExecutionResources and ordered, idempotent cleanup.
├── _robotics/        # Robotics resource wiring; implementations remain in Common/Reasoning.
│   ├── resources.py  # Evaluation validation, resource ownership, delayed Backend activation.
│   ├── methods.py    # Resolved evaluation method options, binding, and method identity.
│   ├── config.py     # RoboticsRunConfig and profile/coverage validation.
│   ├── records.py    # RoboticsRecord, manifests, plans and verified readback.
│   ├── report.py     # Robotics aggregation and offline report command.
│   ├── memory.py     # Episode memory handoff and read-only diagnostics.
│   ├── backends.py   # Simulator backend validation and construction.
│   ├── providers.py  # VLA construction; resolved perception options, construction, identity.
│   ├── deployment.py # OpenPI declarations, identity, service startup and shutdown.
│   ├── run.py        # Single-run planning adaptation, manifests, persistence, and reports.
│   ├── workflow.py   # All Robotics Agent execution via shared WorkflowExecutor and stage evidence.
│   ├── verification.py # Validate opt-in Robotics stop reviews before shared verifier composition.
│   └── ensemble.py   # Independent replicas, output selection, and aggregation.
├── data.py           # Public input loading, private-gold alignment, and compatibility facades.
├── persistence.py    # Compatibility alias for records/persistence.py.
├── records.py        # Compatibility alias for records/workflow.py.
├── executor.py       # Executes one Workflow graph over public WorkflowInput values.
├── memory/           # The memory subsystem behind one package boundary.
│   ├── __init__.py   # Core working/persistent memory; the public entry point (#311).
│   ├── adapter.py    # The adapter protocol every domain projection implements.
│   ├── math.py       # Math candidate memory backed by bounded search policies.
│   ├── unified.py    # One adapter over the three domain projections (#352).
│   ├── bio.py        # Bio projection.
│   ├── robotics.py   # Robotics projection.
│   ├── verification.py # Verification memory.
│   └── _journal.py   # Crash-tolerant JSONL parsing shared by Workflow and Bio memory.
├── scoring.py        # Runs one seeded cell, then grades and reduces metrics out of loop.
├── selection.py      # Declared-answer extraction, equivalence, and ensemble selection.
├── report.py         # Ordinary Workflow report aggregation and rendering.
├── visualize.py      # Renders run directories as a self-contained HTML trajectory viewer.
```

Reusable topology presets live in `alphaapollo/configs/preset/` beside the
other Hydra config groups, rather than inside the execution package.

`config.py` owns configuration models and parser/binding compatibility. `graph.py`
owns route semantics consumed by both config validation and the executor.
`plans.py` owns the immutable execution topology; `alphaapollo.records.workflow`
owns execution and historical result records, while `records.persistence` owns
durable writes. The former local modules remain exact compatibility aliases.
`data.py` keeps the public/private projection beside its input loader and retains
the old persistence entry points as facades. Each resource family keeps
its validation beside construction, so an accepted option has one owner.

### Resource ownership

Import general `ExecutionResources` and `compose_resources` from `setup` (the existing `resources.py` facade remains supported).
Robotics owns `compose_robotics_evaluation_resources` in `_robotics/resources.py`,
exposed by the public `robotics` API. It validates and resolves runtime/verifier
bindings before acquiring policy, method and backend resources. Shared builders
in `setup` have no Robotics dependency; `_resources` keeps exact legacy aliases.

Math owns memory-composition validation, Circle Packing option validation and
construction, and SEARCH/REPLACE adaptation under `_math/resources.py`.
The general composer explicitly dispatches to these domain entry points and
retains runtime/verifier binding and lifecycle ownership. Its owned-Environment
wrapper closes the Math adapter, which delegates to the underlying evaluator.
The existing `resources.py` name and public imports remain unchanged: renaming
the entry point adds no ownership benefit and would overlap the General workstream.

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
from the run-scoped resource owner.
See [the application and migration contract](../../docs/archive/design/robotics-application.md).

This adapts the shared interfaces from #523/#532 while preserving Robotics's
external Runtime and Pi configured-default behavior. The optional
`ExecutionResources.environment_factory` field follows the main interface after
the original positional fields. MathMemory and Robotics memory retain their domain-specific adapters and
share the same Runtime and resource interfaces. General Workflow defaults stay unchanged. `memory/robotics.py` and `_robotics/memory.py`
retain memory ownership. Source identity continues to cover the entire installed
package. The standalone LIBERO OpenPI service ships in
`alphaapollo.common.generation.vla.serving.openpi`; `_robotics/deployment.py` consumes its
resources and owns the process lifecycle for managed evaluation. The operator's
separate model checkout is selected by `deployment.options.source_checkout`.
See the [service deployment/support matrix](../common/generation/vla/serving/openpi/README.md)
for wheel and source-checkout entry points and the scope of the LIBERO dependency
pins.

Tests that patch implementation details must target their owning `_resources`
or `_robotics` module. Shared resource interface changes should be coordinated
with #532; Robotics-specific changes belong in this package. Public Robotics
entry points delegate run, Workflow, and ensemble implementation to this package.

### Reserved fields

`RunRecord.retries_exhausted` is written by nothing today. The reader in
`report.py` renders "answers produced without ever passing a verifier are not
clean solves"; the producer was #160's DAG engine, which was retired, and the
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
  to `_robotics.run` for a single run or `_robotics.ensemble` for independent
  replicas. Each replica calls the same package-internal single-run implementation.
  `_robotics.run` adapts the Profile and prepared rows, composes the run-scoped
  Backend/policy/runtime, and owns manifest/cache/report I/O. It calls
  `reasoning.robotics.RoboticsEvaluator`, which owns ordered Episode execution,
  retries, fatal quarantine, evidence semantics, and metric aggregation.

Every Robotics Agent Workflow uses `_robotics.workflow` to borrow the
Controller-owned Episode. The default single node preserves episode-ending
`finish` and the existing Agent budget; explicit graphs retain stage-ending
`finish` and the shared Environment-interaction budget. A stage does not reset the simulator
or close the Episode or policy. An ensemble acquires and releases resources for
each replica separately; selection refers to one actual Episode's output and
does not alter its oracle verdict. Reporting imports the ensemble formatter only
when rendering an ensemble report, so the run/report/ensemble path has no import
cycle.

The public `resources.py` and `robotics.py` APIs remain supported. This refactor
removes `robotics_workflow.py` and `robotics_ensemble.py` without compatibility
re-exports or a deprecation window. Callers using those module paths must migrate:

| Removed module | Implementation owner |
| --- | --- |
| `alphaapollo.workflows.robotics_workflow` | `alphaapollo.workflows._robotics.workflow` |
| `alphaapollo.workflows.robotics_ensemble` | `alphaapollo.workflows._robotics.ensemble` |

Use `robotics.run_robotics_evaluation()` for public single-run and ensemble
execution. Repository consumers and test patches target the implementation
owners; run orchestration lives in `_robotics.run`.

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
HTML trajectory viewer with the workflow-owned module entry point:

```bash
python -m alphaapollo.workflows.visualize RUN_DIR [RUN_DIR ...] -o OUT.html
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

Run the no-tool AIME 2026 baseline from the repository root:

```bash
bash examples/math/aime/run_aime26_vanilla.sh
```

The shell file is only a convenience wrapper for the canonical entry point:

```bash
python -m alphaapollo.workflows.main \
  --config examples/math/aime/configs/aime26_vanilla.yaml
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
[`alphaapollo/configs/robotics/`](../configs/robotics/README.md). That guide maps
the evaluation root, profiles, deployments, environments, and Workflow presets,
and documents migration of older Hydra defaults lists.

The packaged Hydra root `alphaapollo/configs/workflow.yaml` composes the generic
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
config digest. The contract, journal, Bio modes, and live AIME recipe are
documented in `docs/archive/design/reasoning-memory.md`.

MathMemory (`adapter: math`) uses SkyDiscover's per-run search population for
context selection and does not recall earlier runs. It rejects `cross_run: true`
before constructing resources. Keep `cross_run: false` to use same-run
checkpoints and resume, persistent evidence writes, and scratchpad hooks.

The dedicated Robotics application runs an episode loop and reaches memory through `_robotics/memory.py` instead of the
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
from `alphaapollo.common.prompts`. Inline `system_prompt` and `input_template`
remain supported for compatibility, but a role cannot combine them with
`prompt_ref`, and a step cannot override a referenced role's user template. Use
`roles.model_default` to send no system message; it does not guarantee that the
provider supplies a semantic default instruction. Native tool descriptions
remain separate structured schemas under `alphaapollo.common.execution.tools`.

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

Robotics evaluation memory configuration and existing diagnostic evidence are
described in [the Episode memory handoff](../../docs/archive/design/robotics-episode-memory-handoff.md).

Robotics offline reporting is available through
`python -m alphaapollo.workflows.robotics report RUN_DIRECTORY --output REPORT_DIRECTORY`.
`_robotics/report.py` owns online/offline Robotics report assembly and rendering.
`_robotics/records.py` owns saved-plan I/O and the single verified reader used by both
cache loading and Episode readback. It reads each file once and hashes the same
evidence bytes it validates. Cache loading retains strict path checks and returns
`None` for rejected records; report/exporter readback explicitly permits relocation
and retains structured rejection details. `_robotics/memory.py` interprets journal
diagnostics without constructing a session or recovering writes. See the
[execution readback contract](../../docs/archive/design/robotics-execution-readback.md).
