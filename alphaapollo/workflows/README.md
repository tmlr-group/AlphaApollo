# Workflows

This package owns configuration-driven orchestration above Reasoning. A
`WorkflowConfig` defines roles, steps, and transitions; a `RunConfig` binds that
preset to prepared data, runtimes, verifiers, an Environment, and persistence.

Ordered workflows (an entry step plus transitions) are the default. Explicit
[parallel role DAGs and named joins](../../docs/architecture/execution-and-scheduling.md#parallel-workflow-roles-and-named-joins)
are opt-in through `workflow.parallel` with a shared generation/role binding;
ordinary workflows keep their defaults and execution path.

## Commands

| Command | Purpose |
| --- | --- |
| `python -m alphaapollo.workflows.main --config RECIPE` | Run one configured Workflow, or a repeated/scored matrix |
| `python -m alphaapollo.workflows.robotics --config RECIPE` | Run a Robotics evaluation (single run or ensemble) |
| `python -m alphaapollo.workflows.robotics report RUN_DIRECTORY --output REPORT_DIRECTORY` | Rebuild a Robotics report offline |
| `python -m alphaapollo.workflows.decisions ...` | Select and optionally run a Workflow through a Jev menu ([below](#jev-decisions)) |
| `python -m alphacore_cli.trajectory_viewer RUN_DIR [RUN_DIR ...] -o OUT.html` | Render run directories as a self-contained HTML trajectory viewer |
| `python -m examples.bio.run_gene_discovery` | Supported Bio grading path |

`alphaapollo.workflows.main` and `alphaapollo.workflows.robotics` forward to
Core's `alphacore_cli.workflow` and `alphacore_cli.robotics` commands, which
call back into this package. Options of the general command:

| Option | Effect |
| --- | --- |
| `--config PATH` | JSON or YAML `RunConfig` (required) |
| `--set A.B=VALUE` | Override one mapping value; repeatable |
| `--workdir DIR` | Override the output directory for this run |
| `--no-resume` | Ignore cached workflow state |
| `--quiet` | Suppress per-cell progress |
| `--shard I/N`, `--reverse` | Run cell shard I of N, or process cells tail-first (repeated or scored runs) |

The trajectory viewer reads each cell's canonical trajectory, workflow-step
results, and scored result when present. Missing or malformed cell artifacts
are shown as visible notices, so one bad or still-running cell does not hide
the rest of the run.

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

Two real-endpoint variants exercise the canonical tool-capable Environment:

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

| Variant | Tool grant | Preset |
| --- | --- | --- |
| vanilla | none | packaged `roles.*` prompts (the baseline) |
| tool | `<python_code>` enabled in the Environment | `preset/python_code_reasoning.yaml` |
| CLI | `bash` granted through the solver Runtime options | `preset/bash_reasoning.yaml` |

- All variants keep the solver-and-verifier topology and record tool exchanges
  in the Workflow trajectory.
- The tool variants select presets whose solver prompts name the granted tool:
  a grant alone does not reach the model's instructions, and a solver that is
  not told about a tool does not call it.
- The CLI endpoint must expose OpenAI-compatible tool calls and use the model's
  matching tool-call parser.

### Prepared data and grading

The AIME launcher prepares `data/aime2026_30/v1/`:

| File | Content |
| --- | --- |
| `public/train.parquet` | Model-visible rows |
| `private/train.parquet` | Answers and grader configuration |
| `manifest.json` | Source and build digests |

`alphacore_cli.evaluation.data_prepare_aime` applies the AIME row conventions.
For another task family, `alphacore_cli.evaluation.data_prepare_custom_data`
takes explicit question, answer, and grader fields. The `data` and `cli` extras
supply the Diana and Core CLI dependencies for these commands.

- The dataset's `grader_id` selects the offline grader.
- An extracted answer and its correctness are separate fields. A missing answer
  is recorded as absent and counts conservatively in the aggregate.
- In the AIME presets, the LLM-verifier verdict guides the workflow and is kept
  in the trajectory. A scored row carries a verdict only when it binds to that
  row's exact output.
- Check evidence completeness before interpreting token totals or any paired
  comparison in the aggregate. See the [reasoning contracts](../reasoning/README.md)
  for the witness requirement for certification.

### Repeated runs, scoring, and recovery

The unified runner executes a Workflow once by default. `execution` adds
repeated samples, concurrency, limits, and resume policy; optional `scoring`
joins private gold only after execution. Repeated runs write isolated per-cell
trajectories/results plus aggregate JSON and Markdown reports.

- Private gold is joined in the repeated-run data layer and consumed by
  `scoring.py` only after `run_workflow()` returns; `report.py` only reads the
  resulting `RunRecord` values.
- If a later Workflow step fails, the cell recovers token and tool counts from
  validated completed-step checkpoints in its current `canonical/` directory.
  The failed result reports `metrics_evidence_status: partial` and marks
  in-flight activity as unknown.
- A retry archives the previous attempt before execution; recovery reads only
  the new attempt. A failure with no usable model turns reports accounting as
  `unavailable`. Failed cells always rerun on resume.

## Package layout

```text
alphaapollo/workflows/
├── __init__.py             # Public workflow API (lazy exports)
├── main.py                 # General workflow command
├── run.py                  # Single-run and resumable scored-cell orchestration
├── prepare_math.py         # Math recipe preparation
├── prepare_flashinfer.py   # FlashInfer public inputs and feedback Workflow
├── robotics.py             # Robotics evaluation API/command
├── decisions.py            # Jev Workflow selection (decision_transport.py, decision_assets/)
├── config.py               # Configuration facade (implementations in _config/)
├── graph.py                # Route conditions and graph validation
├── plans.py                # Immutable execution topology and indexes
├── parallel.py             # Opt-in parallel role DAG interpretation
├── generation_binding.py   # Explicit Native model-resource binding to Core
├── environment_binding.py  # Explicit ordinary-Environment injection
├── workspace_binding.py    # Explicit workspace hooks for external-agent runtimes
├── local.py                # Opt-in local workflow admission and run evidence
├── data.py                 # Prepared input and private-gold facade (implementations in _data/)
├── executor.py             # Workflow graph executor facade (implementations in _executor/)
├── memory/                 # Apollo memory-use policy and domain projections
├── scoring.py              # Out-of-loop evaluation orchestration
├── selection.py            # Answer and ensemble selection
├── report.py               # Ordinary workflow report aggregation
└── setup/
    ├── composition.py      # General resource composition
    ├── runtime.py          # Runtime and backend facade (implementations in _runtime/)
    ├── verifier.py         # Verifier construction
    ├── environment.py      # Environment factories and response adaptation
    ├── lifecycle.py        # Ordered resource cleanup
    ├── domains/            # Domain workflow entry points and admission
    ├── math/               # Math-specific resource wiring
    └── robotics/           # Robotics resources, deployment, and evaluation wiring
```

Each facade is stable; tests that patch implementation details must target the
actual implementation module.

| Facade | Implementation modules | Owns |
| --- | --- | --- |
| `config.py` | `_config/` `primitives.py`, `schema.py`, `run_schema.py`, `loading.py`, `parsing.py`, `identity.py` | Configuration models, loading, parsing, digest compatibility |
| `setup/runtime.py` | `setup/_runtime/` `specs.py`, `transport.py`, `backends.py`, `validation.py`, `external_session.py`, `builder.py` | Runtime validation, external session options, backend construction |
| `data.py` | `_data/` `loaders.py`, `gold.py`, `projection.py`, `tool_events.py` | Prepared dataset loading, public/private projection, cell expansion, trajectory metrics projection; also re-exports the persistence entry points |
| `executor.py` | `_executor/` `state.py`, `prompts.py`, `recovery.py`, `engine.py` | Slot state, prompt/request assembly, memory recovery/transitions, batched execution |

Other owners:

- `graph.py` owns route semantics used by both config validation and the
  executor; `plans.py` owns the immutable execution topology.
- Execution records live in `alphaapollo.records.workflow`: `models.py`
  (steps and selected outputs), `summary.py` (report rows), `storage.py`
  (result reads/writes), and `checkpoints.py` (completed-step recovery).
  `data.py` keeps the public writer and recorder entry points.
- Generic memory storage lives in Core.
- Reusable topology presets live in `alphaapollo/configs/shared/preset/` beside
  the other shared Hydra config groups.
- Each resource family keeps its validation beside construction, so an accepted
  option has one owner.
- Historical forwarding modules under `workflows` are removed; import the
  canonical owners directly.

### Execution paths

- **CLI:** `main.main()` → `run.main()` → the one-run or repeated-run path.
- **One execution:** `run_workflow()` → `compose_resources()` →
  `WorkflowExecutor` → `persist_results()`.
- **Repeated or scored execution:** `run()` → `run_batch()` →
  `scoring.run_cell()` → `run_workflow()` → post-execution grading →
  `report.build_report()`.
- **Bio grading:** generic execution rejects the Bio-specific `grading` field
  before loading inputs or constructing resources (its parser and digest stay
  compatible). Use `python -m examples.bio.run_gene_discovery`; generic
  prepared-answer scoring continues to use `scoring`.
- **Robotics evaluation:** see [Robotics evaluation](#robotics-evaluation).

## Configuration

### Hydra composition

The packaged Hydra root `alphaapollo/configs/shared/workflow.yaml` composes the
generic dataset, runtime, verifier, Environment, and Workflow preset groups.

- Each runnable config under `examples/math/aime/configs/` inherits that root
  and directly overrides only its dataset, runtime, tool, scoring, and output
  differences. Examples do not add task-specific config groups or intermediate
  inheritance files.
- Composition is resolved before strict `RunConfig` validation. Standalone
  JSON/YAML recipes remain supported.
- Robotics resources live under
  [`alphaapollo/configs/domains/robotics/`](../configs/domains/robotics/README.md),
  which maps the evaluation root, profiles, deployments, environments, and
  Workflow presets, and documents migration of older Hydra defaults lists.

### Role prompts

Role prompts are referenced by stable IDs such as `roles.proposer` and resolved
from `alphaapollo.prompts`.

- Inline `system_prompt` and `input_template` remain supported, but a role
  cannot combine them with `prompt_ref`, and a step cannot override a
  referenced role's user template.
- `roles.model_default` sends no system message; it does not guarantee that the
  provider supplies a semantic default instruction.
- Native tool descriptions are separate structured schemas under
  `alphaapollo.tool_execution.tools`.

### Private task payloads

An opt-in, separate channel carries state that a Runtime-owned Environment must
consume during an episode.

| Key | Meaning |
| --- | --- |
| `dataset.task_payload_path` | One concrete private split file, such as `private/test.parquet`. Never filtered with the public `dataset.split`, because canonical private rows have no `split` column. |
| `dataset.task_payload_format` | File format; inherits `dataset.format` when unset |
| `dataset.task_payload_key` | Column holding the payload (default `env_payload`) |
| `dataset.task_payload_envelope` | `direct` (default) or `robot_task` |

- Rows join to public inputs by `id_key`.
- `direct`: `task_payload_key` must contain an object or a JSON-encoded object,
  passed through unchanged. `robot_task` decodes the same wire shape and
  reshapes it into the canonical robotics payload. The envelope is explicit so
  a new envelope transforms at this one audited loader boundary instead of
  guessing from private record shape.
- The payload travels in dedicated `WorkflowInput`, `AgentTask`, and
  `EnvironmentContext` fields. It is excluded from prompts, attribution, reprs,
  and persisted Workflow results.

### Memory

Memory is opt-in. Omitting the `memory` block preserves the existing execution
and config digest. Example:

```yaml
memory: {adapter: verification, mode: working, profile: full, top_k: 3}
```

Entries projected by a Workflow memory adapter are stored, and same-input,
same-branch recalls are injected into later agent steps.

| `adapter` | Stores | Notes |
| --- | --- | --- |
| `verification` (default) | Normalized verifier judgments | |
| `robotics` | Terminal `EnvironmentTransition` results | Accepts only an explicit boolean `success`; any model-authored summary is untrusted context |
| `unified` | Dispatches on the output's own type to the single-domain projections (verifier verdicts, terminal Environment results, and — when constructed directly with a discovery budget — coordinator-verified Bio evaluations) | Entries live under the `workflow:<name>` namespace; anything unrecognized fails closed |
| `math` | MathMemory | Uses SkyDiscover's per-run search population; see below |

| Field | Values |
| --- | --- |
| `mode` | `working` (default) or `persistent` |
| `profile` | `semantic` (default; the original thin-memory path), `semantic_lexical`, `scratchpad`, or `full` (`memory/profiles.py`; `off` is rejected by `_config/run_schema.py`). Profiles independently enable semantic recall, lexical grep recall, and the per-branch scratchpad. |
| `top_k` | Recall bound (default 3) |
| `cross_run` | `false` by default; `true` requires `mode: persistent` |

`cross_run: true` turns the built-in projections into explicit per-run evidence
that outlives the run:

- entries become `PERSISTENT`;
- the task id drops its branch suffix, so every run of the same input shares
  one scope;
- a later run recalls earlier runs' outcomes through the persistent channel;
  each run's outcome stays a distinct attributed record, bounded at recall by
  `top_k`.

Further rules:

- Applications with a domain-specific adapter can pass it directly to
  `run_workflow(..., memory_adapter=adapter)`, keeping memory independent of
  the verifier interface.
- Memory is agent-facing only. The runtime keeps the unaugmented public
  instruction for Environment initialization, so Robotics' task-payload
  consistency check stays intact.
- MathMemory (`adapter: math`) does not recall earlier runs and rejects
  `cross_run: true` before constructing resources. Keep `cross_run: false` to
  use same-run checkpoints and resume, persistent evidence writes, and
  scratchpad hooks. The [candidate lifecycle](memory/math.py) and
  [checkpoint record codec](memory/_math_records.py) have separate owners; the
  shared [journal reader](memory/_journal.py) handles JSONL framing and
  crash-tail recovery.
- The memory journal, adapters, and recall channels live under
  `alphaapollo/workflows/memory/`. Robotics memory is described in
  [Robotics evaluation](#robotics-evaluation).

### Persistent external-agent workspaces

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

- Reuse is scoped to one Workflow name, input ID, and ensemble branch.
  Different inputs and branches never share a directory, and concurrent use of
  the same branch is rejected.
- `reuse_workspace` controls reuse during the run; `keep_workspaces`
  independently controls whether those directories remain after the Runtime
  closes. Both default to `false`.

### Application-registered Verifiers

`type: custom` selects a Verifier factory the application registered in Python
before composing resources:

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
execute a Python path. Executable-code selection stays at the application
boundary while a complete `RunConfig` can still configure the registered
implementation.

## Resource ownership

- Import general `ExecutionResources` and `compose_resources` from `setup`.
  The optional `ExecutionResources.environment_factory` field follows the
  original positional fields.
- `WorkflowGenerationBinding` explicitly maps Native runtime names to a
  borrowed Core resource owner. Composition validates the mapping before
  acquiring a model client and owns the bound client's cancellation and
  cleanup. See
  [generation resource binding](../../docs/architecture/execution-and-scheduling.md#explicit-generation-resource-binding)
  for the programmatic API and supported backends.
- Math owns memory-composition validation, Circle Packing option validation and
  construction, and SEARCH/REPLACE adaptation in `setup/math/resources.py`. The
  general composer dispatches to these domain entry points explicitly and keeps
  runtime/verifier binding and lifecycle ownership. Its owned-Environment
  wrapper closes the Math adapter, which delegates to the underlying evaluator.
- Domain workflow entry points live under `setup/domains`; domain
  implementations do not import orchestration.
- Shared builders in `setup` hold the explicit composition bindings; the
  removed `resources.py` forwarding module and `_resources` aliases are not
  supported.
- MathMemory and Robotics memory keep their domain-specific adapters and share
  the same Runtime and resource interfaces. Shared resource interface changes
  should stay coordinated with the general setup layer; Robotics-specific
  changes belong in `setup/robotics/`.

## Robotics evaluation

Robotics uses the independent entry point
`python -m alphaapollo.workflows.robotics --config ...`. Its configuration is
split across the packaged evaluation Profile, a run leaf, and an OpenPI
deployment resource.

- **Identity.** The resolved manifest derives method identity from the Profile,
  prepared dataset, adapter, deployment handshake, Backend, and method/runtime
  settings. User labels, credentials, endpoints, and local paths are not
  evidence. The current OpenPI handshake cannot content-attest a checkpoint, so
  real example runs are diagnostic and a formal request fails before reset.
- **Source identity.** Evaluator identity hashes the entire installed
  `alphaapollo` package, including shared resources, Robotics implementations,
  and non-Python assets; moving a module changes the digest without narrowing
  its source coverage.

### Run path

`robotics.run_robotics_evaluation()` is the public single-run and ensemble API.
It validates the recipe and routes to:

- `setup.robotics.run` for a single run. It adapts the Profile and prepared
  rows, composes the run-scoped Backend/policy/runtime, and owns
  manifest/cache/report I/O. It calls
  `alphaapollo.domains.robotics.planning.evaluator.RoboticsEvaluator`,
  which owns ordered Episode execution, retries, fatal quarantine, evidence
  semantics, and metric aggregation.
- `setup.robotics.ensemble` for independent replicas. Each replica calls the
  same package-internal single-run implementation and acquires and releases its
  own resources. Selection refers to one actual Episode's output and does not
  alter its oracle verdict.

Reporting imports the ensemble formatter only when rendering an ensemble
report, so the run/report/ensemble path has no import cycle.

### Resources and methods

`compose_robotics_evaluation_resources` (in `setup/robotics/resources.py`,
exposed by the public `robotics` API) validates and resolves runtime/verifier
bindings before acquiring policy, method, and backend resources.

- The Robotics controller owns each physical episode. Direct VLA keeps its
  policy method. All Agent methods use the shared Workflow executor and
  runtimes, with one Agent node by default or an explicitly configured graph.
- `workflow: null` plus the driver's runtime/prompt options is normalized to
  that single-node graph before resources are built; it is not a Runtime-only
  bypass.
- MCP policy/perception, provider-free Workflow, and remote diagnostic backends
  are composed through the same independent application, which all Robotics
  execution modes share.
- Partial construction unwinds resources in reverse order; ensemble replicas own
  separate resources. Stage transitions do not reset or close shared resources.
- The resource owner names its executable `evaluation_method` and its manifest
  description `method_identity`; `driver` and `method` remain read aliases.
- Operator-owned and deployed policies share one method construction and
  cleanup path; fake resources keep their separate fixture lifecycle.
- A RoboDojo connection exposes native `infer` directly to the run's quarantine
  adapter; only the episode provider applies replanning and records action
  exposure. Its `AgentEpisodeSession` is referenced as `_session`, distinct
  from the run-scoped resource owner.
- The RoboDojo OpenPI policy server ships in
  `alphaapollo.domains.robotics.policy.serving.robodojo_server`;
  `setup/robotics/deployment.py` consumes its resources and owns the process
  lifecycle for managed evaluation. Select the operator's separate model
  checkout with `deployment.options.source_checkout`.
- External Runtime and Pi configured-default behavior is preserved.

### Agent workflows

Every Robotics Agent Workflow uses `setup.robotics.workflow` to borrow the
controller-owned Episode.

- The default single node keeps episode-ending `finish` and the Agent budget.
- Explicit graphs keep stage-ending `finish` and the shared
  Environment-interaction budget.
- A stage does not reset the simulator or close the Episode or policy.

### Memory

The Robotics application runs an episode loop and reaches memory through
`setup/robotics/memory.py` (with `memory/robotics.py`) instead of the Workflow
executor.

- One session per run, scoped to the benchmark task
  (`suite:task_index:task_name`) under an `evaluation:<profile_id>` namespace,
  so a new benchmark authority retires outcomes that described a different task.
- The agent driver's runner recalls before each episode and offers the finished
  trajectory after it. Recall travels in `agent_memory_context` metadata, so the
  Environment still authors and validates the first model message from the
  public instruction.
- A declared block is honored or refused, never ignored: `memory` under a
  non-agent driver or under `execution.scope: formal` is rejected at
  configuration time.
- Without `cross_run`, evidence is carried between the rollouts of one
  invocation; with it, between invocations. A real evaluation refuses to resume
  and refuses a non-empty output directory, so every invocation starts from a
  fresh journal and only the persistent channel crosses invocations.

### Reports and records

- `setup/robotics/report.py` owns online/offline report assembly and
  rendering (offline: `python -m alphaapollo.workflows.robotics report ...`).
- `setup/robotics/records.py` owns saved-plan I/O and the single verified
  reader used by both cache loading and Episode readback. It reads each file
  once and hashes the same evidence bytes it validates.
- Cache loading keeps strict path checks and returns `None` for rejected
  records. Report/exporter readback explicitly permits relocation and keeps
  structured rejection details.
- Offline readback verifies record hashes before reporting and surfaces
  rejected records explicitly.
- `setup/robotics/memory.py` interprets journal diagnostics without
  constructing a session or recovering writes.

### Removed modules

These modules were removed without compatibility re-exports. Use the public
`setup` and `robotics.py` APIs; repository consumers and test patches target
the implementation owners.

| Removed module | Implementation owner |
| --- | --- |
| `alphaapollo.workflows.robotics_workflow` | `alphaapollo.workflows.setup.robotics.workflow` |
| `alphaapollo.workflows.robotics_ensemble` | `alphaapollo.workflows.setup.robotics.ensemble` |

## Jev decisions

`python -m alphaapollo.workflows.decisions` selects a finite ordinary Workflow
from public task text and a host resource/menu manifest. Each decision request,
response, and resulting YAML is retained before optional execution. See
[the runnable example](../../examples/jev/README.md).

## Reserved fields

`RunRecord.retries_exhausted` currently has a reader but no producer. The
reader in `report.py` renders "answers produced without ever passing a verifier
are not clean solves"; `WorkflowExecutor` does not yet set it, although
`_select_transition` is where a `not_passed` budget runs out. The field is kept
so restoring the signal does not also require restoring the reader. Both halves
are pinned by
`tests/integration/workflows/test_report.py::test_the_retries_exhausted_section_has_a_reader_but_no_producer`.
