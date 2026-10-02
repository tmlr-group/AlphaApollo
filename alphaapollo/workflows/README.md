# Workflows

This package owns configuration-driven orchestration above Reasoning. A
`WorkflowConfig` defines roles, steps, and transitions; a `RunConfig` binds that
preset to prepared data, runtimes, verifiers, an Environment, and persistence.

## Package layout

```text
alphaapollo/workflows/
├── __init__.py       # Small public API: config, records, executor, and run_workflow.
├── main.py           # Canonical CLI shim; delegates parsing and execution to run.py.
├── run.py            # Application runner: one run or repeated/resumable scored cells.
├── config.py         # Immutable config models, Hydra composition, and static graph checks.
├── resources.py      # Public resource API, cross-resource checks, and composition.
├── _resources/       # Shared implementation; each family validates what it constructs.
│   ├── runtime.py    # Runtime options, external sessions, tool grants, and model backends.
│   ├── verifier.py   # Verifier options, role binding, and construction.
│   ├── environment.py # Generic Environment validation, construction, and response adaptation.
│   └── lifecycle.py  # ExecutionResources, ownership, and ordered shutdown/rollback.
├── data.py           # Public input loading, private-gold alignment, and durable projections.
├── records.py        # Workflow input/result records and repeated-run scoring records.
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
├── report.py         # Aggregates RunRecord values into JSON and Markdown reports.
├── visualize.py      # Renders run directories as a self-contained HTML trajectory viewer.
```

Reusable topology presets live in `alphaapollo/configs/preset/` beside the
other Hydra config groups, rather than inside the execution package.

`config.py` owns the recipe schemas and primitive configuration guards.
`data.py` holds both ends of the public/private boundary: the metadata allowlist
stays beside the loader that produces the row it narrows. Their module docstrings
and numbered section markers provide a navigation map.

### Resource composition and downstream synchronization

Import `ExecutionResources`, `validate_composition_config`, and
`compose_resources` from `alphaapollo.workflows.resources`. The public entry
point validates the complete configuration before acquiring resources, resolves
Verifier roles and Runtime tool grants, then constructs the Workflow, Runtimes,
and Verifiers. An Environment factory creates an owned Environment per task;
`ExecutionResources.environment_factory` also remains available to MathMemory.
Partial construction rolls back owned resources in reverse order. Closing the
returned context is idempotent and preserves the original exception on failure.

A domain coordinator that already owns its task loop and MCP bridge can call
`compose_external_runtime(ResourceConfig(type="external", options=...))`. This
uses the same runtime and session validation without inventing a dataset recipe.
The caller owns cleanup and the bridge tool policy. Catalog tools and Environments
still require `compose_resources`.

The four internal modules depend on configuration, records, and lower-level
implementations, never on the public resource entry point. Runtime and Verifier
builders use the shared lifecycle helpers. Composition passes existing configs,
resolved role specifications, and tool catalogs across these boundaries.

For Math, Bio, and Robotics branch synchronization, port changes to the owner
shown below and patch that module directly in tests:

| Previous implementation in `resources.py` | Owner |
| --- | --- |
| Runtime validation/builders, external session options, fake/OpenAI backends, tool grants | `_resources/runtime.py` |
| Verifier validation/builders and role resolution | `_resources/verifier.py` |
| Generic Environment validation/builders, response adaptation, tool schema projection | `_resources/environment.py` |
| `ExecutionResources`, shutdown, termination, ownership cleanup | `_resources/lifecycle.py` |
| Cross-resource checks, domain dispatch, tool catalog selection, MathDiff and Robotics adapters | `resources.py` |

This split preserves main's external Agent and MathMemory integration from
#495, including `final_response`. The unified Math tools merged in #499
(`5525fb69`) keep one catalog in `common/execution/tools/math/catalog.py`.
Catalog selection and host-versus-sandbox checks stay in `resources.py`;
preset expansion, mixed-tool bridge limits, and deployment-environment merging
live in `_resources/runtime.py`; native `python_execute` construction lives in
`_resources/environment.py`. Common tools and MCP behavior retain their owners.

The ALE-Bench and shared execution changes from #479 / #478 merged into main
at `738a66e6`. Their external-runtime validation, provider model propagation,
`reuse_session`, and Codex continuation setup now live in `_resources/runtime.py`,
with `final_response` and the unified Math bridge behavior preserved. The
branch-scoped session and provider adapters retain their Reasoning owners;
Workflow checkpoints, output-directory protection, and archived retry evidence
remain in `executor.py`, `data.py`, `run.py`, and `scoring.py`. ALE-Bench feedback
and final evaluation retain their benchmark owners. Downstream branches should
adopt these merged implementations and patch the extracted Runtime owner in tests.

#536 harness/evolving acceptance should record the synchronized implementation
revision, including merged #479, then verify tool discovery and invocation,
feedback reuse, independent evaluation, and cleanup. Earlier acceptance results
do not validate a later combination of those changes.

Robotics package consolidation is tracked separately in #521. Branches can adopt
the shared split without replacing their own domain extensions.

### Reserved fields

`RunRecord.retries_exhausted` is written by nothing today. The reader in
`report.py` renders "answers produced without ever passing a verifier are not
clean solves"; the producer was #160's DAG engine, which was retired, and the
canonical `WorkflowExecutor` has not been given a replacement even though
`_select_transition` is exactly where a `not_passed` budget runs out. It is kept
rather than deleted so restoring the signal does not also have to restore the
reader, and both halves are pinned by
`tests/workflows/test_report.py::test_the_retries_exhausted_section_has_a_reader_but_no_producer`.

The main dependency paths are:

- CLI: `main.main()` → `run.main()` → the one-run or repeated-run path.
- One execution: `run_workflow()` → `compose_resources()` → `WorkflowExecutor`
  → `persist_results()`.
- Repeated or scored execution: `run()` → `run_batch()` → `scoring.run_cell()`
  → `run_workflow()` → post-execution grading → `report.build_report()`.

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
bash examples/aime/run_aime26_vanilla.sh
```

The shell file is only a convenience wrapper for the canonical entry point:

```bash
python -m alphaapollo.workflows.main \
  --config examples/aime/configs/aime26_vanilla.yaml
```

Two real-endpoint variants exercise the canonical tool-capable Environment. They
keep the vanilla solver-and-verifier topology and select the preset whose solver
prompts state the tool they grant, because a grant alone does not reach the
model's instructions and a solver that is not told does not call:

```bash
# Text-protocol <python_code> compatibility path.
bash examples/aime/run_aime26_tool.sh \
  --set runtimes.solver.options.backend.options.base_url=http://127.0.0.1:8000/v1 \
  --set runtimes.solver.options.model=served-model

# Native OpenAI-compatible bash command-line tool.
bash examples/aime/run_aime26_cli.sh \
  --set runtimes.solver.options.backend.options.base_url=http://127.0.0.1:8000/v1 \
  --set runtimes.solver.options.model=served-model
```

The CLI endpoint must expose OpenAI-compatible tool calls and use the model's
matching tool-call parser. The CLI variant grants `bash` through the solver
Runtime options and selects `preset/bash_reasoning.yaml`; the tool variant
enables `<python_code>` in the Environment and selects
`preset/python_code_reasoning.yaml`. Both retain tool exchanges in the Workflow
trajectory.

The packaged Hydra root `alphaapollo/configs/workflow.yaml` composes the generic
dataset, runtime, verifier, Environment, and Workflow preset groups. Each runnable
config under `examples/aime/configs/` inherits that root and directly overrides
only its dataset, runtime, tool, scoring, and output differences; examples do not
add task-specific config groups or intermediate inheritance files. Composition
is resolved before strict `RunConfig` validation, and standalone JSON/YAML
recipes remain supported.

The launchers build the prepared dataset before invoking the Workflow. The
unified runner executes a Workflow once by default; `execution` adds repeated
samples, concurrency, limits, and resume policy, while optional `scoring` joins
private gold only after execution. Repeated runs write isolated per-cell
trajectories/results plus aggregate JSON and Markdown reports.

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
documented in `docs/design/reasoning-memory.md`.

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
