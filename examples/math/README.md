# Math Workflows and benchmark adapters

This directory contains Math demo applications and runnable benchmark recipes.
Reusable official benchmark loaders and verifiers live in alphaapollo.

The unified Python, CGAL, MATLAB, SageMath, and Regina Agent tool surface,
including multi-tool configuration and result handling, is documented in
[`TOOLS.md`](TOOLS.md).

## Iterative Workflows

These eight examples use AlphaApollo to improve an algorithm or control policy
from measured Verifier feedback over multiple rounds:

The knot task is a certificate-replay loop: each model call submits a structured Regina move certificate, and the trusted Verifier retains only replayed results.

| CLI task | Problem | Calls | Primary objective |
| --- | --- | ---: | --- |
| `steiner` | Connect 2D/3D points with a short tree | 10 | Total edge length |
| `robot-routing` | Route robots on a shared grid | 10 | Collisions, then completion time |
| `non-obtuse-mesh` | Repair a triangular mesh | 12 | Obtuse triangles, then added points |
| `jobshop` | Schedule jobs on eligible machines | 10 | Makespan |
| `cgal-remeshing` | Rebalance a fixed-budget surface mesh | 8 | Sampled error, then triangle quality |
| `matlab-topology` | Tune a fixed-material, three-load topology | 8 | Weighted compliance |
| `sage-spectral` | Rewire a fixed-budget simple graph | 8 | Algebraic connectivity |
| `knot-simplification` | Simplify a Regina knot diagram | 6 | Crossing count |

Each first call starts from an unimplemented scaffold. Later calls receive the
Verifier's aggregate held-out measurements and revise the same source file in a
reused workspace. Held-out instances never enter the model prompt or workspace.

## External benchmarks

Three base adapters project external benchmark catalogs and official scores
onto AlphaApollo's native `WorkflowInput` and `Verifier` contracts:

See [Native Evaluation (ALE-Bench, HorizonMath, AlgoTune)](#native-evaluation-ale-bench-horizonmath-algotune)
below for task selection, rounds, independent repetitions, tool controls, and
official result artifacts.
The execution entry point is `python -m alphaapollo.workflows.main`.
ALE-Bench and HorizonMath have single-submission and iterative recipes;
AlgoTune provides a single-submission recipe.
Benchmark example folders contain YAML, documentation, and ignored official
inputs. Reusable loaders live in `alphadiana.data_preprocess.math`;
official verifiers are in `alphaapollo/domains/math/verification/`.

All three results expose validity, benchmark success, raw metrics, a
higher-is-better task score, evaluator settings, and provenance. Evaluator
scratch directories are removed after success, failure, or timeout. HorizonMath
and AlgoTune execute candidate Python on the host, so their checked-in configs
fail closed until `allow_unsafe_host_execution` is explicitly enabled inside a
disposable external sandbox. The acknowledgement does not create a sandbox, and
these results remain low-trust diagnostics.

## Set up

From the repository root:

```bash
python -m pip install -e ".[math-demo]"
```

SciPy is needed by the mesh example. NumPy and the AlphaApollo Workflow runtime
come from the base package. A live run also requires an authenticated `codex`
CLI on `PATH`.

Live runs execute Agent-produced candidate programs as bounded local Python
subprocesses. Their environment excludes credential variables and their
inherited POSIX process group is stopped after evaluation, but this is not a
container security boundary: candidate code can create a detached process and
can read any host path allowed to the evaluator. Run live evolution only inside
an external sandbox whose contents may be discarded. Viewing the checked-in
replay does not execute candidate Python.

Validate any complete RunConfig without calling the model:

```bash
python -m examples.math.main steiner --validate-only --no-publish
python -m examples.math.main robot-routing --validate-only --no-publish
python -m examples.math.main non-obtuse-mesh --validate-only --no-publish
python -m examples.math.main jobshop --validate-only --no-publish
python -m examples.math.main cgal-remeshing --validate-only --no-publish
python -m examples.math.main matlab-topology --validate-only --no-publish
python -m examples.math.main sage-spectral --validate-only --no-publish
python -m examples.math.main knot-simplification --validate-only --no-publish
```

## Run

Run one task with the Codex CLI's configured default model:

```bash
python -m examples.math.main steiner
```

Pass `--model MODEL` to select a model explicitly. By default, a successful run
also replaces that task's replay data under `examples/basic/replay/bundles/math/`. Use
`--no-publish` to preserve the checked-in demo, or `--publish PATH` to write a
different replay bundle.

Every run gets a unique directory under `runs/math/TASK/RUN_ID/` containing:

- `apollo/workflow_results.jsonl` and `apollo/trajectories.jsonl`, written by
  the standard Workflow runner;
- `verification.json`, the full per-round task measurements;
- `algorithm-versions/`, the candidate source captured after each round;
- `workspaces/`, when `--keep-workspaces` is enabled (the default).

## Architecture boundary

AlphaApollo core provides only two generic additions used here:

- `reuse_workspace: true` preserves one isolated external-agent workspace for
  the same Workflow input and ensemble branch across calls;
- `verifier.type: custom` selects an explicitly registered Verifier factory.

Problem generation, baselines, metrics, held-out suites, best-so-far logic,
source snapshots, and replay conversion remain under `examples/math/`. The
animation and charts remain under `examples/basic/replay/`. The iterative entry point registers
the runnable Math Verifiers, binds a unique run directory, and calls the native
`alphaapollo.workflows.run.run(config)` path for execution and persistence.
External benchmark packages reuse the same records and Verifier registry
without changing that iterative CLI or its replay behavior.

## CGAL runtime

The CGAL task uses the same native Workflow entry point and a registered custom
Verifier. Codex edits `strategy.json`, directly calls the granted
`cgal_surface_remesh` MCP tool, observes its bounded preview, and submits the
resulting candidate mesh. The Verifier separately uses the checksum-pinned
Stanford Armadillo reference to recompute metrics, check the exact 50,000-face
and topology invariants, and retain or roll back each candidate. Build the
isolated GPL executable before a live run:

```bash
podman build --tag alphaapollo-cgal-remesh:6.1.1 \
  examples/math/cgal_remeshing/tool
python -m examples.math.main cgal-remeshing --no-publish
```

The sampled symmetric-distance metric is explicitly approximate; the demo does
not hard-code or promise the illustrative `4.8 -> 2.1 mm` sequence. Fixture and
GPL boundary details are documented in `cgal_remeshing/README.md`.

## MATLAB and SageMath runtimes

Both tasks use the existing Math Workflow and reused Agent workspace. Each Agent
invocation edits a bounded `strategy.json`, directly calls its granted generic
engine tool, receives the normal tool observation, and leaves a complete
`candidate.json`. Only after the Agent finishes does the task Verifier parse and
score that candidate, retain or roll back the best result, and return feedback
for the next existing Workflow round. The checked-in configs pin `gpt-5.6-sol`;
published evidence also records the resolved CLI, direct tool calls, and runtime
versions available in the trajectory.

SageMath is the free primary spectral backend. Activate an environment with
`sage` on `PATH`, or set `ALPHAAPOLLO_SAGE_COMMAND` to its executable, then run:

```bash
python -m examples.math.main sage-spectral --no-publish
```

MATLAB requires a licensed installation plus the matching release of MATLAB
Engine for Python; MATLAB Runtime alone is insufficient. Run the Workflow from
the Python environment where `import matlab.engine` succeeds:

```bash
python -m examples.math.main matlab-topology --no-publish
```

`sage_execute` runs the open SageMath CLI as the Agent's candidate-generation
tool. Its Verifier does not trust SageMath's metrics: it independently checks the
graph and recomputes `lambda_2` with NumPy. `matlab_execute` owns one persistent
MATLAB Engine session per Agent invocation; the MATLAB Verifier may use separate
trusted task code only to score the complete density that the Agent already
submitted.


## Regina knot runtime

The knot task uses the optional math-regina extra and the same native Workflow
entry point. The model receives only the public Monster instance and two
model-callable tools: regina_inspect and regina_propose_or_apply. The Apollo Math
adapter bounds and serializes those calls in a child process; the trusted knot
Verifier owns certificate replay, crossing-count retention, and feedback.
The published trace is one public demo case, not a held-out training/evaluation
split. Install the optional binding with python -m pip install -e .[math-regina]
before running a live or validation workflow.

## Native Evaluation (ALE-Bench, HorizonMath, AlgoTune)

Math benchmarks run through the standard `python -m alphaapollo.workflows.main`
entry point with no separate evaluation runner or config schema. Dataset
projection lives in `alphadiana.data_preprocess.math` and official judges live
in `alphaapollo.domains.math.verification`.

Recipe preparation uses `alphaapollo.workflows.prepare_math` (the former
`alphadiana.data_preprocess.math.prepare` CLI exits with a migration message;
Python callers import `prepare` from `alphaapollo.workflows.prepare_math`).
Catalog loaders return immutable `MathTask` records (`input_id`, `problem`,
`metadata`), which Workflow input loading converts to `WorkflowInput`. Metadata
is directly JSON-serializable; call `metadata_record(task.metadata)` from
`alphadiana.data_preprocess.math.task` when a mutable copy is needed.

### Prepare and run

Provision official inputs first: [ALE-Bench](ale_bench/README.md),
[HorizonMath](horizon_math/README.md), and [AlgoTune](algotune/README.md). Paths
in a recipe resolve relative to that recipe.

```bash
# List zero-based catalog indices and exact upstream IDs; no model call.
python -m alphaapollo.workflows.prepare_math \
  --config examples/math/horizon_math/config.yaml --list-tasks

# Select a subset. Preparation writes only public inputs and a native RunConfig.
python -m alphaapollo.workflows.prepare_math \
  --config examples/math/horizon_math/config_iterative.yaml \
  --task-ids 15 16 33 --rounds 4 --output runs/horizon-prepared

# Three independent repetitions of every selected task.
python -m alphaapollo.workflows.main --config runs/horizon-prepared/run.yaml \
  --set execution.samples=3
```

Use `examples/math/ale_bench/config_iterative.yaml` for iterative ALE-Bench runs
and `config.yaml` for single-submission runs (including AlgoTune). The output
preparation directory must be new. Select tasks via `--task-ids`,
`--official-task-ids ID ...`, or `--all-tasks`.

HorizonMath and AlgoTune default to `allow_unsafe_host_execution: false` and
require a disposable external sandbox plus explicit verifier acknowledgement
(which does not itself create isolation). ALE requires Docker and the official
judge images. Each run cell preflights only its own task before solver
execution, so one blocked task does not block ready tasks. Preparation and
`--list-tasks` validate catalogs rather than evaluator readiness, and failures
remain error records without invented zero scores.

### Controls and limits

| Control | Location |
| --- | --- |
| Numeric or official task IDs | Preparation command |
| Total proposals per task | Preparation `--rounds N` with an iterative recipe |
| Independent repetitions | Native `--set execution.samples=N` |
| Parallel cells | Native `--set execution.concurrency=N` |
| Model | Native `--set runtimes.solver.options.model=MODEL` |
| Runtime, environment, granted tools | RunConfig runtime/environment and Workflow role tools |
| Resume | Native `--set execution.resume=true` |

Iterative recipes default to four proposals when `--rounds` is omitted; each
round is one proposal and, when source is present, one official public
evaluation. Empty answers or empty C++ fences consume their round without
scoring or replacing an earlier valid candidate. Final selection reuses the best
valid score-bearing public judgment without adding another evaluation, and
one-round preparation removes the revision edge. Each repetition creates fresh
verifier state and a separate external workspace (within one iteration loop an
external agent may reuse its session); native sampling seeds do not guarantee
deterministic external Codex sessions.

Tool grants follow each runtime's contract: external Codex retains its built-in
shell/filesystem tools even with an empty AlphaApollo role tool list. For an
enforced allowlist, use a native runtime configured per [TOOLS.md](TOOLS.md).
Evaluator dependencies remain separate from solver tools.

ALE supports `private_final: true` in its iterative recipe: public scores drive
selection, followed by one private evaluation on the selected candidate. Both
preparation and execution require `finish` to be a terminal output verifier step
with no outgoing edges so private evidence never feeds another solver turn.
HorizonMath has no corresponding private split.

### Artifacts and result fields

Preparation writes `tasks.jsonl`, `task_manifest.json`, `run.yaml`, and any ALE
public images. The manifest pins catalog order and selected indices; the
verifier rechecks dataset digest and official provenance before execution. Do
not edit prepared inputs—prepare a new directory when changing selection.

Execution writes per-cell `result.json` plus canonical Workflow results and
trajectories:

- `result.json.verification` retains official validity, success, raw score,
  normalized score, metrics, diagnostics, and provenance.
- `report.json.official_verification` groups results by condition, benchmark,
  and task without averaging scores across different tasks; inspect official
  evidence rather than generic answer accuracy.
- `success_known` counts only judged pass/fail outcomes; inconclusive
  evaluations and run errors stay counted separately even when an adapter sets
  `benchmark_success: false`. Infrastructure failures keep native error
  classifications and never become zero scores.

Legacy `examples.math.evaluate`, per-benchmark `main` commands, and
`ale_bench.run_iterative` have been removed without compatibility wrappers.
Run-record schema version 5 invalidates older cached rows so resumed reports
cannot omit official verification evidence.
