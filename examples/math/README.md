# Math workflows and benchmark adapters

This directory has two kinds of Math examples:

- **Iterative workflows** (`python -m examples.math.main TASK`): an agent improves
  an algorithm or control policy over several rounds of measured Verifier feedback.
- **Benchmark recipes** for ALE-Bench, HorizonMath and AlgoTune, run through the
  standard `python -m alphaapollo.workflows.main` entry point. See
  [Native Evaluation](#native-evaluation-ale-bench-horizonmath-algotune).

Other examples: [AIME](aime/README.md) and [circle packing](circle_packing/README.md).
The unified Python, CGAL, MATLAB, SageMath and Regina agent tool surface, including
multi-tool configuration and result handling, is documented in [`TOOLS.md`](TOOLS.md).

## Set up

From the repository root:

```bash
python -m pip install -e ".[math-demo]"
```

- `math-demo` adds SciPy, needed by the mesh example. NumPy and the AlphaApollo
  Workflow runtime come from the base package.
- A live iterative run also needs an authenticated `codex` CLI on `PATH`.
- Task-specific runtimes (CGAL image, SageMath, MATLAB, Regina) are listed under
  [Task runtimes](#task-runtimes).

## Iterative workflows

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

How a run works:

1. The first call starts from an unimplemented scaffold.
2. Each later call receives the Verifier's aggregate held-out measurements and
   revises the same source file in a reused workspace.
3. Held-out instances never enter the model prompt or workspace.

The knot task is a certificate-replay loop instead: each call submits a structured
Regina move certificate, and the trusted Verifier retains only replayed results.

### Safety

Live runs execute agent-produced candidate programs as bounded local Python
subprocesses.

- Their environment excludes credential variables, and their inherited POSIX
  process group is stopped after evaluation.
- This is **not** a container security boundary: candidate code can create a
  detached process and read any host path the evaluator can read.
- Run live evolution only inside an external sandbox whose contents may be
  discarded. Viewing the checked-in replay does not execute candidate Python.

### Validate and run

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

Run one task with the Codex CLI's configured default model:

```bash
python -m examples.math.main steiner
```

| Option | Effect |
| --- | --- |
| `--model MODEL` | Select a model explicitly. |
| `--agent-timeout-s S`, `--verifier-timeout-s S` | Override the agent and Verifier timeouts. |
| `--no-publish` | Keep the checked-in replay demo unchanged. |
| `--publish PATH` | Write the replay bundle to a different path. |
| `--no-keep-workspaces` | Do not keep agent workspaces (kept by default). |
| `--validate-only` | Build and validate the RunConfig without calling the model. |

By default a successful run **replaces** that task's replay data under
`examples/basic/replay/bundles/math/`.

Every run gets a unique directory `runs/math/TASK/RUN_ID/` containing:

- `apollo/workflow_results.jsonl` and `apollo/trajectories.jsonl`, written by the
  standard Workflow runner;
- `verification.json`, the full per-round task measurements;
- `algorithm-versions/`, the candidate source captured after each round;
- `workspaces/`, when workspaces are kept.

### Architecture boundary

AlphaApollo core provides only two generic additions used here:

- `reuse_workspace: true` preserves one isolated external-agent workspace for the
  same Workflow input and ensemble branch across calls;
- `verifier.type: custom` selects an explicitly registered Verifier factory.

Everything else stays in the examples:

- `examples/math/`: problem generation, baselines, metrics, held-out suites,
  best-so-far logic, source snapshots and replay conversion.
- `examples/basic/replay/`: the animation and charts.

The iterative entry point registers the runnable Math Verifiers, binds a unique run
directory and calls the native `alphaapollo.workflows.run.run(config)` path for
execution and persistence. The benchmark recipes reuse the same records and Verifier
registry without changing the iterative CLI or its replay behavior.

## Task runtimes

### CGAL remeshing

Codex edits `strategy.json`, calls the granted `cgal_surface_remesh` MCP tool,
observes its bounded preview and submits the resulting candidate mesh. The Verifier
separately uses the checksum-pinned Stanford Armadillo reference to recompute
metrics, check the exact 50,000-face and topology invariants, and retain or roll
back each candidate.

Build the isolated GPL executable before a live run:

```bash
podman build --tag alphaapollo-cgal-remesh:6.1.1 \
  examples/math/cgal_remeshing/tool
python -m examples.math.main cgal-remeshing --no-publish
```

The sampled symmetric-distance metric is approximate; the demo does not hard-code
or promise the illustrative `4.8 -> 2.1 mm` sequence. Fixture and GPL boundary
details are in [`cgal_remeshing/README.md`](cgal_remeshing/README.md).

### MATLAB and SageMath

Each agent invocation edits a bounded `strategy.json`, calls its granted engine
tool, receives the normal tool observation and leaves a complete `candidate.json`.
Only after the agent finishes does the task Verifier parse and score that candidate,
retain or roll back the best result, and return feedback for the next round. The
checked-in configs pin `gpt-5.6-sol`; published evidence also records the resolved
CLI, direct tool calls and runtime versions in the trajectory.

| Task | Tool | Requirement | Verifier trust |
| --- | --- | --- | --- |
| `sage-spectral` | `sage_execute` runs the open SageMath CLI | `sage` on `PATH`, or `ALPHAAPOLLO_SAGE_COMMAND` set to its executable | Does not trust SageMath metrics: checks the graph and recomputes `lambda_2` with NumPy |
| `matlab-topology` | `matlab_execute` owns one persistent MATLAB Engine session per agent invocation | Licensed MATLAB plus the matching MATLAB Engine for Python (MATLAB Runtime alone is insufficient); run from the environment where `import matlab.engine` succeeds | Uses separate trusted task code only to score the complete density the agent submitted |

SageMath is the free primary spectral backend.

```bash
python -m examples.math.main sage-spectral --no-publish
python -m examples.math.main matlab-topology --no-publish
```

### Regina knot runtime

Install the optional binding before a live or validation run:

```bash
python -m pip install -e ".[math-regina]"
```

- The model receives only the public Monster instance and two tools:
  `regina_inspect` and `regina_propose_or_apply`.
- The Apollo Math adapter bounds and serializes those calls in a child process.
- The trusted knot Verifier owns certificate replay, crossing-count retention and
  feedback.
- The published trace is one public demo case, not a held-out
  training/evaluation split.

## Native Evaluation (ALE-Bench, HorizonMath, AlgoTune)

Three adapters project external benchmark catalogs and official scores onto
AlphaApollo's native `WorkflowInput` and `Verifier` contracts. They use the standard
`python -m alphaapollo.workflows.main` entry point; there is no separate evaluation
runner or config schema.

| Benchmark | Recipes | Runtime requirement |
| --- | --- | --- |
| [ALE-Bench](ale_bench/README.md) | `config.yaml` (single submission), `config_iterative.yaml` | Docker and the official judge images |
| [HorizonMath](horizon_math/README.md) | `config.yaml` (single submission), `config_iterative.yaml` | Disposable external sandbox (executes candidate Python on the host) |
| [AlgoTune](algotune/README.md) | `config.yaml` (single submission) | Disposable external sandbox (executes candidate Python on the host) |

Code locations:

- Dataset projection (catalog loaders): `alphadiana.data_preprocess.math` in
  AlphaDiana.
- Official judges: `alphaapollo/domains/math/verification/`.
- Recipe preparation: `alphaapollo.workflows.prepare_math` (Python callers import
  `prepare` from it).
- Benchmark folders here contain YAML, documentation and git-ignored official
  inputs.

Catalog loaders return immutable `MathTask` records (`input_id`, `problem`,
`metadata`), which Workflow input loading converts to `WorkflowInput`. Metadata is
directly JSON-serializable; call `metadata_record(task.metadata)` from
`alphadiana.data_preprocess.math.task` when you need a mutable copy.

### Prepare and run

Provision official inputs first (see each benchmark's README). Paths in a recipe
resolve relative to that recipe.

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

- Select tasks with `--task-ids`, `--official-task-ids ID ...` or `--all-tasks`.
- The `--output` preparation directory must be new.

### Safety and readiness

- HorizonMath and AlgoTune configs default to `allow_unsafe_host_execution: false`
  and fail closed. Enable it only inside a disposable external sandbox; the
  acknowledgement does not create isolation, and results remain low-trust
  diagnostics.
- Each run cell preflights only its own task before solver execution, so one
  blocked task does not block ready tasks.
- Preparation and `--list-tasks` validate catalogs, not evaluator readiness.
- Failures remain error records; no zero scores are invented.
- Evaluator scratch directories are removed after success, failure or timeout.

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

Iterative rounds:

- Iterative recipes default to four proposals when `--rounds` is omitted. Each round
  is one proposal plus, when source is present, one official public evaluation.
- Empty answers or empty C++ fences consume their round without scoring or
  replacing an earlier valid candidate.
- Final selection reuses the best valid score-bearing public judgment without
  another evaluation. One-round preparation removes the revision edge.
- Each repetition creates fresh verifier state and a separate external workspace
  (within one iteration loop an external agent may reuse its session). Native
  sampling seeds do not make external Codex sessions deterministic.

Tool grants follow each runtime's contract: external Codex keeps its built-in
shell/filesystem tools even with an empty AlphaApollo role tool list. For an
enforced allowlist, use a native runtime configured per [TOOLS.md](TOOLS.md).
Evaluator dependencies are separate from solver tools.

ALE-Bench private final: set `private_final: true` in the iterative recipe to let
public scores drive selection, then run one private evaluation on the selected
candidate. Preparation and execution both require `finish` to be a terminal output
verifier step with no outgoing edges, so private evidence never feeds another solver
turn. HorizonMath has no private split.

### Artifacts and result fields

Preparation writes `tasks.jsonl`, `task_manifest.json`, `run.yaml` and any ALE
public images. The manifest pins catalog order and selected indices; the verifier
rechecks the dataset digest and official provenance before execution. Do not edit
prepared inputs; prepare a new directory to change the selection.

Execution writes a per-cell `result.json` plus canonical Workflow results and
trajectories:

- `result.json.verification` keeps official validity, benchmark success, raw score,
  normalized higher-is-better score, metrics, diagnostics, evaluator settings and
  provenance.
- `report.json.official_verification` groups results by condition, benchmark and
  task without averaging scores across different tasks; inspect this official
  evidence rather than generic answer accuracy.
- `success_known` counts only judged pass/fail outcomes. Inconclusive evaluations
  and run errors are counted separately even when an adapter sets
  `benchmark_success: false`. Infrastructure failures keep native error
  classifications and never become zero scores.
