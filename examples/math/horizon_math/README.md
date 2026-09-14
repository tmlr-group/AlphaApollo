# HorizonMath

This package maps HorizonMath's 136 public tasks and official evaluator onto
AlphaApollo's `WorkflowInput` and `Verifier` contracts. The upstream catalog,
answers, validators, and dependency environment remain external because the
audited upstream revision does not include a repository license.

## Setup

From the AlphaApollo repository root, obtain the audited checkout in the ignored
`upstream/` directory:

```bash
git clone https://github.com/ewang26/HorizonMath \
  examples/math/horizon_math/upstream
git -C examples/math/horizon_math/upstream checkout \
  a138d4fa960027203efd010824f8cbc53f2396d4
```

Install HorizonMath's dependencies in its own environment. If that environment
uses a different Python, set `python_executable` in `config.yaml`. Set
`sage_command` only for tasks whose official validator requires SageMath.

## Run

From the repository root, list all audited tasks without calling a model:

```bash
python -m examples.math.horizon_math.main --list
```

Select exactly one task by its **zero-based index** or official **string ID**.
No selection means an error, not a 136-task sweep. The checked-in recipe refuses
candidate execution by default. Only inside an external disposable sandbox:

```bash
# Dependency/provenance checks only; no solver or candidate execution.
python -m examples.math.horizon_math.main --task-index 16 --preflight \
  --allow-unsafe-host-execution

# One native solver → official Verifier run.
python -m examples.math.horizon_math.main --task-id schur_6 \
  --allow-unsafe-host-execution
```

Optional flags: `--config`, `--upstream-root`, `--python-executable`,
`--sage-command`, `--model`, and `--output-directory`. Relative upstream paths
are interpreted from the current working directory, matching the existing
custom-Verifier recipe. `--model` binds both the recorded runtime identity and
the actual provider session model.

Both the configured output directory and `--output-directory` are **output
roots**, not files or reusable run directories. Each execution reserves a new
timestamp/UUID child before the solver starts, including when the root already
contains older results. The CLI prints the actual run directory. A collision
fails before the solver; an empty failed-run leaf is removed, while any written
evidence is retained. `--preflight` and `--list` create no result directories.

```text
runs/math/horizon_math/apollo/   # or --output-directory <root>
├── <timestamp>-<uuid>/
│   ├── workflow_results.jsonl   # task result and official verifier fields
│   └── trajectories.jsonl      # native agent trajectory
└── <another-timestamp>-<uuid>/  # another independent run
```

`config.yaml` owns runtime/model, evaluator settings and output; `workflow.yaml`
owns the solver-to-Verifier topology. This selector supports a single native
run, not repeated/scored-run recipes. Programmatic callers must call
`create_verifier(options).preflight(task.input_id)` **before** the native
`run(config, inputs=(task,))`, and supply a fresh output directory themselves.
The generic Workflow entry point does not run HorizonMath-specific preflight.
No core Workflow hook or serialized schema is changed by this package.

## Task index and files

```text
examples/math/horizon_math/
├── main.py                  # explicit selection → preflight → native run
├── qualification.json       # 136 audit rows, source links and limitations
├── qualification.py         # validate rows against the pinned public catalog
├── problem.py               # prompt-safe WorkflowInput projection
├── verifier.py              # one registered official-evaluator adapter
├── diagnostics.py           # advisory interpretation; never replaces official scores
├── config.yaml              # runtime, evaluator and output configuration
├── workflow.yaml            # one solver call followed by verification
└── upstream/                # ignored external checkout; never vendored
    ├── data/problems_full.json
    ├── data/baselines.json
    ├── scripts/evaluate.py
    └── validators/
```

`qualification.json` consolidates [0–39 (#446)](https://github.com/tmlr-group/AlphaApollo/issues/446),
[40–79 (#450)](https://github.com/tmlr-group/AlphaApollo/issues/450),
and [80–135 (#468)](https://github.com/tmlr-group/AlphaApollo/issues/468).
Each row retains the task ID, mechanism, mathematical status, feedback class,
dependencies, disposition, known limitations, and source/evaluator evidence.
It is integration metadata, not a new mathematical audit. Status is as reported
by those audits; `open` is not a live certification of the research frontier.
The qualification index is not exposed to the solver, does not alter scores,
and does not silently remove conditional or excluded tasks from explicit runs.

## Evaluation contract

The Verifier delegates to upstream `scripts/evaluate.py` and preserves its three
evaluation modes:

- `ground_truth_computable`: `score` is the number of matching digits.
- `benchmark_best_known`: `raw_score` is the official objective and minimizing
  values are negated in `score`, so larger remains better.
- `new_construction`: `score` is `1.0` for a valid construction.

| Official mode | Tasks | What the evaluator actually checks | Evolving interpretation |
| --- | ---: | --- | --- |
| Numeric | 71: 56 constants + 15 functions | Agreement with a stored value, or the worst matching-digit count across public test points | Useful numeric feedback, not proof of a closed form or identity |
| Best known | 33 | Task-specific construction validity plus an objective/baseline comparison | Rank valid candidates by the official objective; inspect known score defects first |
| New construction | 32 | Task-specific witness constraints | Binary success; failures have no official improvement gradient |

Numeric `score` is a digit count, not a percentage. The official evaluator may
adjust the effective success threshold using task settings and reference
precision; `required_digits=20` does not imply every task requires exactly 20.
An invalid construction has no rankable canonical score (`None`), not an
invented zero. Valid-but-non-improving constructions can pass validation while
`benchmark_success` is false.

Runtime/dependency errors are not mathematical counterexamples. Sage-dependent
tasks require an explicit, usable `sage_command`; ambient `SAGE_CMD` is not an
implicit configuration source. Preflight failures stop the task before model
execution, with no attempted candidate or benchmark score. Every official task
first checks evaluator Python >= 3.12 and imports the pinned evaluator using the
configured Python or external sandbox wrapper, in a disposable workspace with a
five-second timeout. The same probe checks `mpmath` and the construction
transport's `networkx`/`sympy`. For a construction, it also imports the exact
selected `validators.<task_id>` module and checks its source path and callable
`validate`. This includes required SciPy/fpylll submodules and transitive SymPy
imports without maintaining a separate per-task library map. Missing Python,
mandatory dependencies, or a wrapper that did not execute the probe fails as
setup. The probe never calls `validate`, executes a candidate, or tries arbitrary
candidate-selected imports. Apollo's own Python
minimum is unchanged; the official evaluator runs in its separately configured
environment.

`verdict` reports validity; `benchmark_success` separately reports the official
numeric threshold, strict baseline improvement, or construction success.
Catalog and baseline hashes, the fixed revision, evaluator settings, and raw
metrics are recorded once in each verification result rather than copied into
every input row. The factory requires a clean Git checkout at the pinned
revision; source archives without Git provenance are rejected.

Each evaluator call uses a disposable temporary directory. Candidate files,
temporary files, and bytecode caches are removed after success, failure, or
timeout, and the inherited POSIX process group is stopped. The official
evaluator still executes candidate Python on the host, can expose evaluator
assets to it, and cannot stop a process that deliberately detaches into another
session. `allow_unsafe_host_execution` is only an explicit acknowledgement; it
does not add isolation. Run the complete evaluator inside an external sandbox.
Results therefore use `trust_level=0` and `false_positive_risk=1.0`.

## Official results and additional interpretation

`details.metrics`, `details.baseline`, `raw_score`, `score`, `valid`, and
`benchmark_success` retain official semantics. Additive `details.diagnostics`
and the corresponding feedback describe known limitations, not a second grader
or an automatic admission filter. An official `PASS` must not be presented as a
mathematical discovery merely because the benchmark accepted it.

| Tasks | Preserved official result | Additional interpretation |
| --- | --- | --- |
| Numeric tasks, including 49/50 | Matching digits and official threshold success | `numeric_only`: no closed-form admissibility or symbolic proof was checked |
| 63/65 | Official lattice density and baseline comparison | Equivalent-basis/scaling artifacts require an independent invariant check; no candidate-specific check is claimed |
| 64 | Official periodic-packing density | Independent covolume/distance verification is required; the captured public counterexample has baseline geometry |
| 73 | Official chord-derived angle | Radial scaling can inflate it without better spherical directions; compare normalized directions independently |
| 75 | Official objective remains `null`; no replacement benchmark success | A valid witness's nested scope is separately reported as `diagnostic_scope` (minimize) |
| 72 | Official comparator and validator diagnostic baseline both retained | Source-labelled baseline identities prevent substituting one for the other |

The [pinned handoff](https://github.com/tmlr-group/AlphaApollo/blob/a09d9fd039c0ece89014268bda9a144c68df710a/docs/research/math-hebe-handoff-20260911/REGRESSIONS.md)
and [regression fixtures](../../../tests/examples/math/math_benchmark/fixtures/horizon_math/regressions/README.md)
separate captured public sources, constructed transport fixtures, and new
official-evaluator probes. Reference numeric answers never enter these fixtures.

## Validation and evolving

Contract tests live in `tests/examples/math/math_benchmark/`. See
[validation evidence](VALIDATION.md) for executed checks and limitations.
The [evolving-method comparison](../../../docs/research/math-evolving-methods.md)
distinguishes research recommendations from implemented capabilities. Existing
CirclePacking MathMemory policies do not yet compose with this environment-free
solver-plus-Verifier workflow. [PR #477](https://github.com/tmlr-group/AlphaApollo/pull/477)
was closed without merging its independent loop; its pinned experimental
evidence remains available. Shared sessions, history, incremental checkpoints,
and rollback policy belong to [PR #479](https://github.com/tmlr-group/AlphaApollo/pull/479).
This selector calls the native runner and can consume that shared implementation
without importing ALE-Bench or copying its loop. See the validation record for
the separately tested compatibility snapshot and remaining integration limits.
