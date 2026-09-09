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
custom-Verifier recipe. The default output is a unique subdirectory under
`runs/math/horizon_math/apollo/`; only native Workflow results are persisted.
`--preflight` and `--list` do not create result directories.

`config.yaml` owns runtime/model, evaluator settings and output; `workflow.yaml`
owns the solver-to-Verifier topology. This selector supports a single native
run, not repeated/scored-run recipes. For programmatic callers, run preflight
**before** invoking the existing runner:

```python
from pathlib import Path

from alphaapollo.workflows.config import compose_config_mapping, parse_run_config
from alphaapollo.workflows.run import run
from examples.math.horizon_math import create_verifier, load_tasks
from examples.math.registry import register_math_verifiers

root = Path.cwd()
upstream = root / "examples/math/horizon_math/upstream"
register_math_verifiers()
config_path = root / "examples/math/horizon_math/config.yaml"
raw = compose_config_mapping(config_path)
raw["verifiers"]["horizon_math_verifier"]["options"]["config"][
    "allow_unsafe_host_execution"
] = True
config = parse_run_config(raw, base_dir=config_path.parent)
task = load_tasks(upstream)[16]
create_verifier(raw["verifiers"]["horizon_math_verifier"]["options"]["config"]).preflight(
    task.input_id
)
result = run(config, inputs=(task,))
```

Run this snippet from the repository root because the custom-Verifier path in
the portable recipe is repository-relative. The loader also accepts any
absolute `Path` to a checkout at the same revision.

The CLI performs selected-task preflight before constructing the solver. Direct
users of generic `alphaapollo.workflows.main` must perform that preflight
themselves; the generic workflow still starts with the solver. No core Workflow
hook or public result schema has been changed.

## Task index and files

```text
examples/math/horizon_math/
├── main.py                  # explicit selection → preflight → native run
├── qualification.json       # 136 audit rows, source links and limitations
├── qualification.py         # validate rows against the pinned public catalog
├── problem.py               # prompt-safe WorkflowInput projection
├── verifier.py              # one registered official-evaluator adapter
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
execution, with no attempted candidate or benchmark score.
Task 65 also preflights `cysignals` and `fpylll` in the configured evaluator
Python. These checks cover the audited dependency-sensitive paths, not every
possible library a candidate program might choose to import.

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

## Validation and evolving

Contract tests live in `tests/examples/math/math_benchmark/`. See
[validation evidence](VALIDATION.md) for executed checks and limitations.
The [evolving-method comparison](../../../docs/research/math-evolving-methods.md)
distinguishes research recommendations from implemented capabilities. Existing
CirclePacking MathMemory policies do not yet compose with this environment-free
solver-plus-Verifier workflow. [PR #477](https://github.com/tmlr-group/AlphaApollo/pull/477)
contains separate experimental multi-round evidence; this entry point does not
duplicate that loop or claim a matched benchmark comparison.
