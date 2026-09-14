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

`config.yaml` is a one-call Codex recipe and `workflow.yaml` contains only the
solver-to-Verifier topology. The checked-in recipe refuses host execution by
default. Inside a disposable external sandbox, explicitly acknowledge that
risk and inject one selected task instead of launching all 136 tasks:

```python
from pathlib import Path

from alphaapollo.workflows.config import compose_config_mapping, parse_run_config
from alphaapollo.workflows.run import run
from examples.math.horizon_math import load_tasks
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
result = run(config, inputs=(load_tasks(upstream)[0],))
```

Run this snippet from the repository root because the custom-Verifier path in
the portable recipe is repository-relative. The loader also accepts any
absolute `Path` to a checkout at the same revision.

## Evaluation contract

The Verifier delegates to upstream `scripts/evaluate.py` and preserves its three
evaluation modes:

- `ground_truth_computable`: `score` is the number of matching digits.
- `benchmark_best_known`: `raw_score` is the official objective and minimizing
  values are negated in `score`, so larger remains better.
- `new_construction`: `score` is `1.0` for a valid construction.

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
