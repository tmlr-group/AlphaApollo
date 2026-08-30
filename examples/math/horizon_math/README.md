# HorizonMath adapter

This package projects the 136-task HorizonMath catalog onto AlphaApollo's
existing `WorkflowInput` and `Verifier` contracts. It does not copy the upstream
dataset, numeric answers, validators, or baselines into this repository.
The audited upstream revision has no repository license file, so users must
obtain and use the checkout under the upstream project's terms.

Use a checkout of [HorizonMath](https://github.com/ewang26/HorizonMath) at
revision `a138d4fa960027203efd010824f8cbc53f2396d4`. Install its environment with
the upstream instructions, then load its public tasks:

```python
from pathlib import Path

from examples.math.horizon_math import load_tasks

tasks = load_tasks(Path("/path/to/HorizonMath"))
```

`create_verifier()` accepts `upstream_root` and optional `required_digits`,
`timeout_s`, and `python_executable` settings. An explicitly supplied
`source_revision` must equal the audited revision above. Set
`python_executable` to the upstream virtual environment's Python when its
dependencies are not installed in AlphaApollo's environment. The adapter invokes
HorizonMath's own `scripts/evaluate.py`; benchmark dependencies remain lazy until
a candidate is verified.

The result keeps HorizonMath's three evaluation modes distinct:

- `ground_truth_computable`: `raw_score` and `score` are matching digits.
- `benchmark_best_known`: `raw_score` is the official achieved objective;
  `score` is the objective for maximization and its negation for minimization.
- `new_construction`: both scores are `1.0` for a valid construction and `0.0`
  otherwise.

`score` is only direction-normalized so that larger is better. It is not
normalized across tasks. The complete official result remains in `metrics`, and
the official baseline comparison remains in `baseline`.
The canonical verifier `verdict` reports whether the candidate is valid;
`benchmark_success` separately reports numeric success, a strict baseline
improvement, or a valid new construction according to the official mode.

For a Git checkout, the adapter verifies the commit and rejects changes under
the catalog, baseline, and evaluator paths. Source archives without Git metadata
retain catalog and baseline hashes but cannot attest the named commit.

HorizonMath's upstream evaluator executes construction code as a host process.
Credential filtering, a temporary working directory, and a timeout do not
provide filesystem or network isolation. Use trusted candidate responses only,
or run the complete evaluator command inside an external sandbox.
