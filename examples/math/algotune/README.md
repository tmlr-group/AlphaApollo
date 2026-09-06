# AlgoTune

This package adapts AlgoTune's 154 numerical-programming tasks to AlphaApollo's
native `WorkflowInput` and `Verifier` contracts. Each input is an official task
description. A candidate returns a `Solver.solve(problem, **kwargs)`
implementation. AlgoTune first checks its outputs, then reports speedup over the
reference implementation; an incorrect candidate has no speedup score.

## External assets

The adapter does not vendor AlgoTune source or generated datasets. It targets
the [oripress/AlgoTune](https://github.com/oripress/AlgoTune) source commit
`dff9914c10800c7a031c9e8c3d4d1c8cd1b38906` (MIT). For reproducible setup, the
download command below uses the
[oripress/AlgoTune](https://huggingface.co/datasets/oripress/AlgoTune) dataset
revision `fc3744ffd7eebaa9e9b55427e2cda440955fdd2d`.

From the AlphaApollo repository root, prepare the ignored external roots:

```bash
git clone https://github.com/oripress/AlgoTune \
  examples/math/algotune/upstream
git -C examples/math/algotune/upstream checkout --detach \
  dff9914c10800c7a031c9e8c3d4d1c8cd1b38906
python -m pip install -e examples/math/algotune/upstream

hf download oripress/AlgoTune --repo-type dataset \
  --revision fc3744ffd7eebaa9e9b55427e2cda440955fdd2d \
  --include 'data/<task_id>/**' --local-dir examples/math/algotune
```

Download only the task being evaluated; the complete generated dataset is very
large. Use the same data revision, Python environment, and hardware when
comparing timing results. The verifier records hashes of the local files it
actually evaluates; it does not attest that they came from the recommended
remote revision.

## Run one task

`config.yaml` is API-first. Its dataset entry is an explicit schema placeholder:
the official checkout remains the only task catalog, and `load_tasks()` supplies
the actual inputs. The checked-in recipe refuses host execution by default.
Inside a disposable external sandbox, explicitly acknowledge that risk and run
from the repository root:

```python
from pathlib import Path

from alphaapollo.workflows.config import compose_config_mapping, parse_run_config
from alphaapollo.workflows.run import run_workflow
from examples.math.algotune import load_tasks
from examples.math.registry import register_math_verifiers

upstream_root = Path("examples/math/algotune/upstream").resolve()
register_math_verifiers()
config_path = Path("examples/math/algotune/config.yaml").resolve()
raw = compose_config_mapping(config_path)
raw["verifiers"]["algotune_verifier"]["options"]["config"][
    "allow_unsafe_host_execution"
] = True
config = parse_run_config(raw, base_dir=config_path.parent)
task = next(task for task in load_tasks(upstream_root) if task.input_id == "<task_id>")
[result] = run_workflow(config, inputs=(task,))
print(result.output.details)
```

`create_verifier()` requires a clean Git checkout at the pinned source revision,
binds the generation manifest and selected task data by SHA-256, stages the
candidate in a temporary directory, and delegates to
`scripts/evaluate_results.py`. The inherited POSIX process group and temporary
files are cleaned after success, failure, or timeout. Only the configured
AlphaApollo JSONL output remains.

The official evaluator imports candidate Python on the host. Its filtered
environment, timeout, and process-group cleanup are not a security sandbox: a
candidate can read evaluator-visible files and deliberately detach a process
into another session. `allow_unsafe_host_execution` is only an explicit
acknowledgement; it does not add isolation. Run the complete evaluator inside an
external sandbox. Results therefore use `trust_level=0` and
`false_positive_risk=1.0`.
