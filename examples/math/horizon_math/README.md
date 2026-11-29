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

## Native evaluation

See the
[shared evaluation guide](../README.md#native-evaluation-ale-bench-horizonmath-algotune).
Prepare selected public inputs, then run the generated configuration with the native Workflow CLI:

```bash
python -m alphaapollo.workflows.prepare_math \
  --config examples/math/horizon_math/config.yaml \
  --task-ids 0 --output runs/horizon_math-prepared
python -m alphaapollo.workflows.main --config runs/horizon_math-prepared/run.yaml \
  --set execution.samples=3
```

For public-feedback iteration, prepare `config_iterative.yaml` with `--rounds N`.

- The example recipe uses paths relative to this directory.
- Reusable implementation: `alphadiana.data_preprocess.math` (AlphaDiana) and
  `alphaapollo/domains/math/verification/`. This directory contains no execution
  entry point or benchmark implementation.
- Official scores and diagnostics are preserved in native result records and
  reports.
- The default verifier refuses unsafe host execution
  (`allow_unsafe_host_execution: false`). Enable the acknowledgement only inside a
  disposable external sandbox; it does not create a sandbox.
