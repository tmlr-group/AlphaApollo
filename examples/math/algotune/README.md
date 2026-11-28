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

- Download only the task being evaluated; the complete generated dataset is very
  large.
- Use the same data revision, Python environment and hardware when comparing
  timing results.
- The verifier records hashes of the local files it actually evaluates; it does
  not attest that they came from the recommended remote revision.

## Native evaluation

See the
[shared evaluation guide](../README.md#native-evaluation-ale-bench-horizonmath-algotune).
Prepare selected public inputs, then run the generated configuration with the native Workflow CLI:

```bash
python -m alphaapollo.workflows.prepare_math \
  --config examples/math/algotune/config.yaml \
  --task-ids 0 --output runs/algotune-prepared
python -m alphaapollo.workflows.main --config runs/algotune-prepared/run.yaml \
  --set execution.samples=3
```

- The example recipe uses paths relative to this directory.
- Reusable implementation: `alphadiana.data_preprocess.math` (AlphaDiana) and
  `alphaapollo/domains/math/verification/`. This directory contains no execution
  entry point or benchmark implementation.
- Official scores and diagnostics are preserved in native result records and
  reports.
- The default verifier refuses unsafe host execution
  (`allow_unsafe_host_execution: false`). Enable the acknowledgement only inside a
  disposable external sandbox; it does not create a sandbox.
