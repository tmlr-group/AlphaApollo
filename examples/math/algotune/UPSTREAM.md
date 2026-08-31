# AlgoTune upstream boundary

This adapter targets [oripress/AlgoTune](https://github.com/oripress/AlgoTune) at
commit `dff9914c10800c7a031c9e8c3d4d1c8cd1b38906`. The upstream code is MIT licensed.

AlphaApollo does not vendor AlgoTune's 154 task implementations, generated datasets, or
numerical dependency stack. Clone the pinned revision separately, install its dependencies,
generate the official datasets, and provide these verifier settings:

- `upstream_root`: the checkout containing `AlgoTuneTasks/` and `scripts/evaluate_results.py`;
- `data_dir`: the generated AlgoTune datasets;
- `generation_file`: the matching baseline timing manifest (defaults to
  `<upstream_root>/reports/generation.json`);
- `python_executable`: the Python executable from the environment where AlgoTune is installed;
- `timeout_s`: the per-task command timeout.

`load_tasks()` reads each task's `description.txt`, category, and source hashes, then appends the
official `Solver.solve(problem, **kwargs)` submission contract. It does not import task modules.
During verification, candidate text is staged as `solver.py` and evaluated by AlgoTune's own
`scripts/evaluate_results.py`. A passing result is correctness-gated, and its score is the
reported speedup over the reference implementation. Timing remains machine- and dataset-sensitive,
so comparisons must use the same checkout, generated data, and hardware.

The verifier binds the exact generation manifest by SHA-256 when it is created. Task data stays
lazy: immediately before the first score for a task, it validates the pinned evaluator's required
size-100 pair and warmup input, then hashes every task JSONL the evaluator can reach directly under
the configured data directory or its task subdirectory. Every referenced external NumPy or bytes
payload is included in the stable aggregate digest, and all JSONL identities are recorded in
`dataset_provenance`. The verifier rechecks the same binding after evaluation and on later
submissions, rejecting changed manifests or task data. Official evaluation disables automatic
Hugging Face downloads and sets `DATA_DIR` to the configured directory so the measured inputs are
exactly the ones whose provenance is reported.

For a Git checkout, the adapter verifies the commit and rejects changes under the task and
evaluator paths. Source archives without Git metadata retain per-task description and
implementation hashes but cannot attest the named commit.

The official evaluator imports candidate Python on the host. Environment filtering and a timeout
do not provide filesystem or network isolation, so this adapter is for trusted candidate code only
unless the whole evaluation command is placed inside an external sandbox.

At the audited revision, `evaluate_results.py` accepts `--num-runs` but does not propagate it to
the evaluator used by this command. The adapter therefore does not expose that ineffective option.

This single-submission adapter does not reproduce AlgoTune's interactive agent tools, reference
queries, or iterative editing prompt. Those are harness features rather than inputs required by the
official correctness and timing evaluator.
