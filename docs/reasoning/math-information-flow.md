# Math benchmark information flow

`alphaapollo.data_preprocess.math.prepare` loads official catalogs into immutable
`MathTask` data records, selects tasks, writes public JSONL, and pins the mapping
and digest in a manifest. It does not import Workflow configuration or execution.
Official answers and private seeds stay with the evaluator. ALE public image
files are copied into a public-only asset directory.

`alphaapollo.workflows.prepare_math` owns the preparation CLI and Python API:
it calls the data layer and then binds the resulting files to a native RunConfig.
Workflow graph edits, iteration counts, private-final topology validation,
runtime workspace paths, and `run.yaml` generation belong here. The old
data-layer recipe command reports this migration without forwarding execution.
The generated dataset and manifest formats are unchanged.

Execution uses `alphaapollo.workflows.main`. The packaged Math verifier factory
checks the prepared digest and catalog provenance and preflights selected tasks
before constructing solver steps. Existing Workflow transitions own iteration;
existing repeated-run scheduling owns task/repetition cells and workspaces.
Workflow's input reader constructs `WorkflowInput` from the public dataset;
lower-level loaders and verifiers depend only on the Math data contract.

At each public evaluation, the official verifier binds its judgment to a
candidate reference. The Math adapter retains the best valid finite score.
The explicit terminal `finish` step selects that candidate through the existing
candidate-selection hook. Optional ALE private scoring runs once after public
selection; keep this step terminal so private evidence never reaches a solver.

Canonical Workflow results retain every step. Native run records copy the
selected official evidence into `verification`; reports group it by task and
benchmark without combining incompatible score units. Error cells retain their
error status instead of fabricated zero scores.

Runtime-owned tool grants and evaluator dependencies are separate. External
Codex owns its native shell/filesystem tools. Role tool declarations do not
remove those capabilities. HorizonMath and AlgoTune's host execution
acknowledgement requires external isolation and supplies none itself.

See [evaluation commands](../../examples/math/EVALUATION.md),
[tool contracts](../../examples/math/TOOLS.md), and the
[Workflow architecture](../../alphaapollo/workflows/README.md).
