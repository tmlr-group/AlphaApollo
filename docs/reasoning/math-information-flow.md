# Math benchmark information flow

Official catalogs are loaded by `alphaapollo.data_preprocess.math.prepare`.
Preparation selects tasks, writes public JSONL, and pins the mapping and digest
in a manifest. Official answers and private seeds stay with the evaluator.
ALE public image files are copied into a public-only asset directory.

Execution uses `alphaapollo.workflows.main`. The packaged Math verifier factory
checks the prepared digest and catalog provenance and preflights selected tasks
before constructing solver steps. Existing Workflow transitions own iteration;
existing repeated-run scheduling owns task/repetition cells and workspaces.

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
