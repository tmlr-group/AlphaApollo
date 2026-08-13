# Reasoning

The refactored surface is split into two focused packages:

- `runtime/`: the batch-first Generation-to-Environment loop and complete
  per-task trajectories;
- `verification/`: one shared batch interface for agent-backed and deterministic
  verification.

Workflow topology, prepared-input loading, persistence, and resource composition
live in `alphaapollo.workflows`. Reasoning does not import that package and does
not depend on Torch, Ray, TensorDict, DataProto, or trainer state.

`eval/` remains an application boundary for scoring, resume, reports, and the
durable metrics projection. It delegates every new run to
`alphaapollo.workflows.main.run_workflow`; it is not another Workflow engine.

The superseded plural `runtimes/` and `workflows/` packages, plus the old
solver/session loop, have been removed. There is no legacy compatibility import
surface: use the singular `reasoning.runtime`, `reasoning.verification`, and
`alphaapollo.workflows` packages.
