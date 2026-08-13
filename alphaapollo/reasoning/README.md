# Reasoning

The refactored surface is split into two focused packages:

- `runtime/`: the batch-first Generation-to-Environment loop and complete
  per-task trajectories;
- `verification/`: one shared batch interface for agent-backed and deterministic
  verification.

Workflow topology, prepared-input loading, persistence, and resource composition
live in `alphaapollo.workflows`. Reasoning does not import that package and does
not depend on Torch, Ray, TensorDict, DataProto, or trainer state.

The pre-refactor evaluation/reporting consumers remain available while their
durable trajectory and scoring projections are migrated separately. They are
not part of the new Runtime or WorkflowExecutor contracts and are not re-exported
from the canonical top-level Reasoning namespace.
