# Group Migration Guide

Every group migrates one bounded capability at a time.

## Branch flow

```text
refactor/architecture-vnext
  ├── migrate/execution-tools
  ├── migrate/sandbox-workspace
  ├── integrate/reasoning
  ├── migrate/learning
  └── migrate/evolving
```

Owner branches start from a reviewed foundation commit and target
`refactor/architecture-vnext`. Do not push directly to the integration branch.
After migration and end-to-end gates, the integration branch can target main.
The branch names above describe the intended flow, not authorization to start:
`execution-tools` and `sandbox-workspace` remain blocked until their RFC
ownership decisions close. Schema, ArtifactStore, and TrajectoryStore are
foundation contracts that owner branches consume rather than reimplement.

## Six-step migration

1. Claim the path in `OWNERSHIP.md` and approve the row in `MIGRATION-MAP.md`.
2. Define or reuse the smallest target contract.
3. Adapt the legacy implementation; do not copy an entire directory.
4. Migrate one consumer and test old/new paths together.
5. Migrate remaining consumers in small reviewable changes.
6. Remove the deprecated path in a later PR after all consumers are gone.

Compatibility shim introduction, consumer migration, and legacy deletion must
remain separate commits/PRs so they can be reverted safely.

## Implemented contracts to reuse

| Need | Import | Owner code must do |
|---|---|---|
| persistent records | `alphaapollo.schema` | reuse models; propose additive fields with snapshot update |
| model/API generation | `alphaapollo.common.generation.GenerationBackend` | inject backend; keep prompts/routing policy in owner package |
| complete inference capture | `InferenceRecorder`, `CapturePolicy` | call at rollout input/output boundary, store manifest ref in trajectory, inspect all dispositions |
| DataProto restore | `alphaapollo.learning.adapters.DataProtoAdapter` | extend field mapping if needed; keep verl/vLLM imports inside Learning |
| environment lifecycle | `alphaapollo.common.environment.Env` | implement concrete environment without moving manager/reward policy into Common |
| large payloads | `alphaapollo.common.execution.ArtifactStore` | call `put`, convert with `ref`, and persist the `ArtifactRef` |
| event write | `alphaapollo.common.trajectory.TrajectorySink` | emit semantic events owned by the product line |
| event read/filter | `TrajectoryReader`, `TrajectoryQuery` | consume ordered events; do not parse JSONL privately |
| local persistence | `TrajectoryStore` | inject configured paths; do not add product policy to the store |

## Tasks by group

### Reasoning

1. Use `ProblemSpec`, `CandidateSubmission`, `VerificationReport`, and
   `SolutionPackage` from `alphaapollo.schema`.
2. Inject `GenerationBackend`, `TrajectorySink`, and future Tool/Sandbox
   capabilities; do not construct provider clients or storage paths inside the
   reasoning loop.
3. Emit Problem, Candidate, Verifier, Revision, and Solution events. A revised
   candidate must set `parent_candidate_id`.
4. Put long prompts/completions/evidence into ArtifactStore and attach
   `ArtifactRef`; compact values may stay in the event payload.
5. Deliver one Branch=1 propose → fail → revise → pass → package test.

Reasoning owns prompt policy, workspace content/visibility, termination, and
event meaning. It does not own JSONL mechanics or DataProto.

### Learning

1. Consume events through
   `TrajectoryReader.export(TrajectoryQuery(training_eligible_only=True,
   exclude_contaminated=True))` when that filtering matches the Learning
   policy. Common defaults do not silently exclude contaminated records.
2. Resolve referenced retained content through an injected artifact reader when
   required; reject unresolved required references.
3. Reuse or extend the initial Learning-owned capture-record → DataProto adapter
   and document each field's source, placement, dtype/shape, batching, producer,
   and consumer.
4. Keep verl, torch, vLLM/SGLang rollout, reward, advantage, and trainer imports
   inside `alphaapollo.learning` or its backend adapters.
5. Add CPU adapter tests plus GPU/runtime evidence owned by Learning.

Learning must not change TrajectoryEvent into a trainer-specific container or
add the DataProto runtime class to Common/Schema. The stable capture manifest
may describe safe tensor artifacts without importing verl or torch.

### Tools and Execution

1. Reuse `ToolCallRecord`, `ArtifactRef`, and ArtifactStore.
2. Migrate ToolRequest/ToolExecutor/ToolRegistry only after ownership is
   confirmed; parsing, execution, and persistence remain separate steps.
3. Store large stdout/stderr/files as artifacts and keep a compact normalized
   record in trajectory.
4. Keep tool prompts, verifier policy, and benchmark-specific behavior outside
   Common mechanisms.

### Sandbox and Workspace

1. Implement lifecycle, isolation, materialization, snapshot, fork/restore, and
   cleanup behind owner-reviewed interfaces.
2. Reasoning decides what Solver/Verifier may see; Common only enforces the
   requested isolation. Solver and Verifier use separate sessions.
3. Persist snapshots/evidence through ArtifactStore instead of inventing a
   second blob format.

### Evolving

1. Reuse GenerationBackend, Env, TrajectorySink, ArtifactStore, and the stable
   schema records that match real needs.
2. Keep skill selection, memory policy, operators, and agent orchestration in
   `alphaapollo.evolving`.
3. Request additive Schema fields only with a serialized cross-line/persistence
   use case and affected-consumer review.

### Workflows

Workflows owns construction and configuration: create stores/backends, register
concrete components, inject them into product lines, and expose user/batch entry
points. Lower layers never import Workflows.

## Required PR evidence

- source ref and exact source paths;
- target paths and owner;
- behavior moved and behavior deliberately left behind;
- dependency-direction check;
- compatibility strategy;
- unit/regression/E2E commands and results;
- updated migration-map status;
- OPEN and deferred decisions.

## Prohibited shortcuts

- copying v2 `core/` into `common`;
- cherry-picking Phase 03–05 wholesale;
- moving `DataProto` into Common or Reasoning;
- placing prompts/reward/scheduler policy in Common;
- deleting legacy imports in the same step that introduces the new contract;
- adding unrelated experiment evidence or personal planning files.
