# AlphaApollo Group Migration and Merge Guide

Read [ARCHITECTURE.md](ARCHITECTURE.md) first. This document is the only guide
for moving owner code into the clean architecture branch.

## 1. Branch flow

After Architecture reviewers approve the foundation commit, each group creates
one bounded branch from `refactor/architecture-vnext`:

```text
refactor/architecture-vnext
  ├── integrate/reasoning
  ├── migrate/learning
  ├── migrate/evolving
  ├── migrate/execution-tools       # after owner confirmation
  └── migrate/sandbox-workspace     # after owner confirmation
```

Owner branches target `refactor/architecture-vnext`; nobody pushes directly to
the integration branch. After owner migrations and end-to-end gates, the
integration branch can target main.

## 2. Migration rule

Migrate one capability, not an old directory:

1. confirm the target path and owner;
2. identify the exact v2/v3/Phase source commit and files;
3. reuse the smallest existing Schema/Common contract;
4. adapt the legacy implementation behind that seam;
5. move one consumer and test old/new behavior;
6. move remaining consumers in small commits;
7. delete the legacy path only in a later PR.

Compatibility shim introduction, consumer migration, and old-code deletion
must be separate commits so each can be reviewed or reverted.

Do not copy v2 `core/`, cherry-pick Phase 03–05 wholesale, or move policy into
Common merely to make imports pass.

## 3. Contracts every group should reuse

| Need | Reuse | Owner responsibility |
|---|---|---|
| persistent records | `alphaapollo.schema` | request additive fields with affected-consumer review |
| model/API generation | `GenerationBackend` | keep prompts/routing/retry policy in owner package |
| inference capture | `InferenceRecorder`, `CapturePolicy` | wrap rollout boundary and inspect dispositions |
| DataProto restore | `learning.adapters.DataProtoAdapter` | extend algorithm-specific field mapping inside Learning |
| environment lifecycle | `Env` | keep manager/reward policy outside Common |
| large payloads | `ArtifactStore` | store bytes and retain `ArtifactRef` |
| event write | `TrajectorySink` | own event meaning, not JSONL mechanics |
| event read/filter | `TrajectoryReader`, `TrajectoryQuery` | consume ordered events; do not parse JSONL privately |

If an existing contract is insufficient, propose the smallest additive change
and name every affected consumer. Do not create a parallel schema privately.

## 4. Tasks by group

### Reasoning

Target: `alphaapollo/reasoning/`.

1. Use `ProblemSpec`, `CandidateSubmission`, `VerificationReport`, and
   `SolutionPackage`.
2. Inject Generation, Trajectory, Artifact, and future Tool/Sandbox seams.
3. Keep prompts, revise/stop policy, workspace visibility, and verifier
   composition inside Reasoning.
4. Use separate Solver and Verifier execution sessions.
5. Emit Problem, Proposal, Verification, Revision, and Solution events.
6. A revision sets `parent_candidate_id`.
7. Deliver Branch=1 propose → fail → revise → pass → package E2E coverage.

Reasoning must not construct provider clients/storage paths internally or make
DataProto part of the reasoning interface.

### Learning

Target: `alphaapollo/learning/`.

1. Port the selected verl DataProto/runtime, vLLM/SGLang rollout, reward,
   advantage, and trainer code from an approved source revision.
2. Keep torch, verl, Ray, vLLM, and SGLang imports within Learning adapters and
   workers.
3. Wrap generation with `run_rollout_and_capture` so inputs are saved before
   vLLM mutates them.
4. Supply the concrete output-to-input mapping for `n > 1`.
5. Normalize only reviewed raw vLLM fields; never pickle RequestOutput objects.
6. Reuse or extend `DataProtoAdapter`; document every tensor/non-tensor/meta
   field, dtype, shape, producer, consumer, and required state.
7. Define the later revision writer for rewards/advantages if retained data must
   be replayable.
8. Add CPU adapter tests and owner-controlled GPU/runtime evidence.

Learning may change its runtime adapter but must retain compatibility with the
durable inference manifest or provide a versioned migration.

### Evolving

Target: `alphaapollo/evolving/`.

1. Reuse GenerationBackend, Env, TrajectorySink, ArtifactStore, and stable
   Schema records.
2. Keep skill selection, mutation/evolution operators, memory, and multi-agent
   policy inside Evolving.
3. Add Schema fields only for demonstrated cross-module or durable use cases.

### Tools and execution

Target: `alphaapollo/common/execution/tools/` only after ownership is confirmed.

1. Separate ToolSpec/registration, parsing, execution, and persistence.
2. Reuse `ToolCallRecord`, ArtifactStore, and ArtifactRef.
3. Store large stdout/stderr/files as artifacts and compact normalized facts in
   trajectory.
4. Keep prompts, verifier policy, environment policy, and benchmark behavior
   outside Common.
5. Use a typed ToolRegistry, not a universal component registry.

### Sandbox and workspace

Target: `alphaapollo/common/execution/{sandbox,workspace}/` after ownership is
confirmed.

1. Implement lifecycle, isolation, materialization, snapshot, fork/restore, and
   cleanup behind a reviewed interface.
2. Common enforces requested isolation; Reasoning chooses content/visibility.
3. Solver and Verifier use separate sessions.
4. Store snapshots/evidence through ArtifactStore.

### Workflows

Target: `alphaapollo/workflows/`.

Workflows constructs stores and backends, registers concrete components, injects
them into product lines, and exposes user/batch entry points. Lower packages do
not import Workflows.

## 5. Source reference map

Use exact commit/path evidence in the PR. Current reference points are:

| Capability | Historical source | Target |
|---|---|---|
| Environment | v2 `alphaapollo/core/environments/.../core.py` | `common/environment` |
| API generation | v3 `core/generation/api_generation.py`, Reasoning session LLM | `common/generation` |
| DataProto/vLLM | v2 `core/generation/verl/protocol.py` and rollout workers | `learning` + existing capture seam |
| Artifact/Trajectory | Phase 03–05 execution/trajectory code | implemented Common stores |
| Reasoning/Verifier | v3/Phase reasoning, verifiers and sessions | `reasoning` |
| Tools | v3/Phase tool and execution registries | owner-reviewed `common/execution/tools` |
| Sandbox/workspace | v3/Phase execution and benchmark environments | owner-reviewed Common targets |

Pin the full commit in the PR; branch names such as `main` or `phase3-5` alone
are not reproducible evidence.

## 6. Commit and PR shape

A migration PR should normally contain these reviewable commits:

```text
1. contract/adapter or compatibility shim
2. migrated implementation for one capability
3. first consumer migration
4. tests and documentation/map update
```

Legacy deletion belongs in a later PR after every consumer has moved.

Every PR description must state:

- source commit and exact source paths;
- target paths and owner;
- behavior moved and deliberately left behind;
- reused contracts and any additive Schema change;
- dependency/import evidence;
- compatibility and rollback plan;
- unit, regression, E2E, and applicable GPU commands/results;
- unresolved OPEN/deferred decisions.

## 7. Merge order

Recommended order:

```text
review/freeze foundation boundaries
        ↓
merge small owner adapters independently
        ↓
merge Reasoning + execution dependencies needed by Branch=1
        ↓
merge minimal Learning rollout/capture integration
        ↓
run single-branch cross-module E2E
        ↓
merge Evolving and broader runtime capabilities
        ↓
remove legacy paths in separate cleanup PRs
```

Independent owner PRs may run in parallel, but shared Schema changes must land
first and be rebased by every affected PR. If two PRs change the same contract,
the Schema owner coordinates one canonical change rather than resolving two
different meanings during a Git conflict.

## 8. Acceptance checklist

Before merge, confirm:

- [ ] target path and semantic owner are approved;
- [ ] Common/product dependency direction still passes;
- [ ] no entire legacy package was copied;
- [ ] no new universal registry or `common/core` appeared;
- [ ] persistent data uses existing Schema/Artifact/Trajectory contracts;
- [ ] large or tensor payloads are retained by reference, not embedded in JSONL;
- [ ] optional runtime imports remain lazy and owner-local;
- [ ] compatibility, failure paths, and cleanup are tested;
- [ ] GPU work, if any, followed server ownership and cleanup rules;
- [ ] documentation changes are limited to these two canonical files;
- [ ] human reviewers approved OPEN interface decisions.

