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
  └── migrate/evolving
```

These are the only owner branches invited in the current publish cycle. Do not
create Tools or Sandbox/Workspace migration branches until ownership and scope
are approved in a later decision.

| Branch/area | Responsible people | Review/coordination |
|---|---|---|
| `integrate/reasoning` | Chentao is Part I line lead; Jinbo and Shiyang implement; Jinbo owns the PR | Chentao reviews the logic; Weikai and Chentao give final review |
| `migrate/learning` | Xiao coordinates; Xiangyu and Jiang own post-training, Tangyu pre-training, Zongze text optimization | Xiao co-signs shared Learning interfaces; Schema changes also require Jinbo and affected-consumer review |
| `migrate/evolving` | Xuan coordinates; Tian and Yicheng own multi-agent orchestration, Jiang memory | Xuan co-signs the Evolving boundary; Schema changes also require Jinbo and affected-consumer review |
| Tools, future cycle | Weikai and Jiaxuan; Jiaxuan owns the PR | Weikai leads the lower layer and reviews security; Weikai and Chentao give final review |
| Sandbox/Workspace, future cycle | Ruiqiu and Yiming; Yiming owns the PR | Ruiqiu and Chentao review; Weikai reviews the tool↔sandbox/security seam |

These names are copied from `hjb_docs/initial_plan.md`. Learning and Evolving
do not yet have a per-branch PR author/reviewer sequence as specific as Groups
0–2; Xiao and Xuan must confirm that detail before those branches open.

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
| text generation | `GenerationBackend` | keep prompts/routing/retry policy in owner package |
| inference capture | `InferenceRecorder`, `CapturePolicy` | wrap rollout boundary and inspect dispositions |
| DataProto restore | `learning.adapters.DataProtoAdapter` | extend algorithm-specific field mapping inside Learning |
| environment lifecycle | `Env` | keep manager/reward policy outside Common |
| large payloads | `ArtifactStore` | store bytes and retain `ArtifactRef` |
| event write | `TrajectorySink` | own event meaning, not JSONL mechanics |
| event read/filter | `TrajectoryReader`, `TrajectoryQuery` | consume ordered events; do not parse JSONL privately |

If an existing contract is insufficient, propose the smallest additive change
and name every affected consumer. Do not create a parallel schema privately.

### 3.1 Where to import from

Use this rule consistently:

```text
data shape / serialized contract       → alphaapollo.schema
policy-free operation / persistence    → alphaapollo.common.*
verl/DataProto runtime conversion      → alphaapollo.learning.adapters
concrete construction and wiring       → alphaapollo.workflows
```

Canonical imports:

```python
# Stable data contracts
from alphaapollo.schema import (
    ArtifactRef,
    CapturePolicy,
    CapturePreset,
    ProblemSpec,
    TrajectoryEvent,
)

# Shared mechanisms
from alphaapollo.common.environment import Env
from alphaapollo.common.execution import ArtifactStore
from alphaapollo.common.generation import (
    GenerationBackend,
    InferenceRecorder,
    OpenAICompatibleBackend,
)
from alphaapollo.common.trajectory import (
    TrajectoryReader,
    TrajectorySink,
    TrajectoryStore,
)

# Learning-owned runtime bridge
from alphaapollo.learning.adapters import DataProtoAdapter
```

Do not import private implementation files such as
`alphaapollo.common.trajectory.store` from product code when the public package
exports the symbol. Do not import a concrete store/backend when a product module
only needs the corresponding protocol.

### 3.2 Composition rule

Concrete objects are constructed once in a Workflow or application entry point:

```python
from pathlib import Path

from alphaapollo.common.execution import ArtifactStore
from alphaapollo.common.generation import InferenceRecorder
from alphaapollo.common.trajectory import TrajectoryStore
from alphaapollo.schema import CapturePolicy, CapturePreset

run_dir = Path("run")
artifacts = ArtifactStore(run_dir / "artifacts")
with TrajectoryStore(
    jsonl_path=run_dir / "trajectory.jsonl",
    artifacts=artifacts,
) as trajectory:
    recorder = InferenceRecorder(
        artifacts,
        CapturePolicy(preset=CapturePreset.TRAINING),
    )
    # Workflows inject trajectory and recorder into product code here.
```

The Workflow injects these into product modules. Reasoning should normally type
its dependency as `GenerationBackend` and `TrajectorySink`; Learning should
normally type readers as `TrajectoryReader`. This lets storage/backends change
without rewriting algorithms.

### 3.3 Standard three-plane write path

The normal sequence is:

```text
1. create Schema records for compact semantic facts
2. put large/token/tensor content into ArtifactStore
3. retain returned ArtifactRef in an InferenceCaptureRecord/TrajectoryEvent
4. append the event through TrajectorySink
5. Learning resolves the manifest and restores DataProto through its adapter
```

For text generation, the owner calls a `GenerationBackend`, captures the
normalized request/response with `InferenceRecorder`, and links the returned
manifest reference from a trajectory event. For vLLM, the Learning wrapper uses
`InferenceRecorder.run_rollout_and_capture` around the actual rollout call so
pre-mutation input, output tensors, and B-to-B*n row mapping are retained.
Provider-specific response metadata belongs in
`InferenceCaptureInput.backend_metadata`, where each key receives its own
capture disposition; it is not nested under the normalized semantic response.

Do not embed long completions, tool output, files, or tensor lists directly in
JSONL. Do not use DataProto pickle files as the only durable record.

### 3.4 Changing a shared contract

When a group needs a new persistent field:

1. show its producer, every consumer, and why existing `payload` or
   `ArtifactRef` is insufficient;
2. make the change additive when possible;
3. update the Pydantic model and generated JSON Schema snapshot together;
4. add old-record and new-record round-trip tests;
5. obtain Schema owner and affected-consumer review before merging;
6. make every open owner branch rebase onto the canonical contract commit.

Groups must not create their own incompatible `TrajectoryEvent`, ArtifactRef,
or DataProto persistence format under a product directory.

## 4. Tasks by group

### Reasoning

Target: `alphaapollo/reasoning/`.

Line lead: Chentao. Jinbo and Shiyang implement the loop and verifier logic;
Jinbo owns the PR; Chentao reviews the logic; Weikai and Chentao perform final
review. Verifier package placement remains an Architecture OPEN decision: this
draft keeps policy in Reasoning, while reusable mechanisms may enter Common
only if the three lines agree they are genuinely shared and policy-free.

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

Line lead: Xiao. Subarea owners from the plan are Xiangyu and Jiang for
post-training, Tangyu for pre-training/new architectures, and Zongze for
text-based optimization. Xiao coordinates the shared DataProto/rollout boundary
and co-signs changes to the Group 0 capture contract.

1. Port the selected verl DataProto/runtime, vLLM/SGLang rollout, reward,
   advantage, and trainer code from an approved source revision.
2. Keep torch, verl, Ray, vLLM, and SGLang imports within Learning adapters and
   workers.
3. Wrap generation with `InferenceRecorder.run_rollout_and_capture` so inputs
   are saved before vLLM mutates them.
4. Supply the concrete output-to-input mapping for `n > 1`.
5. Normalize only reviewed raw vLLM fields; never pickle RequestOutput objects.
6. Reuse or extend `DataProtoAdapter`; document every tensor/non-tensor/meta
   field, dtype, shape, producer, consumer, and required state.
7. Define the later revision writer for rewards/advantages if retained data must
   be replayable.
8. Add CPU adapter tests and owner-controlled GPU/runtime evidence.

The pinned compatibility baseline is AlphaApollo v2 commit
`cb17ca2e2e0878ba3f968993ee3d31d44ef69b8d`. Preserve these meanings unless an
explicit reviewed migration changes them:

- input `input_ids` is prompt-only;
- output `input_ids` is the full prompt-plus-response sequence;
- `rollout_log_probs == -1` marks padding and must be masked by Learning using
  the response/attention masks.

Learning may change its runtime adapter but must retain compatibility with the
durable inference manifest or provide a versioned migration.

### Evolving

Target: `alphaapollo/evolving/`.

Line lead: Xuan. Tian and Yicheng own the multi-agent orchestrator; Jiang owns
the memory interface and implementation.

1. Reuse GenerationBackend, Env, TrajectorySink, ArtifactStore, and stable
   Schema records.
2. Keep skill selection, mutation/evolution operators, memory, and multi-agent
   policy inside Evolving.
3. Add Schema fields only for demonstrated cross-module or durable use cases.

### Tools and execution (future, not an invited branch)

Target: `alphaapollo/common/execution/tools/`. Owners are Weikai and Jiaxuan;
Weikai leads the lower layer and reviews the security boundary, Jiaxuan owns the
PR, and Weikai and Chentao perform final review. Implementation remains outside
this publish cycle even though the owner is now known.

1. Separate ToolSpec/registration, parsing, execution, and persistence.
2. Reuse `ToolCallRecord`, ArtifactStore, and ArtifactRef.
3. Store large stdout/stderr/files as artifacts and compact normalized facts in
   trajectory.
4. Keep prompts, verifier policy, environment policy, and benchmark behavior
   outside Common.
5. Use a typed ToolRegistry, not a universal component registry.

### Sandbox and workspace (future, not an invited branch)

Target: `alphaapollo/common/execution/{sandbox,workspace}/`. Owners are Ruiqiu
and Yiming, including security-boundary implementation; Yiming owns the PR,
Ruiqiu and Chentao perform final review, and Weikai reviews the tool↔sandbox
seam and security boundary. Implementation remains outside this publish cycle.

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

For this publish cycle there is no separate Workflows branch. The minimum
Branch=1 composition needed by propose → evaluate → revise lands in
`integrate/reasoning`. Assigning it to Jinbo and Shiyang is a current RFC
inference from Group 1's `eval/solve.py` integration responsibility, not a
verbatim `initial_plan.md` assignment, and requires Architecture review.
Learning-specific entry points land with their owning Learning subteam under
Xiao's coordination. Terminal UI remains HOLD; the plan lists Yiming for
trajectory HTML/TUI exploration but does not assign an active Group 3 owner.

## 5. Source reference map

Use exact commit/path evidence in the PR. Current reference points are:

| Capability | Historical source | Target |
|---|---|---|
| Environment | v2 `cb17ca2e2e0878ba3f968993ee3d31d44ef69b8d` `alphaapollo/core/environments/.../core.py` | `common/environment` |
| Text-generation transport | v3 `core/generation/api_generation.py`, Reasoning session LLM | `common/generation` |
| DataProto/vLLM | v2 `cb17ca2e2e0878ba3f968993ee3d31d44ef69b8d` `core/generation/verl/protocol.py` and rollout workers | `learning` + existing capture seam |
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
- [ ] Ruff, Python 3.10/3.13 tests, schema snapshots, compile, and wheel-resource
      CI checks pass; after first publication an administrator has configured
      them as required branch checks;
- [ ] human reviewers approved OPEN interface decisions.
