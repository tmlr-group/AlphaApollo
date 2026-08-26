# AlphaApollo Group Migration and Merge Guide

Read [ARCHITECTURE.md](ARCHITECTURE.md) first. This document is the only guide
for moving owner code into the clean architecture branch.

## 1. What Group 0 provides

Group 0 provides:

- the clean target tree and dependency direction;
- the minimum component-owned schema and Common contracts already implemented on
  `refactor/architecture-vnext`;
- the source-capability → target-directory map below;
- shared-contract review rules and PR acceptance gates.

Group 0 does **not** rebase, cherry-pick, split, or port another group's branch.
Each roadmap owner chooses how to move its implementation and remains
responsible for behavior, compatibility, tests, and review evidence.

PR #134 is the clean-foundation cutover selected on 2026-07-21. No downstream
consumer currently depends on `main`, and `main` need not remain continuously
runnable during this stage. After Group 0 publishes the reviewed remediation
commit, links it from #100/#134, and confirms CI, the foundation may merge to
`main`; owners then target that canonical commit. Until then, owners continue
their existing roadmap work and should not change bases early.

There are no prescribed branch names such as `integrate/reasoning` or
`migrate/learning`. The roadmap issue is the source of truth for owner, source
branch, milestones, and review flow. An owner may retain its existing
development and group-integration branches. The PR presented to the clean
target must nevertheless contain only the capability migrated into the target
tree; it must not restore unrelated legacy directories.

### 1.1 Roadmap and source-branch snapshot

This table is a navigation aid as of 2026-07-17, not a new branch plan. If it
differs from an issue, the issue wins and the owner updates this table in the
same migration PR.

| Roadmap | Current source branch or PR base | Clean target | Responsible people |
|---|---|---|---|
| #100 Architecture | `w0/arch-gate-and-verifier-protocol`; clean foundation is `refactor/architecture-vnext` | policy-free `common/`, component contracts, package skeleton and gates | Jinbo → Weikai → Chentao |
| #109 Reasoning control core | `w0/arch-gate-and-verifier-protocol`, `w1/reasoning-group1-loop` | `alphaapollo/reasoning/`; minimum composition in `alphaapollo/workflows/` | Chentao lead; Jinbo and Shiyang implement |
| #108 Tools | roadmap defines the capability; owner branch remains issue-owned | `alphaapollo/common/execution/tools/` | Weikai and Jiaxuan |
| #102 Sandbox/Workspace | `feat/podman-sandbox` currently targets the Phase 03–05 line | `alphaapollo/common/execution/sandbox/` and `workspace/` | Ruiqiu and Yiming; Weikai reviews the execution seam |
| #107, #110–#113 Learning work | shared base `branch/learning/file_example`; active children include `learning/rewardflow/environments`, `learning/text-opt`, `learning/codapo`, and `learning/dpo` | `alphaapollo/learning/` plus feature-owned entry points in `workflows/` | Xiao coordinates; subarea owners follow their issues |
| #115, #116, #119 Learning proposals | branch is not yet fixed in the issue snapshot | `alphaapollo/learning/`; request affected component-contract changes separately | roadmap owner named in each issue |
| #106 Evolving framework | `feat/multi-agent-m0-m2` and issue-defined milestone branches | `alphaapollo/evolving/orchestrator/` and related Evolving-owned modules | Xuan; Tian and Yicheng implement orchestration |
| #121 Evolving memory | `feat/shared-working-memory` | `alphaapollo/evolving/memory/` | Jiang, coordinated by Xuan |
| #123 Evolving plan modes | based on the #106 framework branch in its roadmap | `alphaapollo/evolving/orchestrator/` | Tian; Xuan reviews |

Open review/finding issues such as #82 and #96–#98 remain evidence for their
own legacy phase; they do not define new target packages.

### 1.2 Can an existing branch directly target the clean branch?

Only when its PR diff is already limited to the clean target paths and does not
reintroduce files deliberately absent from the skeleton. The current roadmap
branches were created before the clean skeleton and often contain legacy trees,
so changing only the GitHub PR base is generally insufficient. The owner decides
the Git operation used to prepare a clean PR; Group 0 reviews the resulting diff,
not the owner's branch-rewrite procedure.

## 2. Migration rule

Migrate one capability, not an old directory:

1. confirm the target path and owner;
2. identify the exact v2/v3/Phase source commit and files;
3. reuse the smallest existing component/Common contract;
4. let the capability owner adapt the implementation behind that seam;
5. include only the migrated capability and its tests in the clean-target PR;
6. demonstrate that public behavior and dependency rules still pass.

Compatibility shims, capability migration, and cleanup remain separate commits
or PRs so each can be reviewed or reverted. Legacy cleanup on an old development
branch is the owner's concern; the clean target already excludes those trees.

Do not copy v2 `core/`, cherry-pick Phase 03–05 wholesale, or move policy into
Common merely to make imports pass.

### 2.1 Capability placement reference

Owners may choose internal filenames, but these package boundaries are fixed
until Architecture review changes them:

| Capability being migrated | Destination | Boundary rule |
|---|---|---|
| propose/evaluate/revise orchestration, Solver, Verifier policy, sessions and termination | `alphaapollo/reasoning/` | Reasoning decides what/when; it imports Common protocols rather than Podman, provider, or storage internals |
| minimum runnable composition and user/batch entry functions | `alphaapollo/workflows/` | constructs and injects implementations; product and Common packages never import Workflows |
| Tool parsing, catalog, adapters and policy-free execution mechanics | `alphaapollo/common/execution/tools/` | tool schemas stay canonical here and are never duplicated into prompt text |
| shared prompt resources and strict rendering | `alphaapollo/common/prompts/` | consumers select prompts and retain solve, verifier, reward and termination policy |
| Sandbox lifecycle and isolation | `alphaapollo/common/execution/sandbox/` | no benchmark, reward, or solve policy |
| workspace materialization, snapshot/fork/restore mechanics | `alphaapollo/common/execution/workspace/` | content and visibility policy are selected by Reasoning/Evolving |
| content-addressed large-object storage | existing `alphaapollo/common/execution/artifact_store.py` | extend the existing public seam; do not introduce a second artifact store |
| model-generation transports | existing text contract under `alphaapollo/common/generation/`; provider-neutral VLA contract under `alphaapollo/common/generation/vla/` | text and VLA are parallel contracts; benchmark conversion, routing, retry, and execution policy remain with their owners |
| append/replay/filter trajectory persistence | existing `alphaapollo/common/trajectory/` | event meaning belongs to producers; storage stays policy-free |
| DataProto, verl, vLLM/SGLang rollout, rewards, trainer and Learning algorithms | `alphaapollo/learning/` | heavy imports and training semantics remain inside Learning |
| Learning-owned environments and data preparation | an owner-reviewed subtree under `alphaapollo/learning/` | reuse `common.environment.Env`; do not restore top-level legacy `core/` |
| multi-agent orchestration, plan modes and agent policy | `alphaapollo/evolving/orchestrator/` | reuse Reasoning/Common interfaces; do not restore a second top-level framework core |
| working/persistent memory and blackboard policy | `alphaapollo/evolving/memory/` | new persistent cross-line records require owner and consumer review |
| L2E evolving-round production | owner-chosen harness subtree under `alphaapollo/evolving/` | emit backend-neutral component/Trajectory records; never import Learning |
| L2E harvest, Triplet conversion, datasets and training | owner-chosen subtree under `alphaapollo/learning/` | read Evolving records through shared contracts; never import Evolving implementation |
| serialized component records | each owner's `schemas.py` | additive change only, reviewed by the component owner and every affected consumer |
| pinned external dependency or vendored upstream code | `third_party/` only | separate dependency PR; Architecture plus affected product owner review; `third_party/verl` remains read-only unless an explicit project-level decision changes that invariant |

If a roadmap capability does not fit one destination, the owner raises one
small Architecture question before moving code. Group 0 answers the boundary;
the owner still performs the migration.

## 3. Contracts every group should reuse

| Need | Reuse | Owner responsibility |
|---|---|---|
| persistent records | owning component's public `schemas.py` exports | request additive fields with affected-consumer review |
| text generation | `GenerationBackend` | keep prompts/routing/retry policy in owner package |
| raw VLA inference | `generation.vla.VLAPolicy` | keep benchmark observation/action conversion and execution outside the transport |
| inference capture record | `learning.adapters.schemas.InferenceCaptureRecord` | a future producer must atomically write artifacts/manifests and dispositions; no production recorder is currently wired |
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
data shape / serialized contract       → owning component's schemas
policy-free operation / persistence    → alphaapollo.common.*
verl/DataProto runtime conversion      → alphaapollo.learning.adapters
concrete construction and wiring       → alphaapollo.workflows
```

Canonical imports:

```python
# Stable component contracts
from alphaapollo.common.artifacts.schemas import ArtifactRef
from alphaapollo.common.execution.tools.schemas import ToolCallRecord
from alphaapollo.common.trajectory.schemas import TrajectoryEvent
from alphaapollo.learning.adapters.schemas import InferenceCaptureRecord

# Shared mechanisms
from alphaapollo.common.environment import Env
from alphaapollo.common.execution import ArtifactStore
from alphaapollo.common.generation import (
    GenerationBackend,
    OpenAICompatibleGenerationBackend,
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
from alphaapollo.common.trajectory import TrajectoryStore

run_dir = Path("run")
artifacts = ArtifactStore(run_dir / "artifacts")
with TrajectoryStore(
    jsonl_path=run_dir / "trajectory.jsonl",
    artifacts=artifacts,
) as trajectory:
    # Workflows inject the store into product code here.
    pass
```

The Workflow injects these into product modules. Reasoning should normally type
its dependency as `GenerationBackend` and `TrajectorySink`; Learning should
normally type readers as `TrajectoryReader`. This lets storage/backends change
without rewriting algorithms.

### 3.3 Standard three-plane write path

The normal sequence is:

```text
1. create owner-component records for compact semantic facts
2. put large/token/tensor content into ArtifactStore
3. retain returned ArtifactRef in an InferenceCaptureRecord/TrajectoryEvent
4. append the event through TrajectorySink
5. Learning resolves the manifest and restores DataProto through its adapter
```

The current repository implements `InferenceCaptureRecord` validation and
`DataProtoAdapter.restore`, but not a production capture writer. A future text
generation or vLLM owner must persist pre-mutation input, output tensors, and an
explicit B-to-B*n row mapping, then link the resulting manifest reference from
a trajectory event. Provider metadata needs field-level disposition and secret
redaction in that producer; the record model alone does not provide those
behaviors.

Do not embed long completions, tool output, files, or tensor lists directly in
JSONL. Do not use DataProto pickle files as the only durable record.

### 3.4 Changing a shared contract

When a group needs a new persistent field:

1. show its producer, every consumer, and why existing `payload` or
   `ArtifactRef` is insufficient;
2. make the change additive when possible;
3. update the Pydantic model and generated JSON Schema snapshot together;
4. add old-record and new-record round-trip tests;
5. obtain the component owner and affected-consumer review before merging;
6. require every affected owner PR to contain the canonical contract commit,
   without prescribing how the owner updates its branch.

Groups must not create their own incompatible `TrajectoryEvent`, ArtifactRef,
or DataProto persistence format under a product directory.

## 4. Boundary constraints by group

Roadmap issues define milestones and implementation tasks. This section only
states where code may land and what it must not depend on; it is not a second
work plan.

### Reasoning

Target: `alphaapollo/reasoning/`.

Line lead: Chentao. Jinbo and Shiyang implement the loop and verifier logic;
Jinbo owns the PR; Chentao reviews the logic; Weikai and Chentao perform final
review. Verifier package placement remains an Architecture OPEN decision: this
draft keeps policy in Reasoning, while reusable mechanisms may enter Common
only if the three lines agree they are genuinely shared and policy-free.

Reasoning owns prompt selection, iteration/stop policy, workspace visibility,
Verifier composition, and semantic lifecycle events. Shared prompt resources and
policy-free rendering live in Common. Reasoning uses its current `AgentTask`,
`AgentResult`, `VerificationRequest`, and `VerificationResult` contracts plus
the shared Generation, Trajectory, Artifact, and execution seams. It must not
expose DataProto in its interface, construct provider/storage internals, or
place policy in Common. Agent and Verifier execution remain isolated.

### Learning

Target: `alphaapollo/learning/`.

Line lead: Xiao. Subarea owners from the plan are Xiangyu and Jiang for
post-training, Tangyu for pre-training/new architectures, and Zongze for
text-based optimization. Xiao coordinates the shared DataProto/rollout boundary
and co-signs changes to the Group 0 capture contract.

Torch, verl, Ray, vLLM, and SGLang imports stay inside Learning adapters and
workers. Learning owns DataProto/runtime semantics, output-to-input mapping,
post-rollout rewards/advantages, and runtime evidence. It reuses the durable
capture format, never treats pickle or provider RequestOutput objects as the
only record, and proposes reviewed additive contracts when retained training
data exceeds the current manifest.

The pinned compatibility baseline is AlphaApollo v2 commit
`cb17ca2e2e0878ba3f968993ee3d31d44ef69b8d`. Preserve these meanings unless an
explicit reviewed migration changes them:

- input `input_ids` is prompt-only;
- output `input_ids` is the full prompt-plus-response sequence;
- when a Learning-owned profile captures `rollout_log_probs`, `-1` marks
  padding and must be masked by Learning using the response/attention masks;
- `rollout_log_probs` is the inference engine's sampling-time value, never a
  trainer-side recomputation of `old_log_probs`;
- output-to-input mapping is restored separately by default; consumers that
  need it in the tensor batch opt into the reserved
  `__alphaapollo_output_to_input__` name, with collision rejection.

Learning may change its runtime adapter but must retain compatibility with the
durable inference manifest or provide a versioned migration.

### Evolving

Target: `alphaapollo/evolving/`.

Line lead: Xuan. Tian and Yicheng own the multi-agent orchestrator; Jiang owns
the memory interface and implementation.

Evolving reuses Generation, Environment, Trajectory, Artifact, and component seams.
Skill selection, mutation/evolution operators, multi-agent coordination, and
memory policy stay inside Evolving. Cross-line exchange occurs through shared
records, not imports of Learning or Reasoning implementations.

### Tools and execution

Target: `alphaapollo/common/execution/tools/`. Owners are Weikai and Jiaxuan;
Weikai leads the lower layer and reviews the security boundary, Jiaxuan owns the
PR, and Weikai and Chentao perform final review. Migration is tracked by #108
and performed by its owners.

Common may contain typed Tool specification/registration, parsing, policy-free
execution, and persistence mechanisms. It reuses ToolCallRecord and the existing
ArtifactStore. Prompts, Verifier/environment policy, and benchmark behavior stay
outside Common; a ToolRegistry must not become a universal component registry.

### Sandbox and workspace

Target: `alphaapollo/common/execution/{sandbox,workspace}/`. Owners are Ruiqiu
and Yiming, including security-boundary implementation; Yiming owns the PR,
Ruiqiu and Chentao perform final review, and Weikai reviews the tool↔sandbox
seam and security boundary. Migration is tracked by #102/#108 and performed by
its owners.

Common owns lifecycle, isolation, materialization, snapshot/fork/restore, and
cleanup mechanisms. Reasoning/Evolving select content and visibility. Solver and
Verifier use separate sessions, and durable snapshots/evidence reuse the
existing ArtifactStore.

### Workflows

Target: `alphaapollo/workflows/`.

Workflows constructs stores and backends, registers concrete components, injects
them into product lines, and exposes user/batch entry points. Lower packages do
not import Workflows.

For this publish cycle there is no separate Workflows branch. The minimum
Branch=1 composition needed by propose → evaluate → revise lands in
the owner-prepared #109 Reasoning PR. Assigning it to Jinbo and Shiyang is a
current Architecture proposal from Group 1's `eval/solve.py` integration
responsibility and requires the reviewers named in Issues #100/#109 to approve it.
Learning-specific entry points land with their owning Learning subteam under
Xiao's coordination. Terminal UI remains HOLD; the plan lists Yiming for
trajectory HTML/TUI exploration but does not assign an active Group 3 owner.

## 5. Source reference map

The following sources are the only pinned historical inputs used by this
foundation. A migration PR must name the repository, full commit, and exact
source paths; phrases such as "from Phase 03–05" are insufficient.

| Source | Repository | Full commit | Use |
|---|---|---|---|
| v3 Phase 03–05 | `https://github.com/tmlr-group/AlphaApollo` | `5fe306d062fbeb00ec9bb928710244fe4c4b97f2` | capability behavior and old package/schema inventory |
| clean architecture base | `https://github.com/tmlr-group/AlphaApollo` | `a3567d83fbd74c7cd994babf745552a1e361229c` | Git parent of the clean-foundation branch |
| v2 runtime/environment reference | `https://github.com/tmlr-group/AlphaApollo-v2-dev` | `cb17ca2e2e0878ba3f968993ee3d31d44ef69b8d` | DataProto and environment contracts |
| pinned upstream verl | `https://github.com/verl-project/verl` | `74cebc50d424d91a0de967291cf070907c05a47b` | read-only `third_party/verl` gitlink |

Use exact commit/path evidence in the PR. Current reference points are:

| Capability | Historical source | Target |
|---|---|---|
| Environment lifecycle contract | v2 `cb17ca2e2e0878ba3f968993ee3d31d44ef69b8d` `alphaapollo/core/environments/.../core.py` | existing `common/environment` |
| Concrete task/training environment | owner roadmap source | owning product package; reuse `common.environment.Env` |
| Text-generation transport | v3 `5fe306d...` `alphaapollo/core/generation/api_generation.py`, `alphaapollo/reasoning/session_llm.py` | `common/generation` |
| DataProto/vLLM | v2 `cb17ca2e2e0878ba3f968993ee3d31d44ef69b8d` `core/generation/verl/protocol.py` and rollout workers | `learning` + existing capture seam |
| Artifact/Trajectory | v3 `5fe306d...` `alphaapollo/execution/artifact_store.py`, `alphaapollo/trajectory/store.py` | implemented Common stores |
| Reasoning/Verifier | v3 `5fe306d...` `alphaapollo/reasoning/loop.py`, `alphaapollo/reasoning/session_llm.py` | `reasoning` |
| Tools | v3 `5fe306d...` `alphaapollo/execution/tool_registry.py` | owner-reviewed `common/execution/tools` |
| Sandbox/workspace | v3 `5fe306d...` `alphaapollo/execution/sandbox_manager.py`, `alphaapollo/execution/verifier_workspace.py` | owner-reviewed Common targets |

Pin the full commit in the PR; branch names such as `main` or `phase3-5` alone
are not reproducible evidence.

### 5.1 Phase 03–05 schema disposition

The clean branch is a deliberate Schema reduction and replacement, not a
directory-only refactor. This table records the disposition of the public
families exported at v3 commit `5fe306d...`.

| Historical family | Disposition | Canonical destination / compatibility rule |
|---|---|---|
| `TrajectoryEventType`, `TrajectoryEvent`, `TrajectoryRef` | retained | `alphaapollo.common.trajectory.schemas`; changes require the adjacent snapshot review |
| `CostProgressRecord`, `ToolCallRecord` | retained | `alphaapollo.common.execution.tools.schemas` |
| `Artifact`, `ArtifactRef`, `ProvenanceRef`, `ArrayArtifact` | retained | `alphaapollo.common.artifacts.schemas`; artifact occurrence metadata remains on `ArtifactRef` |
| `InferenceCaptureRecord` and array/disposition records | retained for the Learning restore adapter | `alphaapollo.learning.adapters.schemas`; Learning owns required-field profiles and DataProto restore |
| `CapturePolicy`, `CapturePreset` | retired | no production capture writer consumes them; a future writer should introduce only the policy its actual integration requires |
| `ProblemSpec`, `ProblemView`, `CandidateSubmission`, `VerificationReport`, `SolutionPackage` | retired | current Runtime, Verification, and Workflow packages own their semantic records |
| `Domain`, `Verdict`, `VerifierComposition`, `VerifierLayer`, `VerifierGraphConfig`, `VerifierResult`, `VoteSummary` | retired | current owners use their local enums/config/results rather than a global bus |
| ephemeral application session state | excluded from persistent component schemas | only proven cross-component persistent projections may be added |
| `ProgramNode`, `Edge`, `ProgramGraph`, `BranchState` | deferred | multi-branch/scheduler policy is outside the first single-branch slice |
| `Checkpoint` | deferred | checkpoint/global resume is outside this phase |
| `ComponentSpec`, `ToolSpec`, `VerifierSpec`, `AgentSpec`, `RouterSpec` | retired from universal bus | use small owner-specific Protocol/registry seams; do not restore a universal component registry |
| `MemoryContext`, `MemorySpec`, `Skill`, `SkillSpec` | moved to owner design | Evolving owns memory/skill policy and proposes additive records when a real consumer exists |
| `BenchmarkAdapterSpec`, `EnvironmentSpec` | moved to owner design | adapters live with their product line; Common owns only policy-free mechanisms |
| `LifecycleEvent`, `EventRegistry`, `Veto`, `Patch`, `Override`, `LIFECYCLE_EMITS_TRAJECTORY` | retired/deferred | no generic lifecycle registry in the first slice; product lines emit shared `TrajectoryEvent` records |
| Phase snapshot datasets under historical `schema/snapshots/` | relocated/deferred | dataset/eval owners provide versioned fixtures outside component contract packages |

An owner that still consumes a retired symbol must add a compatibility adapter
in its bounded migration PR or propose an additive shared contract with a real
producer, consumer, owner and contract test. Silent restoration to `common` is
not allowed.

## 6. Commit and PR shape

A migration PR should normally contain these reviewable commits:

```text
1. contract/adapter or compatibility shim
2. migrated implementation for one capability
3. first consumer migration
4. tests and documentation/map update
```

The owner chooses its branch and commit mechanics. Group 0 evaluates only the
submitted migration diff and the evidence below.

Every PR description must state:

- source commit and exact source paths;
- roadmap issue and existing development/integration branch used as source;
- target paths and owner;
- behavior moved and deliberately left behind;
- reused contracts and any additive component-schema change;
- dependency/import evidence;
- compatibility and rollback plan;
- unit, regression, E2E, and applicable GPU commands/results;
- unresolved OPEN/deferred decisions.

The PR base is the published clean foundation (`main` after PR #134 merges).
Before opening it, the
owner must inspect the complete base-to-head diff and remove unrelated legacy
paths. A direct PR from an old roadmap branch is acceptable only if it already
passes these same gates; changing the PR base alone does not waive them.

## 7. Merge order

Recommended order:

```text
review and merge the initial foundation baseline
        ↓
owners submit bounded capability PRs independently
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

Independent owner PRs may run in parallel, but shared component/Common contract
changes land first and every affected owner updates its PR onto that canonical
commit. If two PRs propose the same contract, the semantic owner
coordinates one meaning rather than resolving incompatible definitions during
a Git conflict. Group 0 reviews and merges the shared contract; each product
owner updates its own migration.

## 8. Acceptance checklist

Before merge, confirm:

- [ ] target path and semantic owner are approved;
- [ ] PR links its roadmap issue with `Refs #NNN` or the issue's approved close
      wording and names the pinned source branch/commit;
- [ ] PR is based on the published clean foundation target;
- [ ] the complete base-to-head diff contains only the declared capability,
      target paths, tests, and relevant owner design/evidence documents;
- [ ] no intentionally absent legacy path such as `alphaapollo/core/`,
      top-level `trainer/`, `session/`, `eval/`, `verifiers/`, or
      `multi_agent/` is restored; capabilities move under the target packages;
- [ ] product PRs do not restore a global `alphaapollo/schema/` package or add
      parallel Common contracts; required shared-contract changes land with
      their component owner and affected-consumer review;
- [ ] Common/product dependency direction still passes;
- [ ] no entire legacy package was copied;
- [ ] no new universal registry or `common/core` appeared;
- [ ] persistent data uses existing component/Artifact/Trajectory contracts;
- [ ] large or tensor payloads are retained by reference, not embedded in JSONL;
- [ ] optional runtime imports remain lazy and owner-local;
- [ ] `third_party/verl` is unchanged; any other `third_party/` change is a
      separate pinned-dependency PR with Architecture and affected-owner review;
- [ ] compatibility, failure paths, and cleanup are tested;
- [ ] GPU work, if any, followed server ownership and cleanup rules;
- [ ] owner-specific design/evidence docs do not redefine the package tree,
      shared contracts, or merge policy; changes to those decisions update
      these two canonical documents with Architecture review;
- [ ] Ruff, Python 3.10/3.13 tests, schema snapshots, compile, and wheel-resource
      CI checks pass; after first publication an administrator has configured
      them as required branch checks;
- [ ] human reviewers approved OPEN interface decisions.
