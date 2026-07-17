# RFC-0 — AlphaApollo Clean Architecture and Migration Contracts

| Item | Value |
|---|---|
| Status | **REVIEW DRAFT — NOT FROZEN** |
| Draft owner | Jinbo / Architecture Group 0 |
| Required reviewers | Weikai, Chentao, and each affected module owner |
| Integration branch | `refactor/architecture-vnext` |
| Clean foundation | `bf31a41` |
| Historical sources | v2 `cb17ca2`; v3 Phase 03–05 `5fe306d`; main foundation source `a3567d8` |
| Last updated | 2026-07-17 |
| Related issue | [#100](https://github.com/tmlr-group/AlphaApollo/issues/100) |

This is the canonical RFC for the clean reconstruction branch. It supersedes
the earlier working copy `hjb_docs/ARCHITECTURE-RFC-REVIEW-DRAFT.md` when the
two disagree. Historical v2, Phase 03–05, and prototype code remain evidence
and migration sources; they are not silently restored into this branch.

The RFC separates three states:

- **IMPLEMENTED**: present and tested on the clean branch;
- **PROPOSED**: a reviewable boundary, not an importable API;
- **OPEN**: blocked on an owner or reviewer decision.

No PROPOSED or OPEN interface is frozen merely because it appears below.

---

## 1. Decision summary

The target dependency direction is:

```text
workflows → {reasoning | learning | evolving} → common
                                            ↘ stable schema
```

More precisely:

1. `common` provides policy-free mechanisms shared by real consumers.
2. product lines own algorithms, prompts, orchestration, and runtime policy.
3. `workflows` is the composition root; sibling product lines do not import
   one another's concrete implementations.
4. stable serialized cross-boundary records may enter `schema` after contract
   review; runtime convenience records stay with their owner.
5. each product group migrates its own implementation into this foundation.
   Group 0 does not bulk-copy old packages on their behalf.

The clean branch currently implements the minimum Group 0 foundation:

- `common/environment`: the minimal v2-compatible `init/step/close` contract;
- `common/generation`: backend-neutral generation records, an OpenAI-compatible
  API transport, and safe configurable inference capture;
- `schema`: the minimum compatible persistent/cross-line records;
- `common/execution.ArtifactStore`: the large-object data plane;
- `common/trajectory`: the append-only audit data plane and neutral export.

Reasoning, Evolving, Tools, Sandbox/Workspace, and Workflows remain README-only
ownership anchors. Learning contains only the initial DataProto restore adapter;
rollout, reward, advantage, and trainer implementations remain owner migrations.

---

## 2. Goals and non-goals

### 2.1 Goals

This RFC makes the following reviewable before parallel migration begins:

1. target tree and dependency direction;
2. module ownership and the boundary of `common`;
3. the three data planes and their conversion points;
4. minimum Reasoning, Execution, Verifier, Trajectory, and Solution seams;
5. the minimum persistent schema candidates;
6. per-extension-point registry behavior;
7. source-to-target migration and merge workflow;
8. OPEN decisions that require human owners.

### 2.2 Non-goals

This RFC does not:

- restore the Phase 03–05 prototype wholesale;
- freeze dozens of speculative schemas;
- standardize verl, vLLM, or SGLang internal objects;
- implement Reasoning, Learning, Evolving, Tool, Sandbox, or Trajectory policy;
- design branch search, a scheduler, checkpointing, UI, or a global budget;
- create a universal registry or another `core/` under the name `common`.

---

## 3. Target tree and ownership

```text
alphaapollo/
├── common/                         # policy-free shared mechanisms
│   ├── environment/               # Group 0; IMPLEMENTED
│   ├── generation/                # API transport: Group 0; IMPLEMENTED
│   │                              # GPU rollout: Learning; not here
│   ├── execution/                 # ArtifactStore implemented; tools/sandbox/workspace owner-gated
│   └── trajectory/                # Group 0 persistence mechanism implemented
├── schema/                         # minimum compatible records implemented
├── reasoning/                      # Solver, Verifier policy, reasoning loop
├── learning/                       # DataProto, rollout, reward, trainer
├── evolving/                       # evolution, memory, skills, agent policy
└── workflows/                      # composition and user entry points

third_party/                        # reviewed external code only
```

| Area | Semantic owner | Architecture review | Current state |
|---|---|---|---|
| target tree, dependency rules, migration gate | Architecture Group 0 | Weikai, Chentao | PROPOSED |
| Common Environment | Jinbo / Group 0 | Architecture reviewers | IMPLEMENTED |
| Common API Generation | Jinbo / Group 0 | Reasoning consumer | IMPLEMENTED |
| Common ArtifactStore | Jinbo / Group 0 | Tool/Trajectory consumers | IMPLEMENTED; review pending |
| Common Trajectory persistence | Jinbo / Group 0 | Reasoning + Learning consumers | IMPLEMENTED; review pending |
| vLLM/SGLang rollout and `DataProto` runtime | Learning / Xiao and algorithm owners, reconfirm at review | Architecture boundary | restore adapter implemented; runtime migration pending |
| Reasoning loop and Verifier policy | Reasoning | Architecture boundary | owner migration |
| Evolving orchestration and memory | Tian/Yicheng and Jiang respectively, reconfirm at review | Architecture boundary | owner migration |
| Tools and tool registry | OPEN (candidates from Issue #100: Weikai/Jiaxuan) | Execution + Reasoning consumers | blocked on D8 |
| Sandbox and workspace | OPEN (candidates from Issue #100: Ruiqiu/Yiming) | Weikai + Reasoning consumer | blocked on D8 |
| persistent Schema contracts | Jinbo / Group 0 draft; contract-specific semantic owners | all consumers of changed record | minimum IMPLEMENTED; freeze review pending |

Ownership includes semantics, compatibility, tests, and review. An unowned
capability cannot be placed in `common` merely because multiple groups might
eventually use it.

### 3.1 Responsibility boundary from Issue #100 review

The target tree is responsibility-oriented, not a requirement that every owner
use the exact internal filenames shown in a draft diagram.

- Reasoning decides **what to do**, **when to do it**, what Solver/Verifier
  workspaces contain, what each actor may see, and when a solution terminates.
- Common implements **how** a workspace is materialized, isolated, snapshotted,
  forked/restored, and executed without knowing reasoning policy.
- Solver and Verifier may reuse the same ToolExecutor/Sandbox/Workspace
  mechanisms, but they run in separate isolated sessions with visibility chosen
  by Reasoning.
- Trajectory emitters decide semantic event meaning; Common persistence only
  appends, retrieves, resolves artifacts, and replays stored records.
- Workflows selects concrete implementations and wires them together.

### 3.2 Issue #100 and comment traceability

This table is the requirements checklist for this revision. A row marked OPEN
is not silently resolved by the draft owner.

| Issue/review requirement | RFC coverage | Implementation truth |
|---|---|---|
| target tree and dependency direction | §§3–4 | tree anchors exist; direction proposed and Common guard tested |
| module ownership | §3 | Group 0 owners active; other names require reconfirmation |
| prevent `common` becoming another `core/` | §4 admission rule | enforced for current Common code; future owner PR gate |
| registry design | §8 and D7 | per-axis behavior proposed; no registry implemented |
| incremental migration/merge strategy | §9 | documented; owner PRs not started here |
| v2 tensor/non-tensor `DataProto` reference | §5.1 and D9 | safe capture + Learning restore adapter implemented; no eager verl dependency |
| responsibility-oriented tree | §§3–4 | README anchors match; owner internal filenames remain flexible |
| Reasoning owns workspace content/visibility; Common owns lifecycle | §3.1 and §§7.1–7.3 | semantic boundary proposed; execution code not migrated |
| separate Solver/Verifier sandbox sessions | §3.1 | acceptance requirement; not implemented |
| schema retains stable serialized contracts | §6 and D2 | minimum Phase-compatible set implemented; human freeze review pending |
| backend-neutral Reasoning through `ModelSession` or `GenerationBackend` | §§5.1, 7.1 | `GenerationBackend` is the implemented seam; no separate `ModelSession` is proposed without a demonstrated consumer |
| trajectory/artifact → Learning adapter → DataProto | §§5.1–5.4, 7.4 | inference manifest capture and initial restore adapter implemented; rollout hook pending |
| single-branch propose/evaluate/revise/package slice | §§7.5 and 13 | deferred until boundary review and owner migration |

The draft implementation resolves the earlier Schema divergence by choosing the
minimum-compatible path: preserve Phase 03–05 field names for the retained
Problem/Tool/Verifier/Artifact/Trajectory/Solution records, add the reviewed
Solver↔Verifier Candidate/Report projections, and protect them with JSON Schema
snapshots and historical round-trip tests. D2 remains a human freeze review:
reviewers may require a compatibility correction before treating the models as
frozen, but owner branches may review and integrate against this concrete seam.

---

## 4. `common` admission and dependency rules

A capability enters `common` only when all are true:

1. at least two real product-line consumers need the same mechanism;
2. it contains no product policy, prompt policy, reward policy, or scheduler;
3. it has a named semantic owner;
4. it exposes a small tested seam;
5. optional heavy dependencies are lazy and isolated behind adapters;
6. `common` does not import `reasoning`, `learning`, or `evolving`.

Examples:

| Capability | Placement | Reason |
|---|---|---|
| API chat transport | `common/generation` | backend mechanism; no solve policy |
| `GenerationBackend` protocol | `common/generation` | backend-neutral seam consumed by Reasoning |
| concrete vLLM/SGLang/verl rollout backend | `learning` | GPU/DataProto/runtime ownership; implements the neutral seam at the edge |
| model selection, retry after truncation | owning product line | policy decision |
| `Env.init/step/close` | `common/environment` | minimal shared lifecycle |
| trainer environment manager | `learning` | batching/DataProto/reward policy |
| deterministic checker mechanism | candidate for `common` | only after owner and second consumer review |
| autonomous verifier agent | `reasoning` | prompts, tools, voting, retry policy |
| tensor rollout and advantage | `learning` | GPU/training runtime |
| skill selection and memory policy | `evolving` | evolving algorithm policy |

The current import-boundary test enforces that implemented Common Python code
does not import product lines and remains importable without torch, Ray, verl,
vLLM, SGLang, or the OpenAI package installed.

---

## 5. Three data planes

AlphaApollo needs three related containers. They are not competing universal
formats and should not duplicate every payload.

| Plane | Container | Owner | Lifetime | Purpose |
|---|---|---|---|---|
| runtime training | verl-style `DataProto` | Learning | in-memory/job | tensor batch, non-tensor batch, rollout/reward/advantage/trainer exchange |
| audit persistence | `TrajectoryEvent` JSONL | Group 0 store; event semantics owned by emitter | durable append-only | replay, debugging, lineage, tool/verifier/solution history |
| large object | `ArtifactStore` + `ArtifactRef` | Group 0 mechanism | configured durable store | files, code, long completions, tool output, workspace snapshots |

### 5.1 Runtime training: `DataProto`

The v2 reference uses the verl-style split:

```python
DataProto(
    batch=TensorDict(...),       # GPU/tensor-oriented values
    non_tensor_batch={...},      # text, IDs, metadata and Python/NumPy values
    meta_info={...},             # runtime/config control metadata
)
```

Calling `.to(device)` moves the tensor portion. It does not turn every prompt,
ID, or trajectory field into a GPU tensor.

`DataProto` remains Learning-owned. `schema`, `common`, and `reasoning` must
not import verl. Common persists an `InferenceCaptureRecord` with safe array
artifacts; the initial Learning adapter lazily restores it with
`DataProto.from_dict`. The current automated guard proves the dependency
boundary for implemented Common code; future owner PRs must extend it.

```text
domain records / trajectory events
              ↓
Learning-owned adapter and field profile
              ↓
DataProto(batch, non_tensor_batch, meta_info)
              ↓
rollout → reward → advantage → trainer
```

The seed adapter and each algorithm-specific extension must document field name,
dtype/shape, batch alignment, producer, consumer, and required/optional state.
TRAINING/FULL base capture requires the six v2 rollout fields (`prompts`,
`responses`, `input_ids`, `rollout_log_probs`, `attention_mask`,
`position_ids`). Later reward/advantage fields remain algorithm-owned. See
[INFERENCE-CAPTURE.md](INFERENCE-CAPTURE.md).

For online rollout, a Learning-owned backend may translate a neutral
`GenerationRequest` into DataProto/tokenized runtime inputs and translate the
native result back into `GenerationResponse`. Reasoning sees only the injected
`GenerationBackend` (or a future reviewed `ModelSession` facade) and never
imports the Learning adapter.

### 5.2 Audit persistence: `TrajectoryEvent`

A trajectory is an ordered semantic event log, not only an array of training
tensors and not only an index table. The event envelope is PROPOSED as:

```text
event_id       immutable identity
event_type     namespaced semantic type
schema_version envelope version
session_id     problem-session partition
branch_id      optional; `main` in the first slice
sequence       append/replay order within the trajectory
timestamp      observation time; not the replay ordering authority
payload        compact event facts and references
artifact_refs  resolvable large-object references
provenance     producer/model/tool/version information
cost_delta     optional normalized usage facts
```

The first single-branch loop should be auditable through events equivalent to:

```text
problem.accepted
candidate.proposed
verifier.completed      # pass/fail/unknown plus feedback
candidate.revised       # explicit parent_candidate_id
solution.packaged
```

Exact names are OPEN until the Schema/Trajectory owners review historical v3
readers. The important freeze is semantic: append-only ordering, stable IDs,
candidate lineage, and resolvable retained inputs/outputs.

Trajectory must retain or resolve, subject to redaction/retention policy:

- effective problem and prompt/template identity;
- rendered prompt or an artifact reference;
- model response or an artifact reference;
- normalized tool request/result;
- verifier feedback and evidence;
- revision parent linkage;
- final `SolutionPackage` linkage.

Provider client objects, GPU caches, live sandbox handles, and secrets are not
durable trajectory data.

### 5.3 Large objects: `ArtifactStore`

JSONL embeds compact audit facts. Large or binary values go to an artifact
store and return a stable `ArtifactRef`.

Minimum PROPOSED behavior:

```python
class ArtifactStore(Protocol):
    def put(self, content: bytes, *, media_type: str, metadata: Mapping[str, Any]) -> ArtifactRef: ...
    def get(self, ref: ArtifactRef) -> bytes: ...
```

`ArtifactRef` must be serializable and resolvable within its declared store.
Content hashing, remote backends, encryption, retention, and garbage collection
are OPEN operational decisions, not requirements for the initial scaffold.

### 5.4 Relationship among the planes

```text
Reasoning / Tools / Verifier
          │
          ├── append compact TrajectoryEvent
          │          └── reference large content in ArtifactStore
          │
          └── return domain outputs
                         │
Learning adapter selects eligible records and reconstructs training examples
                         │
                         └── builds DataProto for a specific runtime
```

Trajectory is the audit source, not necessarily the sole online rollout
buffer. `DataProto` is optimized for runtime transport, not durable truth.

---

## 6. Schema policy and minimum candidates

`schema` is not a dumping ground for every dataclass. A type belongs there only
if it is serialized durably, crosses product-line boundaries, or needs explicit
compatibility/versioning. Runtime-only command/context objects remain local.

### 6.1 Current and proposed records

| Record | Placement | State | Owner/review needed |
|---|---|---|---|
| `EnvStepOutput` | `common/environment` | IMPLEMENTED runtime contract | Group 0 |
| `SamplingOptions` | `common/generation` | IMPLEMENTED runtime record | Group 0 + consumer |
| `GenerationRequest` | `common/generation` | IMPLEMENTED runtime record, not persistent schema | Group 0 + consumer |
| `GenerationCandidate/Response` | `common/generation` | IMPLEMENTED runtime record, not persistent schema | Group 0 + consumer |
| `ProblemSpec` | `schema` | PROPOSED migration candidate | Reasoning + dataset consumers |
| `CandidateSubmission` | `schema` only if persisted/cross-line | PROPOSED | Reasoning + Verifier |
| `ToolCallRecord` | stable serialized projection in `schema`; execution command stays local | PROPOSED | Tool + Trajectory |
| `VerificationReport` | stable serialized projection in `schema` | IMPLEMENTED draft; freeze review pending | Reasoning + Learning consumers |
| `TrajectoryEvent` | envelope in `schema`; store/query in `common/trajectory` | IMPLEMENTED draft; freeze review pending | Trajectory + Architecture |
| `ArtifactRef` | stable serialized record | PROPOSED | Execution + Trajectory |
| `SolutionPackage` | stable session output | PROPOSED | Reasoning + downstream consumers |

This is a minimum review set, not an instruction to recreate the earlier
40-plus-schema prototype. Additional fields or models require a demonstrated
consumer.

### 6.2 Placement examples

| Data | Owner location |
|---|---|
| persistent verifier outcome | stable Schema projection |
| verifier LLM client, retry context, voting state | `reasoning/verifier` |
| persistent normalized tool result | stable Schema projection |
| live sandbox session and execution command | `common/execution` implementation |
| tensor batch, rewards, advantages | `learning` / DataProto |
| generation transport request/response | `common/generation` |
| candidate ranking scratch state | `reasoning` |
| evolving memory-selection state | `evolving` unless a persisted shared need is approved |

### 6.3 Evolution rules

Before freeze, every proposed record needs an owner, sample JSON, round-trip
test, and historical reader decision. After freeze:

- additive optional fields require owner review and regenerated snapshots;
- removal, renaming, type change, or semantic reinterpretation is breaking;
- readers ignore unknown optional fields unless security-sensitive;
- durable records carry a schema/envelope version;
- references must resolve or explicitly record redaction/expiration.

Escape-hatch dictionaries must be namespaced and cannot replace stable identity,
ordering, verdict, or lineage fields.

---

## 7. Minimum inter-module contracts

These are semantic review shapes, not current importable APIs.

### 7.1 Reasoning loop

```python
class Solver(Protocol):
    def propose(self, problem: ProblemSpec, *, session: ProblemSession) -> CandidateSubmission: ...
    def revise(
        self,
        candidate: CandidateSubmission,
        feedback: VerifierReport,
        *,
        session: ProblemSession,
    ) -> CandidateSubmission: ...
```

Reasoning owns prompt construction, propose/revise policy, stopping, candidate
selection, and `ProblemSession`. It consumes `GenerationBackend`; it does not
depend on the OpenAI client directly.

`CandidateSubmission` minimally needs stable candidate/session identity,
round, answer or answer reference, produced artifacts, and optional
`parent_candidate_id`. Exact fields and sync/async shape are OPEN.

### 7.2 Verifier

```python
class Verifier(Protocol):
    def evaluate(
        self,
        submission: CandidateSubmission,
        *,
        context: VerifyContext,
    ) -> VerifierReport: ...
```

Verifier requirements:

1. consume an immutable submission, not a mutable loop object;
2. receive tool/sandbox/generation capabilities by injection;
3. distinguish pass, fail, unknown, and infrastructure/tool error;
4. return structured, serializable revise feedback;
5. reference evidence artifacts rather than live backend objects.

Recommended ownership boundary: deterministic checker mechanisms may enter
Common after admission review; autonomous verifier prompts, tools, retry/voting,
and evaluation policy remain in Reasoning. Public sync versus async is OPEN and
must follow real backends rather than offering two parallel APIs.

### 7.3 Execution

Execution separates model-call parsing from tool execution:

```text
provider/model tool call
        ↓ parse/normalize
Execution-local ToolRequest
        ↓ ToolExecutor + injected Sandbox/Workspace
normalized ToolCallRecord + ArtifactRef(s)
        ↓
trajectory and verifier/reasoning consumers
```

Expected failures return structured results. Secrets and live handles are not
serialized. Whether an exact request is persistent is OPEN; the default is to
keep the command local and persist the normalized record plus raw artifact when
replay requires it.

### 7.4 Trajectory sink/store

```python
class TrajectorySink(Protocol):
    def append(self, event: TrajectoryEvent) -> None: ...

class TrajectoryReader(Protocol):
    def replay(self, trajectory_id: str) -> Iterable[TrajectoryEvent]: ...
    def export(self, query: TrajectoryQuery) -> Iterable[TrajectoryEvent]: ...
```

Reasoning/Tool/Verifier code emits events through the sink. Learning consumes
eligible events through an adapter; it does not import Reasoning internals.
Replay does not rerun external side effects.

### 7.5 Solution package and minimum call graph

```text
workflow
  └─ open ProblemSession(ProblemSpec)
       └─ Solver.propose
            ├─ GenerationBackend.generate
            └─ emit candidate.proposed
       └─ Verifier.evaluate
            └─ emit verifier.completed
       └─ if failed: Solver.revise
            └─ emit candidate.revised(parent_candidate_id=...)
       └─ optional re-evaluation
       └─ build SolutionPackage
            └─ emit solution.packaged
```

The first vertical slice is Branch=1 with a small local iteration limit. Fork,
scheduler, global budget, checkpoint, and UI remain deferred.

---

## 8. Registry design

A registry finds an implementation by stable name. It does not define data
format, own component policy, or serialize runtime results.

Do not implement a universal registry. Keep one registry per real extension
point:

| Registry | Owns | Does not own | State |
|---|---|---|---|
| `ToolRegistry` | tool name → validated factory | tool-call record schema or sandbox policy | BLOCKED on D7/D8 |
| `VerifierRegistry` | verifier name → factory | verdict semantics or loop retry policy | BLOCKED on D7/D8 |
| `EnvironmentRegistry` | environment name → factory | trainer batching/reward policy | DEFERRED until owner need |
| `GenerationBackendRegistry` | backend name → factory | model routing and solve policy | DEFERRED; direct injection is enough now |

Every registry must define:

- stable names and optional implementation version;
- factory/config validation;
- duplicate-name failure;
- unknown-name error listing available choices;
- lazy optional imports;
- lifecycle/cleanup responsibility;
- provenance name exposed to trajectory;
- composition-time registration in `workflows`, not reverse imports in Common.

A dotted-path escape hatch may be allowed for experiments after security and
validation review. Shared registry mechanics should be extracted only after at
least two concrete registries demonstrate identical behavior.

---

## 9. Incremental migration and merge workflow

Owner branches start from a reviewed foundation commit and target the
integration branch, never main or the integration branch directly:

```text
refactor/architecture-vnext
  ├── migrate/reasoning             # after Reasoning boundary review
  ├── migrate/learning              # Learning owner
  ├── migrate/evolving              # Evolving owner
  ├── migrate/execution-tools       # BLOCKED until D8 owner confirmation
  ├── migrate/sandbox-workspace     # BLOCKED until D8 owner confirmation
  └── migrate/trajectory            # BLOCKED until D3/D8 close
```

For each bounded capability:

1. claim the path and owner;
2. approve the smallest boundary it needs;
3. cite exact source revision and path;
4. adapt selected behavior rather than copying a directory wholesale;
5. add focused contract/regression tests;
6. demonstrate dependency direction;
7. update the migration map and OPEN decisions;
8. merge through a scoped PR after the affected owner reviews it.

Required PR evidence includes source/target map, retained and deliberately
omitted behavior, optional dependency policy, compatibility strategy, tests,
and rollback. Group branches may use v2, main, and Phase 03–05 as sources.

### 9.1 Suggested wave order

| Wave | Scope | Gate |
|---|---|---|
| M0 | review this RFC, tree, owners, and dependency rules | blocking decisions named |
| M1 | minimum persistent records and trajectory/artifact seams | sample JSON + round trip + owner review |
| M2 | bounded execution/tool/sandbox mechanisms | structured failures + lifecycle tests |
| M3 | Reasoning/Verifier single-branch loop | propose → fail → revise → pass → package audit |
| M4 | Learning DataProto/rollout/reward/trainer | adapter field profile + CPU/GPU owner evidence |
| M5 | Evolving and remaining owner migrations | independent smoke and dependency gate |

M1–M5 may be refined or parallelized only where their public boundaries no
longer conflict. An owner must not wait for speculative future schemas when a
private local record is sufficient.

---

## 10. Current implementation truth

On the current clean foundation branch:

| Capability | Truth |
|---|---|
| clean package tree | IMPLEMENTED; see `CURRENT-TREE.md` and the pinned foundation commit |
| Common Environment | IMPLEMENTED and tested |
| Common API Generation | IMPLEMENTED and tested |
| minimum compatible Schema + eight snapshots | IMPLEMENTED and tested; human freeze review pending |
| Common ArtifactStore | IMPLEMENTED and tested |
| Common Trajectory JSONL/query/export | IMPLEMENTED and tested |
| dependency/import guard | IMPLEMENTED and tested |
| inference capture + initial DataProto restore adapter | IMPLEMENTED draft; Learning review and concrete rollout hook pending |
| Reasoning, Evolving, Workflows | README-only anchors |
| Tool, Sandbox, Workspace | README-only anchors |
| Registry implementations | none |
| single-branch reasoning loop | not migrated |

Local validation covers compatibility, schema drift, artifact integrity,
trajectory replay/filtering, generation, environment, and import boundaries.
A800 Python 3.10 evidence is refreshed for each implementation series before
publication. Passing tests are foundation evidence, not human contract freeze.

---

## 11. Deferred work

- branch fork/join and scheduler;
- global token/GPU/cost budget;
- checkpoint and distributed recovery;
- UI;
- universal plugin framework;
- complete typed payload family;
- provider-internal/token-level persistence without a concrete consumer;
- GPU rollout implementation by Group 0;
- bulk restoration of any legacy entry point.

---

## 12. Reviewer decisions required

| ID | Decision | Recommendation | Blocks |
|---|---|---|---|
| D1 | Is the target tree and dependency direction acceptable? | approve with owner-specific refinements | all migration |
| D2 | Accept/correct the implemented minimum compatible Schema set? | preserve retained historical fields; additive Candidate/Report | freeze review |
| D3 | Accept Common TrajectoryStore with emitter-owned semantics? | implemented proposal matches recommendation | freeze review |
| D4 | Is Execution request local while normalized result is persistent? | yes unless exact replay proves otherwise | M2 |
| D5 | Verifier split? | deterministic mechanism may be Common; autonomous policy Reasoning | M3 |
| D6 | Sync or async public Execution/Verifier seams? | one shape following real backend requirements | M2/M3 |
| D7 | Registry strategy? | per-extension registries; no generic primitive yet | M2/M3 |
| D8 | Who owns Tools and Sandbox/Workspace? | confirm Issue #100 candidates before migrations | M2 |
| D9 | Learning DataProto adapter boundary? | verl only inside Learning | M4 |

D2 review must verify historical wire compatibility and approve the additive
Candidate/Report/event-envelope fields; “delete and forget” is not an accepted
outcome for durable records.

Reviewers should focus on these decisions rather than line-editing speculative
fields. Accepted outcomes must be recorded below before this RFC changes to
`ACCEPTED FOR IMPLEMENTATION`.

### Decision log

| Date | ID | Outcome | Rationale | Owner/reviewers | Follow-up |
|---|---|---|---|---|---|
| 2026-07-17 | D2 draft implementation | minimum compatible set implemented; freeze pending | give owner branches a concrete reviewed diff without restoring 40+ models | Jinbo; Weikai/Chentao and consumers pending | inspect snapshots and compatibility tests |
| 2026-07-17 | D3 draft implementation | Common store implemented; acceptance pending | shared policy-free persistence, emitter-owned semantics | Jinbo; Reasoning/Learning review pending | integrate first consumers |
| OPEN | D1, D4–D9 | — | — | — | — |

---

## 13. Acceptance gates

The foundation may be published for owner PRs when:

- [ ] Weikai and Chentao review D1, Common boundaries, and migration flow;
- [ ] each initially active owner confirms its path;
- [ ] no document presents PROPOSED code as implemented;
- [ ] the owner PR evidence expectations in §9 are accepted;
- [ ] remote integration policy is agreed: owner branches target this branch,
      and nobody pushes migrations directly into it.

The later single-branch slice is accepted only when one real problem produces:

- [ ] proposed candidate;
- [ ] structured verifier failure;
- [ ] revised candidate with parent linkage;
- [ ] verifier pass;
- [ ] `SolutionPackage` linked to trajectory/artifacts;
- [ ] replay/audit of retained prompt, response, tool, and verifier evidence.

This RFC intentionally leaves implementation to the responsible groups while
giving them a shared tree, data boundaries, review vocabulary, and merge gate.
