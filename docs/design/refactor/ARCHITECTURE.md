# AlphaApollo v3 Architecture

Status: living architecture note. The initial Group 0 design below has been
updated where later implementation established different package boundaries.

This is the single architecture document for the clean refactor branch. It
combines the target tree, dependency rules, ownership, shared contracts, data
design, registry boundary, current implementation, and deferred decisions.
Concrete imports, composition examples, per-group tasks, PR shape, and merge
order are defined in [MERGE-GUIDE.md](MERGE-GUIDE.md).

## 1. Goal

AlphaApollo ultimately needs Reasoning, Learning, and Evolving, but Group 0
should not move every historical implementation into a new `common/core`.
Instead, Group 0 supplies a small merge foundation; each product group migrates
and owns its own algorithms.

The first integration target remains one auditable single-branch loop:

```text
WorkflowInput → AgentRuntime → VerificationResult → WorkflowResult
                                      └→ ordered trajectory records
```

Branch search, scheduler, global budget, checkpoint, UI, and complete training
runtime are not prerequisites for this slice.

## 2. Target tree

```text
alphaapollo/
├── common/                         # policy-free shared mechanisms
│   ├── artifacts/schemas.py        # artifact records and references
│   ├── environment/               # v2-compatible Env lifecycle
│   ├── generation/                # model transport: text plus parallel VLA contract
│   ├── execution/
│   │   ├── tools/schemas.py        # tool execution records
│   │   ├── backends/               # Docker/Podman execution
│   │   └── workspace.py            # workspace and ArtifactStore implementation
│   └── trajectory/schemas.py       # event records and JSONL persistence
├── reasoning/                      # agent runtime, verification, evaluation
├── learning/
│   └── adapters/schemas.py         # Learning capture records
└── workflows/                      # composition root and user entry points

third_party/                        # reviewed external code only
```

This is an ownership map, not a complete file listing. The current branch has
real Reasoning, Learning, tool, backend, and Workflow implementations. It does
not retain the legacy `core/` tree, the global `schema/` package, or empty
product placeholders.

## 3. Dependency direction

```text
workflows → {reasoning | learning | evolving} → common
```

Rules:

1. `common` cannot import Reasoning, Learning, or Evolving.
2. Product lines do not import one another's concrete policy.
3. Persistent schemas live with their semantic owner and cannot import a
   higher policy layer or optional heavy runtime.
4. `workflows` chooses implementations and injects dependencies.
5. Heavy optional runtimes are imported lazily inside owner adapters.
6. A capability enters Common only after two real consumers need the same
   policy-free mechanism and a semantic owner accepts it.

NumPy is the one unconditional array dependency permitted in Common. Torch,
verl, Ray, vLLM, SGLang, and provider SDKs remain optional and lazily imported.

Reasoning decides **what and when**. Common supplies **how**:

- Common owns canonical prompt resources and policy-free rendering shared by
  Learning and Reasoning. Reasoning decides which prompt to select, termination,
  Solver/Verifier visibility, and event meaning.
- Common materializes environments, stores artifacts, persists events, and
  transports generation requests without deciding solve policy.
- Solver and Verifier may reuse execution mechanisms but must use isolated
  sessions with visibility selected by Reasoning.

## 4. Ownership

The named line/group assignments below are tracked in
[Issue #100](https://github.com/tmlr-group/AlphaApollo/issues/100)
and the owner roadmap issues linked by `MERGE-GUIDE.md`. Rows marked **current
assignment** are Architecture proposals that still require the named reviewers'
approval. “Owner” means responsibility for semantics, compatibility, tests, and
migration; it does not mean Group 0 implements every area. A private or
untracked planning file is not required to reproduce these assignments.

| Area | Responsible people and review path | Current state |
|---|---|---|
| target tree, dependency and merge gate | Jinbo drafts → Weikai reviews → Chentao signs off; Learning and Evolving leads co-sign their boundaries | implemented draft |
| Common Environment/text-generation transport | **current assignment:** Jinbo; Architecture review by Weikai and Chentao | implemented; review pending |
| inference capture record and restore | Learning owns the record, required-field profile, and DataProto adapter | restore implemented; a production capture writer is not currently wired |
| ArtifactStore | Weikai and Jiaxuan own the Pair A capability; Weikai reviews the security boundary; current base implementation by Jinbo | implemented; owner review pending |
| TrajectoryStore and replay semantics | Jinbo and Shiyang; Chentao reviews loop semantics; Weikai and Chentao review the shared contract | implemented base; Reasoning integration pending |
| persistent component contracts | each component owner; affected consumers review wire-format changes | implemented with adjacent snapshots |
| Reasoning/Solver/Verifier loop policy | Chentao is Part I line lead; Jinbo and Shiyang implement; Chentao reviews; PR owner Jinbo; final review Weikai and Chentao | owner migration; Verifier package placement OPEN |
| Learning/DataProto, rollout, reward and trainer | Xiao is line lead; Xiangyu and Jiang own post-training; Tangyu owns pre-training; Zongze owns text optimization | adapter seeded; runtime migration |
| Evolving orchestration and memory | Xuan is line lead; Tian and Yicheng own multi-agent orchestration; Jiang owns memory | owner migration |
| tools registry/execution | Weikai and Jiaxuan; Weikai leads the lower layer and reviews security; PR owner Jiaxuan; final review Weikai and Chentao | owner migration tracked by #108 |
| sandbox/workspace | Ruiqiu and Yiming own security-boundary implementation; Weikai reviews the tool↔sandbox/security seam; PR owner Yiming; final review Ruiqiu and Chentao | owner migration tracked by #102/#108 |
| minimum Branch=1 Workflow composition | **current assignment:** inferred from Group 1's `eval/solve.py`; Jinbo and Shiyang implement, Architecture reviews | lands with the #109 Reasoning migration |
| Learning-specific Workflow entries | owning Learning subteam, coordinated by Xiao | lands with the corresponding Learning capability |
| Terminal UI | Group 3 is HOLD/TBD in the plan; Yiming is listed for the trajectory HTML/TUI exploration | deferred |

Ownership includes semantics, compatibility, tests, documentation, and review.
Directory placement alone does not transfer ownership to Group 0. Names above
record the current plan; any reassignment must update both this table and the
merge guide in the same reviewed change.

## 5. Shared contracts

There is no global `alphaapollo.schema` package. The persistent contracts proven
by current producers and consumers live with their owners:

- artifact records, safe array descriptors, and `ArtifactRef` under
  `common.artifacts.schemas`;
- `ToolCallRecord` and its cost record under `common.execution.tools.schemas`;
- append-only `TrajectoryEvent` and `TrajectoryRef` under
  `common.trajectory.schemas`;
- `InferenceCaptureRecord` and capture policy under
  `learning.adapters.schemas`.

Their generated JSON Schema snapshots sit in an adjacent `json/` directory.
Runtime provider objects, prompt-selection policy, and the verl `DataProto` class
do not enter these persistent schemas. The old global `ProblemSpec`, `ProblemView`,
`CandidateSubmission`, `VerificationReport`, and `SolutionPackage` were retired:
the current runtime, verification, and workflow packages use their own semantic
records and had no callers for those global models.

`ArtifactRef`, `TrajectoryRef`, and `ProvenanceRef` intentionally share the same
base serialized shape. Their subclasses provide semantic names to readers and
static type checkers; they are not distinct wire formats.

The principal runtime seams are:

```text
GenerationBackend.generate(GenerationRequest) → GenerationResponse
VLAPolicy.infer(Mapping[str, Any]) → Mapping[str, Any]
Env.init/step/close
TrajectorySink.append(TrajectoryEvent)
TrajectoryReader.query/export(...)
ArtifactStore.put/get/ref(...)
```

Reasoning should consume these seams through injection rather than instantiate
providers or storage paths internally.

Generation retry count and network timeout are overrideable transport defaults
on `OpenAICompatibleBackend`. Sampling temperature, token limit and sample count
are owner policy and must be supplied explicitly in every `GenerationRequest`;
Common has no public provider-client escape hatch that bypasses
`GenerationBackend.generate`.

The first slice freezes synchronous structural protocols only:

```text
WorkflowExecutor.run(WorkflowInput) -> WorkflowResult
AgentRuntime.run(AgentTask) -> AgentResult
Verifier.verify(VerificationRequest) -> VerificationResult
ToolExecutor.execute(ToolRequest, ExecutionContext) -> ToolResponse
```

`VerificationResult.feedback` is the explicit feedback channel consumed by a
workflow transition. `details` and witnesses remain audit information. These
records are in-process semantic contracts; only data that is actually persisted
belongs in a component `schemas.py`.

## 6. Three data planes

The containers solve different problems and must not be collapsed into one
universal object.

| Plane | Container | Purpose |
|---|---|---|
| runtime training | verl `DataProto` | tensor/non-tensor/meta exchange among rollout, reward, advantage, trainer |
| audit persistence | `TrajectoryEvent` JSONL | ordered semantic history, replay, lineage and debugging |
| large objects | `ArtifactStore` + `ArtifactRef` | tokens, arrays, code, files, long completions, tool output and snapshots |

Intended connection:

```text
vLLM/SGLang/API
      ├─ runtime → DataProto → Learning
      └─ InferenceCaptureRecord
             ├─ arrays/manifests → ArtifactStore
             └─ manifest ref → TrajectoryEvent JSONL
```

### 6.1 Complete inference capture

Compatibility is currently based on AlphaApollo v2 commit
`cb17ca2e2e0878ba3f968993ee3d31d44ef69b8d`. Its
`DataProto.save_to_disk()` uses pickle, so it is not the durable source of
truth. `InferenceCaptureRecord` can describe a backend-neutral manifest using
JSON, safe NumPy, raw tensor bytes, explicit dtype/shape/byte order, and
content hashes. `DataProtoAdapter` reconstructs an installed verl `DataProto`
with `from_dict`. The repository currently has this restore path and test
fixtures, but no production capture writer; a future rollout integration must
create and persist the manifest atomically before relying on this flow.

The durable record does not globally require one fixed training profile.
Learning's default DataProto adapter currently requires these five core rollout
tensors:

```text
prompts, responses, input_ids, attention_mask, position_ids
```

`rollout_log_probs` is optional in the core profile. A Learning-owned capture or
restore profile may require it for algorithms that consume behavior-policy log
probabilities. That requirement is not frozen into every durable Common record.
When present, it means the value returned by the inference engine at sampling
time. It must not be back-filled from trainer-recomputed `old_log_probs`: kernel,
precision, and batching differences make those distinct signals. Full logits
are not a default durable field; an explicitly reviewed top-k log-prob field is
the practical future extension if distribution information is required.

At the input boundary, `input_tensor_batch["input_ids"]` means prompt-only
tokens and does not need all six output fields. At the output boundary,
`tensor_batch["input_ids"]` means the full prompt-plus-response sequence. In
inherited v2 data,
`rollout_log_probs == -1` is a padding sentinel: capture preserves it for audit,
while Learning must mask padded positions with the response/attention masks
before computing training objectives.

The output-to-input row map remains a separate durable manifest artifact.
`DataProtoAdapter` validates it on every restore and does not inject it into the
runtime tensor batch by default. A Learning consumer may opt into the reserved
`__alphaapollo_output_to_input__` tensor name; any collision fails loudly.

Generation transport preserves response and reasoning strings byte-for-byte.
Whitespace normalization belongs to a presentation or owner-policy layer, not
Common, because re-tokenization and log-prob alignment require the raw text.
Any future capture writer must explicitly record omitted/rejected fields, redact
credential-like data, preserve the input before backend mutation, and require an
explicit output-row-to-input-row mapping when `n > 1`; none of those guarantees
should be inferred from the record model alone.

Rewards, old/reference log probabilities, advantages, and returns are normally
produced after inference. Their revision contract is deferred to a
Learning-owned PR; no incomplete revision model is part of the frozen public
component schemas in this foundation.

## 7. Trajectory semantics

Trajectory JSONL is an audit log, not merely an index and not a trainer batch.
Every event has stable identity, session/branch, sequence, timestamp, payload,
artifact references, provenance, and schema version. Per-event cost lives on
`ToolCallRecord.cost`, not on the event: event schema 1.1 removed the unread
`cost_delta` field.

The first loop should retain enough information to reproduce:

```text
problem.accepted
candidate.proposed
verifier.completed
candidate.revised       # parent_candidate_id points to the proposal
solution.packaged
```

Long prompts, completions, token batches, tool output, verifier evidence, and
workspace snapshots go to ArtifactStore; events retain their references.
Learning reads ordered events/manifests and applies its own eligibility and
contamination policy. Common does not decide training eligibility.

`TrajectoryStore` allows one writer per JSONL file and enforces this with a
non-blocking process lock. Workflows must close it explicitly or use it as a
context manager. Repeated reads through the owning store are supported; a
separate multi-process read-only handle and cross-run namespace remain deferred.

New and reopened trajectory files default to owner-only mode `0600`.
ArtifactStore roots/shards use `0700` and blobs use `0600`, including existing
blobs when accessed. Encryption at rest, retention duration and deletion policy
remain deployment decisions owned by the workflow/deployment operator; a
production workflow must record those settings before it persists real prompts,
verifier data or hidden evaluation material.

## 8. Registries

There is no universal registry. Each extension point may have a small typed
registry only when real consumers require dynamic lookup:

| Registry | Maps | Must not own |
|---|---|---|
| ToolRegistry | tool name → spec/factory | prompts, solve policy, sandbox lifecycle |
| VerifierRegistry | verifier ID → factory | voting/retry/termination policy |
| EnvironmentRegistry | environment name → factory | reward/training policy |
| Generation registry, if needed | backend name → factory | routing/model-selection policy |

Direct dependency injection remains preferable until dynamic registration is
demonstrated. Registration, construction, execution, and persistence are
separate concerns.

## 9. Current implementation and validation

Implemented on `refactor/architecture-vnext`:

- component-owned artifact, tool, trajectory, and Learning adapter schemas with
  four generated JSON Schema snapshots;
- v2-compatible Environment contract;
- OpenAI-compatible generation backend;
- safe inference input/output capture and initial DataProto restore adapter;
- SHA-256 ArtifactStore;
- append/replay/filter/export TrajectoryStore;
- dependency/import guards.

The Environment `init` seam accepts both legacy v2 positional arguments and
named keyword configuration. Concrete owners may narrow their implementation,
but callers must not assume that the historical variable name `kwargs` meant
keyword-only invocation.

Validation:

```bash
ruff check alphaapollo tests
ruff format --check alphaapollo tests
pytest -q
python -m alphaapollo._schema_export
python -m compileall -q alphaapollo tests
python -m build --wheel
```

`.github/workflows/ci.yml` reproduces these checks on Python 3.10 and 3.13,
verifies the component-owned snapshots, and checks their installed-wheel
resources. Pull requests must record their own observed validation results;
historical counts are not evidence for a new change.
no GPU was reserved or initialized.

Claude Code's first whole-repository release review found contract-loss,
packaging, durability, concurrency, boundary-test, and documentation gaps.
Those findings are fixed in the foundation commit above. Its second whole-repo
review classified every BLOCKER and HIGH as fixed and returned
`READY_AS_MIGRATION_BASE`, conditional on human architecture review, first
remote CI, and required-check configuration.

## 10. Deferred and open decisions

Deferred until owner migration/review:

- concrete vLLM/SGLang lifecycle and GPU workers;
- reward, reference/old log probabilities, advantage, actor/critic and trainer;
- Solver/Verifier/revise/stop implementation;
- Evolving memory/skills/multi-agent policy;
- scheduler, branch search, global budget, checkpoint and UI;
- universal registry and wholesale legacy compatibility.

Reviewers should decide before component-contract/interface freeze:

1. which Learning-owned capture profiles require optional fields such as
   `rollout_log_probs`, and whether the input/output `input_ids` semantics are
   the intended Learning baseline;
2. concrete vLLM raw-field normalization and `n > 1` row mapping;
3. whether Learning accepts responsibility for masking the inherited `-1`
   `rollout_log_probs` padding sentinel;
4. retention/privacy/encryption for prompts, ground truth and tool/verifier data;
5. the minimum policy-free interfaces needed for #108 and #102 to migrate Tools
   and Sandbox/Workspace without importing Reasoning policy into Common;
6. whether any persistent field needs compatibility adjustment before component
   contract freeze;
7. whether Learning needs durable post-rollout rewards/advantages, and therefore
   must propose the revision writer, schema snapshot and chain validator;
8. whether reusable Verifier mechanisms live in `common/` or all Verifier code
   stays in `reasoning/`. The current draft keeps Verifier policy in Reasoning,
   but the plan requires Reasoning, Learning, and Evolving to align on placement
   if Evolving reuses the same verifier stack.
