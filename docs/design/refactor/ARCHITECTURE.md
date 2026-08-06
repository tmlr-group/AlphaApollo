# AlphaApollo v3 Architecture

Status: Architecture Group 0 implemented draft. Weikai, Chentao, and affected
module owners must review the boundaries before large-scale migration.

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
Problem → propose → verifier feedback → revise → SolutionPackage
                                      └→ ordered trajectory records
```

Branch search, scheduler, global budget, checkpoint, UI, and complete training
runtime are not prerequisites for this slice.

## 2. Target tree

```text
alphaapollo/
├── schema/                         # stable serialized cross-module contracts
├── common/                         # policy-free shared mechanisms
│   ├── environment/               # minimal v2-compatible Env lifecycle
│   ├── generation/                # text-generation transport and safe inference capture
│   ├── execution/
│   │   ├── artifact_store.py      # implemented large-object storage
│   │   ├── tools/                 # owner migration target
│   │   ├── sandbox/               # owner migration target
│   │   └── workspace/             # owner migration target
│   └── trajectory/                # append-only JSONL persistence
├── reasoning/                      # Solver/loop policy; Verifier policy in this draft
├── learning/                       # DataProto adapter, rollout, reward, trainer
├── evolving/                       # evolution, memory, skills, agent policy
└── workflows/                      # composition root and user entry points

third_party/                        # reviewed external code only
```

The current branch intentionally contains no copied legacy `core/`, concrete
GPU rollout, trainer, reasoning loop, tool registry, or sandbox implementation.
It supplies the reviewed package skeleton and shared foundation. Reasoning,
Learning, Evolving, Tools, and Sandbox/Workspace owners migrate their own
capabilities through their existing roadmap issues; Group 0 does not port those
implementations for them.

## 3. Dependency direction

```text
workflows → {reasoning | learning | evolving} → common → schema
```

Rules:

1. `common` cannot import Reasoning, Learning, or Evolving.
2. Product lines do not import one another's concrete policy.
3. `schema` cannot import torch, verl, vLLM, SGLang, Ray, or product code.
4. `workflows` chooses implementations and injects dependencies.
5. Heavy optional runtimes are imported lazily inside owner adapters.
6. A capability enters Common only after two real consumers need the same
   policy-free mechanism and a semantic owner accepts it.

NumPy is the one unconditional array dependency permitted in Common. Torch,
verl, Ray, vLLM, SGLang, and provider SDKs remain optional and lazily imported.

Reasoning decides **what and when**. Common supplies **how**:

- Reasoning decides prompts, termination, Solver/Verifier visibility, and event
  meaning.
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
| inference capture manifest/mechanism | **current assignment:** Jinbo drafts; Learning co-signs training semantics; Weikai and Chentao review the shared boundary | implemented; field semantics co-signed by Xiangyu at `5e796b8`; live backend evidence pending |
| ArtifactStore | Weikai and Jiaxuan own the Pair A capability; Weikai reviews the security boundary; current base implementation by Jinbo | implemented; owner review pending |
| TrajectoryStore and replay semantics | Jinbo and Shiyang; Chentao reviews loop semantics; Weikai and Chentao review the shared contract | implemented base; Reasoning integration pending |
| persistent Schema contracts | Jinbo is contract owner; Weikai and Chentao review; Xiao and Xuan co-sign Learning/Evolving fields | implemented; freeze pending |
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

The stable minimum Schema contains:

- `ProblemSpec` and ground-truth-free `ProblemView`;
- `CandidateSubmission` with parent candidate lineage;
- `ToolCallRecord` and `ArtifactRef`;
- `VerificationReport`, `VerifierResult`, and repairable feedback;
- append-only `TrajectoryEvent`;
- `SolutionPackage`;
- `InferenceCaptureRecord` and safe array artifact descriptors.

Runtime provider objects, prompts as policy, and the verl `DataProto` class do
not enter Schema.

`ProblemRef`, `ArtifactRef`, `TrajectoryRef`, and `ProvenanceRef` intentionally
share the same serialized shape. Their subclasses provide semantic names to
readers and static type checkers; they are not distinct wire formats.

The principal runtime seams are:

```text
GenerationBackend.generate(GenerationRequest) → GenerationResponse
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
Workflow projects ProblemSpec -> GT-free ProblemView
Solver.propose(ProblemView) -> CandidateSubmission
Solver.revise(ProblemView, CandidateSubmission, VerificationReport) -> CandidateSubmission
Verifier.verify(CandidateSubmission) -> VerificationReport
ToolExecutor.execute(ToolRequest, ExecutionContext) -> ToolResponse
```

`VerificationReport.failures[].message` is the sole feedback channel consumed
by revise. `report_text`, `details` and individual results remain audit/debug
information. Async adapters may be added later without changing these durable
records. Concrete registry, sandbox, workspace and verifier policies remain in
their owner PRs.

## 6. Three data planes

The containers solve different problems and must not be collapsed into one
universal object.

| Plane | Container | Purpose |
|---|---|---|
| runtime training | verl `DataProto` | tensor/non-tensor/meta exchange among rollout, reward, advantage, trainer |
| audit persistence | `TrajectoryEvent` JSONL | ordered semantic history, replay, lineage and debugging |
| large objects | `ArtifactStore` + `ArtifactRef` | tokens, arrays, code, files, long completions, tool output and snapshots |

Connection:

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
truth. Group 0 stores a backend-neutral manifest using JSON, safe NumPy, raw
tensor bytes, explicit dtype/shape/device/byte order, and content hashes. The
Learning adapter reconstructs an installed verl `DataProto` with `from_dict`.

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
Typed `GenerationResponse.backend_metadata` is merged into per-key backend
capture automatically. Credential-like nested semantic fields are redacted at
the offending key while the surrounding prompt/response remains auditable.

All additional presented tensor, non-tensor, meta, semantic, and allowlisted
raw fields are either saved or explicitly marked `unavailable`, `omitted`, or
`rejected`; there is no silent loss.

Capture presets are `none`, `semantic`, `training`, and `full`. Exclusion wins
over inclusion. Raw provider fields additionally need an explicit opt-in and
allowlist, and credential-like values are rejected.

`InferenceRecorder.run_rollout_and_capture` saves the input manifest before
invoking the backend, so an exception cannot lose pre-mutation
`raw_prompt_ids`. Input and output have separate batch sizes. When `n > 1`, the
Learning adapter must supply an explicit output-row-to-input-row mapping; the
recorder refuses to guess repeat order.

Rewards, old/reference log probabilities, advantages, and returns are normally
produced after inference. Their revision contract is deferred to a
Learning-owned PR; no incomplete revision model is part of the frozen public
Schema in this foundation.

## 7. Trajectory semantics

Trajectory JSONL is an audit log, not merely an index and not a trainer batch.
Every event has stable identity, session/branch, sequence, timestamp, payload,
artifact references, provenance, schema version, and optional cost delta.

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

- minimum compatible Schema and eight generated JSON Schema snapshots;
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
python -m alphaapollo.schema.export
python -m compileall -q alphaapollo tests
python -m build --wheel
```

On local Python 3.13, foundation commit
`553b30c90a1c0736960f05f0aaedc11b49915484` passes Ruff, schema snapshot and
compile checks, `72 passed, 2 skipped`, and wheel inspection confirms all eight
JSON Schema resources are packaged. `.github/workflows/ci.yml` reproduces the
checks on Python 3.10 and 3.13 and verifies the built wheel. Remote CI cannot be
claimed green until this unpushed branch is published; after publication, a
repository administrator must make its checks required before owner PRs merge.

The same suite on A800 Python 3.10 with `CUDA_VISIBLE_DEVICES=""` reports
`72 passed, 2 skipped`. A separate existing torch 2.10 environment passed
int64/bfloat16 raw-byte round trips with `torch.cuda.is_initialized() == False`;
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

Reviewers should decide before Schema/interface freeze:

1. which Learning-owned capture profiles require optional fields such as
   `rollout_log_probs`, and whether the input/output `input_ids` semantics are
   the intended Learning baseline;
2. concrete vLLM raw-field normalization and `n > 1` row mapping;
3. whether Learning accepts responsibility for masking the inherited `-1`
   `rollout_log_probs` padding sentinel;
4. retention/privacy/encryption for prompts, ground truth and tool/verifier data;
5. the minimum policy-free interfaces needed for #108 and #102 to migrate Tools
   and Sandbox/Workspace without importing Reasoning policy into Common;
6. whether any persistent field needs compatibility adjustment before Schema
   freeze;
7. whether Learning needs durable post-rollout rewards/advantages, and therefore
   must propose the revision writer, schema snapshot and chain validator;
8. whether reusable Verifier mechanisms live in `common/` or all Verifier code
   stays in `reasoning/`. The current draft keeps Verifier policy in Reasoning,
   but the plan requires Reasoning, Learning, and Evolving to align on placement
   if Evolving reuses the same verifier stack.
