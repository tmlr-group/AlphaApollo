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
├── reasoning/                      # Solver, Verifier, loop policy
├── learning/                       # DataProto adapter, rollout, reward, trainer
├── evolving/                       # evolution, memory, skills, agent policy
└── workflows/                      # composition root and user entry points

third_party/                        # reviewed external code only
```

The current branch intentionally contains no copied legacy `core/`, concrete
GPU rollout, trainer, reasoning loop, tool registry, or sandbox implementation.
The three active owner migrations are Reasoning, Learning, and Evolving. Tools
and Sandbox/Workspace are placeholders outside the current publish scope until
the team assigns semantic owners.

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

| Area | Owner | Current state |
|---|---|---|
| target tree, dependency and merge gate | Architecture Group 0 | implemented draft |
| Common Environment/text-generation transport | Jinbo / Group 0 | implemented; review pending |
| inference capture manifest/mechanism | Jinbo / Group 0 draft | implemented; Learning review pending |
| ArtifactStore and TrajectoryStore | Jinbo / Group 0 | implemented; review pending |
| persistent Schema contracts | Group 0 draft + affected semantic owners | implemented; freeze pending |
| Reasoning/Solver/Verifier loop policy | Reasoning group | owner migration |
| DataProto runtime, vLLM/SGLang, reward/trainer | Learning group | adapter seeded; runtime migration |
| Evolving algorithms and memory | Evolving group | owner migration |
| tools registry/execution | owner must be confirmed | blocked until claimed |
| sandbox/workspace | owner must be confirmed | blocked until claimed |
| minimal Branch=1 composition | Reasoning integration + Architecture review | lands in `integrate/reasoning` |
| broader workflows and entry points | long-term owner OPEN | deferred until claimed |

Ownership includes semantics, compatibility, tests, documentation, and review.
Directory placement alone does not transfer ownership to Group 0.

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

TRAINING/FULL capture requires the six v2 rollout tensors:

```text
prompts, responses, input_ids, rollout_log_probs,
attention_mask, position_ids
```

At the input boundary, `input_tensor_batch["input_ids"]` means prompt-only
tokens and does not need all six output fields. At the output boundary,
`tensor_batch["input_ids"]` means the full prompt-plus-response sequence and
all six fields above are required. In inherited v2 data,
`rollout_log_probs == -1` is a padding sentinel: capture preserves it for audit,
while Learning must mask padded positions with the response/attention masks
before computing training objectives.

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
produced after inference. `InferenceCaptureRevision` reserves their sidecar
schema, but its writer and chain validation remain a Learning-owned follow-up.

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
context manager. Multiple readers remain supported.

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
- concrete tools, sandbox and workspace (unowned and outside current publish
  scope);
- Solver/Verifier/revise/stop implementation;
- Evolving memory/skills/multi-agent policy;
- scheduler, branch search, global budget, checkpoint and UI;
- universal registry and wholesale legacy compatibility.

Reviewers should decide before Schema/interface freeze:

1. whether the pinned v2 six-field contract and input/output `input_ids`
   semantics are the intended Learning baseline;
2. concrete vLLM raw-field normalization and `n > 1` row mapping;
3. whether Learning accepts responsibility for masking the inherited `-1`
   `rollout_log_probs` padding sentinel;
4. retention/privacy/encryption for prompts, ground truth and tool/verifier data;
5. whether and when Tools and Sandbox/Workspace receive owners and enter scope;
6. whether any persistent field needs compatibility adjustment before Schema
   freeze;
7. whether Learning needs durable post-rollout rewards/advantages, and therefore
   must own the `InferenceCaptureRevision` writer and revision-chain validator.
