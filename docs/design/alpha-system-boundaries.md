# RFC: Responsibility Boundaries for AlphaApollo, AlphaDiana, AlphaHebe, and AlphaCore

Status: Proposed, pending discussion and agreement. Date: 2026-10-28.

This document proposes target boundaries for the four systems and a phased migration plan. The proposal has not been implemented. If adopted, Apollo's formal evaluation responsibilities move to Diana, training and improvement policies move to Hebe, and shared mechanisms move to Core. Publishing this document does not approve every interface change; existing interfaces retain their semantics until compatibility decisions are made.

## 1. Proposed decisions

| System | Core responsibility | Main outputs |
|---|---|---|
| Apollo | Reason and act on a given task using a published model/policy and available capabilities | Answers, actions, raw trajectories, execution observations |
| Diana | Define and execute evaluation/measurement protocols and produce verifiable measurements | Scores, measurements, coverage, reports, protected evaluation evidence |
| Hebe | Use permitted feedback to modify persistent candidates and decide selection, training, and promotion | Candidates, checkpoints, improvement history, promotion decisions |
| Core | Provide shared data contracts, identities, content references, and execution primitives | Lightweight records, shared IO, optional backend adapters, compatibility configuration |

Ownership follows who makes each decision, rather than whether a function calls a model or contains score/evaluate/dataset in its name. Diana's LLM judges and Hebe's proposers can call models. Apollo owns task-solving methods; it is not the mandatory entry point for every model call.

Apollo's "pure inference" includes multi-turn agent loops, tool use, planning, search within a task, self-checks, retries, ensembles/voting, budget control, and observation recording. It does not own official benchmark gold answers, final scoring policies, cross-task statistics, or training/promotion control.

Diana continues to support harnesses other than Apollo. Its base installation should not require Apollo or the GPU training stack.

## 2. Migration inventory grounded in current code

| Current component | Proposed treatment | Rationale |
|---|---|---|
| Apollo workflows/scoring.py | Move evaluation-cell orchestration and gold-based grading to Diana | It already runs run_workflow before scoring with gold answers. [E01] |
| Apollo workflows/report.py | Move to Diana | Aggregation across repeated experiments, denominators, paired comparisons, and reporting belong to measurement. [E02] |
| Apollo workflows/run.py | Split responsibilities | Keep pure run_workflow execution; move experiment scheduling across cells/seeds to Diana. [E03] |
| Benchmark grading in Apollo common/grader | Move to Diana scorers/benchmarks | The evaluator owns official correctness, answer normalization, and environment success criteria. |
| Apollo common/grader/declared.py | Keep on the inference side | Extracting candidate declarations for voting differs from grading against reference answers. [E04] |
| Apollo reasoning/verification | Split by capability | Public problem/candidate verification currently feeds the next reasoning step; do not move the entire directory. [E05] |
| Apollo common/trajectory/metrics.py | Move authoritative measurement reducers to Diana | It reconstructs measurements from persisted events and handles partial/unavailable evidence; event production stays with the executor. [E06] |
| Apollo reasoning/robotics/evaluator.py, metrics.py, accounting.py | Move experiment protocols and measurement to Diana | Episode scheduling, validity, retries, statistics, and evidence accounting belong to evaluation. [E07] |
| Apollo reasoning/robotics/controller.py | Split roles | Policy actions stay in Apollo; Diana's harness controls benchmark reset/initial-state, horizon, success, and validity protocols. |
| Apollo benchmark data preparation and official evaluator bindings | Move to the corresponding Diana benchmark | Sources, membership, answers, scoring criteria, and official environment identities need to be managed together. |
| Training policies and recipes in Apollo learning | Target ownership: Hebe | Algorithm selection, training budgets, data, and objectives belong to improvement; numerical execution still relies on the official backend. |
| Generic Apollo tensor/config/backend adaptation | Optional Core adapter | For example, alpha-verl-adapter; do not copy the official verl algorithm implementations. |
| Scorer/runtime/evaluation/dataset/calibration in Hebe integrations/diana/measurement | Move the evaluation implementation to Diana | These files already declare evaluator ownership but are distributed by Hebe. [E08], [E09] |
| Hebe's Diana calls, candidate binding, and feedback projection | Keep in Hebe integrations | They serve optimization and access control, rather than implement the evaluator. |
| Hebe SFTSelection, search, and promotion | Keep in Hebe | They determine improvement policies and candidate selection. [E10] |
| Apollo's optimization application composition entry points | Target Hebe or a separate composition entry point | Apollo's deployable inference path should not own the optimizer through a reverse dependency; CLI/API changes require a separate compatibility decision. |

The first migration should not move whole directories according to this table. Each item needs an inventory of callers, schemas, resource paths, tests, and implementation identities.

## 3. Semantic boundaries to preserve

### 3.1 Online self-checks and formal evaluation

Public proof checkers, compilers, public tests, and model critiques can be Apollo inference capabilities. They help the current task-solving process continue.

Hidden tests, reference answers, holdout labels, and official metric definitions belong to Diana. If an experiment permits an online feedback oracle, its permissions, call budget, feedback contents, and experiment identity must be explicit. The final evaluator must not silently become an inference tool.

Shared deterministic checkers can enter small common components when there is a real shared need; their evaluation permissions and benchmark interpretation remain with Diana. Apollo should not import the Diana application package merely to use an online verifier.

The existing VerificationResult contains Apollo AgentResult and cannot move directly into Core. Keep the native object or project it through neutral content references. [E05]

### 3.2 Raw observations and measurement interpretation

- Request tokens, latency, tool calls, termination reasons, errors, and model publication: collected by the actual executor.
- Online token/time budgets: controlled by the executing Apollo/Hebe/backend component.
- Evidence completeness, statistical denominators, coverage, pass@k, cost price tables, and aggregation rules: defined by Diana.
- Generic usage/event records, units, and content references: may be maintained by Core.
- Training diagnostics such as loss and gradient norm: produced by the training backend and used by Hebe for training control. Diana may analyze these artifacts without taking over all training-loop logging.

Unknown must not become measured zero; invalid must not become incorrect. Unscoreable cases, scorer failures, execution failures, and valid zero scores must remain distinct. Diana and Apollo already implement relevant semantics that need item-by-item comparison during migration. [E06], [E11]

### 3.3 Reward, objective, and promotion

Diana produces score/success and availability evidence under a fixed task protocol. Hebe maps permitted measurements into training/search objectives and decides mixture weights, constraints, and promotion policy. Core adapters convert an already-defined training signal into backend inputs; native loss/advantage computation remains in the official framework or an explicit algorithm extension.

The objective/reward transform must itself be versioned and included in training identity. Changing reward shaping, length normalization, weights, or constraints changes the experiment. Preserve the original Diana measurement, the transformation rules and their digest, and the transformed training reward, rather than only the final scalar.

Apollo environments may return online feedback permitted by the protocol; this does not give Apollo authority over formal evaluation. Result retrieval, length normalization, and final-token attribution in the current reward_manager should be treated separately. [E12]

Hebe improving a judge is improvement; Diana running a judge and measuring its accuracy and cost is measurement. A judge candidate participating in search cannot change the external standard used to evaluate itself during that search.

### 3.4 Environments and resource lifecycles

Apollo observes and acts through injected environment/session capabilities. Diana owns the task/reset/validity protocol for benchmark sessions. Shared process or container mechanisms may enter Core; domain rules do not.

The creator of a resource is responsible for closing it. Arbitrary consumers must not destroy borrowed sessions/clients. Success, failure, cancellation, and timeout paths all require complete cleanup and explicit evidence status.

## 4. Dataset responsibilities across four layers

| Content | Owner |
|---|---|
| DatasetRef, source revision, item/member identity, content digests, manifests, caching, and generic IO | Core data layer |
| AIME/HLE/Math/Robotics/PerturbHD source adaptation, normalization, official splits, gold, hidden tests, and grader bindings | Diana benchmarks |
| Training sample selection, filtering, synthesis, curriculum, mixture weights, and training data lineage | Hebe |
| Inference input rendering, public knowledge bases/RAG evidence, and model input/output conversion | Apollo |
| Padding, loss masks, torch Dataset, and verl collators | Optional training adapters |
| Raw and derived data files, model weights, and large evaluation assets | External versioned storage or images; Git stores manifests/build recipes |

Core owns storage and reading mechanisms, not all data or the authority to grant access to protected assets.

Despite the name of Apollo data_preprocess/core.py, PreparedExample requires answer and grader_id and contains public/private and evaluation semantics. It cannot become a shared DatasetRecord unchanged. [E13] Diana BenchmarkTask also contains ground_truth and cannot directly serve as Apollo's public input type. [E14]

Additional component decisions:

- Apollo's AIME preparer and Diana's AIME benchmark both encode source and answer semantics. Align them and select Diana as the sole owner. [E15]
- Move PerturbHD's official source registry, split reconstruction, protected labels, evaluator image, and freeze together as a complete benchmark lifecycle into Diana. [E16]
- Move calibration/holdout data and correctness labels for Hebe HLE measurement into Diana; Hebe retains permitted feedback and candidate improvement policy. [E08]
- score_matrix in bio/target_scoring.py applies a frozen mapping to produce predictions. It is inference postprocessing and should not move to Diana merely because its name contains scoring. Fitting that mapping belongs to the Diana protocol if it is fixed benchmark calibration, or to Hebe if it is an optimized model policy. [E17]
- SFT top-k/success thresholds belong to Hebe. Do not apply SFT sample filtering to complete GRPO groups. [E10]

A source split named train is not automatically permitted for a particular training run. Run purpose and benchmark protocol must be bound separately. When multiple solver responses correspond to one item, preserve calibration/holdout separation at the item level.

Core's Parquet/HuggingFace support uses optional dependencies. Installing lightweight records must not force installation of Arrow, datasets, or Torch.

## 5. Target interfaces and dependency direction

These are proposed responsibility interfaces, not existing APIs or a requirement to freeze every type at once.

~~~text
Apollo:
  execute(public_task, execution_spec, capabilities) -> execution_outcome

Diana:
  evaluate(subject_adapter, benchmark_spec, dataset_ref) -> evaluation_report
  analyze(execution_evidence, measurement_spec) -> measurement_report
  collect_training(sampling_plan, policy_context) -> training_batch_envelope

Hebe:
  improve(candidate_ref, objective, evaluation_port, training_port)
    -> candidate_artifacts + decision_history

Core:
  ContentRef / PolicyIdentity / DatasetRef
  Shared training records / neutral execution and usage records
  Purpose-specific, versioned manifests and wire codecs
~~~

Diana's existing EvaluationRunner.compute and analyzer provide integration points. Extend their adapters instead of creating a second evaluation system in parallel. [E18] Offline rescoring must bind the same raw evidence to a new scorer identity without requiring another model run.

~~~mermaid
flowchart TD
  H[Hebe improvement control] --> HI[Hebe evaluation integration]
  HI --> D[Diana evaluation and sampling]
  D --> DA[Diana Apollo subject adapter]
  DA --> A[Apollo inference execution]
  H --> T[Optional training adapter]
  A --> C[Core contracts and shared mechanisms]
  D --> C
  H --> C
  T --> C
  T --> V[Official training framework]
~~~

The diagram shows code/call direction; feedback returns through artifacts. Diana's Apollo adapter is optional and may use a Python API or an isolated worker. Diana's base package does not need to depend on Apollo. Core must not import any application.

## 6. Input and evidence exchange

1. Diana holds the complete benchmark task and protected targets, and explicitly constructs a public task projection.
2. Apollo receives public inputs, permitted resources, and a fixed execution configuration, then returns candidates and raw evidence.
3. Diana associates the evidence with private targets and produces a report containing validity, coverage, and implementation identity.
4. Hebe's integration layer projects authorized feedback and selects the next candidate or training data. Final evaluation information must not flow back into training without permission.
5. Hebe produces a new version and Diana evaluates it under a fixed comparison protocol. Hebe records the promotion decision; Apollo explicitly loads the selected new version.

Apollo should not receive the complete BenchmarkTask and rely on a promise not to read ground_truth. Public projections require a field allowlist; files, directory mounts, and access credentials must also be isolated. Replacing an object with a DTO does not by itself prove access isolation.

Preserve the existing separation between protected promotion tasks and training/search tasks, feedback authorization, and evaluator identity. [E19]

## 7. Proposed directory layout

These are target locations for responsibilities. They do not require creating empty directories; the existing structure can evolve incrementally.

~~~text
AlphaApollo/alphaapollo/
  reasoning/                  # runtime, planning, public verification
  workflows/                  # inference composition and pure execution entry points
  inputs/                     # public inputs/evidence and domain model conversion
  integrations/               # execution capability adapters

AlphaDiana/alphadiana/
  benchmarks/<benchmark>/     # source/tasks/splits/protocol/scoring
  harness/apollo/             # optional subject adapter
  scorer/                     # correctness/judge
  analysis/                   # metric/reducer/report
  measurement/                # domain logic such as judge measurement
  training/                   # public entry points for controlled sampling/capture

AlphaHebe/alphahebe/
  methods/ search/ control/   # improvement, decisions, and promotion
  data/                       # selection/synthesis/curriculum, as needed
  integrations/diana/         # calls, binding, authorized feedback
  integrations/verl/          # training backend composition

AlphaCore/
  src/alphacore/
    identity.py
    training/
    data/                     # refs/manifest/integrity, optional IO
    telemetry/                # neutral raw observations, as needed
    generation/
  packages/alpha-verl-adapter/
  compatibility/             # version policy and exact tested combinations
~~~

## 8. AlphaCore distributions and public APIs

### 8.1 Two distribution packages

- alpha-core / alphacore: initially limited to identity, shared training records, validation, and wire codecs. Retain the current Python >=3.10 baseline as the proposed minimum; the base package depends only on the standard library.
- alpha-verl-adapter / alpha_verl_adapter: an optional training integration package, released independently from the same repository, adapting Alpha contracts to a pinned official verl version in a separate training environment.
- Add generation, data IO, telemetry, and similar capabilities later when there is a real shared need. SDKs, Arrow, Torch, and other heavy dependencies do not become mandatory dependencies of the base records package.
- Core and its adapters do not import Apollo, Diana, or Hebe. Applications inject their execution, scoring, and sampling implementations through ports.

### 8.2 Initial training contracts

The following APIs are candidates, not a frozen new version. The first extraction preserves the fields and validation already shared by Hebe and Diana.

| Type | Fields |
|---|---|
| PolicyIdentity | weights_digest, tokenizer_digest, chat_template_digest |
| SamplingPlan | round_id, policy, task_ids, group_size, max_new_tokens, temperature, seed |
| TokenTurn | prompt_token_ids, response_token_ids, response_mask, behavior_log_probs |
| TrainingSample | round_id, task_id, sample_index, policy, turns, reward, success |
| TrainingBatch | plan, samples |

~~~python
from alphacore.identity import PolicyIdentity
from alphacore.training import SamplingPlan, TokenTurn, TrainingSample, TrainingBatch
from alphacore.training.validation import validate_for_algorithm
from alphacore.training.wire import decode_batch, encode_batch

batch = decode_batch(document)
validate_for_algorithm(batch, algorithm="grpo")
wire = encode_batch(batch, schema="alphahebe.training-batch.v2")
~~~

PolicyIdentity retains full SHA-256 constraints. Model names and short fingerprints cannot replace weights/tokenizer/template identity. Preserve batch round/policy consistency, task × sample_index completeness, and token/mask/logprob alignment requirements.

Readers retain existing v1/v2 behavior covered by fixtures; the initial writer explicitly emits the current v2. Moving source ownership does not require renaming historical schemas. Do not add default fields such as metadata for convenience in the first extraction: Hebe's SFT data digest uses canonical mappings such as asdict, so even an empty field may change dataset identity. [E20], [E10]

### 8.3 Evidence and model publication

Introduce TrainingBatchEnvelope explicitly in a later step to associate a batch with per-sample capture references and a collection manifest. Do not silently trim the original Diana archive. Batch and envelope digests use separately versioned profiles.

~~~text
ContentRef:
  uri / sha256 / media_type / schema

TrainingBatchEnvelope:
  batch / capture_refs / collection_manifest

PublishedPolicy:
  step / publication_id / policy / live_generation_handle

CollectedBatch:
  envelope / publication_id

RolloutProvider.collect(PublishedPolicy) -> CollectedBatch
TrainingBackend.train(job, rollout=provider) -> TrainingReceipt
~~~

A live handle is only for injection within a worker; cross-process communication carries serializable jobs/manifests. The backend checks the live publication before and after sampling, the Diana adapter verifies attestation of actual calls, and the receipt links batch/envelope identities to the checkpoint. Comparing caller-supplied strings is insufficient proof of model identity.

### 8.4 Generation and verl boundaries

Generation extraction should first preserve existing GenerationRequest/GenerationResponse/GenerationBackend behavior, batch identity, and ordering. [E21] Verify Diana's parameter-omission, partial-evidence, retry, and timeout rules individually; do not force them into a universal request object.

alpha-verl-adapter can contain batch/tensor conversion, configuration resources, rollout integration, publication/checkpoint binding, and training receipts. Official verl continues to provide workers, the training engine, native loss/advantage computation, and parameter updates. Do not copy its source into another framework.

Apollo's current trainer already has a substantial custom fit(), so a thin adapter is the target, not the current state. [E22] Inspect extension points in the pinned upstream version before extracting the required hooks. Preserve numerical behavior; moving the whole trainer and maintaining a permanent upstream copy is insufficient.

Hebe retains training plans, SFT selection, and reward/objective policy. Diana remains responsible for training sampling and scoring. SFT consumes selected data artifacts; GRPO preserves complete groups. Their filtering rules must not be mixed.

## 9. Third-party dependencies and version governance

The AlphaCore repository maintains shared compatibility policy. The alpha-core base package declares only dependencies it actually needs. Applications that use a library directly still declare it as a direct dependency rather than relying on incidental installation through Core.

| Layer | Purpose | Owner |
|---|---|---|
| pyproject dependency declarations | Direct dependencies and supported ranges | The consuming package |
| Shared constraints / sources manifest | Shared version constraints, source URLs/commits, and patch ownership | Core compatibility maintainers and consumers jointly review |
| Complete lockfiles / images | Exact dependencies and build artifacts for a specific environment | That environment's maintainers |
| Tested combinations | Tested application commits, Core versions, environments, and evidence | Cross-repository integration maintainers |

Installing alpha-core does not automatically apply constraints stored in its repository. Installation scripts/CI must explicitly consume a pinned configuration version. Constraints cannot resolve contradictory requirements. Maintain version ranges, complete lockfiles, and actual test matrices separately.

- One Python environment needs a compatible dependency combination. Isolated workers may use different versions, provided their exchange protocols and artifacts are validated.
- Validate verl, Torch, inference engines, CUDA, Python, build artifacts, and images together as a GPU-stack combination.
- Do not copy ordinary third-party packages into Core. Where source or patches are necessary, record upstream/fork commits, patch digests, and maintenance ownership within the relevant adapter/build scope.
- A shared directory does not require a single environment. Diana harnesses and Apollo Robotics/Bio domain environments retain their own lockfiles.
- From the first consumer of extracted code, include Core's version, exact source, effective code/resource digests, and actual import origin in run identity. Do not wait for a later generic manifest API.

Suggested compatibility metadata layout:

~~~text
compatibility/
  policy.toml
  sources.toml
  constraints/
    evaluation.txt
    training-verl.txt
  tested-combinations.toml

packages/alpha-verl-adapter/
  pyproject.toml
  environments/<profile>/     # only jointly maintained training environments
~~~

The reviewed baselines already use different pinned combinations: Apollo's verl gitlink is 1876b06d0a3e4e71e06230be10af14492ca8a75b, while Hebe's training pin is 74cebc50d424d91a0de967291cf070907c05a47b. Do not silently align or upgrade them during source migration. [E23]

Apollo's math-evolve and Hebe's evox-problems also pin different SkyDiscover commits. First determine whether they must run in the same environment, then validate a common version or retain isolation. Moving dependency declarations into Core does not itself resolve this difference. [E24], [E25]

## 10. Migration sequence

| Phase | Deliverable | Gate |
|---|---|---|
| B0: Boundary decisions | This RFC, unique owners, related issue/PR mapping, and schema inventory | Resolve in-flight design choices that would overturn the interfaces; do not require every repository issue to be closed |
| B1: Execution/evaluation interface | Diana Apollo adapter, explicit public inputs, and raw evidence contracts | Fixed-task inference behavior is unchanged; protected inputs do not leak into inference |
| B2: Small end-to-end pilot | Select one text benchmark and move scoring/report plus required loaders/reducers | Compare replay of fixed evidence, covering valid, incorrect, invalid, failed, and missing-usage cases; one scoring owner after cutover |
| B3: Remaining measurement ownership | Hebe judge measurement → Diana; then individual Math/Bio/Robotics benchmarks | Preserve protected splits, environment/resource identities, and measurement policy; accept each module independently |
| B4: Shared data mechanisms | Extract genuinely duplicated refs/manifest/IO into Core | At least two direct consumers; shared packages have no application dependencies; existing data digests do not change silently |
| B5: Complete improvement ownership | Training/optimization control in Hebe; backend adapters in Core | Complete SFT/GRPO numerical, publication, and independent evaluation acceptance checks |

Apollo's embedded alphahebe and the standalone Hebe have diverged. Before a migration that runs them together, decide on one distribution source and align APIs; do not simply delete the copy. Merge necessary fixes for the selected components into each repository's main and pin an actually validated set of commits and environments. Unrelated development can continue; experimental branches do not all need to merge.

Core's base records and identity inventory can be prepared alongside B0/B1. B2 need not wait for every complex benchmark to migrate, and B4 should not block B2 in pursuit of unifying all datasets.

B5 must at least verify that SFT updates weights and that Diana can reload the checkpoint; GRPO performs at least two sampling/update rounds and uses the new publication; and numerical tolerances for tensors/logprobs/advantages on fixed inputs are declared in advance. Cover complete groups, masks, tokenizer/template identity, baseline invariance, and failure cleanup. Internal training diagnostics do not replace Diana's independent promotion evaluation.

Complete necessary fixes independently. Review relocation, scoring-rule changes, and version upgrades separately. A migration can use a one-time comparison on fixed evidence, but should not maintain two authoritative evaluators indefinitely. Prefer existing execution evidence for comparing old and new scoring so model randomness does not obscure migration differences.

## 11. Acceptance and rollback

- Apollo's base package can run inference independently without Diana, Hebe, or the training stack.
- Diana can evaluate Apollo in an optional environment while retaining other harnesses; Apollo does not import Diana in the reverse direction.
- On identical evidence, preserve scores, denominators, coverage, error classifications, and historical digests that are designated unchanged.
- Online self-check, voting, and test-time search behavior is not accidentally removed.
- Validate public/private fields and actual file-access boundaries. Held-out data does not enter training or optimizer context.
- Historical schema names may retain their original prefixes. Upgrade readers before switching writers for new schemas.
- Extracted code immediately participates in execution identity, including Apollo, Diana, Core, benchmark, scorer/reducer, source revision, environment, and model identities.
- Validate package installation, resource loading, and actual import origins outside the checkout. Do not hide dependency cycles with sys.path changes.
- Roll back a complete pinned run combination. Preserve new artifacts and use their corresponding readers; old environments must not rewrite unknown formats.
- List unexecuted GPU/provider/container checks as not run. Import smoke tests do not replace end-to-end acceptance.

## 12. Roles of the document and tracking issue

Use both:

- One version-controlled Markdown RFC explains boundaries, rationale, alternatives, interfaces, migration, and acceptance. Its status moves from Proposed to Accepted and is revised through subsequent decisions.
- One umbrella tracking issue links a fixed RFC version and records owners, blockers, repository-specific child issues, and phase acceptance.
- Each repository uses child issues and PRs for independently reviewable migration units. Every PR links its child issue and RFC version.
- Publishing or merging a Proposed RFC does not automatically approve implementation. Accepted requires an explicit decision record. Merging the document does not close the overall migration tracker.
- Do not maintain four complete RFC copies across four repositories or turn the tracker into one enormous implementation PR.

Core does not yet exist. Keep the canonical RFC initially at Apollo's docs/design/alpha-system-boundaries.md and create the umbrella tracking issue in Apollo; Diana/Hebe child issues link to it. If the authoritative document later needs to move to Core, make that a deliberate migration and retain a forwarding note at the original location.

Section 14 lists existing related work and its relationship to this proposal. The umbrella issue coordinates the additional scope introduced here and reuses existing implementation tasks without reassigning or closing them.

## 13. Decisions still to confirm

1. Whether to accept this definition of pure inference: retain online public verification and test-time search; move formal evaluation and training control out of Apollo.
2. Align with the small initial AIME deliverable already proposed in Diana #124 and confirm exact tasks and execution baselines. Do not start a duplicate pilot or assume the existing implementations are equivalent.
3. Whether the public APIs/CLIs selected for cutover may introduce breaking changes, and what compatibility period is required. Relocation must not silently remove entry points.
4. Which exact commits/environments form the migration baseline. A combination of current main branches is not automatically a supported run combination.
5. Maintainers and child issues for each component. This document does not preassign people or deadlines.

## 14. Related work and coordination

The following statuses are a snapshot queried on 2026-10-28 and must be rechecked before implementation. Related open/closed issues and PRs were searched across all three repositories using terms including AlphaCore, measurement, evaluation, and boundaries, and the directly related items below were read. Publishing this RFC does not automatically close, reassign, or accept those tasks.

| Existing work | Status | Relationship to this RFC |
|---|---|---|
| [Apollo #611: Shared infrastructure and plugins](https://github.com/tmlr-group/AlphaApollo/issues/611) | Open | This RFC details four-system boundaries, packages, and dependency governance. The first memory/context capability milestone remains tracked by #611. Coordinate implementation priorities without silently replacing existing commitments. |
| [Diana #124: Evaluate Apollo in Diana and migrate evaluation](https://github.com/tmlr-group/AlphaDiana/issues/124) | Open | Reuse directly as the B1/B2 workstream. It already covers ApolloAgent, public inputs, result conversion, and a small AIME deliverable; do not create a duplicate child issue. |
| [Apollo #608: Code quality and consistency on main](https://github.com/tmlr-group/AlphaApollo/issues/608) | Open | Treat items affecting migration interfaces as module prerequisites; do not require the entire tracker to close before starting. |
| [Apollo PR #620: Workflow graph/plan/persistence](https://github.com/tmlr-group/AlphaApollo/pull/620) | Open | It is changing execution and persistence ownership. Align with its final API before extracting the corresponding modules. |
| [Apollo PR #622: Pi sampling and compaction usage](https://github.com/tmlr-group/AlphaApollo/pull/622) | Open | It affects the baseline for raw observations and usage on failure. Preserve these behaviors during migration. |
| [Apollo #619: Agent-driven harness optimization](https://github.com/tmlr-group/AlphaApollo/issues/619) | Open | Preserve Fast/Middle/Slow improvement experiments. Its adaptive cheap evaluator is versioned development feedback and must not replace official evaluation standards. |
| [Diana PR #128: Direct VLA](https://github.com/tmlr-group/AlphaDiana/pull/128) | Open | Robotics migration reuses its native benchmark/worker/scoring direction. This path does not require a runtime import of Apollo. |
| [Hebe #11: Measurement agent](https://github.com/tmlr-group/AlphaHebe/issues/11) | Open | Existing requirements and acceptance criteria for judges, protected data, and measurement. |
| [Hebe PR #44: Reference-free judges](https://github.com/tmlr-group/AlphaHebe/pull/44) | Merged | Implementation baseline for physical migration. Merging does not mean every live-model/consumer handoff is complete. |
| [Hebe #14: SFT/GRPO/GEPA/Meta-Harness baselines](https://github.com/tmlr-group/AlphaHebe/issues/14) | Open | Preserve Diana's sampling ownership and existing baseline workflows; migration does not require stopping all experiments first. |
| [Hebe PR #43: Native GRPO numerical and routing evidence](https://github.com/tmlr-group/AlphaHebe/pull/43) | Merged | Training adapter extraction must preserve its defined support scope, publication checks, and numerical acceptance requirements. |

Hebe #11/#14 currently permit an evaluator-owned implementation to live as a Diana plugin distributed within Hebe. Physically moving formal evaluation logic into Diana is therefore a new ownership decision proposed by this RFC, not a claim that the current implementation violates the original requirements. Preserve existing workflows and acceptance criteria until the decision is accepted and migration is complete.

## 15. Code evidence and baselines

Read-only review baselines:

- Apollo b7d7644a37f0ff5abf43b062ac1a0321311287f7
- Diana 40d3c28f0f3f1265c904238a7a4f2404dce62c2a
- Hebe f427f772e7245112ba7f23817febc81e4a53929d

The links below point to those baselines, not necessarily the latest remote state.

[E01]: https://github.com/tmlr-group/AlphaApollo/blob/b7d7644a37f0ff5abf43b062ac1a0321311287f7/alphaapollo/workflows/scoring.py#L15
[E02]: https://github.com/tmlr-group/AlphaApollo/blob/b7d7644a37f0ff5abf43b062ac1a0321311287f7/alphaapollo/workflows/report.py#L15
[E03]: https://github.com/tmlr-group/AlphaApollo/blob/b7d7644a37f0ff5abf43b062ac1a0321311287f7/alphaapollo/workflows/run.py#L196
[E04]: https://github.com/tmlr-group/AlphaApollo/blob/b7d7644a37f0ff5abf43b062ac1a0321311287f7/alphaapollo/common/grader/declared.py#L14
[E05]: https://github.com/tmlr-group/AlphaApollo/blob/b7d7644a37f0ff5abf43b062ac1a0321311287f7/alphaapollo/reasoning/verification/base.py#L3
[E06]: https://github.com/tmlr-group/AlphaApollo/blob/b7d7644a37f0ff5abf43b062ac1a0321311287f7/alphaapollo/common/trajectory/metrics.py#L113
[E07]: https://github.com/tmlr-group/AlphaApollo/blob/b7d7644a37f0ff5abf43b062ac1a0321311287f7/alphaapollo/reasoning/robotics/evaluator.py#L132
[E08]: https://github.com/tmlr-group/AlphaHebe/blob/f427f772e7245112ba7f23817febc81e4a53929d/alphahebe/integrations/diana/measurement/dataset.py#L1
[E09]: https://github.com/tmlr-group/AlphaHebe/blob/f427f772e7245112ba7f23817febc81e4a53929d/alphahebe/integrations/diana/measurement/evaluation.py#L20
[E10]: https://github.com/tmlr-group/AlphaHebe/blob/f427f772e7245112ba7f23817febc81e4a53929d/alphahebe/search/model/selection.py#L25
[E11]: https://github.com/tmlr-group/AlphaDiana/blob/40d3c28f0f3f1265c904238a7a4f2404dce62c2a/alphadiana/analysis/measurements.py#L25
[E12]: https://github.com/tmlr-group/AlphaApollo/blob/b7d7644a37f0ff5abf43b062ac1a0321311287f7/alphaapollo/learning/on_policy/reward_manager/episode.py#L27
[E13]: https://github.com/tmlr-group/AlphaApollo/blob/b7d7644a37f0ff5abf43b062ac1a0321311287f7/alphaapollo/data_preprocess/core.py#L152
[E14]: https://github.com/tmlr-group/AlphaDiana/blob/40d3c28f0f3f1265c904238a7a4f2404dce62c2a/alphadiana/benchmarks/base.py#L27
[E15]: https://github.com/tmlr-group/AlphaDiana/blob/40d3c28f0f3f1265c904238a7a4f2404dce62c2a/alphadiana/benchmarks/aime/benchmark.py#L30
[E16]: https://github.com/tmlr-group/AlphaApollo/blob/b7d7644a37f0ff5abf43b062ac1a0321311287f7/alphaapollo/data_preprocess/bio/perturbhd/evaluator.py#L18
[E17]: https://github.com/tmlr-group/AlphaApollo/blob/b7d7644a37f0ff5abf43b062ac1a0321311287f7/alphaapollo/data_preprocess/bio/target_scoring.py#L88
[E18]: https://github.com/tmlr-group/AlphaDiana/blob/40d3c28f0f3f1265c904238a7a4f2404dce62c2a/alphadiana/api.py#L81
[E19]: https://github.com/tmlr-group/AlphaHebe/blob/f427f772e7245112ba7f23817febc81e4a53929d/alphahebe/integrations/diana/sampling.py#L66


[E20]: https://github.com/tmlr-group/AlphaHebe/blob/f427f772e7245112ba7f23817febc81e4a53929d/alphahebe/search/model/sampling.py#L26
[E21]: https://github.com/tmlr-group/AlphaApollo/blob/b7d7644a37f0ff5abf43b062ac1a0321311287f7/alphaapollo/common/generation/base.py#L397
[E22]: https://github.com/tmlr-group/AlphaApollo/blob/b7d7644a37f0ff5abf43b062ac1a0321311287f7/alphaapollo/learning/on_policy/trainer.py#L16
[E23]: https://github.com/tmlr-group/AlphaHebe/blob/f427f772e7245112ba7f23817febc81e4a53929d/alphahebe/integrations/apollo/pin.json#L2
[E24]: https://github.com/tmlr-group/AlphaApollo/blob/b7d7644a37f0ff5abf43b062ac1a0321311287f7/pyproject.toml#L136
[E25]: https://github.com/tmlr-group/AlphaHebe/blob/f427f772e7245112ba7f23817febc81e4a53929d/pyproject.toml#L19
