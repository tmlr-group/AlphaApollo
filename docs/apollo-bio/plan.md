# Apollo-Bio Implementation Plan

[`design.md`](design.md) is the sole contract for tasks, system boundaries, and measurements. This
document states what the code can do, what remains, and how milestones are accepted. PerturbHD gene
hit discovery is the primary implementation track. D1 benchmark selection proceeds in parallel using
the design's Gate A and Gate B rather than a duplicate task definition.

## 1. Mental model and current capability

### 1.1 Runtime model every implementer must understand

Five facts prevent this project from collapsing into “pick one drug, call STATE once, and describe
what happens to the cell”:

1. **Input is a retrieval task:** one query/context plus a frozen gene or compound-dose index—not one
   drug awaiting prediction.
2. **STATE is a feature tool:** it predicts cellular response; it neither sees benchmark hits nor
   decides efficacy.
3. **Output is a proposal revision:** a falsifiable hypothesis, tool/evidence lineage, ranking policy,
   and finite score/rank for every candidate. One gene/drug is one row, not the entire answer.
4. **One round may contain many tool calls:** the Agent reads each observation before choosing the next
   analysis, retrieval, model call, or final proposal.
5. **Evolution changes the ranking strategy:** validation returns aggregates only. Acceptance moves the
   head; rejection rolls back. Candidate-level labels and test results never enter the next round.

Current scope is the hit-identification / virtual-screening stage of traditional discovery. Benchmark
target definition is fixed. New SMILES, hit-to-lead, ADMET, dose optimization, and clinical claims are
out of scope.

Minimal teaching trace:

```text
Seed
  input: frozen query + complete candidate index
  output: initial full ranking, accepted as the head

Round 1
  H1: a particular STATE response pattern should move hits earlier
  Agent → state_predict → reads response artifact
        → response_analyze → reads effect/pathway summary
        → evidence is insufficient → retrieval/specialist call
        → emits complete ranking revision r1
  validation: aggregate primary/guardrail do not improve
  decision: reject r1; seed remains head; retain r1 and all evidence

Round 2
  H2: revise evidence-to-score rule based on the failed aggregate result
  Agent → reads granted cached artifacts → adds tools if needed → emits r2
  validation: preregistered acceptance condition passes
  decision: accept r2; r2 becomes the next parent
```

Code, tests, trajectory, and UI must distinguish candidate, hypothesis, tool observation, proposal
revision, aggregate decision, and accepted head.

### 1.2 What the current code can do

The control plane exists, while formal G1 scientific assets remain incomplete:

1. The `apollo-bio` compatibility implementation can run revision-planning sessions, expose Bio
   tools through MCP, and parse final JSON into a coordinator-owned immutable ranking revision. Its
   main-aligned target must additionally route calls through `environment_factory`,
   `RuntimeEnvironmentSocket`, and real Bio `Environment.step` transitions.
2. STATE → response analysis → complete ranking → aggregate validation → accept/reject → rollback/replay
   is implemented with evidence lineage. The bridge now registers the complete precomputed H5AD and
   returns its matrix ID through a response manifest, but STATE still runs once on the host and the
   Agent does not yet choose a new perturbation and trigger a new VC response each round.
3. The evaluator validates exact index coverage, PerturbHD metrics, validation budgets, and a test-once
   bundle behind an isolated boundary; a synthetic rootless-Podman smoke has passed.

These pieces have run together on a real but non-formal demo. `codex-via-pi / gpt-5.6-sol` received
only `state_predict`; a real Replogle checkpoint generated evidence for 76 compatible candidates;
five proposals ran through `WorkflowExecutor`; Podman returned aggregate metrics; and the UI rendered
the locked result. One revision was accepted and four were rolled back. The compatibility-filtered
K562 slice is not the official evaluation index and has not completed checkpoint-leakage auditing. It
proves executable control flow, not benchmark performance.

The package has one Agent discovery path plus the deterministic `VC-Ridge` control. They write
`demo_run.json` and `vc_baseline_run.json`, respectively.
Ownership follows the repository's domain pattern: preparation is under `data_preprocess/bio`, Bio
execution, evolution, and tools are under `common`, runnable Agent composition is under
`examples/bio`, and the merged cross-domain UI is owned by `demo/`. Each ranking proposal executes
through the generic `WorkflowExecutor`; there is no
domain-specific `workflows/bio` package. Migration from the compatibility manifest to the generic
TrajectoryStore remains separately scoped.

| Capability | Current implementation | Verified | Remaining boundary |
| --- | --- | --- | --- |
| Frozen task | `TaskPackage` schema v2 freezes a model-independent `(pert, pheno)` index, evaluator-contract digest, and manifest digest; checkpoint identity stays in the compatibility report and evaluator-image identity stays in the trusted binding | missing/extra/duplicate candidates and model-coupled schema v1 manifests fail closed | materialize 12 formal units, splits, and hashes |
| VC-only baseline | fixed STATE inference + public-train Ridge calibration + complete predicted-`mean_diff` ranking; no Agent/tools/evolution | real matched K562 demo: VC-Ridge `0.6667` vs Apollo `1.0000` Recall@Budget; accepted-head Recall@FDR is `0.6667` for both; UI shows signed delta and strict provenance match | run the frozen four-dataset × three-seed formal G1 task after leakage audit |
| External Agent | `WorkflowExecutor` → `ExternalAgentRuntime` + strict ranking parser; isolated session/workspace per revision | real 15-round `codex-via-pi / gpt-5.6-sol` with high reasoning; strict schema and candidate coverage | observation-driven multi-tool teaching trace; native `codex exec` MCP remains disallowed because built-ins cannot be disabled |
| Scientific tools | `state_predict`, `response_analyze`, `effect_to_hit_rank`, `artifact_get`, `benchmark_validate`; experimental model-callable `pathway_enrich` compatibility slice | schema, grant, budget, MCP round trip, artifact lineage, real Replogle GPU inference; constructed-DE pathway model smoke | Ruiqiu's sandboxed `response_matrix_inspect`, formal factory, leakage audit, and production Yiming analysis/retrieval/specialist tools with shared sandbox receipts |
| Evolution | immutable parent/head, aggregate comparator, rollback, resume/replay/lock | matched VC seed + 15 trials; exact tested rankings remain paired with aggregate feedback; one improving revision and 14 rollbacks | locked initial/final strategy bundle and multi-seed validation |
| Validation | exact-index preflight and PerturbHD tie semantics | metric golden tests and synthetic Podman smoke | differential reproduction against pinned upstream evaluator/data |
| Test isolation | digest-pinned Podman, validation budget, test-once ledger, atomic bundle | timeout, redaction, concurrency, crash, bundle tests | production image, ACL, leakage audit, label canary |
| Package ownership | execution/MCP/evolution live under `common`; runnable Agent composition lives under `examples`; recorded-data adapters and UI live under `demo` | layout guard rejects `workflows/bio` and the former `examples/bio/ui`; proposals run through `WorkflowExecutor` | generic TrajectoryStore integration remains future work |

### 1.3 Two-week demo split

- **DDL-1 — 2026-08-19:** Xuan closes the reproducible minimum loop. Contributor features are not
  prerequisites.
- **DDL-2 — 2026-08-26:** only independently accepted task, Bio tool sandbox, UI, Bio
  evidence-tool, and model extensions are composed.
- **Final — 2026-08-28:** regression and release freeze; no new functionality.

After `BIO-PR-01` merges, other contributors extend the runnable baseline in parallel using independent
fixtures. Everyone branches from `origin/apollo-bio`, and every feature PR targets `apollo-bio`.
Ownership and dependencies are authoritative in [`ownership.md`](ownership.md).

## 2. Milestone roadmap

```mermaid
flowchart LR
  M0["M0<br/>Freeze G1 task"] --> M1["M1<br/>Reproduce PerturbHD"]
  M0 --> M2["M2<br/>Integrate trusted STATE"]
  M1 --> M3["M3<br/>External Agent + tools"]
  M2 --> M3
  M3 --> M4["M4<br/>Isolated self-evolution"]
  M4 --> M5["M5<br/>Formal G1 evaluation"]
  D0["D1 requirements<br/>design §5.2"] --> M6["M6<br/>Select D1 benchmark"]
  M6 --> M7["M7<br/>Implement and evaluate D1"]
  M4 -. "reuse public pipeline" .-> M7
```

Status vocabulary: `complete` means every gate passes; `partial` means implementation exists but the
gate is open; `not started` means no qualifying result. Unknowns are verification conditions, not
generic blockers.

| Milestone | Status | Goal | Deliverables | Gate |
| --- | --- | --- | --- | --- |
| M0 Freeze G1 | partial | immutable label-free PerturbHD task package | pinned code/data/splits; 12 units; ordered index; public/protected manifests; compatibility/leakage report | revisions and hashes are auditable; no validation/test labels in Agent input; index is not reduced by method intersection |
| M1 Reproduce PerturbHD | partial | prove local evaluator is the same task as upstream | hit construction; Recall@Budget/FDR differential tests; Mean and runnable baselines; four-dataset × three-seed aggregation | pinned-upstream agreement; audited deviations; no invented overall score |
| M2 Trusted STATE | partial | auditable G1 evidence without test leakage | checkpoint/config/map hashes; public basal artifacts; batch inference; Hallmark effects; coverage report | checkpoint did not see target responses/labels; full mapping; nonzero exit/missing row/context mismatch fail closed |
| M3 External Agent + tools | partial | observation-driven hypotheses and full-ranking changes | MCP composition; Ruiqiu's isolated Bio tool sandbox and `response_matrix_inspect`; STATE plus `anndata_qc`/DE/pathway/retrieval/specialist artifacts; teaching trace; grants/costs | all tool contracts in design §4.6 pass; every Yiming tool carries the shared sandbox receipt; trajectory shows non-fixed tool use and observation-dependent choices; no shell/hidden test; every revision covers all candidates |
| M4 Isolated self-evolution | partial | autonomous validation evolution with rollback and no leakage | 3–5 rounds; accepted/rejected/failed revisions; label canary; protected image; replay; fixed budget | STATE lineage per scored revision; aggregate-only feedback; rejected head does not move; no test in Agent catalog/memory |
| M5 Formal G1 | not started | one-shot initial/final/control evaluation and auditable report | locked bundle; test-once receipt; recall curves; 95% CI; baselines; ablations; runtime/cost; trajectory | one test claim; four datasets × three seeds; claims limited to benchmark evidence |
| M6 Select D1 | partial | select a reproducible public drug hit-ranking task that can be audited for STATE | benchmark card; official baseline/evaluator reproduction; Gate A verdict; original IDs/context for Gate B | all Gate A items pass; metric matches official evaluator; rejected candidates have explicit reasons |
| M7 Implement D1 | not started | audit STATE compatibility and reuse the public pipeline | Gate B report; frozen TaskPackage; STATE evidence; initial/final/controls; test-once receipt | official candidates/splits/hits/metric unchanged; complete STATE lineage; reproducible hidden test |

## 3. Milestone work packages

### M0 — Freeze G1 task

- Pin `snap-stanford/perturb-hd@36620ca...`, data, official split pickle, and file hashes.
- Materialize K562, RPE1, HepG2, Jurkat × seeds 1/2/3 as 12 task units.
- Build ordered indexes from trusted splits; labels exist only in protected bundles.
- Record Replogle checkpoint training provenance and reject any unit with target-response leakage.

### M1 — Reproduce PerturbHD

- Differential-test budget boundary ties, FDR tie RNG, phenotype order, and no-valid-cutoff cases.
- Reproduce upstream top-2% hit construction, Mean, and runnable public baselines.
- Preserve per-phenotype/per-seed rows; report phenotype macro then three-seed mean.

### M2 — Integrate trusted STATE

- Build a real external-MCP STATE configuration without validation/test response cells in the tool workspace.
- Batch each task unit once and cache a content-addressed response artifact.
- Produce direction, magnitude, Hallmark effect, and context diagnostics without host paths/raw stdout.

### M3 — External Agent and scientific tools

- Use latest-main `ExternalAgentRuntime(environment_factory=...)`; external sessions call
  runtime-local tools through `RuntimeEnvironmentSocket` and a distinct Bio `Environment.step`.
  Bio MCP stdio is transport-only and must route into the same environment authority.
- Disable built-in shell/file tools. Allow Claude Code, pi, or latest-main `codex_via_pi`; reject native
  `codex exec` MCP while its built-ins cannot be disabled.
- Connect `ExternalAgentRankingProposer` to `StateEvolutionRunner`; coordinator validates hypothesis,
  parent, ranking-policy diff, evidence refs, and full coverage.
- Ruiqiu delivers `BIO-PR-11`: move the current host `run_state_inference` path behind the canonical
  sandbox. The model-visible `state_predict` request contains only task-visible candidate IDs; the
  binding supplies the initial-cell-state artifact, checkpoint, and device grant. The internal
  sandbox request preserves those strict inputs plus the normalized tool request and returns the
  response manifest/matrix, typed tool result, and sandbox receipt. Extend
  `common.execution.sandbox` only with the reviewed
  copy-in/staging and Podman hardening primitives, then configure one per-call rootless-Podman
  scientific-tool sandbox plus
  `response_matrix_inspect` Python demo. A real external model must call it; the sandbox reads the captured VC
  response matrix and returns only independently verified dimension metadata. It is physically and
  logically separate from the protected evaluator sandbox. It must not introduce a Bio-private
  Podman subprocess, host mount, or alternate launcher. GPU selection is an operator-declared grant,
  never a model field; its finite timeout/memory/output caps come from a recorded captured VC run.
- Yiming delivers `BIO-PR-21/22/23` on top of the accepted `BIO-PR-11` request/receipt and evidence
  schemas: AnnData QC, differential expression, pathway enrichment, public Bio retrieval, and one
  concrete task-declared specialist-model adapter. Exact requests, artifact rows, provenance,
  coverage, and fail-closed behavior are frozen in design §4.6; no tool may use an in-process or
  alternate launcher. Every required model argument must come from the initial task/tool schema or a
  preceding visible tool result; task-bound profiles, references, indexes, and models are not model
  arguments.
- After the foundation tools pass, Yiming's staged `BIO-PR-24/25` backlog adds the
  Scanpy/scvi-tools/OmicVerse-derived state-structure and biological-interpretation bundles defined
  in `tool-catalog.md`. These tools are granted selectively per task; low-level preprocessing,
  plotting, arbitrary backend selection, and model training do not become Agent tools.
- Add a two-round annotated trace with one rejection/rollback, one acceptance, and at least one
  observation-dependent perturbation change: round 1 runs sandboxed VC for perturbation set A and a
  Yiming analysis tool; round 2 cites that result, selects set B, and produces a different response
  artifact. A ranking-only change over cached effects is insufficient.
- Capture every call ID, arguments, artifact ref, revision, duration, failure, and cost.

### M4 — Isolated self-evolution

- Run 3–5 unattended validation rounds; record every accepted, rejected, and failed revision.
- Use aggregate-only sandbox receipts and verify label canaries never enter prompts, artifacts, logs, or UI.
- Replay the event stream to reconstruct the same accepted head.
- Lock the initial strategy/control before evolution and final strategy afterward.

### M5 — Formal G1 evaluation

- Atomically evaluate initial, final, and controls in one test-once claim.
- Report official dataset/seed aggregation, confidence intervals, runtime, tool calls, and cost.
- Include random/Mean, STATE-only, retrieval-only, no-evolution, and full Agent ablations.
- State only what the benchmark supports.

### M6 — Select D1 benchmark

Ruiqiu owns only the external benchmark contract and reproduction. Deliver a compact task card with
query, gallery, hidden-positive rule, split, prediction schema, metric, baseline command/result,
original compound identifiers, dose/time/cell context, license, and Gate A verdict. Biology expertise
and LLM/Agent design are not required.

### M7 — Implement and evaluate D1

- Audit the frozen benchmark vocabulary against Tahoe compound-dose mappings without deleting rows.
- Reject ambiguity, unsupported context, or checkpoint leakage; do not repair the benchmark silently.
- Compose the accepted TaskPackage and Tahoe adapter through the same Agent/evolution/evaluation path.
- Run the same baseline, ablation, lineage, and test-once acceptance used for G1.

## 4. Evolution acceptance contract

For candidate revision `c` and accepted head `h`:

1. reject malformed, incomplete, non-finite, unsandboxed, or lineage-free candidates;
2. accept if the preregistered primary metric improves and every guardrail remains within tolerance;
3. on a primary tie, prefer lower cost only if the tie policy was preregistered;
4. otherwise reject and keep `h` unchanged;
5. append every candidate and decision to the audit stream;
6. final test results never become evolution feedback.

## 5. Project definition of done

### G1

- Frozen PerturbHD package and eligible Replogle checkpoint with a defensible leakage report.
- External Agent uses STATE-backed evidence to revise complete rankings over multiple rounds.
- Sandboxed validation, rollback, replay, locked bundle, and test-once evaluation work.
- Official metrics, baselines, ablations, uncertainty, runtime, costs, and trajectories are reported.

### D1

- One public benchmark passes Gate A and Tahoe compatibility passes Gate B.
- Frozen D1 task preserves official candidates, split, hit definition, and metric.
- The same Agent/tool/evolution/evaluation pipeline runs with compound-dose evidence.
- If no candidate passes, publish explicit rejection reports; do not invent a replacement task.

## 6. Mandatory boundaries

- Do not invent tasks, labels, splits, hits, metrics, or candidate subsets.
- Do not call multi-round prose self-evolution without real observations, evidence-backed ranking diffs,
  and accept/rollback decisions.
- Do not use an LLM judge for biological correctness or recover labels from test artifacts/errors.
- Retain accepted, rejected, and failed revisions; do not report only the best run.
- G1 uses audited public Replogle single-gene perturbations. Tahoe is reserved for D1 compatibility.
- New SMILES, combinations, continuous dose/time, variants, overexpression, custom checkpoints, and
  STATE fine-tuning are further work.
- External Agents cannot bypass Bio MCP/ToolBridge to use shell, hidden artifacts, or evaluator backends.
- Specialist models supply evidence but cannot change the candidate vocabulary or benchmark truth.

## 7. Current verification record

- `tests/common/execution/bio`, `tests/common/execution/tools/bio`, `tests/data_preprocess/bio`, and
  `tests/examples/bio` cover task packages, scientific tools, external-Agent revisions, MCP round trips,
  evolution state, PerturbHD metrics, sandbox policy, and test-once failure paths.
- Synthetic Podman smoke covers seed → STATE-informed revision → aggregate validation → acceptance →
  persistence. Synthetic recall is not a benchmark result.
- The real aligned demo covers `codex-via-pi / gpt-5.6-sol` with high reasoning, one `state_predict`
  grant, Replogle GPU inference, a matched VC seed, 15 rounds/calls, one improving revision, 14
  rollbacks, and UI evidence. Its compatibility-filtered 76-candidate slice is not formal;
  accepted-head Recall@Budget is `1.0000` versus VC-Ridge `0.6667`, while Recall@FDR is `0.6667`
  for both.
- The cross-boundary Bio regression passed with **120 passed, 3 skipped**. The broader repository
  suite excluding the known on-policy collection test passed with **1688 passed, 17 skipped**.
- Full-repository `python -m pytest -q` currently stops during existing on-policy collection because
  the environment's `verl` lacks `verl.utils.ray_utils.get_event_loop`. Do not record this as either a
  Bio failure or a full-repository pass.

Run after code changes:

```bash
python -m pytest -q tests/examples/bio tests/common/execution/bio \
  tests/common/execution/tools/bio tests/data_preprocess/bio
ruff check alphaapollo tests
ruff format --check alphaapollo tests
python -m alphaapollo._schema_export
python -m compileall -q alphaapollo tests
git diff --check
```

Record why any formal GPU, large-data, leakage, or hidden-test check was skipped. Keep synthetic,
compatibility-filtered demo, frozen task-unit, and formal benchmark results explicitly separated.
