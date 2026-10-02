# Apollo-Bio Two-Week Demo: Scope, Acceptance, and Ownership

This document is the execution entry point for the two-week demo. It answers six questions: what we
are building, what exists, what is missing, how to build it, how to accept it, and how contributors
work together.

- Scientific tasks, system boundaries, and measurements are authoritative in [`design.md`](design.md).
- Long-term milestone status is authoritative in [`plan.md`](plan.md).
- People, PRs, code ownership, dates, dependencies, and handoffs are authoritative here.

## 1. What we are building

Within two weeks, deliver a runnable and auditable Apollo-Bio demo that makes self-evolution visible:

```text
frozen discovery task
→ External Agent states a falsifiable hypothesis
→ Agent selects and calls STATE / granted scientific tools
→ Agent analyzes evidence and revises the complete ranking
→ sandbox validation returns aggregate metrics
→ accept or rollback, then start the next round
→ UI shows evidence, ranking changes, decisions, and accepted head
```

For an engineer without a biology background, this is iterative retrieval with tools:
`gene/compound = gallery item`, experimental context = `query`, STATE response = `feature`, and
experimental hit = evaluator-private `hidden positive`. Every round outputs a ranking over the entire
gallery.

The final demo must establish:

1. **Real tool loop:** `codex-via-pi / gpt-5.6-sol` actually calls STATE; observations are not prewritten.
2. **Real evolution:** at least five rounds; later proposals cite tool evidence and prior aggregate
   feedback; rejected proposals roll back correctly.
3. **Verifiability:** an external benchmark fixes candidates, splits, labels, and metrics; evaluation
   is isolated and never reveals candidate-level labels.
4. **Explainability:** the UI answers what was hypothesized, which tools ran, what evidence returned,
   how the ranking changed, and why a revision was accepted or rejected.
5. **Extensibility:** one public contract supports a gene task, a drug task, and a Tahoe
   compound-dose adapter without copying the pipeline.

This demo is not a paper result. It does not promise all 12 PerturbHD task units, formal D1
hidden-test performance, new-SMILES optimization, STATE fine-tuning, wet-lab discovery, or clinical
conclusions.

## 2. What already exists

The following baseline was rechecked in this workspace on 2026-08-18.

| Layer | Existing implementation and evidence | Current limitation |
| --- | --- | --- |
| Task contract | `TaskPackage` freezes candidate index, manifest digest, and STATE compatibility; missing, extra, and duplicate candidates fail closed | Formal PerturbHD task units and checkpoint-leakage audit are not materialized |
| External Agent | shared `WorkflowExecutor` → `ExternalAgentRuntime`, Bio MCP bridge, strict ranking parser; real `codex-via-pi / gpt-5.6-sol` run with only `state_predict` granted | The real run changes a ranking, not a perturbation; it reuses the same precomputed STATE evidence each round and does not yet demonstrate an observation-driven VC loop |
| Scientific tools | STATE prediction, response analysis, ranking, artifact, and validation contracts; real Replogle GPU inference | VC runs once on the bare-metal host before the LLM; sandboxed VC, formal G1 factory, retrieval, and specialist evidence remain incomplete |
| Evolution | immutable parent, accepted head, aggregate comparator, rejection rollback, replay, and lock | Real run accepted round 1 and rejected four ties; rollback works but optimization signal is weak |
| Evaluation | exact-index preflight, PerturbHD metrics, rootless Podman, aggregate-only validation, test-once ledger | Current run is a compatibility-filtered validation slice, not a leaderboard task; protected image and label canary remain incomplete |
| UI | reads the real manifest/trajectory and shows workflow, STATE Virtual Cell, revision graph, and accept/rollback | evidence delta, ranking diff, tool cost, and unavailable states need improvement |
| Tests | Bio cross-boundary regression: **120 passed, 3 skipped**; repository suite excluding the known VERL collection test: **1688 passed, 17 skipped** | Full collection still stops at the existing `verl.utils.ray_utils.get_event_loop` import error; formal benchmark assets remain unverified |

The latest aligned local run is
`runs/apollo-bio-gene-demo-gpt56-issue252-aligned/demo_run.json`: 76 STATE-compatible genes, seed plus
five revisions, five STATE calls/artifacts, one acceptance, and four rejection rollbacks. It is a
gitignored local artifact, explicitly a PerturbHD-derived validation slice, and not formal benchmark
performance.

## 3. What remains

| Gap | Why it matters | PR | Due | Completion signal |
| --- | --- | --- | --- | --- |
| Freeze foundational schemas and fixtures | Prevent downstream branches from interpreting TaskPackage, trajectory, and STATE response handoffs differently | `BIO-PR-00` | 08-18 | schema version, three shared fixtures, producers/consumers, and failure behavior are explicit |
| Reproducible minimum five-round demo | Convert a historical run into a clean one-command demo | `BIO-PR-01` | **DDL-1 · 08-19** | one command in a clean output directory runs real STATE, five rounds, Podman validation, and produces the UI manifest |
| Public D1 task contract | No reproduced external drug-ranking benchmark exists yet | `BIO-PR-10` | 08-21 | query, gallery, hidden positives, prediction row, metric, and reproducible official baseline |
| Sandboxed VC and Bio tool foundation | VC runs on the host and Agent-callable Bio tools do not share an isolated execution contract | `BIO-PR-11` | 08-20 | sandboxed VC consumes a captured basal state plus perturbations on an operator-granted GPU and emits a verified response manifest/matrix; a real model then calls `response_matrix_inspect` and receives dimensions plus a typed receipt |
| Evolution UI detail | Current UI does not clearly explain how evidence changes proposals | `BIO-PR-20` | 08-21 | five rounds distinguish evidence, ranking diff, cost, accepted, rejected, and failed states |
| Bio analysis tools | Current response summary does not provide sandboxed QC, DE, or pathway rows | `BIO-PR-21` | 08-22 | `anndata_qc`, `differential_expression`, and `pathway_enrich` pass model-view closure, MCP, and `BIO-PR-11` sandbox-receipt tests without host-only request fields |
| Public Bio retrieval | The Agent cannot inspect cited literature/gene/drug/pathway evidence | `BIO-PR-22` | 08-24 | `bio_retrieve` uses only task-visible candidates/semantic options, returns cited replayable evidence, and distinguishes no-match from backend failure |
| Specialist model evidence | No task-declared sequence/chemistry model can contribute typed candidate evidence | `BIO-PR-23` | 08-25 | `specialist_model_run` uses one composition-bound concrete adapter, needs no opaque grant/query ID, and records complete model/mapping lineage |
| Tahoe compound-dose adapter | D1 must use a perturbation supported by a public STATE model | `BIO-PR-30` | 08-24 | canonical IDs resolve; real or replay evidence records checkpoint/config/map digests |
| First frozen G1 task unit | Compatibility slice cannot represent the formal task | post-demo backlog | after demo | one complete upstream task unit with ordered index, public/protected boundary, and provenance |
| D1 + Tahoe composition | Benchmark and model adapter must use the shared Agent/evolution pipeline | `BIO-PR-50` | **DDL-2 · 08-26** | consumes accepted `BIO-PR-10/30` contracts without changing the task or shared tool contract |
| Final regression and demo package | Prevent late feature integration from breaking the demo | `BIO-PR-60` | **Final · 08-28** | frozen revisions, launch guide, limitations, regression record, and UI walkthrough |

## 4. Implementation model

### 4.1 One public runtime pipeline

```mermaid
flowchart LR
  TP["TaskPackage<br/>query + complete index"]
  AG["External Agent<br/>hypothesis + tool choice"]
  ST["STATE / scientific tools<br/>evidence artifacts"]
  RV["Complete ranking revision"]
  VA["Podman validation<br/>aggregate only"]
  EV["Accept / rollback<br/>persistent state"]
  UI["Read-only UI"]
  HT["Test-once<br/>final bundle"]

  TP --> AG
  AG --> ST --> AG
  AG --> RV --> VA --> EV --> AG
  AG --> UI
  ST --> UI
  EV --> UI
  EV --> HT
```

Gene and drug tasks differ only in `TaskPackage`, perturbation adapter, and metric configuration.
External Agent, tool bridge, evolution, sandbox evaluation, and UI projection are not copied. STATE
produces evidence; it does not determine hits. The UI only renders captured state.

### 4.2 Three delivery gates

| Gate | Scope | Failure policy |
| --- | --- | --- |
| **DDL-1 · 2026-08-19** | real five-round loop on the existing G1 slice; contributor extensions are not dependencies | if it cannot rerun, stop and report the concrete failure; do not substitute an old run |
| **DDL-2 · 2026-08-26** | independently accepted D1 contract, Bio tool sandbox, Tahoe adapter, Evolution UI, Bio analysis/retrieval/specialist tools, and D1 composition form the candidate | if any required PR fails, mark DDL-2 failed; do not rewrite missing work in the integration PR |
| **Final · 2026-08-28** | cross-module regression, docs, launch command, revisions, and package freeze | no new features after DDL-2; release a clearly partial demo if the gate is not restored |

### 4.3 Correct behavior in every evolution round

1. Read the parent, aggregate history, and granted artifact references from the accepted head.
2. State a falsifiable hypothesis and choose STATE, analysis, or another granted tool as needed.
3. Receive a typed artifact and cite it in the analysis and ranking change.
4. Validate full candidate coverage, parent, lineage, and finite scores before sandbox evaluation.
5. Accept only if the primary metric improves and guardrails pass; otherwise keep the old head.
6. Expose only aggregate feedback and public artifacts in the next round; test labels never enter context.

## 5. Acceptance

### 5.1 System acceptance

| Dimension | Pass | Explicit failure |
| --- | --- | --- |
| Task | query, complete ordered index, split, revision, and metric are frozen | silently dropping candidates, building the task from method intersection, or LLM-defined hits/metrics |
| Tool use | real external-Agent call with traceable call ID, artifact, and checkpoint provenance | prewritten observation, ungranted shell/file tool, or normal result after tool failure |
| Evolution | seed + at least five rounds; evidence-backed revisions; replayable accept/reject/rollback | prose-only repetition, calling identical evidence mechanically and calling it optimization, or moving the head after rejection |
| Evaluation | exact-index preflight; no-network/read-only Podman; aggregate-only Agent feedback | label, candidate score, raw stderr, or evaluator path leakage |
| UI | hypothesis, tool observation, evidence delta, ranking diff, decision, head, and cost are visible | rendering missing values as zero, inventing analysis, or rewriting scientific state |
| Reproducibility | one command in a clean output directory; manifest records model/checkpoint/task/evaluator digests | undocumented manual files, old-run dependency, or a failing process returning success |

### 5.2 Demo and formal benchmark are separate gates

- **Demo pass:** proves the real model, STATE, evolution, sandbox, and UI connect and replay.
- **Benchmark pass:** additionally requires all official task units, baseline reproduction, checkpoint
  leakage audit, protected evaluator, and test-once initial/final/control bundle.
- UI and reports must distinguish `demo slice`, `frozen task unit`, and `formal benchmark`.

## 6. PR collaboration

`BIO-PR-*` values are internal plan IDs, not GitHub numbers. After PR creation, add the actual link
without changing the plan ID. `apollo-bio` is the only integration branch: every contributor branches
from the latest `origin/apollo-bio`, and every sprint PR targets `apollo-bio`, never `main`.

| Plan PR | DRI | Date | Head branch | Base | Sole deliverable | Non-goals | Dependency | GitHub PR |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `BIO-PR-00` | Xuan | 08-18 | `xuan/bio-demo-contracts` | `apollo-bio` | freeze demo schemas and three shared fixtures | runtime and new UI features | none | pending |
| `BIO-PR-01` | Xuan | **08-19** | `xuan/bio-min-demo` | `apollo-bio` | reproducible five-round STATE gene demo | formal benchmark, new models, extra UI | `BIO-PR-00` | pending |
| `BIO-PR-10` | Ruiqiu | ~08-21 | `ruiqiu/bio-d1-benchmark` | `apollo-bio` | D1 benchmark, baseline, evaluator fixture, and public TaskPackage | STATE adapter, UI, protected evaluator | `BIO-PR-01` | pending |
| `BIO-PR-11` | Ruiqiu | 08-20 | `ruiqiu/bio-tool-sandbox` | `apollo-bio` | move VC behind the canonical per-call sandbox; frozen input/output schemas, reviewed copy-in/hardening, response manifest, environment transition, and `response_matrix_inspect` demo | proposal/evolution policy, protected evaluator, biological analysis, retrieval, specialist models, arbitrary code execution, private launcher | `BIO-PR-01` + Xuan main-sync | pending |
| `BIO-PR-20` | Yiming | ~08-21 | `yiming/bio-evolution-ui` | `apollo-bio` | evidence/revision/cost UI on the minimum demo | trajectory writer, STATE, metric | `BIO-PR-01` | pending |
| `BIO-PR-21` | Yiming | 08-22 | `yiming/bio-analysis-tools` | `apollo-bio` | sandboxed AnnData QC, DE, and pathway-enrichment tools | sandbox launcher/policy, retrieval, specialist models, UI, ranking policy | `BIO-PR-11` | pending |
| `BIO-PR-22` | Yiming | 08-24 | `yiming/bio-retrieval-tool` | `apollo-bio` | cited public literature/gene/drug/pathway retrieval with captured replay | analysis algorithms, specialist models, evaluator, ranking policy | `BIO-PR-11` | pending |
| `BIO-PR-23` | Yiming | 08-25 | `yiming/bio-specialist-tool` | `apollo-bio` | task-granted specialist-model interface plus one concrete adapter and replay/live evidence | model training, arbitrary models/prompts, benchmark or candidate changes | `BIO-PR-11` | pending |
| `BIO-PR-24` | Yiming | post-demo backlog | `yiming/bio-state-structure-tools` | `apollo-bio` | embedding, clustering, marker, gene-set score, and response-similarity tools from the expanded catalog | sandbox policy, annotation/dynamics, plotting, arbitrary preprocessing | accepted `BIO-PR-11/21` | planned |
| `BIO-PR-25` | Yiming | post-demo backlog | `yiming/bio-interpretation-tools` | `apollo-bio` | annotation, composition, trajectory, gene-program, communication, and regulatory-network tools selected per task | new sandbox/runtime, arbitrary databases/backends, ranking policy | accepted `BIO-PR-11/21/24` | planned |
| `BIO-PR-30` | Xieyi | ~08-24 | `xieyi/bio-tahoe-adapter` | `apollo-bio` | Tahoe compound-dose adapter on the shared tool contract | benchmark selection, full D1, UI, runtime refactor | `BIO-PR-01` | pending |
| `BIO-PR-50` | Ruiqiu | **08-26** | `ruiqiu/bio-d1-compose` | `apollo-bio` | compose accepted D1 TaskPackage and Tahoe evidence into the minimum pipeline | rewriting Agent/evolution or filling in adapter/UI work | `BIO-PR-10`, `BIO-PR-30` | pending |
| `BIO-PR-60` | Xuan | **08-28** | `xuan/bio-demo-release` | `apollo-bio` | integration acceptance and two-week demo freeze | implementing contributor-side features | `BIO-PR-11`, `BIO-PR-20/21/22/23`, `BIO-PR-50` | pending |

Canonical new-file paths are frozen in the
[`design.md` package tree](design.md#41-current-and-planned-package-tree):

- `BIO-PR-10`: `drug_task.py`, `benchmarks/d1.md`, `test_drug_task.py`;
- `BIO-PR-11`: `tools/bio/sandbox.py`, `tools/bio/vc.py`, `tools/bio/evidence.py`,
  `tools/bio/response_matrix_inspection.py`, `tools/bio/container_entrypoint.py`, `test_sandbox.py`,
  `test_vc.py`, `test_response_matrix_inspection.py`;
- `BIO-PR-20`: extend `demo/adapters/bio_discovery.py`, `demo/ui/components.py`, and
  `tests/demo/test_workbench.py`; do not recreate `examples/bio/ui`;
- `BIO-PR-21`: `tools/bio/analysis.py`, `test_analysis.py`;
- `BIO-PR-22`: `tools/bio/retrieval.py`, `test_retrieval.py`;
- `BIO-PR-23`: `tools/bio/specialist.py`, `test_specialist.py`;
- `BIO-PR-24`: `tools/bio/structure.py`, `test_structure.py`; shared marker and gene-set scoring
  contracts remain in `analysis.py` / `test_analysis.py`;
- `BIO-PR-25`: `tools/bio/annotation.py`, `tools/bio/dynamics.py`, `test_annotation.py`,
  `test_dynamics.py`;
- `BIO-PR-30`: `tahoe.py`, `test_tahoe.py`;
- `BIO-PR-50`: `drug_demo.py`, `run_bio_drug_demo.py`, `test_drug_demo.py` only.

Ruiqiu's task is equivalent to CV retrieval: score every gallery item for a query and evaluate against
official hidden positives with an early-retrieval metric. Separately, Ruiqiu owns the no-network Bio
tool sandbox and its minimum matrix-inspection reference tool; this sandbox never owns evaluator
labels. Yiming owns read-only UI projection and the label-free analysis/retrieval/specialist evidence
tools built on Ruiqiu's accepted sandbox contract, but not ranking acceptance or evaluator code.
Xieyi extends only the STATE adapter.

### 6.1 Branch and PR rules

1. `apollo-bio` is the sole base/integration branch; personal branches are never each other's final base.
2. After `BIO-PR-00/01` merge, contributors create their branches from updated `origin/apollo-bio`.
3. Regularly merge or rebase the latest integration branch; never force-push another person's branch.
4. Every feature, including Xuan's demo/release, enters through a PR; do not push feature commits
   directly to `apollo-bio`.
5. Only Xuan brings `main` updates into `apollo-bio` through a separate sync change.
6. Before Ruiqiu cuts `BIO-PR-11`, Xuan syncs `origin/main@285686cd` or later into `apollo-bio` so
   the implementation extends the canonical sandbox and environment-socket contracts.
7. PR descriptions include `Plan ID`, dependencies, target DDL, and acceptance commands. Keep a PR
   draft while dependencies are unmerged.

```bash
git fetch origin
git switch apollo-bio
git pull --ff-only origin apollo-bio
git switch -c <owner>/<planned-branch>
```

Create GitHub PRs as `base: apollo-bio ← compare: <personal feature branch>`.

### 6.2 Merge DAG

```mermaid
flowchart TD
  C["BIO-PR-00 · Xuan<br/>contracts + fixtures<br/>08-18"]
  D["BIO-PR-01 · Xuan<br/>minimum five-round demo<br/>DDL-1 · 08-19"]
  R["BIO-PR-10 · Ruiqiu<br/>D1 benchmark + TaskPackage<br/>~08-21"]
  B["BIO-PR-11 · Ruiqiu<br/>Bio tool sandbox + matrix inspect<br/>08-20"]
  U["BIO-PR-20 · Yiming<br/>Evolution UI<br/>~08-21"]
  A["BIO-PR-21 · Yiming<br/>sandboxed analysis tools<br/>08-22"]
  R2["BIO-PR-22 · Yiming<br/>Bio retrieval<br/>08-24"]
  M["BIO-PR-23 · Yiming<br/>specialist model<br/>08-25"]
  S["BIO-PR-30 · Xieyi<br/>Tahoe adapter<br/>~08-24"]
  I["BIO-PR-50 · Ruiqiu<br/>D1 + Tahoe composition<br/>08-26"]
  K["DDL-2 gate<br/>integration candidate<br/>08-26"]
  F["BIO-PR-60 · Xuan<br/>final demo freeze<br/>08-28"]

  C --> D
  D --> R --> I
  D --> U --> K
  D --> B --> A --> K
  B --> R2 --> K
  B --> M --> K
  D --> S --> I --> K
  K --> F

  classDef xuan fill:#162033,stroke:#62d9ff,color:#f4fbff,stroke-width:2px;
  classDef student fill:#241a35,stroke:#bd8cff,color:#fff7ff,stroke-width:2px;
  class C,D,K,F xuan;
  class R,B,U,A,R2,M,S,I student;
```

`BIO-PR-01` is the shared runnable baseline. `BIO-PR-10/11/20/30` begin only after it merges.
`BIO-PR-21/22/23` independently consume the sandbox request/receipt and evidence envelope frozen by
`BIO-PR-11`, so Yiming can implement the three tool families in parallel without copying the
launcher. DDL-2 requires independent acceptance of `BIO-PR-10/11/20/21/22/23/30/50`; Xuan does not
copy or take over delayed extensions to manufacture apparent completion.

### 6.3 Handoff contracts and code ownership

| Producer → Consumer | Required output | Fail closed when | Canonical owner |
| --- | --- | --- | --- |
| Xuan → Yiming | versioned manifest, ordered events, artifact refs, captured/constructed flag | event/ref is missing; UI must show unavailable | Xuan: `demo/adapters/bio.py`; Yiming: extend `demo/adapters/bio_discovery.py` and shared `demo/ui/components.py` |
| Xuan → Ruiqiu sandbox | latest-main canonical `SandboxManager`/`PodmanBackend`, `SandboxLifecycle.PER_CALL`, Bio `environment_factory`/socket binding; frozen candidate index; granted basal-cell and perturbation artifacts; checkpoint/model and logical accelerator grants; artifact store; bridge budget | stale pre-sync API, unknown grant/artifact/candidate/device, hidden field, missing manifest field, or incompatible schema | Xuan: orchestration, main sync, shared catalog/bridge/environment grants; Ruiqiu: VC sandbox staging/execution, measured GPU profile, response manifest, and matrix demo |
| Ruiqiu sandbox → Yiming tools | versioned sandbox request/receipt and evidence schemas; reviewed digest-checked copy-in; per-call no-network, read-only-root, non-root, capability-dropped Podman profile; sandboxed `state_predict`; verified response manifest/matrix; `response_matrix_inspect`; captured VC fixture; EnvironmentTransition plus MCP/model trace | host VC fallback, alternate launcher/policy, host mount, unverified artifact, missing receipt/transition, matrix value/path leakage, evaluator mount, or sandbox smoke failure | Ruiqiu: `sandbox.py`, `vc.py`, `evidence.py`, `response_matrix_inspection.py`, `container_entrypoint.py`; Yiming: domain adapters only |
| Yiming analysis → Agent | QC/DE/pathway artifacts with complete dispositions, method revisions, digests, cost, captured flag, and Ruiqiu sandbox receipt | duplicate/non-finite row, missing disposition/receipt, incompatible gene space/context, ungranted profile, or in-process execution | Yiming: `analysis.py`; Xuan: Agent/evolution composition |
| Yiming retrieval → Agent | bounded cited evidence plus candidate/kind match status, snapshot/query digests, and Ruiqiu sandbox receipt | missing/corrupt index is reported as no-match, citation/receipt is missing, or content exposes labels/private paths | Yiming: `retrieval.py`; Xuan: Agent/evolution composition |
| Yiming specialist → Agent | one disposition per requested candidate, model/checkpoint/mapping lineage, and Ruiqiu sandbox receipt | unresolved grant, arbitrary model/prompt/path, incomplete coverage, missing receipt, alternate launcher, or gateway has no concrete adapter | Yiming: `specialist.py`; Xuan: Agent/evolution composition |
| Ruiqiu → D1 composition | public TaskPackage, ordered index, metric config, baseline; labels separately sealed | missing/extra/duplicate/NaN/index drift | Ruiqiu: `drug_task.py`; composition: `drug_demo.py` |
| Xieyi → Ruiqiu | canonical compound-dose mapping, checkpoint/config/map digests, coverage, evidence artifact | unknown/ambiguous ID, incompatible context, nonzero exit | Xieyi: `common/execution/tools/bio/tahoe.py`; Xuan: shared `tools/bio/tool_executor.py` contract |
| Xuan → Agent | typed evidence, coverage, cost, provenance; no hidden responses/labels | host path, ungranted tool, unreadable artifact, missing lineage | Xuan: Agent/evolution/composition |
| Xuan → final demo | accepted PR digests, launch command, limitations, regression record | unaccepted PR or undocumented manual dependency | Xuan: release manifest |

`BIO-PR-00` freezes after merge. `BIO-PR-11` is the named additive sandbox/evidence-contract PR and
must not rewrite the foundational TaskPackage, trajectory, or STATE response handoff. Yiming's PRs
consume that contract without adding another launcher, receipt, or policy. Any other shared-contract
change requires a separate Xuan-reviewed contract PR naming producers, consumers, defaults, and
failure behavior. Do not copy resolvers, metrics, accept comparators, or UI projections into
composition modules.

The current discovery UI contract is projected by `demo/adapters/bio_discovery.py` and discovered by
`demo/adapters/bio.py`. New task, adapter, evolution, and UI work must extend this contract and the
shared `demo/ui/` renderer rather than reintroduce a second frontend, manifest, or parallel loop.

## 7. Uniform PR acceptance checklist

1. **Owner / scope:** DRI, changed files, and explicit non-goals.
2. **Inputs:** frozen schema, fixture, revision, or artifact.
3. **Outputs + consumer:** concrete output and the code/person that reads it.
4. **Boundary:** no labels, candidate-index reduction, tool-grant bypass, or duplicate canonical logic.
5. **Failure test:** at least one malformed, timeout, missing, or incompatible case fails loudly.
6. **Reality check:** at least one real dataset/model/container/CLI check, or an explicit constructed/replay label.
7. **Checks:** focused tests, formatter/lint, and `git diff --check`; record every skipped check.
8. **Handoff:** one command and one frozen fixture for the downstream consumer.

A branch that fails this checklist may continue as an experiment but cannot enter `BIO-PR-60`.
