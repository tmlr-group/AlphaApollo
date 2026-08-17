# Apollo-Bio Self-Evolving Discovery Design

## 1. Objective

Apollo-Bio addresses an open-ended, verifiable problem: **an Agent uses STATE, retrieval, analysis,
and other scientific tools to improve gene/drug hit rankings and discover more real hits under a
fixed experimental budget on an external benchmark.**

The Agent may form hypotheses, select tools, combine evidence, and reprioritize a frozen candidate
pool. Verification comes from frozen validation/test data, labels, and evaluators—not an LLM judge.
The objective is to solve gene and drug discovery tasks more effectively through model/tool use, not
to optimize an isolated model metric.

## 2. Design principles

1. **External task authority.** Candidates, hits, splits, evaluator, and measurements come from a
   public benchmark. Apollo-Bio changes the solution method, not the task.
2. **Agent decides; tools provide evidence.** The reasoning model owns hypotheses, tool selection, and
   proposal revisions. STATE and other tools never become experimental truth.
3. **One authority per concept.** This file owns task/system contracts; `plan.md` owns implementation
   state; task manifests own candidates/revisions; ToolCatalog owns callable tools; evaluators own
   metrics; accepted head owns the current strategy.
4. **Mutable strategy, frozen scientific boundary.** Evolution may change evidence synthesis, ranking,
   calibration, and acquisition policy. It may not change STATE weights, candidate universe, labels,
   splits, metrics, or test policy.
5. **Exploration and evaluation are separate trust domains.** Validation returns aggregate feedback;
   test runs once after the strategy is locked.
6. **Evidence lineage over prose.** Every ranking change links to tool calls, typed artifacts,
   model/data revisions, and an aggregate decision.

## 3. What counts as self-evolving

### 3.1 Response prediction is not hit discovery

“Given one drug, call STATE once, and describe its cellular effect” is a single-candidate response
prediction task. Apollo-Bio receives a query plus a frozen library and outputs a score/rank for every
candidate.

| Task | Input | Output | STATE role | Evaluation |
| --- | --- | --- | --- | --- |
| response prediction | one perturbation + cell context | predicted post-perturbation state | directly generates the requested response | error/correlation against measured response |
| gene/drug hit discovery | cell/phenotype query + complete library | `hit_score` and full ranking for every candidate | supplies predicted-response features | hits recovered under a limited budget |

In retrieval terms, the context is the query, genes or compound-doses are gallery items, experimental
hits are hidden relevance labels, and STATE is an expensive feature extractor—not a ground-truth
classifier.

### 3.2 Mapping traditional hit discovery to Apollo-Bio

Traditional discovery follows a design–test–learn loop. Apollo-Bio preserves that decision structure
but substitutes frozen benchmark validation for wet-lab feedback. Current scope is **hit
identification / virtual screening**, not full pharmaceutical development.

| Traditional stage | Real-world activity | Apollo-Bio mapping |
| --- | --- | --- |
| target/problem definition | define disease target, assay, context, success | frozen benchmark query, hit definition, and metric |
| library triage / virtual screening | decide which genes/compounds to test first | Agent ranks the complete candidate library using tools |
| primary assay | test top candidates and record hits | protected validation/test labels |
| learn and reprioritize | analyze evidence and change selection rules | aggregate validation drives acceptance or rollback |
| hit-to-lead / lead optimization | modify structure, dose, selectivity, and ADMET | out of scope; new SMILES and continuous-dose optimization are further work |

```mermaid
flowchart LR
  Q["Target context<br/>cell + phenotype"] --> L["Candidate library<br/>genes / compound-dose"]
  L --> P["Prioritize<br/>limited assay budget"]
  P --> X["Experimental assay<br/>hits / non-hits"]
  X --> A["Analyze evidence<br/>revise strategy"]
  A --> P

  Q -. "benchmark mapping" .-> BQ["Query"]
  L -.-> BC["Frozen candidate index"]
  P -.-> BR["Complete ranking revision"]
  X -.-> BV["Protected labels"]
  A -.-> BE["Evidence analysis<br/>aggregate decision"]
```

Unlike a wet-lab team, the Agent never receives candidate-level validation/test outcomes. It evolves
the method that produces a full ranking, not a memory of disclosed hits.

### 3.3 Falsifiable hypothesis and proposal revision

| Object | Definition | Not equivalent to |
| --- | --- | --- |
| Candidate | one gene or compound-dose in the frozen index | a complete solution |
| Falsifiable scientific hypothesis | a mechanistic/screening claim with observable evidence expectations, an explicit ranking intervention, and a rejection condition | “this gene is important” |
| Proposal revision | hypothesis + tool plan + evidence refs + ranking policy + complete candidate ranking + parent revision | one candidate, prose answer, or one STATE result |

A valid hypothesis answers:

1. What observable response/mechanism evidence should correlate with hit enrichment?
2. Which granted tool checks it?
3. How will the ranking change if evidence supports it?
4. What evidence or metric result rejects it?

G1 example: genes predicted by STATE to induce a specified Hallmark response in the query context
should be enriched among hits. The Agent obtains batch responses, derives that feature, and reranks the
entire gene index. Failure to improve Recall@Budget or preserve the Recall@FDR guardrail rejects the
revision.

D1 example: compatible compound-dose candidates predicted to move the cell state toward the
benchmark-defined target direction should be prioritized. The actual direction, candidates, and hits
must come from the selected external benchmark; this example cannot define them.

### 3.4 Round, Agent session, and tool call

A round produces one complete ranking revision and one accept/reject decision. It is not one tool
call. A session may make zero, one, or multiple auxiliary calls, but every scored revision requires
real STATE lineage.

```text
read task + accepted head
→ state one primary hypothesis
→ call STATE, usually once per task unit with cache reuse
→ inspect response artifact
→ adaptively call analysis, retrieval, or a specialist model
→ synthesize evidence and uncertainty
→ emit a complete ranking revision
→ receive aggregate validation metrics
→ accept or roll back
```

The Agent chooses call order and whether more evidence is needed; tool budgets impose limits. Reusing
a cached STATE batch is preferable to repeating expensive inference merely to create more rounds.

### 3.5 Self-evolution contract

```text
read accepted revision + aggregate history + granted artifacts
→ state one falsifiable hypothesis and intended ranking change
→ choose and call STATE / retrieval / analysis / specialist tools
→ analyze evidence, conflicts, failures, and uncertainty
→ create the next complete proposal revision
→ run the frozen validation evaluator
→ accept or reject under a preregistered comparator
→ persist revision, trajectory, evidence, parent, and decision
→ repeat; after locking, call hidden test exactly once
```

Only accepted revisions become the new head. Prompt-only changes, mechanical repetition, or rounds
that do not use new evidence to change the ranking strategy are not self-evolution. STATE checkpoints,
weights, and perturbation representation stay frozen.

## 4. Shared pipeline

Apollo-Bio is a **model-driven tool loop**, not a fixed model chain. The reasoning model chooses tools,
reads typed artifacts, analyzes evidence, and revises the full ranking. STATE is required; other tools
share the same interface. The task, candidate set, model revisions, and evaluator remain frozen.

```mermaid
flowchart TD
  PKG["Preselected frozen task package<br/>dataset, candidates, split, evaluator, tool/model grants"]

  subgraph AB["Apollo-Bio — model-driven discovery pipeline"]
    direction TD

    subgraph AG["Agent reasoning — ranking revision loop"]
      ER["ExternalAgentRuntime<br/>isolated session, workspace, projection"]
      A["Reasoning model<br/>understand task, form hypothesis, choose tool"]
      C["Structured tool call<br/>tool ID + schema-valid arguments"]
      Z["Evidence synthesis<br/>compare artifacts, failures, uncertainty"]
      B["Proposal revision<br/>hypothesis, policy, full ranking, evidence refs"]
      M["Persistent evolution state<br/>revision, evidence, parent, decision"]
    end

    subgraph TI["Unified tool interface"]
      MCP["Bio MCP stdio server<br/>external-Agent protocol entry"]
      CAT["ToolCatalog / ToolSpec<br/>discovery and schemas"]
      BR["ToolBridge.dispatch<br/>allowlist, budget, timeout, policy"]
      AR["ArtifactStore + trajectory<br/>typed output, lineage, revisions"]
    end

    subgraph DT["Agent-callable scientific tools"]
      R["Retrieval<br/>literature / gene / drug / pathway"]
      DA["Analysis<br/>AnnData QC, DE, enrichment, response summary"]
      ST["state_predict — required<br/>public STATE checkpoint"]
      OM["specialist_model.run — task-declared<br/>sequence / chemistry / other evidence"]
    end

    subgraph VE["Protected ranking and evaluation"]
      H["effect_to_hit_rank<br/>task-specific full ranking"]
      V["benchmark_validate<br/>aggregate validation only"]
      Q{"Preregistered acceptance passes?"}
      L["Lock best validation revision"]
      T["Test-once coordinator<br/>not in Agent catalog"]
      O["Final report<br/>metrics, cost, trajectory, provenance"]
    end

    ER --> A
    A --> C --> MCP --> BR
    CAT --> C
    CAT --> MCP
    BR --> R
    BR --> DA
    BR --> ST
    BR --> OM
    BR --> H
    BR --> V
    R --> AR
    DA --> AR
    ST --> AR
    OM --> AR
    H --> AR
    V --> AR
    AR --> Z --> B
    B -->|"collect more evidence"| A
    B --> H
    V --> Q
    Q -->|"accept/reject + metrics"| M --> A
    M -->|"budget exhausted"| L --> T --> O
  end

  PKG -->|"public task specification"| ER
  PKG -->|"tool grants and revisions"| CAT
  PKG -->|"basal cells + candidate IDs"| ST
  PKG -->|"task conversion"| H
  PKG -->|"isolated validation labels"| V
  PKG -->|"isolated test labels"| T
```

The current entry uses latest-main `ExternalAgentRuntime`. Claude Code, pi, or `codex_via_pi`
sessions with disabled built-ins call runtime-local scientific tools through a Bio MCP stdio server.
The core loop is `reason → call tool → receive artifact → analyze → revise full ranking`.

### 4.1 Target package tree and code ownership

The tree distinguishes current code from planned sprint files:

- `[shared]`: generic AlphaApollo infrastructure; do not fork it for Bio.
- `[current]`: implementation currently present on `apollo-bio`.
- `[compat]`: earlier loop surface retained for compatibility; do not extend it this sprint.
- `[BIO-PR-*]`: canonical planned path; it does not exist until that PR merges.

```text
alphaapollo/
├── common/                                             [shared]
│   ├── environment/default/                            # grants, budgets, observation loop
│   ├── execution/
│   │   ├── tools/                                      # ToolSpec, ToolCatalog, request validation
│   │   └── sandbox/                                    # rootless Podman primitives
│   └── trajectory/                                     # append-only events and artifact capture
├── reasoning/runtime/external/                         [shared]
│   ├── agents/pi.py                                    # codex-via-pi session
│   └── bridge/mcp_server.py                            # generic MCP transport
└── workflows/bio/
    ├── task_package.py                                 [current]  # frozen label-free task contract
    ├── agent_runtime.py                                [current]  # external-Agent proposal composition
    ├── external_bridge.py                              [current]  # Bio MCP stdio composition
    ├── scientific_tools.py                             [current]  # granted tools and typed artifacts
    ├── evolve.py                                       [current]  # revision, accept/reject, rollback, replay
    ├── state_evolve_client.py                          [current]  # strategy → scientific tools
    ├── gene_demo.py                                    [current]  # five-round gene demo
    ├── drug_task.py                                    [BIO-PR-10] # D1 query/gallery/metric contract
    ├── tahoe.py                                        [BIO-PR-30] # compound-dose → STATE adapter
    ├── drug_demo.py                                    [BIO-PR-50] # D1 + Tahoe composition
    ├── evaluation/                                     [current]  # sole protected-evaluation owner
    │   ├── models.py                                   # submission and aggregate schemas
    │   ├── metrics.py                                  # pinned benchmark metric adapter
    │   ├── sandbox.py                                  # isolated evaluator runner
    │   ├── validator.py                                # exact-index preflight and policy
    │   ├── ledger.py                                   # atomic test-once claim
    │   └── bundle.py                                   # locked initial/final/control bundle
    ├── ui/
    │   ├── run_view.py                                 [current]  # manifest → stable view model
    │   ├── discovery_view.py                           [current]  # current evolution projection
    │   ├── legacy_view.py                              [compat]   # historical summary projection
    │   ├── components.py                               [current]  # HTML components
    │   ├── app.py                                      [current]  # UI server
    │   ├── state.py                                    [current]  # selection state
    │   └── evolution_view.py                           [BIO-PR-20] # evidence/ranking/cost deltas
    ├── legacy/                                         [compat]   # superseded response-scoring owner
    │   ├── task.py
    │   ├── vc.py
    │   ├── loop.py
    │   └── score.py
    ├── task.py                                         [compat]   # stable facade only
    ├── vc.py                                           [compat]   # stable facade only
    ├── loop.py                                         [compat]   # stable facade only
    └── score.py                                        [compat]   # stable facade only
scripts/
├── run_bio_gene_demo.py                                [current]
├── run_bio_ui.py                                       [current]
└── run_bio_drug_demo.py                                [BIO-PR-50]
tests/workflows/bio/
├── evaluation/                                         [current]
├── test_gene_demo.py                                   [current]
├── test_agent_runtime.py                               [current]
├── test_evolve.py                                      [current]
├── test_scientific_tools.py                            [current]
├── test_ui.py                                          [current]
├── test_drug_task.py                                   [BIO-PR-10]
├── test_evolution_view.py                              [BIO-PR-20]
├── test_tahoe.py                                       [BIO-PR-30]
└── test_drug_demo.py                                   [BIO-PR-50]
docs/apollo-bio/
├── README.md                                            [current]
├── design.md                                            [current]
├── plan.md                                              [current]
├── ownership.md                                         [current]
├── benchmarks/d1.md                                    [BIO-PR-10]
└── assets/current-ui.png                               [current]
```

Boundaries:

1. `common/` and `reasoning/runtime/external/` remain domain-neutral; no second Bio Agent runtime or
   Bio-only MCP transport.
2. `workflows/bio/evaluation/` is the sole owner of protected labels, official metric adapters, and
   test-once behavior. Agent, STATE adapter, UI, and composition never read those labels.
3. D1 task contract, Tahoe adapter, and D1 composition remain separate because they respectively
   define what is evaluated, how evidence is generated, and how existing components are wired.
4. `ui/run_view.py` is the sole manifest dispatcher and rejects a directory that mixes current and
   legacy manifests. Current discovery projection lives in `discovery_view.py`; `legacy_view.py` is
   the only UI module allowed to import the quarantined prototype. `evolution_view.py` consumes the
   current view model and cannot infer missing trajectory events.
5. `legacy/` is a compatibility quarantine, not an extension point. Root-level `task.py`, `vc.py`,
   `loop.py`, and `score.py` are identity-tested facades. New discovery code must not import them.

Planned files, owners, dependencies, and dates are authoritative in [`ownership.md`](ownership.md).

### 4.2 Authority and trust boundaries

```mermaid
flowchart TB
  subgraph ORCH["Coordinator trust domain"]
    TP["TaskPackage<br/>candidates, split refs, grants, digests"]
    ER["ExternalAgentRuntime<br/>session, workspace, lifecycle"]
    EV["Evolution state<br/>head, parent, budget, replay"]
    TC["Test-once coordinator<br/>locked final bundle"]
  end

  subgraph AGENT["External Agent process"]
    RM["Reasoning model<br/>hypothesis, tool choice, ranking revision"]
  end

  subgraph TOOL["Scientific tool process"]
    MCP["Bio MCP server<br/>runtime-local ToolSpecs"]
    TB["ToolBridge<br/>grants, budget, timeout"]
    ST["STATE / analysis / retrieval / specialist models"]
    AS["ArtifactStore<br/>typed evidence + lineage"]
  end

  subgraph EVAL["Protected evaluator trust domain"]
    VL["Validation labels + evaluator"]
    TL["Test labels + evaluator"]
  end

  TP --> ER --> RM
  TP --> MCP
  RM <--> MCP --> TB --> ST --> AS --> MCP
  RM -->|"complete ranking"| EV
  EV -->|"validation submission"| VL
  VL -->|"aggregate metrics only"| EV
  EV -->|"accepted context + artifact refs"| ER
  EV -->|"locked initial/final/controls"| TC --> TL
```

| Authority | Sole responsibility | Explicitly not responsible for |
| --- | --- | --- |
| External benchmark | task, labels, split, metric, evaluator | Agent reasoning/tool choice |
| `TaskPackage` | public index, artifact revisions, grants | hidden labels and acceptance decisions |
| `ExternalAgentRuntime` | session, workspace, lifecycle, result projection | scientific semantics and scoring |
| Bio MCP + `ToolBridge` | discovery, dispatch, allowlist, budget, typed response | Agent policy and final-test access |
| Scientific adapter | STATE/analysis/retrieval evidence and provenance | experimental truth and acceptance |
| Evolution state | parent, accepted head, rollback, replay | evaluator mutation or labels |
| Protected evaluator | exact-index scoring and aggregate receipt | ranking generation and Agent memory |
| Test-once coordinator | locked bundle, atomic claim, final receipt | feedback for subsequent rounds |

All sprint PRs target `apollo-bio`; merge dependencies in `ownership.md` describe integration order,
not direct merges to `main`.

### 4.3 One-round runtime sequence

```mermaid
sequenceDiagram
  participant C as Coordinator
  participant E as ExternalAgentRuntime
  participant A as External Agent
  participant M as Bio MCP / ToolBridge
  participant S as STATE + scientific tools
  participant V as Validation sandbox
  participant R as Evolution state

  C->>E: AgentTask(accepted head, aggregate history, artifact refs)
  E->>A: start isolated external session
  A->>M: STATE / artifact / analysis call
  M->>S: validate grant and execute
  S-->>M: typed artifact + provenance
  M-->>A: structured observation
  A->>A: analyze evidence and revise ranking
  A-->>E: complete ranking + rationale
  E-->>C: normalized outcome
  C->>V: full-index validation submission
  V-->>C: aggregate metrics + receipt
  C->>R: accept or reject
  R-->>E: next accepted context
```

An external Agent may call tools multiple times in one session. The coordinator accepts only a final
ranking that covers the frozen index. `benchmark_test` is absent from every Agent tool catalog.

### 4.4 Shared input/output contract

| Stage | Input | Output | Frozen boundary |
| --- | --- | --- | --- |
| Hypothesis + plan | accepted head, aggregate history, artifacts, public knowledge | one hypothesis, expected evidence, ranking intervention, tool plan | no candidate-level validation/test outcomes |
| Tool call | hypothesis, catalog, artifact refs | schema-valid request | only task grants; allowlist/budget/timeout enforced |
| Resolution | benchmark candidate, checkpoint manifest | canonical perturbation or explicit rejection | no candidate deletion |
| STATE inference | basal cells, legal perturbation, checkpoint | predicted cells/effects + evidence artifact | frozen weights/mapping; Agent-readable output |
| Evidence synthesis | artifacts and failures | support/refutation, uncertainty, next action | every claim links to an artifact |
| Proposal revision | hypothesis, evidence, parent | policy + complete scores/ranking | full frozen-index coverage; no labels |
| Validation | ranking + isolated labels | aggregate discovery metrics | no candidate-level answer |
| Final test | locked strategies/rankings | one final receipt | no feedback into evolution |

### 4.5 Tool surface

All tools use the existing `ToolSpec → ToolCatalog → MCP → ToolBridge.dispatch` contract. Every call
records arguments, artifact refs, backend/model revision, duration, and failure. Results must be typed
artifacts, not prose-only conclusions.

| Tool | Role | Current boundary |
| --- | --- | --- |
| `state_predict` | post-perturbation cellular-response evidence | implemented with real Replogle demo; formal task units/leakage audit incomplete |
| `response_analyze` | convert response artifact into effect evidence | implemented; no hidden labels |
| `effect_to_hit_rank` | generate complete candidate ranking | implemented default conversion; retains STATE lineage |
| `benchmark_validate` | aggregate validation feedback | implemented; production path requires Podman validator |
| `artifact_get` | read a granted structured artifact | implemented; current-run grants only |
| future retrieval/specialist tool | literature, sequence, structure, or other evidence | interface seam exists; no backend is currently authorized |

`benchmark_test` intentionally does not exist. Specialist models may provide evidence but cannot
change the benchmark task or candidate vocabulary.

## 5. External scientific tasks

Both tasks have the same ML form: **for a query and fixed candidate set, rank candidates so true hits
appear early.**

### 5.1 G1 — PerturbHD gene hit discovery

External authority: [PerturbHD](https://github.com/snap-stanford/perturb-hd), pinned at revision
`36620ca45f18fb088dd894cea5336744524dff0a`.

| Field | Contract |
| --- | --- |
| Query | dataset/cell context + Hallmark phenotype + technical replicate mode + seed |
| Candidate | perturbation gene in the frozen official evaluation index |
| Output row | `(pert, pheno, hit_score)` with finite score, one row per key |
| Hidden hit | upstream top-2% AUCell effect construction, including upstream tie behavior |
| Split | official `cell-gears==0.1.2` simulation split, seeds 1/2/3 |
| Primary | Recall@Budget at 5% |
| Co-primary | Recall@FDR at 20% |
| Aggregation | phenotype macro within dataset/seed, then mean across three seeds; four datasets reported separately |

Formal units are K562, RPE1, HepG2, and Jurkat × seeds 1/2/3. K562 uses the official all-pathway and
biological-replicate setting; other datasets use the official GEM split/technical-replicate setting.
The ordered index is generated before hit construction and never from a method intersection.

#### G1 ML mapping

| Biology | ML |
| --- | --- |
| Hallmark phenotype in a cell context | query |
| perturbed gene | gallery item |
| predicted cellular response | candidate feature |
| experimental top-2% effect | hidden positive |
| complete `hit_score` vector | retrieval logits/ranking |
| assay budget | top-k retrieval budget |

#### G1 alignment requirements

Apollo-Bio aligns only if it submits a complete official prediction table to a pinned evaluator. The
Agent tool loop is merely the ranking-generation method. It may use train/public evidence and aggregate
validation feedback; it may not read test labels. The selected STATE checkpoint must not have trained
on target test responses/labels. Compatibility-filtered demos are useful system checks but cannot be
reported as formal PerturbHD performance.

### 5.2 D1 — Drug hit discovery

#### One-sentence task

Given an externally defined query `q` (target, assay, or cell context) and fixed candidate set `C(q)`,
output one finite `hit_score` for every candidate. The external evaluator uses hidden experimental hit
labels to measure early retrieval under a limited assay budget.

```text
Input:  query q + frozen candidates C(q) + public train/validation evidence
Output: {(candidate_id, hit_score)} for every candidate in C(q)
Hidden: binary experimental hit for every (q, candidate_id)
Score:  upstream early-retrieval metric on the frozen test split
```

| D1 concept | CV / ML analogy | Engineering meaning |
| --- | --- | --- |
| target, assay, or context | query | the hit class to retrieve |
| fixed compound library | gallery | every allowed candidate |
| compound / compound-dose | gallery item | stable ID required |
| experimental hit | hidden positive | evaluator-only truth |
| `hit_score` | retrieval logit | higher means test earlier |
| EF, Recall@Budget, PR-AUC | retrieval metric | rewards early positives |
| STATE/retrieval/chemistry model | feature extractor | evidence, never truth |

#### Two benchmark gates

```mermaid
flowchart LR
  Q["Public benchmark candidate"] --> A{"Gate A<br/>public and reproducible?"}
  A -->|"no"| R["Reject with reason"]
  A -->|"yes"| P["Reproduce official baseline/evaluator"]
  P --> B{"Gate B<br/>STATE-compatible?"}
  B -->|"no"| S["Keep as external comparison<br/>not STATE-based D1"]
  B -->|"yes"| F["Freeze official task unit<br/>build D1 TaskPackage"]
  F --> W["Agent calls STATE/tools<br/>and evolves full ranking"]
  W --> V["Official hidden-test evaluator"]
```

Gate A evaluates the benchmark independently of Apollo-Bio. Gate B determines whether the unchanged
task can use public Tahoe STATE evidence. Never delete hard-to-map candidates, alter splits, or invent
a new task to pass Gate B.

#### Gate A — external benchmark acceptance for Ruiqiu

All ten conditions must pass:

1. Public paper, repository, stable release, and upstream-defined task/hit/split/metric.
2. Enumerable complete candidate set per query, with SMILES and stable IDs.
3. Upstream binary hits or upstream hit-construction code; Apollo-Bio does not choose thresholds.
4. Official split files or exact split code, revision, and seeds.
5. One score per `(query, candidate)` with missing/duplicate/extra-row checks.
6. Early-retrieval primary metric such as EF, Recall@Budget, AP/PR-AUC, or NDCG. Regression-only
   MSE/R²/Pearson tasks fail.
7. Locally executable evaluator with explicit ties and aggregation; private leaderboard-only fails.
8. At least one public baseline with checkpoint/config and verifiable score.
9. Test labels can remain evaluator-only.
10. Data/code license permits download, research evaluation, and reporting; size/dependencies recorded.

Automatic rejection: regression-only; no fixed split/evaluator; self-created hit threshold; per-method
candidate intersections; generated-SMILES-only evaluation; or test API that leaks candidate feedback.

#### Gate B — Apollo-Bio STATE compatibility

Apollo-Bio, not Ruiqiu, must:

1. map every official compound/dose/context key to the public ST-Tahoe mapping and publish coverage and ambiguity;
2. select an upstream-defined complete task unit, never an intersection-derived subset;
3. audit STATE training data against benchmark response/label splits;
4. establish that STATE response evidence has clear semantics for the query.

If Gate B fails, the benchmark may remain an external comparison but cannot be called STATE-based D1.

#### Ruiqiu's compact deliverable

| Field | Required content |
| --- | --- |
| Identity | benchmark, paper/repo/data URL, commit/DOI, license |
| Task | “Given ___, rank ___; hidden hit is ___” |
| Data | query fields, candidate fields/count, SMILES/stable ID, label field |
| Split | official files or code/revision/seed |
| Submission | columns, full-index source, score direction |
| Evaluation | metrics, top-k, ties, aggregation, command |
| Baseline | method, config/checkpoint, official and local score |
| Runtime | download size, dependencies, CPU/GPU, evaluator time |
| Verdict | `pass/fail + one-line evidence` for every Gate A item |

Minimum proof: run the evaluator on an official example/baseline and match the published metric; then
show that preflight rejects a missing-row and duplicate-row submission. Agent prompts and STATE
adapters are outside Ruiqiu's scope.

#### Current candidates

- [CARA](https://tiantz17.github.io/CARA/) is the priority audit candidate. Its Virtual Screening task
  is assay-level compound ranking with VS-All/VS-Kinase/VS-GPCR splits and EF@1%, EF@5%, SR@1%, SR@5%.
- [Lo-Hi](https://github.com/SteshinSS/lohi_neurips2023) is a reproducible low-similarity binary
  hit-identification reference using fixed splits and PR-AUC, but initial overlap with the public
  ST-Tahoe catalog is low.
- [Rhaister](https://huggingface.co/tahoebio/Rhaister) is growth-rate regression evaluated with MSE,
  MAE, R², and Pearson. It is a response-prediction reference, not a D1 hit-discovery benchmark.

## 6. Required role and boundary of STATE

STATE is required for G1 and any activated D1, but it is neither orchestrator nor judge. The Agent
combines STATE with other task-granted evidence and owns the ranking revision.

### 6.1 Public checkpoint perturbations

Current implementation depends only on public Arc Institute ST checkpoints:

| Model family | Supported perturbation | Agent candidate | Use |
| --- | --- | --- | --- |
| `ST-HVG-Replogle` / `ST-SE-Replogle` | mapped single-gene perturbations | normalized gene symbol/ID | G1 |
| `ST-HVG-Tahoe` / `ST-SE-Tahoe` | mapped Tahoe compound-dose conditions | canonical compound + catalogued dose | D1 compatibility |
| `ST-HVG-Parse` / `ST-SE-Parse` | mapped cytokine stimulation | canonical cytokine label | supported upstream, outside current tasks |

HVG and SE are basal-cell representations, not new perturbation types. “Supported” means exact
resolution against the checkpoint mapping plus compatible basal representation, gene space, and
context. Public STATE checkpoints accept structured labels/encodings, not arbitrary natural language
or arbitrary SMILES.

```json
{"perturbation_type": "gene", "target": "STAT1", "context": "K562"}
{"perturbation_type": "compound_dose", "compound": "<Tahoe label>", "dose": "<catalogued dose>", "context": "<supported cell line>"}
```

Resolution is deterministic and audited. Ambiguous/out-of-vocabulary/incompatible requests fail
closed and never silently shrink the benchmark index.

### 6.2 STATE position in the pipeline

STATE produces response evidence, not a hit verdict. Evidence adapters expose differential expression,
pathway effects, direction, magnitude, uncertainty, and context diagnostics rather than one opaque
score. G1 freezes an audited checkpoint/task combination before pipeline construction. D1 freezes a
Gate-A benchmark before auditing Tahoe mappings. Every round records reasoning model, calls, model and
data revisions, parameters, seeds, artifacts, and proposal lineage.

## 7. Further work outside public checkpoint support

- new SMILES generation or molecular optimization;
- gene pairs, drug combinations, or gene-drug combinations;
- arbitrary continuous dose, treatment time, or dosing trajectory;
- sgRNA, SNP, promoter edit, protein variant, or other sequence-level perturbation;
- overexpression, hypoxia, medium, temperature, or other unsupported conditions;
- STATE fine-tuning, custom perturbation embeddings, or new checkpoints.

These require new public experimental data, encoders/training, and independent benchmarks before
entering the main task.

## 8. Measurement

### 8.1 Discovery metrics

| Measurement | Definition | Direction |
| --- | --- | --- |
| Recall@Budget | fraction of all hits recovered in the first `ceil(b·n)` ranked candidates | higher is better |
| Recall@FDR | maximum recall at any cutoff whose empirical FDR is at most the target | higher is better |

G1 reports PerturbHD Recall@Budget at 5% and Recall@FDR at 20%, full budget curves, three seeds, four
datasets, and 95% confidence intervals. D1 inherits metrics from its selected upstream benchmark.
Rhaister R² is not a D1 discovery measurement.

### 8.2 Model/tool diagnostics

STATE response-fidelity measures such as MAE, MSE, and Pearson explain failures/successes but never
replace discovery metrics or form an invented overall score. Other tools report frozen diagnostics,
coverage, failure rate, and cost. Ablations explain contribution without redefining the benchmark.

### 8.3 Evolution audit

Record hypothesis, tool plan/calls, artifacts, evidence synthesis, complete revision, ranking diff,
validation metrics, runtime/cost, decision, failure, and parent. Every ranking change must trace to
evidence. Best-so-far curves and valid-call rates audit system behavior but are not biology metrics.

### 8.4 What benchmark performance means

| Result | Supported conclusion | Unsupported conclusion |
| --- | --- | --- |
| higher Recall@Budget | more experimental hits recovered under equal budget in measured screens | discovery of an unmeasured novel gene or clinical target |
| higher Recall@FDR | better retrospective recall/FDR tradeoff under evaluator semantics | prospective experimental FDR control |
| stable gain across datasets/seeds | robustness within tested contexts/splits | arbitrary gene/cell/disease generalization |
| final > initial/no-evolution | evolved workflow beats its starting strategy | STATE or Agent alone caused the gain |
| full system > preregistered ablations | removed component has incremental ranking value | a new causal biological mechanism was proven |

Formal claims require frozen indexes/splits/evaluator/ties, no checkpoint leakage, validation-only
evolution, one locked test, baselines, ablations, confidence intervals, trajectory, and cost. New-gene
or new-drug claims require prospective experimental validation outside the benchmark.

## 9. Data isolation and anti-cheating

- `train`: may build retrieval indexes and external calibration/ranking; does not train/fine-tune STATE.
- `validation`: aggregate metrics only for acceptance; no candidate labels.
- `test`: inaccessible to Agent, tools, memory, logs, and UI; one call after evolution.
- Validation/test use fresh rootless Podman with digest-pinned image, `network=none`, read-only rootfs,
  no host mounts/capabilities, bounded CPU/memory/PIDs/time/stdout.
- Labels/evaluator live only in protected storage. Raw stderr/stdout, candidate labels, host paths,
  copy-out, and evaluator artifacts never return to the Agent.
- Final test atomically claims a coordinator-only ledger entry before evaluating one locked
  `FinalEvaluationBundle` containing initial, final, and preregistered controls. A crash consumes the
  opportunity, and results never enter subsequent context.
- Final verification uses datasets/splits not used for evolution.

## 10. Current UI rendering

The image is rendered directly from the real run
[`gene-state-a32a1f4fe5`](../../runs/apollo-bio-gene-demo-real-5/demo_run.json), not from a design mock.
It shows the frozen target/query, candidate count, split and metric; the gene perturbation → STATE
Virtual Cell → single-cell response flow; seed + five revisions; accepted head and rollback; aggregate
metrics; evidence; sandbox decision; isolation; and provenance.

![Apollo-Bio current UI showing a real five-round gene-discovery run](assets/current-ui.png)

The screenshot was captured on 2026-08-17 at 1440 px with DejaVu Sans fallback. Rounds 2–5 reuse the
same STATE evidence and are rejected, making the current optimization-signal limitation visible.
`BIO-PR-20` adds evidence delta, ranking diff, tool cost, and unavailable/failed states without
rebuilding the page.

Implementation status and missing runtime evidence are authoritative in [`plan.md`](plan.md).
