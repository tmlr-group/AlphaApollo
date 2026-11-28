# Apollo-Bio Self-Evolving Discovery Design

> Reference architecture for Apollo-Bio. See [installation](../../INSTALL.md),
> [canonical ownership](../../architecture/layout.md), and the
> [Bio tool catalog](tool-catalog.md) for current environment profiles and detailed tool schemas.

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
3. **One authority per concept.** This file owns task/system contracts; task manifests own
   candidates/revisions; ToolCatalog owns callable tools; evaluators own metrics; accepted head owns
   the current strategy.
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
      MCP["optional Bio MCP adapter<br/>external-Agent transport only"]
      CAT["ToolCatalog / ToolSpec<br/>discovery and schemas"]
      RS["RuntimeEnvironmentSocket<br/>recorded tool call"]
      BE["Bio Environment.step<br/>one transition authority"]
      BR["ToolBridge.dispatch<br/>allowlist, budget, timeout, policy"]
      SB["canonical per-call sandbox<br/>fixed binding, staged public artifacts"]
      AR["ArtifactStore + trajectory<br/>typed output, lineage, revisions"]
    end

    subgraph DT["Agent-callable scientific tools"]
      R["Retrieval<br/>literature / gene / drug / pathway"]
      DA["Analysis<br/>AnnData QC, DE, enrichment, response summary"]
      ST["state_predict — required<br/>public STATE checkpoint"]
      OM["specialist_model_run — task-declared<br/>sequence / chemistry / other evidence"]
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
    ER -->|"environment_factory"| BE
    A --> C --> MCP --> RS --> BE --> BR
    CAT --> C
    CAT --> MCP
    BR --> ST
    BR --> SB
    SB --> R
    SB --> DA
    SB --> OM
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

The target entry executes each proposal with the shared `WorkflowExecutor`, which targets
`ExternalAgentRuntime` with a Bio `environment_factory`. Claude Code, Pi, or
`codex_via_pi` sessions with disabled built-ins call runtime-local scientific tools through
`RuntimeEnvironmentSocket`; each call becomes one Bio `Environment.step` transition before the
canonical bridge and executor run it. A Bio MCP stdio adapter may carry the external protocol, but
it is transport-only and cannot become a second dispatch or policy authority. The core loop is
`reason → call tool → receive artifact → analyze → revise full ranking`.

### 4.1 Current and planned package tree

The tree distinguishes shared infrastructure, implemented Bio modules, and planned extensions:

- `[shared]`: generic AlphaApollo infrastructure; do not fork it for Bio.
- `[implemented]`: canonical implementation present on `main`.
- `[planned]`: canonical planned path not yet implemented.

```text
alphadiana/
├── data_preprocess/
│   └── bio/                                            [implemented] # PerturbHD / drug task preparation and snapshots
└── scorer/
    └── bio/                                            [implemented] # protected aggregate-only grader, Podman runner, test-once ledger

alphaapollo/
├── configs/
│   └── domains/bio/                                    [implemented] # experiment profiles, STATE bindings, prompts, grader recipe
├── domains/
│   └── bio/
│       ├── __init__.py                                 [implemented]
│       ├── chemistry.py                                [implemented] # label-free RDKit descriptors and similarity
│       ├── execution.py                                [implemented] # Bio execution composition helpers
│       ├── environment/
│       │   ├── __init__.py                             [implemented]
│       │   └── environment.py                          [implemented] # tool grants and Bio environment binding
│       ├── runtime/
│       │   ├── __init__.py                             [implemented]
│       │   ├── evolution.py                            [implemented] # revision/head/rollback/replay state
│       │   ├── state.py                                [implemented] # frozen STATE inference helpers
│       │   ├── state_eligibility.py                    [implemented] # checkpoint eligibility and coverage checks
│       │   ├── state_parity.py                         [implemented] # STATE parity verification
│       │   ├── strategy_evaluation.py                  [implemented] # strategy → scientific tools
│       │   └── vc_baseline.py                          [implemented] # deterministic VC-only ranking baseline
│       └── tools/
│           ├── __init__.py                             [implemented]
│           ├── scientific.py                           [implemented] # single catalog/dispatch authority
│           ├── mcp.py                                  [implemented] # optional stdio transport adapter
│           ├── sandbox.py                              [implemented] # isolated BioToolSandbox execution contract
│           ├── vc.py                                   [implemented] # sandboxed STATE/VC predictor adapter
│           ├── evidence.py                             [implemented] # shared evidence envelope and sandbox receipt
│           ├── response_matrix.py                      [implemented] # response_matrix_inspect metadata tool
│           ├── container_entrypoint.py                 [implemented] # fixed in-container operation dispatch
│           ├── analysis.py                             [implemented] # feature lookup, AnnData QC, DE, pathway enrichment
│           ├── analysis_operation.py                   [implemented] # fixed in-container analysis operations
│           ├── analysis_sandbox.py                     [implemented] # sandbox suite for analysis tools
│           ├── chemistry_operation.py                  [implemented] # fixed in-container RDKit operations
│           ├── chemistry_sandbox.py                    [implemented] # sandbox suite for compound_profile/similarity
│           ├── retrieval.py                            [implemented] # offline snapshot bio_retrieve implementation
│           ├── retrieval_http.py                       [implemented] # public retrieval HTTP client and error mapping
│           ├── retrieval_operation.py                  [implemented] # fixed in-container retrieval operation
│           ├── retrieval_sandbox.py                    [implemented] # sandbox runner for bio_retrieve
│           ├── database_retrieval.py                   [implemented] # multi-source bio_database_retrieve
│           ├── database_sources.py                     [implemented] # public database source bindings
│           ├── functional_sources.py                   [implemented] # functional annotation sources
│           ├── knowledge_graph.py                      [implemented] # bounded bio_kg_query traversal
│           ├── graphrag.py                             [implemented] # GraphRAG query adapter
│           ├── rrs_graphrag.py                         [implemented] # ranked GraphRAG evidence helpers
│           ├── hpa_context.py                          [implemented] # HPA cell/tissue context adapter
│           ├── research_protocol.py                    [implemented] # record_experiment_plan / interpretation journal
│           ├── state_image_identity.py                 [implemented] # STATE container digest identity checks
│           ├── state_operation.py                      [implemented] # fixed in-container STATE operation
│           ├── state_parity_operation.py               [implemented] # in-container STATE parity operation
│           ├── state_runtime.py                        [implemented] # resident/sandboxed STATE runtime
│           ├── state_worker.py                         [implemented] # STATE worker protocol
│           ├── specialist.py                           [planned]     # task-granted specialist model adapter
│           └── tahoe.py                                [planned]     # compound-dose STATE adapter
├── tool_execution/
│   ├── sandbox/                                        [shared]      # canonical SandboxProfile/SandboxManager/Podman backend
│   └── tools/
│       └── mcp.py                                      [shared]      # generic MCP server builder
├── reasoning/
│   └── agents/
│       └── external/                                   [shared]      # generic ExternalAgentRuntime implementations
│           └── bridge/mcp_server.py                                  # protocol entry; delegates builder
└── workflows/                                          [shared]      # generic WorkflowExecutor/results/reporting

examples/bio/
├── README.md                                           [implemented]
├── agent.py                                            [implemented] # WorkflowExecutor proposal composition
├── gene_discovery.py                                   [implemented] # configurable G1 composition
├── vc_baseline.py                                      [implemented] # VC-Ridge + protected evaluation
├── drug_evolution.py                                   [implemented] # drug discovery composition
├── run_gene_discovery.py                               [implemented]
├── run_vc_baseline.py                                  [implemented]
├── run_ui.py                                           [implemented] # compatibility launcher → examples.basic.replay.ui.app
├── configs/                                            [implemented] # runnable experiment and Pi profiles
├── frozen_ranking/                                     [implemented] # checkout-first and frozen K562 workflows
└── agent_state_comparison/                             [implemented] # multi-cell STATE comparison workflow

examples/basic/replay/
├── serve.py                                            [implemented] # canonical bundled launcher
├── adapters/
│   ├── bio.py                                          [implemented] # run discovery and projection dispatch
│   ├── bio_discovery.py                                [implemented] # gene-discovery run → stable BIO view
│   └── bio_drug.py                                     [implemented] # drug-discovery run → stable BIO view
└── ui/
    ├── app.py                                          [implemented] # shared HTTP server
    ├── components.py                                   [implemented] # BIO/VLA/MATH rendering
    └── state.py                                        [implemented] # safe run selection

tests/
├── contracts/diana_compatibility/bio/                  [implemented] # task package, PerturbHD, snapshot contracts
├── unit/common/execution/bio/                          [implemented] # evolution, STATE, strategy, VC baseline tests
├── unit/common/execution/tools/bio/                    [implemented] # sandbox, VC, matrix, analysis, chemistry, retrieval, KG tests
├── unit/common/grader/bio/                             [implemented] # protected evaluator and sandbox bundle tests
└── integration/examples/bio/                           [implemented] # end-to-end launcher, frozen ranking, tool bundle tests

docs/guides/bio/
├── README.md                                           [implemented]
├── design.md                                           [implemented]
├── perturbhd-and-state.md                              [implemented]
├── tool-catalog.md                                     [implemented]
└── assets/current-ui.png                               [implemented]
```

Boundaries:

1. `alphadiana/data_preprocess/bio/` owns task construction and real input preparation. It never
   imports Agent, workflow, or UI code.
2. `alphadiana/scorer/bio/` is the sole owner of protected labels, official metric adapters, Podman
   grading, and test-once behavior. Agent, STATE tools, UI, and composition never read protected
   labels.
3. `alphaapollo/domains/bio/tools/` owns scientific `ToolSpec`s and adapters; its `sandbox.py` owns
   only public scientific-tool isolation and cannot import or reuse protected evaluator state.
   `alphaapollo/domains/bio/environment/` owns tool grants and environment binding. Neither package
   imports workflows.
4. There is no domain-specific `workflows/bio/` engine. Each Agent proposal runs through the shared
   `WorkflowExecutor`; generic `ExternalAgentRuntime` remains in `alphaapollo/reasoning/agents/external/`,
   while the optional Bio MCP transport adapter is owned beside its tools.
5. D1 task preparation, Tahoe adapter, and D1 composition remain separate because they respectively
   define what is evaluated, how evidence is generated, and how existing components are wired.
6. `examples/bio/` owns runnable Agent/task composition and recorded-run production.
   `examples/basic/replay/` is the sole UI owner: adapters project domain manifests, while
   `examples/basic/replay/ui/` renders and serves them. Reusable preparation, execution, evolution,
   tool, evaluation, or frontend contracts cannot be implemented in the example package.

This layout reuses `WorkflowExecutor` and `AgentRuntime`, keeps domain execution and tools below the
composition root, and keeps runnable workflows under `examples/bio/`.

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

  subgraph TOOL["Scientific environment and tool process"]
    RS["RuntimeEnvironmentSocket<br/>recorded Environment.step"]
    BE["Bio Environment<br/>one transition authority"]
    MCP["optional Bio MCP adapter<br/>transport only"]
    TB["ToolBridge<br/>grants, budget, timeout"]
    ST["STATE / analysis / retrieval / specialist models"]
    AS["ArtifactStore<br/>typed evidence + lineage"]
  end

  subgraph EVAL["Protected evaluator trust domain"]
    VL["Validation labels + evaluator"]
    TL["Test labels + evaluator"]
  end

  TP --> ER --> RM
  TP --> BE
  RM <--> MCP <--> RS --> BE --> TB --> ST --> AS --> BE
  RM -->|"complete ranking"| EV
  EV -->|"validation submission"| VL
  VL -->|"aggregate metrics only"| EV
  EV -->|"accepted context + artifact refs"| ER
  EV -->|"locked initial/final/controls"| TC --> TL
```

| Authority | Sole responsibility | Explicitly not responsible for |
| --- | --- | --- |
| External benchmark | task, labels, split, metric, evaluator | Agent reasoning/tool choice |
| `TaskPackage` | model-independent public task identity, index, artifact revisions, grants, evaluator-contract digest | evaluator-image or model/checkpoint identity, hidden labels, and acceptance decisions |
| `ExternalAgentRuntime` | session, workspace, lifecycle, result projection | scientific semantics and scoring |
| `RuntimeEnvironmentSocket` + Bio Environment | record each external tool call as a real environment transition and expose its structured observation | scientific implementation, hidden labels, or acceptance policy |
| Bio MCP + `ToolBridge` | transport adaptation, discovery, grant enforcement, budget, and typed dispatch | a second environment authority, Agent policy, or final-test access |
| Bio tool sandbox | execute one fixed, granted scientific operation over staged public artifacts and emit a typed receipt | protected evaluation, labels, arbitrary Agent code, network, or ranking acceptance |
| Scientific adapter | STATE/analysis/retrieval evidence and provenance | experimental truth and acceptance |
| Evolution state | parent, accepted head, rollback, replay | evaluator mutation or labels |
| Protected evaluator | exact-index scoring and aggregate receipt | ranking generation and Agent memory |
| Test-once coordinator | locked bundle, atomic claim, final receipt | feedback for subsequent rounds |

### 4.3 One-round runtime sequence

```mermaid
sequenceDiagram
  participant C as Coordinator
  participant E as ExternalAgentRuntime
  participant A as External Agent
  participant X as RuntimeEnvironmentSocket
  participant B as Bio Environment / ToolBridge
  participant S as STATE + scientific tools
  participant V as Validation sandbox
  participant R as Evolution state

  C->>E: AgentTask(accepted head, aggregate history, artifact refs)
  E->>B: initialize a distinct Bio Environment
  E->>A: start isolated external session
  A->>X: STATE / artifact / analysis call
  X->>B: Environment.step(tool action)
  B->>S: validate grant and execute
  S-->>B: typed artifact + provenance
  B-->>X: EnvironmentTransition
  X-->>A: structured observation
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

All tools use one canonical contract:
`ToolSpec → ToolCatalog → RuntimeEnvironmentSocket → Bio Environment.step → ToolBridge.dispatch`.
An optional MCP adapter transports the model call into that path; it does not bypass or duplicate
it. Every call records arguments, artifact refs, backend/model revision, duration, failure, and its
environment transition. Results must be typed artifacts, not prose-only conclusions.

| Tool | Role | Status and boundary |
| --- | --- | --- |
| `state_predict` | post-perturbation cellular-response evidence | implemented via sandboxed VC / resident STATE runtime (`vc.py`, `state_runtime.py`); registers predicted-cell H5AD and returns bounded manifest/matrix artifact IDs and receipt |
| `response_analyze` | convert response artifact into effect evidence | implemented with no hidden labels; reads a granted STATE manifest and emits bounded effect summaries |
| `effect_to_hit_rank` | generate complete candidate ranking | implemented default conversion; retains STATE lineage |
| `benchmark_validate` | aggregate validation feedback | implemented; production path runs through the isolated Podman validator |
| `artifact_get` | read a granted structured JSON artifact | implemented; current-run grants only (H5AD matrices require matrix/analysis tools) |
| `response_matrix_inspect` | read a VC response matrix in the tool sandbox and return dimensions only | implemented through `BioToolSandbox` (`response_matrix.py`) |
| `feature_lookup` | resolve task-visible genes/features against the VC response gene space | implemented through `BioToolSandbox` (`analysis.py`, `analysis_sandbox.py`) |
| `anndata_qc` | validate response-cell coverage and numerical integrity | implemented through `BioToolSandbox` (`analysis.py`, `analysis_sandbox.py`) |
| `differential_expression` | derive per-candidate gene effects against a granted public reference | implemented through `BioToolSandbox` (`analysis.py`, `analysis_sandbox.py`) |
| `pathway_enrich` | derive Hallmark/pathway evidence from a DE artifact | implemented through `BioToolSandbox` (`analysis.py`, `analysis_sandbox.py`) |
| `compound_profile` | derive label-free RDKit descriptors for frozen drug candidates | implemented through `BioToolSandbox` (`chemistry.py`, `chemistry_sandbox.py`); task-bound chemical catalog |
| `compound_similarity` | compare frozen drug candidates with Morgan/Tanimoto similarity | implemented through `BioToolSandbox` (`chemistry.py`, `chemistry_sandbox.py`); fixed radius and bit count |
| `bio_retrieve` | retrieve public literature/gene/drug/pathway evidence with citations | implemented through `BioToolSandbox` (`retrieval.py`, `retrieval_sandbox.py`); composition-bound offline snapshot |
| `bio_database_retrieve` | query configured public biological databases for candidate gene function and pathways | implemented (`database_retrieval.py`); per-candidate, per-source cited records and explicit status |
| `bio_kg_query` | explore cited knowledge-graph neighborhoods for task candidates | implemented (`knowledge_graph.py`, `graphrag.py`); undirected up to two hops, excluding experimental effect/test edges |
| `record_experiment_plan` / `record_experiment_interpretation` | lock per-round hypotheses, allocations, and evidence-backed interpretations | implemented (`research_protocol.py`); requires a bound research journal and `state_predict` |
| `cell_state_embed` / `cell_state_cluster` | expose response geometry and subpopulations | planned (state-structure bundle) |
| `marker_genes` / `gene_set_score` / `response_similarity` | explain clusters, score pathway activity, and compare perturbations | planned (state-structure bundle) |
| `cell_type_annotate` / `cell_composition_compare` | attach task-bound cell labels and quantify state shifts | planned (biological interpretation bundle) |
| `trajectory_infer` / `gene_program_discover` | detect response progressions and coordinated programs | planned (biological interpretation bundle) |
| `cell_cell_communication` / `regulatory_network_infer` | identify intercellular signals and candidate regulators | planned (biological interpretation bundle) |
| `latent_state_encode` | obtain task-bound scvi-tools latent and normalized-expression artifacts | planned (probabilistic specialist adapter) |
| `specialist_model_run` | run one task-granted sequence/chemistry/other evidence model | planned (task-granted specialist adapter) |

`benchmark_test` intentionally does not exist. Specialist models may provide evidence but cannot
change the benchmark task or candidate vocabulary.

The complete expanded list, exact model-visible requests, typed outputs, upstream backend mapping,
artifact dependency graph, and staged delivery plan are maintained in
[`tool-catalog.md`](tool-catalog.md). Low-level loading/preprocessing/plotting APIs are deliberately
not exposed as separate model tools.

### 4.6 Bio evidence-tool contracts

The sandboxed VC, matrix inspection, analysis, chemistry, and retrieval tools share one canonical
`BioToolSandbox` execution contract and extend the single catalog and executor in
`alphaapollo/domains/bio/tools/scientific.py`. They do not introduce another MCP server, artifact
store, dispatch path, candidate resolver, or ranking loop. Each domain tool module owns its strict
validation and fixed container operation. Optional scientific dependencies stay behind the `bio`
extra and are not imported when their tool is not granted.

#### 4.6.1 Shared infrastructure boundaries

Bio tools compose directly on shared AlphaApollo infrastructure rather than maintaining private
container lifecycles or dispatch layers:

| Shared authority | Provided contract | Bio boundary |
| --- | --- | --- |
| `alphaapollo.tool_execution.sandbox` | `SandboxProfile`, `SandboxManager`, `SandboxLifecycle.PER_CALL`, and rootless Podman execution with no network, no host mounts, finite CPU/memory/PID/open-file/timeout caps, and kill/poison on timeout | Bio tools use `SandboxLifecycle.PER_CALL` and reviewed copy-in staging, hardening flags (read-only root, non-root UID, dropped capabilities, `no-new-privileges`, size-bounded writable tmpfs), and composition-time GPU allowlists; never bypass with host mounts or private `podman` subprocesses |
| `alphaapollo.tool_execution.tools.ToolCatalog` | enforces a strict JSON-Schema subset and rejects unenforced/no-op keywords | model-visible Bio `ToolSpec.parameters` project Pydantic models onto the enforced subset; Pydantic remains the strict runtime and artifact validator |
| `alphaapollo.reasoning.agents.external` | `ExternalAgentRuntime` with `environment_factory` and `RuntimeEnvironmentSocket` recording `Environment.step` transitions | Bio composition runs through `WorkflowExecutor → ExternalAgentRuntime(environment_factory=...) → RuntimeEnvironmentSocket → Bio Environment` |
| `alphaapollo.domains.bio.tools` | provider-neutral request, result, and sandbox contracts | `mcp.py` adapts stdio transport only and never owns grants, scientific semantics, sandbox policy, or result validation |

#### 4.6.2 Sandboxed VC and minimum tool interface

Sandboxed VC execution runs STATE inference behind the canonical `BioToolSandbox` rather than
bare-metal host execution, keeping the outer LLM/evolution pipeline and the protected evaluator
sandbox separate.

Canonical files:

| File | Responsibility |
| --- | --- |
| `alphaapollo/tool_execution/sandbox/` | shared copy-in/staging and Podman hardening primitives |
| `alphaapollo/domains/bio/tools/sandbox.py` | `BioSandboxToolBinding`, `BioSandboxRequest`, `BioSandboxReceipt`, and the fixed-binding `BioToolSandbox.execute` adapter |
| `alphaapollo/domains/bio/tools/vc.py` | `SandboxedVCPredictor`: adapt the `state_predict` contract to sandboxed STATE/VC execution and validate the response manifest |
| `alphaapollo/domains/bio/tools/response_matrix.py` | strict `response_matrix_inspect` request/result models and the matrix-dimension operation |
| `alphaapollo/domains/bio/tools/container_entrypoint.py` | fixed internal operation dispatch used by the digest-pinned image; never accepts arbitrary Python or shell |
| `tests/unit/common/execution/tools/bio/test_{sandbox,vc,response_matrix}.py` | contracts, refusal paths, captured fixture, Podman smoke, and model round trip |

The model-visible VC request reuses the `state_predict` ID:

```json
{
  "candidate_ids": ["<ordered-frozen-perturbation-id>"]
}
```

The model knows `candidate_ids` from the initial task context. It does not need to know a basal-cell
artifact ID: the TaskPackage/tool binding owns the one frozen initial-cell-state artifact. The
trusted host resolves that artifact plus the frozen checkpoint/model grant, verifies all digests,
creates a perturbation manifest, and stages the basal-cell artifact plus that manifest. The sandbox executes
VC/STATE and must emit two content-addressed outputs:

1. `predicted_cells_artifact_id`: the H5AD/AnnData cellular-response matrix;
2. `response_manifest_artifact_id`: ordered perturbation IDs, both artifact digests, matrix media
   type, cell-context/gene-space digests, and checkpoint/config/mapping revisions.

The model-visible successful `state_predict` response is bounded metadata, not the matrix:

```json
{
  "response_manifest_artifact_id": "<response-manifest-id>",
  "predicted_cells_artifact_id": "<cell-response-matrix-id>",
  "candidate_count": 76,
  "backend_revision": "<STATE-revision>",
  "sandbox_receipt": {"request_digest": "sha256:<digest>", "output_digest": "sha256:<digest>"}
}
```

The “tool query” entering the sandbox is always a schema-validated `ToolRequest`; it is not a raw
natural-language prompt, source string, Python expression, command, or path. One request selects one
fixed, granted operation. To inspect matrix dimensions, the model issues:

```json
{
  "response_manifest_artifact_id": "<granted-VC-response-manifest-id>"
}
```

`response_matrix_inspect` accepts no path, candidate list, field selector, code, command, timeout,
or output option. The host executor validates the grant and response-manifest schema, resolves its
content-addressed `predicted_cells_artifact_id`, verifies both digests, and stages only those two
public artifacts into the tool sandbox. The sandbox reads the AnnData/H5AD response matrix produced
by Virtual Cell/STATE and returns this exact `data` object:

```json
{
  "ndim": 2,
  "shape": [128, 2000],
  "axes": [
    {"name": "cell", "size": 128},
    {"name": "gene", "size": 2000}
  ],
  "dtype": "float32",
  "storage": "csr",
  "candidate_count": 76
}
```

`ndim` must equal 2; both shape values and `candidate_count` are positive integers; axis names are
exactly `cell` then `gene`; `dtype` is a canonical NumPy dtype string; and `storage` is one of
`dense|csr|csc`. `candidate_count` is read from the verified public response manifest, while all
other values are read from the matrix representation. The tool never returns expression values,
gene/cell/candidate identifiers, `.obs`/`.var` contents, a matrix preview, statistics, or paths.

The host-to-sandbox request is a separate internal contract, never model-authored. The same envelope
is used for VC inference and downstream tools; a fixed binding determines the allowed `tool_id`,
input names, image, entrypoint, and output schema:

```json
{
  "schema_version": 1,
  "tool_id": "<state_predict|response_matrix_inspect|analysis-or-retrieval-tool-id>",
  "call_id": "<call-id>",
  "inputs": [
    {
      "logical_name": "response_manifest",
      "relative_path": "inputs/response_manifest.json",
      "sha256": "<digest>",
      "media_type": "application/vnd.alphaapollo.bio+json"
    },
    {
      "logical_name": "response_matrix",
      "relative_path": "inputs/response.h5ad",
      "sha256": "<digest>",
      "media_type": "application/x-anndata+h5ad"
    }
  ],
  "arguments": {"<strict-normalized-field>": "<value>"}
}
```

The container writes one bounded `result.json` and declared output files under `outputs/`:

```json
{
  "schema_version": 1,
  "tool_id": "<same-fixed-tool-id>",
  "call_id": "<same-call-id>",
  "status": "ok",
  "outputs": [
    {
      "logical_name": "<response_manifest|response_matrix|evidence>",
      "relative_path": "outputs/<fixed-name>",
      "sha256": "<digest>",
      "media_type": "<declared-media-type>",
      "size_bytes": 123
    }
  ],
  "data": {"<bounded-tool-specific-summary>": "<value>"}
}
```

The host rejects an undeclared output, path, media type, digest, size, tool/call ID, status, or data
schema before copying anything into the artifact store. It then adds the measured
`BioSandboxReceipt` and returns the canonical `ToolResponse`. Thus “cell response” crosses the
boundary as verified output artifacts, while “tool response” crosses as bounded typed `data` plus
artifact references and the receipt.

Downstream Bio tool modules consume one fixed-binding runner:

```python
BioToolSandbox.execute(
    *,
    request: ToolRequest,
    context: ExecutionContext,
    input_artifacts: Mapping[str, ArtifactRef],
) -> ToolResponse
```

One `BioToolSandbox` instance is constructed with one immutable `BioSandboxToolBinding` containing
the `tool_id`, digest-pinned image, fixed entrypoint, required logical input names/media types, strict
output Pydantic model, `SandboxProfile`, and optional operator-resolved accelerator grant. The
`state_predict` binding requires the frozen VC accelerator grant; lightweight tools normally require
none. `execute` refuses a mismatched `request.tool_id` before
staging. Per-call code cannot override the image, entrypoint, network policy, resource profile, input
contract, accelerator/device IDs, or output model. Each tool module provides its request/result
models and binding at composition time, resolves only granted `ArtifactRef`s, then calls this method;
tool modules do not spawn processes or containers themselves.

Relative staging paths are fixed by the host implementation and must reject absolute paths, `..`,
symlinks, duplicate logical names, digest mismatches, unexpected media types, and extra inputs. The
container entrypoint validates this request again before opening either file and emits one bounded
JSON result. The host validates that result, stores it as
`kind=response_matrix_metadata`, and only then returns its artifact ref and `data` summary to the
model.

The Bio/VC tool sandbox reuses the canonical rootless-Podman execution primitives under
`alphaapollo.tool_execution.sandbox` without duplicating process, timeout, device, or container
lifecycle code. Lightweight tools derive a profile from `PODMAN_DEFAULT` with finite defaults:
30-second wall clock, 30 CPU seconds, 2 GiB memory, 64 processes, 64 open files, no network, and no
host mounts. VC uses a separate `VC_SANDBOX_PROFILE` for CUDA inference with finite caps grounded in
measured wall time, peak memory, GPU model/memory, CUDA/runtime revision, and output bytes. Both
profiles use digest-pinned images and `SandboxLifecycle.PER_CALL`, enforcing a read-only root,
read-only digest-checked staged inputs, a size-bounded writable temporary/output area, a non-root UID,
all capabilities dropped, and `no-new-privileges`. Tool-level input/output byte limits remain part of
the fixed binding. A timeout kills and poisons the container before cleanup; the per-call lifecycle
then releases it rather than reusing state for another model call.

This is a scientific-tool sandbox, not the protected evaluator sandbox. It uses a separate image,
workspace, policy, and receipt, and can never mount validation/test labels, evaluator bundles,
container sockets, credentials, arbitrary host directories, or the test-once ledger. Tool success
attests execution isolation only; it does not certify biological correctness.

Verification requirements for sandboxed VC and matrix inspection include: one captured basal-cell
input and perturbation manifest run through sandboxed VC on an explicitly granted GPU producing a
verified response manifest/matrix whose receipt records the image, STATE/CUDA revisions, and logical
accelerator grant without exposing a host device path; strict request/result schema tests; dense and
sparse H5AD fixtures; ungranted/wrong-kind/corrupt/digest-mismatch/empty/non-2D refusal tests;
path/symlink, binding/tool-ID mismatch, per-call override refusal, network, resource-limit, timeout,
output-size, cleanup, and concurrent-call tests; proof that no matrix values or paths reach stdout;
a rootless-Podman smoke test; and a real external-model trace calling `response_matrix_inspect` on a
captured VC response without host fallback.

#### 4.6.3 Common request and artifact rules

**Model-callability invariant:** every required model argument must be either (a) a semantic value
listed in the initial Agent task context/tool schema, such as a frozen candidate ID, `top_n`, or an
evidence kind, or (b) an artifact ID returned verbatim by an earlier visible tool result. A tool may
not require the model to guess or discover an internal profile, method, reference dataset, gene set,
query artifact, checkpoint, provider, model grant, sandbox, or device ID.

The composition root binds those internal resources before the Agent starts:

| Hidden from model input | Binding authority |
| --- | --- |
| basal/initial cells and VC checkpoint/config/mapping | TaskPackage + `state_predict` binding |
| QC thresholds/profile | `anndata_qc` binding |
| reference cells and DE method | `differential_expression` binding |
| gene-set database and enrichment method | `pathway_enrich` binding |
| public task query, provider, offline index snapshot, ranking algorithm | `bio_retrieve` binding |
| specialist operation, model/checkpoint, mapping, input/output schema | `specialist_model_run` binding |

The initial Agent context must enumerate the frozen candidate IDs and granted tool IDs. Every tool
result must return each created artifact as `{artifact_id, kind, usable_by}` so the next valid calls
are discoverable without reading host state. For the first implementation, each tool ID has exactly
one task-bound profile/method/provider/model. If future tasks need model-selectable alternatives,
they must be exposed as finite enum values in that task's `ToolSpec` and initial context; accepting a
free opaque ID is forbidden.

Every new tool uses a strict Pydantic request model (`extra="forbid"`, strict types), is exposed as a
`ToolSpec`, and is called through the canonical `ToolCatalog`, `RuntimeEnvironmentSocket`, Bio
`Environment.step`, and `ToolBridge.dispatch` path. MCP, when present, is only the transport adapter
into that path. Requests contain only visible prior-result artifact IDs and frozen candidate IDs, never host paths, evaluator
paths, raw labels, arbitrary URLs, shell commands, or backend-specific credentials.

Every evidence result is stored before it is returned and uses this common envelope:

```json
{
  "schema_version": 1,
  "kind": "<response_matrix_metadata|qc_evidence|differential_expression_evidence|pathway_evidence|retrieval_evidence|specialist_evidence>",
  "revision": "<adapter-or-model-revision>",
  "provenance": {
    "source": "apollo-bio",
    "tool_id": "<tool-id>",
    "call_id": "<call-id>",
    "session_id": "<session-id>",
    "branch_id": "<branch-id-or-null>",
    "input_artifact_ids": ["<granted-artifact-id>"],
    "backend_revision": "<pinned-revision>",
    "backend_digest": "<content-or-config-digest>",
    "captured": false
  },
  "sandbox_receipt": {
    "image_digest": "sha256:<digest>",
    "policy_digest": "sha256:<digest>",
    "request_digest": "sha256:<digest>",
    "output_digest": "sha256:<digest>",
    "exit_code": 0,
    "timed_out": false,
    "duration_ms": 123,
    "cost_usd": null,
    "cost_unavailable": true
  },
  "coverage": {
    "requested_candidate_ids": ["<ordered-id>"],
    "resolved_candidate_ids": ["<ordered-id>"],
    "rejected": [{"candidate_id": "<id>", "reason_code": "<stable-code>"}]
  },
  "artifacts": [
    {
      "artifact_id": "<created-artifact-id>",
      "kind": "<typed-kind>",
      "usable_by": ["<next-tool-id>"]
    }
  ],
  "data": {}
}
```

Requirements:

1. candidate IDs are unique, preserve request order, and are a subset of the frozen `TaskPackage`
   index; every requested ID appears exactly once in either `resolved_candidate_ids` or `rejected`;
2. artifact inputs must be granted to the current run and have an accepted kind/schema/revision;
3. all numeric outputs are finite; unavailable values are `null`, never fabricated zeroes;
4. the response records duration, cost or an explicit `cost_unavailable`, backend/model revision,
   configuration digest, and captured-versus-live status in the trajectory;
5. large matrices stay in artifacts; model-visible stdout contains a bounded summary plus the new
   artifact reference, never raw AnnData, full papers, raw backend stderr, host paths, or secrets;
6. an unknown grant, schema mismatch, timeout, backend failure, or zero successfully executed backend
   operations returns a typed nonzero tool error. A successful query with no biological match is
   represented as `no_match`, not as a backend failure;
7. evidence scores are features only. They are never named `hit_score`, never remove candidates, and
   never read validation/test labels or call `benchmark_test`.

Tool failures use stable public codes: malformed request → `invalid_arguments`; ungranted or
incompatible artifact/grant/candidate → `invalid_tool_input`; timed-out backend →
`backend_timeout`; backend exception → `backend_failure`; malformed, non-finite, or incomplete
backend result → `invalid_tool_output`; a `state_predict` call after the episode's STATE budget
is spent → `state_budget_exhausted` (exit code 2; `details.reason` states the spent budget so the
agent stops requesting STATE evidence instead of retrying). Apollo's Pi bridge then withdraws
`state_predict` and keeps the other tools; calling it again withdraws every tool, so the next reply
is the final answer. A bridge `budget_exhausted` or `tool_budget_exhausted` refusal withdraws every
tool at once. All are nonzero `ToolResponse`s and,
apart from that budget reason, expose no backend message. `tool_not_allowed` remains the
bridge/catalog refusal for an ungranted tool ID.

The sandbox contract modules (`sandbox.py`, `evidence.py`) own the sandbox request/receipt, shared
evidence-envelope models, and their JSON Schema snapshots. Analysis, chemistry, retrieval, and
planned specialist tools consume those models and execute through the same `BioToolSandbox` runner
without copying or weakening validation. A tool supplies only its strict request/result models and
fixed container entrypoint operation; it cannot supply an alternate launcher or sandbox policy.

A sandbox failure diagnostic is the other exception to "no backend message". When Podman cannot
start the container, the fixed operation exits nonzero, or cleanup fails, `BioToolSandbox` keeps
the stable code and adds `error.details.diagnostic`: the last 4096 characters, not bytes
(`DIAGNOSTIC_MAX_CHARS` in `sandbox_diagnostics.py`), of the exception text or container stderr.
Redaction removes credential-looking values (upper- or lower-case `name=value` / `name: value`,
JSON and Python mappings, authorization headers, token shapes, URL user info), the host name, the
local user name and IPv4/IPv6 addresses. Host paths are redacted too: container stderr keeps paths
below the fixed image roots, while host-side exception text (for example a Podman start failure)
keeps only standard system paths such as `/usr/bin`, because `/opt`, `/models` or `/usr/local`
there are host locations. The in-container STATE operation puts the last 2 KiB of the `state` CLI
stderr in its error, so that tail reaches the diagnostic. `SandboxedVCPredictor` re-raises such a
failure as `BioSandboxFailure`; the executor then returns `backend_failure` with
`details.sandbox_code` and `details.diagnostic`, and the adaptive VC budget ledger records the same
details on the failed call. Any other exception from an injected backend still yields a bare
`backend_failure` without its message.

#### 4.6.4 Analysis tools

The analysis, retrieval, and planned specialist modules define domain request/result models and their
fixed sandbox operations; `scientific.py` imports and registers them in the single catalog/dispatch
authority. `anndata_qc`, `differential_expression`, `pathway_enrich`, and `feature_lookup` run
through `BioAnalysisSandboxSuite` (`analysis.py`, `analysis_operation.py`, `analysis_sandbox.py`),
attaching a canonical `BioSandboxReceipt` to every result.

| Module and status | Tool and use case | Exact model-visible input | Typed `data` output |
| --- | --- | --- | --- |
| `alphaapollo/domains/bio/tools/analysis.py` (implemented) | `anndata_qc`: call immediately after VC to decide whether a response is numerically usable before interpreting it | `response_manifest_artifact_id: str` returned by `state_predict` | ordered per-candidate cell counts/dispositions, `gene_count`, finite `missing_fraction`, finite `nonfinite_fraction`, `failed_checks[]`, `warnings[]` |
| same file (implemented) | `differential_expression`: compare sandboxed VC responses with the task-bound basal/reference population and identify response genes per perturbation | `response_manifest_artifact_id: str` returned by `state_predict`; `top_n: int` in 1–500 | rows of `candidate_id`, `gene_id`, finite `effect_size`, finite `statistic`, nullable finite `adjusted_p_value`, `direction`; bound reference/method revision |
| same file (implemented) | `pathway_enrich`: compress DE rows into pathway-level evidence the LLM can use to choose its next perturbation | `differential_expression_artifact_id: str` returned by the DE tool; `top_n: int` in 1–100 | rows of `candidate_id`, `pathway_id`, finite `score`, `direction`, nullable finite `adjusted_p_value`, ordered `leading_edge_gene_ids`; bound gene-set/method revision |
| `alphaapollo/domains/bio/tools/retrieval.py` (implemented) | `bio_retrieve`: obtain bounded, cited public literature/gene/drug/pathway context before choosing or revising perturbations | unique task-visible `candidate_ids: list[str]`; unique `evidence_kinds`; `max_records_per_candidate: int` in 1–20 | deterministically ordered cited records plus `matched|no_match` for every candidate/kind pair, retrieval scores, bound snapshot/query digests |
| `alphaapollo/domains/bio/tools/specialist.py` (planned) | `specialist_model_run`: request the one task-bound sequence/chemistry/other model when VC and public evidence are insufficient | unique task-visible `candidate_ids: list[str]`; optional `evidence_artifact_ids: list[str]` returned by earlier tools | one `scored|unsupported` disposition per candidate, nullable finite score/uncertainty, reason code, bound operation/checkpoint/model/mapping revisions and digests |

Each module also defines strict frozen Pydantic request/result types (`extra="forbid"`) and exports
only the handler/binding symbols that `scientific.py` consumes. All successful payloads are wrapped
in the common evidence envelope and carry the canonical `sandbox_receipt`; matrices, raw papers,
model stdout, paths, and secrets never enter model-visible `data`. Downstream tool modules never
modify `state_predict`, `response_matrix_inspect`, `BioToolSandbox`, Podman policy, artifact grants,
candidate resolution, ranking acceptance, or evaluator code.

The upstream `state_predict` result consumed here must grant a response-manifest artifact containing
the ordered requested candidate IDs, predicted-cells artifact ID, cell-context digest, gene-space
digest, and STATE checkpoint/config/mapping digests. The predicted-cell matrix itself remains a typed
artifact and is never embedded in model-visible stdout. Missing manifest fields are an incompatible
input, not permission to infer them from filenames or array order.

| Tool | Strict request | Required artifact data | Fail closed when |
| --- | --- | --- | --- |
| `anndata_qc` | `response_manifest_artifact_id` | ordered candidate coverage; cells per candidate; gene count; finite/missing fractions; failed checks and warnings; bound profile revision | response kind/revision is wrong, the bound profile is unavailable, candidate coverage cannot be reconstructed, matrix is unreadable, or any required check did not execute |
| `differential_expression` | `response_manifest_artifact_id`, `top_n` (1–500) | rows of `candidate_id`, `gene_id`, finite `effect_size`, finite `statistic`, nullable finite `adjusted_p_value`, and `direction`; bound reference/method/config revisions | bound response/reference gene spaces or contexts differ, the bound method/reference is unavailable, a requested candidate has no disposition, or backend output contains duplicate/non-finite rows |
| `pathway_enrich` | `differential_expression_artifact_id`, `top_n` (1–100) | rows of `candidate_id`, `pathway_id`, finite `score`, `direction`, nullable finite `adjusted_p_value`, and ordered `leading_edge_gene_ids`; bound gene-set/method revision/digest | the bound gene set/method is unavailable, DE input is incompatible, pathway IDs are unknown, or candidate coverage is incomplete |

The `response_analyze` ID remains supported as the bounded response-summary tool; analysis tools do
not silently change its input ID or introduce a second summary implementation. Analysis methods,
references, gene sets, and thresholds come from the single task-bound profile for each tool; the
Agent selects only semantic bounds such as `top_n` and may not submit profile IDs or executable
analysis code.

#### 4.6.5 Retrieval tool

`bio_retrieve` has this strict request:

```json
{
  "candidate_ids": ["<frozen-candidate-id>"],
  "evidence_kinds": ["literature", "gene", "drug", "pathway"],
  "max_records_per_candidate": 5
}
```

`candidate_ids` must be non-empty and unique, `evidence_kinds` must be a non-empty unique subset of
the four values above, and `max_records_per_candidate` is bounded to 1–20. The task grant, not the
Agent request, supplies the public task query and selects the provider, content-addressed offline
index snapshot, ranking algorithm, and revision. Agent-time retrieval runs through the no-network
Bio tool sandbox; a separate preparation step may fetch public sources and build the snapshot, but
that ingestion path is not model-callable.

Each returned record contains `record_id`, `candidate_id`, `evidence_kind`, `title`, a bounded
`summary`, stable `source_id`, optional public `source_url`, optional `published_at`, and a finite
`retrieval_score`. Records are deterministically ordered by candidate request order, evidence kind,
descending retrieval score, then record ID. Every candidate/kind pair reports `matched` or
`no_match`. Citations and snapshot/query digests are mandatory; retrieved content is public evidence
and must not contain benchmark labels. Verification requires a public ingestion producing a
content-addressed captured index fixture, followed by an Agent-time offline sandbox query of that
fixture. Ingestion/provider failure must not be serialized as `no_match`.

#### 4.6.6 Specialist model tool (planned)

`specialist_model_run` has this strict request:

```json
{
  "candidate_ids": ["<frozen-candidate-id>"],
  "evidence_artifact_ids": ["<optional-granted-evidence-id>"]
}
```

The request cannot contain a model/grant name, checkpoint path, prompt, URL, arbitrary SMILES,
operation, query artifact, or output schema. The task's single `specialist_model_run` binding resolves
all of those at composition time and declares one frozen operation such as sequence evidence or
chemistry evidence. Construction fails before a run if the binding, adapter, expected input kind,
model revision, task query, or output schema cannot be resolved. A future task needing multiple
specialist choices exposes separate tool IDs or a finite enum in `ToolSpec`; it never asks the model
for an undisclosed grant ID.

The result contains one disposition per requested candidate: `candidate_id`, `status`
(`scored|unsupported`), nullable finite `score`, nullable finite `uncertainty`, and a stable nullable
`reason_code`. It also records the operation, model/checkpoint revision and digest, mapping revision,
input digests, and coverage. A specialist score is evidence, not a benchmark prediction. Unsupported
candidates remain in the frozen task and must later receive an explicit ranking-policy treatment.

A specialist-model integration is not accepted as a gateway-only abstraction: it must include at
least one task-declared adapter exercised by a real model call or an explicitly captured replay whose
source revision and limitations are recorded.

#### 4.6.7 Tests and verification requirements

Each Bio tool suite requires one constructed unit fixture, one captured real fixture where
applicable, strict-schema tests, grant/candidate/artifact refusal tests, timeout/backend-failure
tests, coverage and deterministic ordering tests, provenance/cost/redaction tests, an MCP round trip,
and proof that execution produces a canonical `BioToolSandbox` receipt rather than an in-process or
alternate launcher. Specialist adapters additionally verify binding resolution before side effects and
stage pinned model inputs without network. Every tool also requires a model-view closure test that
constructs only the initial Agent context plus preceding visible tool results, proving every required
request field can be populated without host-only IDs. End-to-end adaptive verification requires a
two-round trace: in round 1 the Agent selects granted perturbation set A, calls sandboxed
`state_predict`, and analyzes the new response with a downstream Bio tool; in round 2 it cites that
observation, selects a different granted perturbation set B, triggers a second sandboxed VC response,
and updates the complete ranking policy. One round must reject and roll back while the other
satisfies the preregistered acceptance comparator. Captured public evidence may be used when
label-free and explicitly marked captured.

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

#### Gate A — external benchmark acceptance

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

Apollo-Bio integration must:

1. map every official compound/dose/context key to the public ST-Tahoe mapping and publish coverage and ambiguity;
2. select an upstream-defined complete task unit, never an intersection-derived subset;
3. audit STATE training data against benchmark response/label splits;
4. establish that STATE response evidence has clear semantics for the query.

If Gate B fails, the benchmark may remain an external comparison but cannot be called STATE-based D1.

#### Gate A compact deliverable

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
adapters are outside Gate A scope.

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

The image is rendered from a captured five-round gene-discovery run
(`gene-state-a32a1f4fe5`; the gitignored run artifact is not checked in), not from a design mock.
It shows the frozen target/query, candidate count, split and metric; the gene perturbation → STATE
Virtual Cell → single-cell response flow; seed + five revisions; accepted head and rollback; aggregate
metrics; evidence; sandbox decision; isolation; and provenance.

![Apollo-Bio current UI showing a real five-round gene-discovery run](assets/current-ui.png)

In this trace, rounds 2–5 reuse the same STATE evidence and are rejected, making the optimization-signal
limitation visible. The maintained renderer is `examples/basic/replay/ui/`. Its BIO adapter reads the
same manifest and its live replay adds round selection, STATE evidence, aggregate metrics,
accepted/rejected state, and LLM trajectory without creating a second frontend. Future BIO UI work
extends that adapter and shared renderer.
