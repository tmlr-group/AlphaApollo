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
      SB["BioToolSandbox<br/>fixed binding, staged public artifacts"]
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
    A --> C --> MCP --> BR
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

The current entry executes each proposal with the shared `WorkflowExecutor`, which targets the
latest-main `ExternalAgentRuntime`. Claude Code, pi, or `codex_via_pi` sessions with disabled
built-ins call runtime-local scientific tools through a Bio MCP stdio adapter owned beside the
tools. The core loop is `reason → call tool → receive artifact → analyze → revise full ranking`.

### 4.1 Current and planned package tree

The tree distinguishes current code from planned sprint files:

- `[shared]`: generic AlphaApollo infrastructure; do not fork it for Bio.
- `[current]`: implementation currently present on `apollo-bio`.
- `[BIO-PR-*]`: canonical planned path; it does not exist until that PR merges.

```text
alphaapollo/
├── data_preprocess/
│   └── bio/
│       ├── __init__.py                                 [current]
│       ├── task_package.py                             [current]  # frozen public task contract
│       ├── prepare_gene_discovery.py                    [current]  # Replogle/PerturbHD normalization
│       └── prepare_drug_discovery.py                    [BIO-PR-10] # D1 task and benchmark preparation
├── common/
│   ├── environment/
│   │   └── bio/
│   │       ├── __init__.py                             [current]
│   │       └── environment.py                          [current]  # grants and environment binding
│   └── execution/
│       ├── bio/
│       │   ├── __init__.py                             [current]
│       │   ├── evolution.py                            [current]  # revision/head/rollback/replay
│       │   ├── schemas.py                              [current]  # shared public row identity
│       │   ├── state.py                                [current]  # frozen STATE process execution
│       │   ├── strategy_evaluation.py                  [current]  # strategy → scientific tools
│       │   └── evaluation/                             [current]  # protected evaluation owner
│       │       ├── __init__.py                         # supported evaluator imports
│       │       ├── models.py                           # exact-index submission
│       │       ├── metrics.py                          # PerturbHD metrics
│       │       ├── sandbox.py                          # one-way Podman runner
│       │       ├── validator.py                        # ranking validation adapter
│       │       ├── ledger.py                           # budgets and test-once claim
│       │       └── bundle.py                           # initial/final/control bundle
│       └── tools/
│           ├── mcp.py                                  [shared]   # generic MCP server builder
│           └── bio/
│               ├── __init__.py                         [current]
│               ├── mcp.py                              [current]  # optional stdio transport adapter
│               ├── scientific.py                       [current]  # one catalog/dispatch authority
│               ├── sandbox.py                          [BIO-PR-11] # isolated tool execution contract
│               ├── evidence.py                         [BIO-PR-11] # shared evidence rows/envelope
│               ├── response_matrix.py                  [BIO-PR-11] # minimum matrix metadata tool
│               ├── analysis.py                         [BIO-PR-21] # AnnData QC, DE, enrichment
│               ├── retrieval.py                        [BIO-PR-22] # public Bio evidence retrieval
│               ├── specialist.py                       [BIO-PR-23] # task-granted model adapter
│               └── tahoe.py                            [BIO-PR-30] # compound-dose STATE adapter
├── reasoning/
│   └── runtime/
│       └── external/                                   [shared]   # generic AgentRuntime implementations
│           └── bridge/mcp_server.py                               # protocol entry; delegates builder
└── workflows/                                          [shared]   # generic WorkflowExecutor/results/reporting
examples/bio/
├── __init__.py                                         [current]
├── README.md                                           [current]
├── agent.py                                            [current]  # WorkflowExecutor proposal composition
├── gene_discovery.py                                   [current]  # five-round G1 composition
├── run_gene_discovery.py                               [current]
├── run_ui.py                                           [current]
├── run_drug_discovery.py                               [BIO-PR-50]
└── ui/
    ├── __init__.py                                     [current]
    ├── run_view.py                                     [current]  # demo_run.json projection
    ├── discovery_view.py                               [current]  # evolution view model
    ├── components.py                                   [current]  # HTML components
    ├── app.py                                          [current]  # UI server
    ├── state.py                                        [current]  # safe run selection
    └── evolution_view.py                               [BIO-PR-20]
tests/
├── data_preprocess/bio/
│   ├── test_task_package.py                            [current]
│   └── test_prepare_drug_discovery.py                  [BIO-PR-10]
├── common/execution/bio/
│   ├── evaluation/                                     [current]
│   ├── test_evolution.py                               [current]
│   ├── test_state.py                                   [current]
│   └── test_strategy_evaluation.py                     [current]
├── common/execution/tools/bio/
│   ├── test_scientific.py                              [current]
│   ├── test_sandbox.py                                 [BIO-PR-11]
│   ├── test_response_matrix.py                         [BIO-PR-11]
│   ├── test_analysis.py                                [BIO-PR-21]
│   ├── test_retrieval.py                               [BIO-PR-22]
│   ├── test_specialist.py                              [BIO-PR-23]
│   └── test_tahoe.py                                   [BIO-PR-30]
└── examples/bio/
    ├── test_agent.py                                   [current]
    ├── test_gene_discovery.py                          [current]
    ├── test_layout.py                                  [current]
    ├── test_evolution_view.py                          [BIO-PR-20]
    └── test_drug_discovery.py                          [BIO-PR-50]
docs/apollo-bio/
├── README.md                                            [current]
├── design.md                                            [current]
├── plan.md                                              [current]
├── ownership.md                                         [current]
├── benchmarks/d1.md                                    [BIO-PR-10]
└── assets/current-ui.png                               [current]
```

Boundaries:

1. `data_preprocess/bio/` owns task construction and real input preparation. It never imports Agent,
   workflow, or UI code.
2. `common/execution/bio/evaluation/` is the sole owner of protected labels, official metric adapters,
   and test-once behavior. Agent, STATE tools, UI, and composition never read those labels.
3. `common/execution/tools/bio/` owns scientific ToolSpecs and adapters; its `sandbox.py` owns only
   public scientific-tool isolation and cannot import or reuse protected evaluator state.
   `common/environment/bio/` owns tool grants and environment binding. Neither package imports
   workflows.
4. There is no domain-specific `workflows/bio/` engine. Each Agent proposal runs through the shared
   `WorkflowExecutor`; generic `ExternalAgentRuntime` remains in `reasoning/runtime/`, while the
   optional Bio MCP transport adapter is owned beside its tools.
5. D1 task preparation, Tahoe adapter, and D1 composition remain separate because they respectively
   define what is evaluated, how evidence is generated, and how existing components are wired.
6. `examples/bio/` owns runnable Agent/task/UI composition. Reusable preparation, execution,
   evolution, tool, or evaluation contracts cannot be implemented there.

This is structurally aligned with
[Robotics issue #252](https://github.com/tmlr-group/AlphaApollo/issues/252): it reuses
`WorkflowExecutor` and `AgentRuntime`, keeps domain execution/tools below the composition root, and
keeps the runnable workflow in `examples`. Generic trajectory storage is not yet integrated;
`demo_run.json` remains the explicit compatibility output.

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
| Bio tool sandbox | execute one fixed, granted scientific operation over staged public artifacts and emit a typed receipt | protected evaluation, labels, arbitrary Agent code, network, or ranking acceptance |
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
| `response_matrix_inspect` | read a VC response matrix in the tool sandbox and return dimensions only | `BIO-PR-11`; not implemented |
| `anndata_qc` | validate response-cell coverage and numerical integrity | `BIO-PR-21`; not implemented |
| `differential_expression` | derive per-candidate gene effects against a granted public reference | `BIO-PR-21`; not implemented |
| `pathway_enrich` | derive Hallmark/pathway evidence from a DE artifact | `BIO-PR-21`; not implemented |
| `bio_retrieve` | retrieve public literature/gene/drug/pathway evidence with citations | `BIO-PR-22`; not implemented |
| `specialist_model_run` | run one task-granted sequence/chemistry/other evidence model | `BIO-PR-23`; not implemented |

`benchmark_test` intentionally does not exist. Specialist models may provide evidence but cannot
change the benchmark task or candidate vocabulary.

### 4.6 Planned Bio evidence-tool contracts

`BIO-PR-11` is owned by Ruiqiu and freezes the sandbox execution contract plus one minimum matrix
inspection tool. `BIO-PR-21/22/23` are owned by Yiming and build on that contract. Together they
extend the existing catalog and executor; they do not introduce another MCP server, artifact store,
dispatch path, candidate resolver, or ranking loop.
`scientific.py` remains the single catalog/dispatch composition authority, while each planned module
owns its domain validation and backend adapter. No production dependency may be added without
explicit approval; an optional dependency must stay behind the `bio` extra and must not be imported
when its tool is not granted.

#### 4.6.1 Sandboxed minimum interface (`BIO-PR-11`)

The Agent-visible call is deliberately small:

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

The host-to-sandbox request is a separate internal contract, never model-authored:

```json
{
  "schema_version": 1,
  "tool_id": "response_matrix_inspect",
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
  ]
}
```

The Python handoff consumed by Yiming is one fixed-binding runner:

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
output Pydantic model, and `SandboxProfile`. `execute` refuses a mismatched `request.tool_id` before
staging. Per-call code cannot override the image, entrypoint, network policy, resource profile, input
contract, or output model. Yiming's tool modules provide their request/result models and binding at
composition time, resolve only granted `ArtifactRef`s, then call this method; they do not spawn
processes or containers themselves.

Relative staging paths are fixed by the host implementation and must reject absolute paths, `..`,
symlinks, duplicate logical names, digest mismatches, unexpected media types, and extra inputs. The
container entrypoint validates this request again before opening either file and emits one bounded
JSON result. The host validates that result, stores it as
`kind=response_matrix_metadata`, and only then returns its artifact ref and `data` summary to the
model.

The Bio tool sandbox reuses the canonical rootless-Podman execution primitives under
`common.execution.sandbox`; Ruiqiu must not copy process, timeout, or container lifecycle code. Its
image and entrypoint are digest-pinned. Every call runs with no network, a read-only root filesystem,
read-only staged inputs, a writable size-bounded temporary/output area, a non-root UID, all
capabilities dropped, `no-new-privileges`, and finite wall-clock, CPU, memory, PID, input, output, and
open-file limits. A timeout kills the container/process group before cleanup. One sandbox instance
serves one call at a time.

This is a scientific-tool sandbox, not the protected evaluator sandbox. It uses a separate image,
workspace, policy, and receipt, and can never mount validation/test labels, evaluator bundles,
container sockets, credentials, arbitrary host directories, or the test-once ledger. Tool success
attests execution isolation only; it does not certify biological correctness.

Ruiqiu's acceptance evidence includes: strict request/result schema tests; dense and sparse H5AD
fixtures; ungranted/wrong-kind/corrupt/digest-mismatch/empty/non-2D refusal tests; path/symlink,
binding/tool-ID mismatch, per-call override refusal, network, resource-limit, timeout, output-size,
cleanup, and concurrent-call tests; proof that no matrix values or paths reach stdout; one
rootless-Podman smoke; and one real external-model trace in which the model calls
`response_matrix_inspect`, receives the independently verified dimensions of a
captured VC response, and cites them. A constructed fixture alone is insufficient.

#### 4.6.2 Common request and artifact rules

Every new tool uses a strict Pydantic request model (`extra="forbid"`, strict types), is exposed as a
`ToolSpec`, and is called through `ToolCatalog → MCP → ToolBridge.dispatch`. Requests contain
artifact IDs and frozen candidate IDs, never host paths, evaluator paths, raw labels, arbitrary URLs,
shell commands, or backend-specific credentials.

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
backend result → `invalid_tool_output`. All are nonzero `ToolResponse`s and expose no backend
message. `tool_not_allowed` remains the bridge/catalog refusal for an ungranted tool ID.

`BIO-PR-11` owns the sandbox request/receipt, shared evidence-envelope models, and their JSON Schema
snapshots. `BIO-PR-21/22/23` consume those models and execute through the same sandbox runner without
copying or weakening validation. A new tool supplies only its strict request/result models and fixed
container entrypoint operation; it cannot supply an alternate launcher or sandbox policy.

#### 4.6.3 Analysis tools (`BIO-PR-21`)

The upstream `state_predict` result consumed here must grant a response-manifest artifact containing
the ordered requested candidate IDs, predicted-cells artifact ID, cell-context digest, gene-space
digest, and STATE checkpoint/config/mapping digests. The predicted-cell matrix itself remains a typed
artifact and is never embedded in model-visible stdout. Missing manifest fields are an incompatible
input, not permission to infer them from filenames or array order.

| Tool | Strict request | Required artifact data | Fail closed when |
| --- | --- | --- | --- |
| `anndata_qc` | `response_manifest_artifact_id`, `qc_profile_id` | ordered candidate coverage; cells per candidate; gene count; finite/missing fractions; failed checks and warnings | response kind/revision is wrong, profile is not task-granted, candidate coverage cannot be reconstructed, matrix is unreadable, or any required check did not execute |
| `differential_expression` | `response_manifest_artifact_id`, `reference_cells_artifact_id`, `method_id`, `top_n` (1–500) | rows of `candidate_id`, `gene_id`, finite `effect_size`, finite `statistic`, nullable finite `adjusted_p_value`, and `direction`; method/config revision | response/reference gene spaces or contexts differ, method is ungranted, a requested candidate has no disposition, or backend output contains duplicate/non-finite rows |
| `pathway_enrich` | `differential_expression_artifact_id`, `gene_set_artifact_id`, `method_id`, `top_n` (1–100) | rows of `candidate_id`, `pathway_id`, finite `score`, `direction`, nullable finite `adjusted_p_value`, and ordered `leading_edge_gene_ids`; gene-set revision/digest | gene-set or method is ungranted, DE input is incompatible, pathway IDs are unknown, or candidate coverage is incomplete |

The existing `response_analyze` ID remains supported as the bounded response-summary tool. PR-21 may
make its output consume the same evidence envelope, but must not silently change its input ID or keep
a second summary implementation. Analysis methods and thresholds come from task-granted profiles;
the Agent may select among granted IDs but may not submit executable analysis code.

#### 4.6.4 Retrieval tool (`BIO-PR-22`)

`bio_retrieve` has this strict request:

```json
{
  "query_artifact_id": "<public-query-artifact>",
  "candidate_ids": ["<frozen-candidate-id>"],
  "evidence_kinds": ["literature", "gene", "drug", "pathway"],
  "max_records_per_candidate": 5
}
```

`candidate_ids` must be non-empty and unique, `evidence_kinds` must be a non-empty unique subset of
the four values above, and `max_records_per_candidate` is bounded to 1–20. The task grant, not the
Agent request, selects the provider, content-addressed offline index snapshot, ranking algorithm, and
revision. Agent-time retrieval runs through Ruiqiu's no-network sandbox; a separate preparation step
may fetch public sources and build the snapshot, but that ingestion path is not model-callable.

Each returned record contains `record_id`, `candidate_id`, `evidence_kind`, `title`, a bounded
`summary`, stable `source_id`, optional public `source_url`, optional `published_at`, and a finite
`retrieval_score`. Records are deterministically ordered by candidate request order, evidence kind,
descending retrieval score, then record ID. Every candidate/kind pair reports `matched` or
`no_match`. Citations and snapshot/query digests are mandatory; retrieved content is public evidence
and must not contain benchmark labels. Acceptance requires one live public ingestion that produces a
content-addressed captured index fixture, followed by an Agent-time offline sandbox query of that
fixture. Ingestion/provider failure must not be serialized as `no_match`.

#### 4.6.5 Specialist model tool (`BIO-PR-23`)

`specialist_model_run` has this strict request:

```json
{
  "model_grant_id": "<task-declared-grant>",
  "query_artifact_id": "<public-query-artifact>",
  "candidate_ids": ["<frozen-candidate-id>"],
  "evidence_artifact_ids": ["<optional-granted-evidence-id>"]
}
```

The request cannot contain a model name, checkpoint path, prompt, URL, arbitrary SMILES, operation,
or output schema. `model_grant_id` resolves all of those at composition time and declares one frozen
operation such as sequence evidence or chemistry evidence. Construction fails before a run if the
grant, adapter, expected input kind, model revision, or output schema cannot be resolved.

The result contains one disposition per requested candidate: `candidate_id`, `status`
(`scored|unsupported`), nullable finite `score`, nullable finite `uncertainty`, and a stable nullable
`reason_code`. It also records the operation, model/checkpoint revision and digest, mapping revision,
input digests, and coverage. A specialist score is evidence, not a benchmark prediction. Unsupported
candidates remain in the frozen task and must later receive an explicit ranking-policy treatment.

PR-23 is not accepted as a gateway-only abstraction: it must include at least one task-declared
adapter exercised by a real model call or an explicitly captured replay whose source revision and
limitations are recorded. If no concrete adapter is accepted, the PR remains unmerged rather than
shipping a dead registry.

#### 4.6.6 Tests and handoff acceptance

Each PR provides one constructed unit fixture, one captured real fixture where required, strict-schema
tests, grant/candidate/artifact refusal tests, timeout/backend-failure tests, coverage and deterministic
ordering tests, provenance/cost/redaction tests, an MCP round trip, and proof that execution uses the
`BIO-PR-11` sandbox receipt rather than an in-process or alternate launcher. PR-23 additionally tests
grant resolution before side effects and stages its pinned model inputs without network. Yiming
hands Xuan one two-round teaching trace in which the Agent reads an analysis or retrieval observation,
makes an observation-dependent second tool choice, and changes the complete ranking policy; one
round must reject and roll back, and the other must satisfy
the preregistered acceptance comparator. The trace may use captured public evidence but must be
label-free and visibly marked captured.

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
