# Apollo-Bio Tools

Constrained scientific tools, deterministic analysis algorithms, sandbox bindings,
and cached public-database retrieval helpers for the Apollo-Bio domain. The
model-visible contracts and readiness of each tool are documented in the
[tool catalog](../../../../docs/guides/bio/tool-catalog.md).

## Module map

### Stable facades and private implementation packages

- `scientific.py` — supported public import surface for Bio tool input contracts,
  catalog definitions, and `BioScientificToolExecutor`. Implementations live in `_scientific/`:
  - `_scientific/contracts.py` — strict Pydantic input schemas, media type constants,
    and injected STATE/validator protocols.
  - `_scientific/catalog.py` — model-visible `ToolSpec` catalog definitions and
    JSON Schema projection.
  - `_scientific/validation.py` — finite-number checks, host-path guards, manifest
    coverage checks, and executor constructor binding validators.
  - `_scientific/sandbox_handlers.py` — sandbox-backed execution handlers for analysis,
    chemistry, matrix inspection, and offline snapshot retrieval.
  - `_scientific/state_handlers.py` — STATE prediction, response analysis, hit ranking,
    and benchmark validation handlers.
  - `_scientific/executor.py` — `BioScientificToolExecutor` orchestration, artifact
    grant lookup, and receipt-bearing result persistence.
- `analysis.py` — supported public import surface for pure deterministic analysis
  models and algorithms. Implementations live in `_analysis/`:
  - `_analysis/schemas.py` — strict Pydantic request/result schemas and `ToolUnavailableError`.
  - `_analysis/matrix.py` — normalized `ResponseMatrix` representation and numeric rounding.
  - `_analysis/qc.py` — `FeatureCatalog` axis lookup and `QualityControl` summaries.
  - `_analysis/differential_expression.py` — `DifferentialExpressionAnalyzer` Wilcoxon test.
  - `_analysis/pathway.py` — `PathwayEnrichmentProfile` and `PathwayEnricher` over-representation.

### Sandbox and STATE runtime

- `sandbox.py` — canonical per-call scientific-tool sandbox.
- `container_entrypoint.py` — fixed in-container dispatch for scientific operations.
- `evidence.py` — shared evidence envelope and sandbox receipt.
- `vc.py` — sandboxed STATE predictor.
- `state_operation.py`, `state_parity_operation.py` — fixed in-container STATE inference
  and native/replay parity operations.
- `state_runtime.py`, `state_worker.py` — operator-owned resident STATE worker lifecycle
  and the single-owner STATE process.
- `state_image_identity.py` — verifies every identity component baked into a STATE image.

### Sandboxed tool operations

| Tool family | In-container operation | Sandbox composition |
| --- | --- | --- |
| Analysis (feature lookup, QC, DE, pathway) | `analysis_operation.py` | `analysis_sandbox.py` |
| Matrix inspection | `response_matrix.py` | dispatched by `container_entrypoint.py` |
| RDKit chemistry | `chemistry_operation.py` | `chemistry_sandbox.py` |
| Offline snapshot retrieval (`bio_retrieve`) | `retrieval_operation.py` (contract in `retrieval.py`) | `retrieval_sandbox.py` |

### Public database retrieval helpers

- `database_retrieval.py` — configured database availability checks and task-bound,
  cited Agent retrieval (`bio_database_retrieve`).
- `database_sources.py` — per-source query helpers for PubMed, UniProt, STRING,
  Open Targets, and functional-source UniProt resolution.
- `functional_sources.py` — per-source query helpers for Reactome, QuickGO, HPA, and KEGG.
- `hpa_context.py` — explains HPA expression categories and locations beside observed values.
- `retrieval_http.py` — bounded public HTTP retrieval with process-shared throttling and
  response cache.

### Knowledge graph, MCP, and research protocol

- `knowledge_graph.py` — task-bound access to AlphaDiana's curated KG snapshots
  (`bio_kg_query`), shared by function calls and MCP.
- `graphrag.py` — optional question-ranked relationship retrieval using Microsoft
  GraphRAG's local context builder.
- `rrs_graphrag.py` — optional local reranking of paths for AlphaDiana's RRS verifier.
- `mcp.py` — exposes Bio tools to external agents over MCP stdio (`bio_external_bridge`).
- `research_protocol.py` — locked, round-bound tool plans and exact claims for
  `hypothesis_loop_v1`.
