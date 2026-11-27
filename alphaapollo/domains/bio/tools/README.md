# Apollo-Bio Tools

Constrained scientific tools, deterministic analysis algorithms, sandbox bindings,
and cached public-database retrieval helpers for the Apollo-Bio domain.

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

### Public database retrieval helpers

- `database_sources.py` — per-source query helpers for PubMed, UniProt, STRING,
  Open Targets, and functional-source UniProt resolution.
- `functional_sources.py` — per-source query helpers for Reactome, QuickGO, HPA, and KEGG.
