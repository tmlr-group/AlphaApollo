# Yiming parallel-development handoff

## Decision

Yiming can develop `BIO-PR-21`, `BIO-PR-22`, and `BIO-PR-23` in parallel with Ruiqiu's sandbox work, with one boundary:

- **Can complete now:** strict model-visible schemas, pure domain algorithms, constructed fixtures, deterministic fake backends, output validation, failure tests, and model/MCP argument-closure tests.
- **Must wait for BIO-PR-11:** production `BioToolSandbox` binding, real `BioSandboxReceipt`, captured-VC staging, container/GPU execution, and final end-to-end acceptance.

Do not define a second sandbox runner, receipt schema, artifact resolver, launcher, or host-path convention in Yiming's branches.

## Parallel work lanes

| Lane | Files owned by Yiming | Can start now | Merge gate |
| --- | --- | --- | --- |
| `BIO-PR-21` | `tools/bio/analysis.py`, `test_analysis.py` | QC, DE, pathway schemas and algorithms against constructed H5AD/DE fixtures | Ruiqiu runner + receipt; captured VC H5AD |
| `BIO-PR-22` | `tools/bio/retrieval.py`, `test_retrieval.py` | deterministic captured retrieval snapshot and cited output contract | shared runner/receipt + captured retrieval snapshot |
| `BIO-PR-23` | `tools/bio/specialist.py`, `test_specialist.py` | specialist request/result schemas and deterministic fake adapter | one approved concrete adapter + shared runner/receipt |

`BIO-PR-24/25` should not start as production PRs yet. They depend on accepted foundation artifact kinds and candidate-disposition schemas.

## Model-visible inputs

These are the only values the model supplies:

```text
anndata_qc(response_manifest_artifact_id)
differential_expression(response_manifest_artifact_id, top_n=100)
pathway_enrich(differential_expression_artifact_id, top_n=10)
bio_retrieve(candidate_ids, evidence_kinds, max_records_per_candidate=5)
specialist_model_run(candidate_ids, evidence_artifact_ids=[])
```

The model never supplies paths, H5AD bytes, references, gene sets, backend names, checkpoints, model IDs, seeds, devices, arbitrary kwargs, or code.

## Constructed raw-response fixture

### `constructed_response.h5ad`

Use a real, readable AnnData/H5AD file, not a JSON object pretending to be H5AD.
Generate it at test runtime in `tmp_path`; do not commit a binary H5AD fixture.

| Field | Required value |
| --- | --- |
| Media type | `application/x-anndata+h5ad` |
| `X` | CSR `float32`, shape `(12, 8)`, finite, non-negative |
| `obs_names` | unique `cell_000` through `cell_011` |
| `var_names` | unique `GENE_A` through `GENE_H` |
| `obs["candidate_id"]` | six `PERT_A`, then six `PERT_B` |
| `obs["cell_context_id"]` | `K562` for all cells |
| `var["feature_id"]` | identical to `var_names` |
| `uns["fixture_kind"]` | `constructed` |
| `uns["fixture_revision"]` | `constructed-response-v1` |

Choose deterministic values so that:

- `PERT_A` has higher `GENE_A`, `GENE_B`, and `GENE_C`;
- `PERT_B` has higher `GENE_D` and `GENE_E`;
- every cell has a positive library size;
- no biological claim is made from this fixture.

### `constructed_basal.h5ad`

This is a **task-bound hidden input**, not a model argument.

| Field | Required value |
| --- | --- |
| Media type | `application/x-anndata+h5ad` |
| `X` | CSR `float32`, shape `(6, 8)`, finite, non-negative |
| `obs_names` | unique `basal_000` through `basal_005` |
| `obs["candidate_id"]` | `CONTROL` for all cells |
| `obs["cell_context_id"]` | `K562` for all cells |
| `var_names` / `feature_id` | exact ordered match with the response fixture |
| fixture metadata | `constructed`, `constructed-basal-v1` |

### `state_response_manifest.json`

Artifact IDs are 64-character lowercase SHA-256 hex strings. Provenance digests use `sha256:<64 hex>`.

```json
{
  "schema_version": 1,
  "kind": "state_response",
  "revision": "constructed-state-v1",
  "data": {
    "candidate_ids": ["PERT_A", "PERT_B"],
    "candidate_count": 2,
    "predicted_cells_artifact_id": "<64-hex-H5AD-artifact-id>",
    "predicted_cells_media_type": "application/x-anndata+h5ad",
    "cell_context_digest": "sha256:<64-hex>",
    "gene_space_digest": "sha256:<64-hex>",
    "checkpoint_revision": "constructed-checkpoint-v1",
    "config_digest": "sha256:<64-hex>",
    "mapping_digest": "sha256:<64-hex>",
    "fixture_kind": "constructed"
  }
}
```

The model receives only this manifest's artifact ID. The fake trusted runner resolves the H5AD ID from the manifest, verifies the grant/media type/digest, and supplies the staged H5AD to the operation.

## Constructed DE fixture

Media type: `application/vnd.alphaapollo.bio+json`.

```json
{
  "schema_version": 1,
  "kind": "differential_expression_evidence",
  "revision": "constructed-de-v1",
  "data": {
    "method": "constructed_fixture",
    "rows": [
      {"candidate_id": "PERT_A", "gene_id": "GENE_A", "effect_size": 4.0, "statistic": 5.0, "adjusted_p_value": 0.01, "direction": "up"},
      {"candidate_id": "PERT_A", "gene_id": "GENE_B", "effect_size": 3.0, "statistic": 4.0, "adjusted_p_value": 0.02, "direction": "up"},
      {"candidate_id": "PERT_A", "gene_id": "GENE_D", "effect_size": -2.0, "statistic": -3.0, "adjusted_p_value": 0.04, "direction": "down"},
      {"candidate_id": "PERT_B", "gene_id": "GENE_D", "effect_size": 4.0, "statistic": 5.0, "adjusted_p_value": 0.01, "direction": "up"},
      {"candidate_id": "PERT_B", "gene_id": "GENE_E", "effect_size": 3.0, "statistic": 4.0, "adjusted_p_value": 0.02, "direction": "up"},
      {"candidate_id": "PERT_B", "gene_id": "GENE_A", "effect_size": -2.0, "statistic": -3.0, "adjusted_p_value": 0.04, "direction": "down"}
    ],
    "candidate_dispositions": [
      {"candidate_id": "PERT_A", "status": "analyzed"},
      {"candidate_id": "PERT_B", "status": "analyzed"}
    ],
    "fixture_kind": "constructed"
  }
}
```

The pathway profile remains task-bound. For the fake test use:

```json
{
  "HALLMARK_SIGNALING": ["GENE_A", "GENE_B", "GENE_C"],
  "HALLMARK_STRESS": ["GENE_D", "GENE_E"],
  "HALLMARK_NO_MATCH": ["GENE_F", "GENE_G"]
}
```

The measured universe is all eight genes, not the returned top-DE rows.

## Retrieval fake snapshot

Use JSONL with deterministic ordering. Each line has:

```json
{
  "record_id": "REC-001",
  "candidate_id": "PERT_A",
  "evidence_kind": "gene",
  "title": "Constructed evidence for PERT_A",
  "source": "constructed-fixture",
  "citation_url": "https://example.invalid/REC-001",
  "publication_year": 2025,
  "snippet": "Constructed test content; not biological evidence.",
  "retrieval_score": 0.9
}
```

Allowed fake `evidence_kind` values: `literature`, `gene`, `drug`, `pathway`. Include at least one matched and one no-match candidate/kind pair. A no-match is a valid disposition; a missing/corrupt snapshot is `backend_failure`, not `no_match`.

## Specialist fake adapter

The fake adapter is composition-bound and deterministic:

```json
{
  "operation_revision": "constructed-specialist-v1",
  "rows": [
    {"candidate_id": "PERT_A", "status": "scored", "score": 0.8, "uncertainty": 0.1, "reason_code": "constructed_score"},
    {"candidate_id": "PERT_B", "status": "unsupported", "score": null, "uncertainty": null, "reason_code": "unsupported_candidate"}
  ],
  "fixture_kind": "constructed"
}
```

The model supplies candidate IDs only. The fake model revision, mapping, checkpoint, and operation are bound by composition and recorded in output provenance.

## Required negative fixtures

Each lane must cover:

1. unknown or ungranted artifact ID;
2. wrong artifact kind or media type;
3. digest mismatch;
4. duplicate/missing candidate disposition;
5. NaN/Inf output;
6. gene-space mismatch;
7. unexpected model-visible field such as `path`, `backend`, or `device`;
8. backend exception versus valid no-match;
9. deterministic ordering under shuffled input;
10. missing optional dependency reported as `tool_unavailable`.

Until Ruiqiu's receipt schema lands, tests may use a test-only runner with the already planned call shape:

```python
class FakeBioToolSandbox:
    def execute(
        self,
        *,
        request: ToolRequest,
        context: ExecutionContext,
        input_artifacts: Mapping[str, ArtifactRef],
    ) -> ToolResponse: ...
```

The fake records calls and returns deterministic test results. It must not appear in production modules or define a substitute receipt type. After `BIO-PR-11`, replace it with the canonical binding and rerun the same cases against a captured VC fixture.

## Completion boundary

Yiming's parallel work is ready for integration when each tool has:

- a strict frozen request model with `extra="forbid"`;
- a strict bounded result model;
- constructed-fixture success and failure tests;
- a model/MCP test proving every argument comes from initial context or a preceding visible result;
- no path, launcher, sandbox policy, artifact resolver, receipt schema, or hidden ID in its module.

It is production-complete only after the same contract passes with Ruiqiu's sandbox receipt and a captured VC-derived H5AD.
