# Apollo-Bio model-callable tool catalog

This catalog translates capabilities from Scanpy, scvi-tools, and OmicVerse into the narrower
Apollo-Bio contract. It is a design and ownership document, not a claim that every listed tool is
implemented. The canonical runtime path remains:

`ToolSpec → RuntimeEnvironmentSocket → Bio Environment.step → ToolBridge → BioToolSandbox`.

Upstream libraries are fixed, task-bound backends. They are not alternate MCP servers, artifact
stores, launchers, or model-visible Python APIs.

## 1. Upstream capability review

- [Scanpy](https://github.com/scverse/scanpy) provides public APIs for preprocessing, QC,
  dimensionality reduction, neighborhood graphs, Leiden clustering, marker discovery, gene-set
  scoring, label ingestion, PAGA, and diffusion pseudotime. Its official
  [tool API](https://scanpy.readthedocs.io/en/latest/api/tools.html) is the primary deterministic
  backend reference.
- [scvi-tools](https://github.com/scverse/scvi-tools) provides probabilistic models for normalized
  expression, latent representations, batch-aware integration, differential expression, label
  transfer, and multimodal analysis. The official
  [model guide](https://docs.scvi-tools.org/en/stable/user_guide/index.html) and
  [downstream-analysis guide](https://docs.scvi-tools.org/en/stable/user_guide/use_case/downstream_analysis_tasks.html)
  define the supported model methods.
- [OmicVerse](https://github.com/omicverse/omicverse) covers single-cell, bulk, spatial, and
  multi-omics workflows. Relevant Apollo-Bio capabilities include AnnData inspection, marker
  discovery, AUCell pathway scoring, cell annotation, metacells, differential cell composition,
  trajectory inference, cell-cell communication, regulatory networks, and topic/gene-program
  analysis. Its official [MCP tool catalog](https://omicverse.readthedocs.io/en/latest/Tutorials-llm/t_mcp_tools.html)
  is useful interface prior art, but Apollo-Bio does not import its path-based handle or lifecycle
  contract.

Scanpy and scvi-tools are BSD-3-Clause projects. OmicVerse is GPL-3.0. Reusing an algorithm or adding
an optional runtime dependency requires a pinned-version compatibility and license review; this
catalog alone authorizes no dependency change.

## 2. Interface invariants

Every accepted tool obeys all of these rules:

1. Model-visible arguments are task-visible candidate/feature IDs, bounded semantic options, or
   artifact IDs returned by earlier visible tools.
2. The task binding, not the model, supplies matrix paths, reference cells, gene sets, databases,
   preprocessing recipes, random seeds, backend names, model/checkpoint paths, device IDs, and
   dependency environments.
3. Large matrices, embeddings, graphs, and per-cell tables remain content-addressed artifacts.
   Model-visible `data` contains bounded summaries plus new artifact references.
4. Each result records input digests, backend package/version, method/profile revision, random seed,
   coverage/dispositions, duration/cost, captured/constructed status, and Ruiqiu's sandbox receipt.
5. A missing optional dependency is `tool_unavailable`; malformed input is `invalid_arguments`;
   incompatible artifacts or task bindings are `invalid_tool_input`; backend failure and malformed
   output remain distinct. None may be reported as a biological `no_match`.
6. The global catalog may contain all accepted tools, but a run grants only the small bundle needed
   for that task. An unconfigured optional tool is absent from the Agent allowlist.

The model never receives or submits `path`, `adata_id`, `model_id`, `checkpoint_path`, `gene_set_path`,
`reference_path`, arbitrary Python kwargs, or executable code.

## 3. Tool bundles and implementation priority

| Bundle | Purpose | Tools | Delivery |
| --- | --- | --- | --- |
| Foundation | prove a VC response is readable and obtain first biological evidence | `response_matrix_inspect`, `feature_lookup`, `anndata_qc`, `differential_expression`, `pathway_enrich` | current `BIO-PR-11/21` scope |
| Drug chemistry | inspect task-visible structures without response labels | `compound_profile`, `compound_similarity` | current canonical sandbox implementation |
| State structure | reveal response substructure and perturbation similarity | `cell_state_embed`, `cell_state_cluster`, `marker_genes`, `gene_set_score`, `response_similarity` | `BIO-PR-24`, after foundation acceptance |
| Biological interpretation | turn state structure into cell-level mechanisms | `cell_type_annotate`, `cell_composition_compare`, `trajectory_infer`, `gene_program_discover`, `cell_cell_communication`, `regulatory_network_infer` | `BIO-PR-25`, selectively granted per task |
| Probabilistic model | use one pinned scvi-tools model where deterministic analysis is insufficient | `latent_state_encode`, plus a task-bound `scvi_bayes` backend for `differential_expression` | `BIO-PR-23` concrete specialist adapter |

Plotting, raw data loading, filtering, normalization, scaling, PCA, neighbor construction, and model
training are intentionally not separate model tools. They are result-affecting recipe steps owned by
the relevant task binding. This keeps artifacts comparable and prevents a model from mutating the
analysis state through an arbitrary sequence of preprocessing calls.

## 4. Exact model-visible contracts

All request objects are strict and reject unknown fields. Defaults shown below are part of the
`ToolSpec`; task-bound configuration is never added to the request.

### 4.1 Foundation bundle

| Tool | Use | Exact model-visible input | Bounded typed output |
| --- | --- | --- | --- |
| `response_matrix_inspect` | confirm the VC result shape before analysis | `response_manifest_artifact_id: str` | verified matrix `n_cells`, `n_genes`, rank, dtype and sparse/dense format only; no values, feature names, cell metadata, or paths |
| `feature_lookup` | check whether task-visible genes/features exist before requesting an interpretation | `response_manifest_artifact_id: str`; unique `feature_ids: list[str]` of length 1–100 | one ordered `present|absent|ambiguous` disposition per requested feature and canonical resolved ID where unique |
| `anndata_qc` | decide whether predicted cells are numerically usable | `response_manifest_artifact_id: str` | per-candidate cell counts/dispositions, gene count, library-size and detected-gene summaries, missing/non-finite fractions, failed checks and warnings |
| `differential_expression` | compare each perturbation with the bound basal/reference cells | `response_manifest_artifact_id: str`; `top_n: int = 100` in 1–500 | ordered gene rows with candidate, effect, statistic, adjusted p-value/posterior probability, direction and method revision; complete candidate dispositions; DE artifact ref |
| `pathway_enrich` | convert DE genes into pathway-level evidence | `differential_expression_artifact_id: str`; `top_n: int = 10` in 1–100 | ordered pathway rows with candidate, direction, score, adjusted p-value, leading-edge genes and dispositions; pathway artifact ref |
| `compound_profile` | derive label-free chemical evidence for frozen candidates | unique `candidate_ids: list[str]` of length 1–100 | ordered resolved/missing/invalid dispositions plus bounded RDKit descriptors and fixed fingerprint metadata |
| `compound_similarity` | compare a query compound with frozen references | `query_candidate_id: str`; unique `reference_candidate_ids: list[str]` of length 1–100 | ordered dispositions and Morgan radius-2, 2,048-bit Tanimoto similarities |

`differential_expression` has one task-bound backend per run. The initial production backend is
`scanpy_wilcoxon`; constructed DE fixtures are test inputs, not another backend. A future
`scvi_bayes` binding uses a pinned scvi-tools model, but the backend name is recorded in output and is
never a model argument. `pathway_enrich` binds its measured-gene universe and gene-set snapshot;
deriving the universe from returned top-DE rows is forbidden.

### 4.2 State-structure bundle

| Tool | Use | Exact model-visible input | Bounded typed output |
| --- | --- | --- | --- |
| `cell_state_embed` | obtain a comparable low-dimensional response representation | `response_manifest_artifact_id: str` | embedding artifact ref, dimensions, explained-variance or latent diagnostics, per-candidate centroid rows and binding revision |
| `cell_state_cluster` | detect response subpopulations | `embedding_artifact_id: str`; `granularity: "coarse"|"default"|"fine" = "default"` | cluster-assignment artifact ref, ordered cluster sizes, candidate-by-cluster counts, stability/QC summaries and complete candidate dispositions |
| `marker_genes` | characterize clusters discovered from the VC response | `response_manifest_artifact_id: str`; `cluster_artifact_id: str`; `top_n: int = 50` in 1–500 | ordered cluster/gene rows with scores, log fold changes, adjusted p-values and detection fractions; marker artifact ref |
| `gene_set_score` | measure pathway activity per cell/candidate rather than only DE-list overlap | `response_manifest_artifact_id: str`; `pathway_evidence_artifact_id: str`; `top_n: int = 20` in 1–100 | pathway-score matrix artifact ref and bounded candidate/pathway mean, dispersion, effect and coverage rows |
| `response_similarity` | find perturbations producing similar or opposing cell states | `embedding_artifact_id: str`; optional unique task-visible `candidate_ids: list[str]`; `top_k: int = 10` in 1–50 | ordered candidate pairs with finite similarity/distance, direction, uncertainty/coverage and embedding revision |

The deterministic `cell_state_embed` binding is a frozen Scanpy PCA/neighbors recipe. A task may
instead bind `latent_state_encode` output as its embedding source. `gene_set_score` initially uses a
fixed Scanpy `score_genes` or OmicVerse AUCell recipe; gene-set selection comes from the preceding
visible pathway artifact while the gene-set contents remain task-bound.

### 4.3 Biological-interpretation bundle

| Tool | Use | Exact model-visible input | Bounded typed output |
| --- | --- | --- | --- |
| `cell_type_annotate` | determine whether a perturbation changes predicted cell identity/state | `response_manifest_artifact_id: str`; optional `cluster_artifact_id: str`; `top_n_labels: int = 3` in 1–10 | annotation artifact ref, label probabilities/scores, per-candidate label proportions, `annotated|uncertain|unmapped` dispositions and reference revision |
| `cell_composition_compare` | quantify perturbation-associated shifts in annotated states | `annotation_artifact_id: str`; `top_n: int = 20` in 1–100 | candidate/state abundance, bound-reference contrast, effect, uncertainty/adjusted p-value and coverage rows |
| `trajectory_infer` | test whether responses move along a bound biological progression | `embedding_artifact_id: str`; optional `annotation_artifact_id: str`; `top_n_lineages: int = 5` in 1–20 | pseudotime/branch artifact ref, candidate pseudotime summaries, lineage/fate rows, topology and root-policy revision |
| `gene_program_discover` | discover coordinated response programs not covered by known pathways | `response_manifest_artifact_id: str`; `program_scale: "compact"|"default"|"rich" = "default"` | program-score artifact ref, ordered program genes/loadings, candidate program effects, stability and coverage |
| `cell_cell_communication` | identify altered ligand-receptor signaling between predicted cell states | `response_manifest_artifact_id: str`; `annotation_artifact_id: str`; `top_n: int = 50` in 1–200 | ordered sender/receiver/ligand/receptor/pathway rows, score, adjusted p-value, coverage and database revision |
| `regulatory_network_infer` | identify candidate regulators explaining the VC response | `response_manifest_artifact_id: str`; optional `differential_expression_artifact_id: str`; `top_n: int = 50` in 1–200 | network artifact ref and ordered regulator/target/sign/weight/confidence rows with regulon activity and coverage |

References, ontologies, ligand-receptor databases, roots, topology methods, program counts, and network
priors are composition-bound. An optional artifact ID is legal only when the producing tool was
visible earlier in the same run and the tool binding declares that artifact kind compatible.

### 4.4 Probabilistic scvi-tools adapter

| Tool | Use | Exact model-visible input | Bounded typed output |
| --- | --- | --- | --- |
| `latent_state_encode` | encode predicted cells with one pinned, task-compatible scvi-tools model | `response_manifest_artifact_id: str` | latent and normalized-expression artifact refs, latent dimensions, reconstruction/coverage diagnostics, per-candidate centroids and model/checkpoint/data-registry revisions |

The binding fixes the concrete model class (`SCVI`, `SCANVI`, or another separately accepted
adapter), checkpoint, AnnData registry, gene mapping, covariates, accelerator grant, and inference
parameters. It fails before execution on gene-space/context incompatibility. Training or fine-tuning
inside an Agent call is out of scope. A `SCANVI` label-transfer adapter may back
`cell_type_annotate`; it does not create a second public tool ID.

## 5. Artifact dependency graph

```mermaid
flowchart LR
  VC["state_predict<br/>response manifest + matrix"]
  INS["inspect / feature lookup / QC"]
  DE["differential_expression"]
  PW["pathway_enrich"]
  EMB["cell_state_embed<br/>or latent_state_encode"]
  CL["cell_state_cluster"]
  MK["marker_genes"]
  GS["gene_set_score"]
  SIM["response_similarity"]
  AN["cell_type_annotate"]
  CO["cell_composition_compare"]
  TR["trajectory_infer"]
  GP["gene_program_discover"]
  CC["cell_cell_communication"]
  GRN["regulatory_network_infer"]

  VC --> INS
  VC --> DE --> PW --> GS
  VC --> EMB --> CL --> MK
  EMB --> SIM
  VC --> AN --> CO
  EMB --> TR
  AN --> TR
  VC --> GP
  VC --> CC
  AN --> CC
  VC --> GRN
  DE --> GRN
```

This graph is also the model-view closure rule: every required artifact ID must have a visible
producer upstream. The initial prompt may expose only the frozen task/candidate vocabulary and the
first response-manifest ID; it may not inject later artifact IDs.

## 6. Implementation ownership and acceptance

- Ruiqiu owns only the shared sandbox contract, sandboxed `state_predict`, response manifest/matrix,
  and reference `response_matrix_inspect` binding.
- Yiming owns the domain adapters and strict schemas in `inspection.py`, `analysis.py`,
  `structure.py`, `annotation.py`, `dynamics.py`, and the concrete scvi-tools adapter in
  `specialist.py`. These modules call Ruiqiu's fixed binding runner and never launch a process or
  container.
- Yiming may develop `BIO-PR-21/22/23` schemas, algorithms, and deterministic fake-backed tests in
  parallel with `BIO-PR-11`; the exact constructed H5AD, manifest, DE, retrieval, specialist, and
  negative-fixture contracts are in [`yiming-tool-handoff.md`](yiming-tool-handoff.md).
- `scientific.py` remains the only catalog/allowlist/dispatch composition authority. The new modules
  do not own MCP registration, artifact grants, candidate resolution, or ranking acceptance.

Each tool requires strict-schema, model-view closure, artifact-kind/grant, candidate coverage,
determinism, non-finite/duplicate output, missing dependency, timeout, provenance, sandbox receipt,
and MCP round-trip tests. At least one external-model trace must call each accepted tool using only
initial context and preceding visible results. A constructed fixture validates shape only; production
acceptance requires a captured VC-derived artifact and must state which biological claims it cannot
support.
