# Apollo-Bio Tool and Connector Catalog

This catalog defines the model-visible Apollo-Bio tools: what each tool accepts and returns, how
it runs, which ones are ready, and which upstream frameworks, packages, and databases are
candidates for future tools. An entry for an upstream system records a candidate, not approval or
implementation.

## Quick start

| Tool set | Tools | Default | How to enable |
| --- | --- | --- | --- |
| Core | `state_predict`, `artifact_get`, `response_analyze`, `effect_to_hit_rank`, `benchmark_validate` | On (`CORE_BIO_TOOL_IDS`) | Nothing to do |
| First-release analysis bundle | `response_matrix_inspect`, `feature_lookup`, `anndata_qc`, `differential_expression`, `pathway_enrich`, `bio_retrieve` | Off | Bind inputs in a bundle YAML; see below |
| Online database retrieval | `bio_database_retrieve` | Off | Research opt-in; see [Capability readiness](#capability-readiness) |
| Knowledge graph | `bio_kg_query` | Off | [Section 12](#12-task-bound-knowledge-graph-queries) |
| Drug chemistry | `compound_profile`, `compound_similarity` | Off | [Section 13](#13-drug-perturbation-task-and-chemistry-tools) |
| Research rounds | `record_experiment_plan`, `record_experiment_interpretation` | Off | [Research rounds](perturbhd-and-state.md#evidence-checked-state-research-rounds) |

Every task-bound tool needs explicit candidate or input bindings and is absent from the Agent
allowlist until configured. Runtime source-access checks and configured KEGG permission checks
always apply.

To try the six-tool bundle, start from `examples/bio/configs/tool_bundle_smoke.yaml`
(relative artifact paths resolve against the YAML file):

```bash
# 1. Check bytes and grants only; no tool runs.
python -m examples.bio.tool_bundle_smoke --check-config bundle.yaml
# 2. Scripted two-run replay of every tool, without a model.
python -m examples.bio.tool_bundle_smoke --check-tools bundle.yaml --run-dir RUN_DIR
# 3. Launch one external agent episode (requires all four options).
python -m examples.bio.tool_bundle_smoke --run-model bundle.yaml --run-dir RUN_DIR \
  --agent pi --model MODEL --prompt-file prompt.txt
```

Image builders and per-image smoke checks are listed in
[examples/bio/README.md](../../../examples/bio/README.md).

### Runtime path and design rules

Every call follows one path:

`ToolSpec → RuntimeEnvironmentSocket → Bio Environment.step → ToolBridge → BioToolSandbox`

- Apollo runs upstream libraries as fixed, task-bound backends. It does not expose them as MCP
  servers, artifact stores, launchers, or model-visible Python APIs.
- Public tool IDs name biological tasks, not packages. The catalog keeps four decisions apart:
  task, backend, execution class, and replay profile. A package may add or replace a backend
  without changing the model request.

## Tool validation results

These results cover the opt-in six-tool bundle. Passing does not add a tool to any registered
evaluation profile. `Passed (constructed)` is execution evidence, not admission of a biological
task or proof of scientific understanding. The captured-task release gate is separate from model
execution.

| Tool execution evidence | Native reference | Actual image | Two-run scientific replay | Captured task | Registered-session model gate |
| --- | --- | --- | --- | --- | --- |
| `response_matrix_inspect` | Passed (constructed and captured) | Passed | Passed | Passed (K562) | Passed (GPT-5.6 Sol/Pi; captured) |
| `feature_lookup` | Passed (constructed and captured) | Passed | Passed | Passed (K562) | Passed (GPT-5.6 Sol/Pi; captured) |
| `anndata_qc` | Passed (constructed and captured) | Passed | Passed | Passed (K562) | Passed (GPT-5.6 Sol/Pi; captured) |
| `differential_expression` | Passed (constructed and captured) | Passed | Passed | Passed (K562) | Passed (GPT-5.6 Sol/Pi; captured) |
| `pathway_enrich` | Passed (constructed and captured, same-run DE) | Passed | Passed | Passed (K562; bound Hallmark profile) | Passed (GPT-5.6 Sol/Pi; captured, same-run DE) |
| `bio_retrieve` | Passed (constructed and captured) | Passed | Passed | Passed (prepared PubMed snapshot) | Passed (GPT-5.6 Sol/Pi; captured) |

Evidence behind the table:

- **Captured-input check (2026-10-03).** All six tools passed native comparisons and two-run replay in
  125.88 seconds with DE `top_n=20`. A default-parameter check (`top_n=100`, 12,500 DE rows)
  passed in 138.93 seconds, with the analysis result bound aligned to the configured observation
  budget.
- **Captured inputs.** The retained K562 matrix has 125 candidates, 1,008 cells, and 2,000 named
  genes; the original manifest and matrix hashes match. The bundle keeps its 49-set Hallmark
  profile and uses two prepared PubMed records for PPIA. The real-tool integration test
  (`tests/integration/examples/bio/test_tool_bundle_real.py`) uses constructed inputs unless
  `BIO_TOOL_BUNDLE_CONFIG` names an approved capture.
- **Model checks.** A registered GPT-5.6 Sol/medium session on captured inputs passed all six
  tools in 170.81 seconds, including the default DE request and its pathway artifact handoff. A
  registered Pi session using DeepSeek also completed all six tools on constructed inputs.

### Capability readiness

Groups: **A** first-release bundle, **B** data sources, **C** state structure, **D** biological
interpretation, **E** probabilistic models, **F** other third-party methods.

| Group / capability | Designation | Implementation / evidence | Release disposition |
| --- | --- | --- | --- |
| A: response_matrix_inspect | Required | `response_matrix.py`; captured/native/replay/model checks above | Ready |
| A: feature_lookup | Required | `analysis.py`; captured/native/replay/model checks above | Ready |
| A: anndata_qc | Required | `analysis.py`; captured/native/replay/model checks above | Ready |
| A: differential_expression | Required | `analysis.py`; captured/native/replay/model checks above | Ready |
| A: pathway_enrich | Required | `analysis.py`; captured/native/replay/model and same-run DE lineage checks above | Ready |
| A: bio_retrieve | Required | `retrieval.py`; captured/native/replay/model checks above | Ready |
| B: PubMed snapshot acquisition | Required by A retrieval | AlphaDiana `alphadiana.data_preprocess.bio.build_evidence_snapshot`; captured two-record snapshot verified | Ready |
| B: UniProt, STRING, Open Targets, Reactome, GO, HPA, KEGG online evidence | Optional research source expansion | `database_retrieval.py`, `database_sources.py`, `functional_sources.py`; startup checks, cache/rate/retry tests | Research opt-in only; source and captured-task admission pending; KEGG also requires configured permission |
| B: Identifiers.org, Ensembl/GENCODE, Europe PMC | Deferred | Source-specific task and snapshot contracts required | Ungrantable |
| B: GEO, SRA/ENA, CELLxGENE Census/HCA, OmicsPred, PGS Catalog | Deferred | Metadata/manifest contracts and bounded bulk worker required | Ungrantable |
| B: ClinVar, gnomAD, GWAS Catalog, ChEMBL, PubChem | Deferred | Namespace, units, release, evidence type and source policy required | Ungrantable |
| B: ENCODE, DepMap, GDC/cBioPortal, PRIDE, MetaboLights | Deferred | Pinned study/sample/reference universe required | Ungrantable |
| C: cell_state_embed, cell_state_cluster, marker_genes, gene_set_score, response_similarity | Deferred | Captured axes, fixed recipes, native parity and replay required | Ungrantable |
| D: cell_type_annotate, cell_composition_compare | Deferred | Context-compatible annotation reference and replicate design required | Ungrantable |
| D: trajectory_infer, gene_program_discover, cell_cell_communication, regulatory_network_infer | Deferred | Reviewed roots/priors/references and stability gates required | Ungrantable |
| E: latent_state_encode, scvi_bayes DE | Deferred | Frozen checkpoint, registry, gene/context compatibility and dependency approval required | Ungrantable |
| F: Scrublet; PyDESeq2/DESeq2/edgeR; Pertpy/MAGeCK; scVelo/CellRank; LIANA+/CellPhoneDB/pySCENIC/decoupler; spatial, genomics, protein/docking intake | Deferred | Task-specific child scope, licenses, reference and cost review required | Ungrantable |
| Chemistry: compound_profile, compound_similarity | Optional; outside required A bundle | Existing chemistry adapters and isolated image | Separate task-specific admission |
| Research: hypothesis_loop_v1 | Independent delivery; outside the six-tool gate | Locked journal, round identity, exact claims and configurable attempts implemented; live scout + two allocations passed | Required boundary-review approvals pending |

Online research evidence uses `bio_database_retrieve`; the first-release `bio_retrieve` contract
stays offline and snapshot-bound. Both need explicit task bindings, neither belongs to
`CORE_BIO_TOOL_IDS`, and registered evaluation grants do not include them.

## 1. Upstream capability review

- [Scanpy](https://github.com/scverse/scanpy) exposes APIs for preprocessing, QC, dimensionality
  reduction, neighborhood graphs, Leiden clustering, marker discovery, gene-set scoring, label
  ingestion, PAGA, and diffusion pseudotime. Its official
  [tool API](https://scanpy.readthedocs.io/en/latest/api/tools.html) is the main deterministic
  backend reference.
- [scvi-tools](https://github.com/scverse/scvi-tools) implements probabilistic models for
  normalized expression, latent representations, batch-aware integration, differential
  expression, label transfer, and multimodal analysis. Its
  [model guide](https://docs.scvi-tools.org/en/stable/user_guide/index.html) and
  [downstream-analysis guide](https://docs.scvi-tools.org/en/stable/user_guide/use_case/downstream_analysis_tasks.html)
  define the supported methods.
- [OmicVerse](https://github.com/omicverse/omicverse) spans single-cell, bulk, spatial, and
  multi-omics workflows. Apollo-Bio can draw on its AnnData inspection, marker discovery, AUCell
  pathway scoring, cell annotation, metacells, differential cell composition, trajectory
  inference, cell-cell communication, regulatory networks, and topic/gene-program analysis. Its
  official [MCP tool catalog](https://omicverse.readthedocs.io/en/latest/Tutorials-llm/t_mcp_tools.html)
  informs Apollo's interface design; Apollo keeps its own handle and lifecycle contract.

Licenses: Scanpy and scvi-tools use BSD-3-Clause; OmicVerse uses GPL-3.0. Any algorithm reuse or
optional dependency must pass a pinned-version compatibility and license review. This catalog
authorizes no dependency change.

Section 2 records agent frameworks. They inform candidate adapters; they do not control Apollo at
runtime.

## 2. Framework and connector survey

For each framework, this survey records its surface, returned data, and call path. Section 3 sets
Apollo's admission rules.

### 2.1 Evidence labels

Framework counts mix databases, software, models, and files. These labels separate them.

| Label | Meaning | Replay rule |
| --- | --- | --- |
| `API` | A function, CLI, or MCP tool calls an upstream API | Save the request and response. Claim exact replay when the source pins a release. |
| `SNAPSHOT` | The framework ships a table or download bundle | Record the source release, file list, license, and checksum. |
| `SOFTWARE` | The framework runs Python, R, or CLI software | Pin the environment, parameters, references, seed, and output artifact. |
| `MCP` | The framework exposes an MCP tool | MCP defines transport. It does not prove authority, license, or replay. |
| `HELPER` | A package exports a function outside its stable MCP catalog | Build and test an adapter before the Agent can call it. |
| `GENERATED` | A system generates an MCP adapter from a paper or repository | Quarantine the code. Run license, schema, fixture, sandbox, and replay gates. |
| `ADVERTISED` | A product page names a resource but omits a stable implementation or version | Treat the claim as a lead until runtime enumeration and a trace confirm it. |

Search and analysis are distinct tasks. A GEO metadata query, an SRA transfer, and a Scanpy
cluster run each require a contract.

### 2.2 Framework comparison

| System | Public surface | Output | Short call path | Apollo can adopt | Boundary |
| --- | --- | --- | --- | --- | --- |
| [Biomni](https://github.com/snap-stanford/Biomni) | `API`, `SNAPSHOT`, `SOFTWARE`, inbound and outbound `MCP` | API text/JSON, tables, local data, analysis files | `A1().go(...)`, `biomni.tool.database`, or `add_mcp` | broad intake, task-scoped retrieval, joint data and software planning | Product counts, open-source E1, Biomni Lab, and deployments do not share one frozen catalog. Its Agent can run Python, R, and shell. |
| [BioMCP](https://github.com/genomoncology/biomcp) | typed CLI and `MCP`; live APIs and managed downloads | gene, variant, drug, disease, article, trial, pathway, protein, PGx, and safety records | `biomcp ... --json` or `biomcp serve` | entity verbs, typed sections, source errors, auth and license notes | Most calls read live services. Cache does not create a release snapshot. Some sources need keys or licenses. |
| [ToolUniverse](https://github.com/mims-harvard/ToolUniverse) | typed registry through Python, MCP, HTTP, and remote workers | native or normalized API/model results | `ToolUniverse.run(...)` or `uvx tooluniverse` | search, describe, scoped load, schemas, jobs, remote workers | A large catalog raises selection noise. Its HTTP service can expose code execution. |
| [OmicVerse MCP](https://omicverse.readthedocs.io/en/latest/Tutorials-llm/t_mcp_tools.html) | phased `MCP` tools with server-side AnnData handles; package `HELPER`s | handles, tables, plots, artifacts, and traces | `python -m omicverse.mcp --phase P0+P0.5` | server-side objects, inspection, phases, manifests, health checks | Its stable MCP surface centers on analysis. Package helpers do not count as MCP tools. |
| [Paper2Agent](https://github.com/jmiao24/Paper2Agent) | paper-to-`MCP` generation | server code, tool modules, notebooks, tests, and reports | generate, then run `fastmcp install ...` | adapter and test generation for long-tail methods | Generated code cannot approve itself. A paper demo does not test production inputs. |
| [ChromSkills](https://github.com/TongjiZhanglab/ChromSkills) | assay Skills, Python/FastMCP tools, and Docker | chromatin artifacts, workflow reports, and replay scripts | install Skills and MCP servers inside its image | `Overview / Inputs & Outputs / Decision Tree`, decision/execution split, reusable units | Its 24 backends serve BAM, methylation tables, and `.cool/.mcool`, not the VCC H5AD path. Natural-language rules and ad hoc scripts can drift. |
| LangGraph, AutoGen, CrewAI, OpenAI Agents SDK | user-defined functions and MCP connectors | application-defined | register a function or MCP server | orchestration, state, and traces | These frameworks ship no authoritative bio-database catalog. |

### 2.3 Biomni

Biomni requires the E1 environment and data lake before package installation. Build them outside
the Agent run.

```python
from biomni.agent import A1

agent = A1()
result = agent.go("Find evidence linking BRAF V600E to melanoma therapy response")
```

Database functions live in `biomni.tool.database`. Many `query_*` functions accept a prompt or an
endpoint. In prompt mode, an LLM writes the REST or GraphQL request, so Apollo does not treat
this path as a deterministic connector.

Biomni supports both MCP directions:

```python
from biomni.agent import A1

agent = A1()
agent.add_mcp(config_path="./mcp_config.yaml")
mcp = agent.create_mcp_server(tool_modules=["biomni.tool.database"])
```

The [MCP guide](https://github.com/snap-stanford/Biomni/blob/main/docs/mcp_integration.md)
documents both paths. Pass keys through environment variables, run the Agent in a sandbox, and
deny host and private-data access by default.

The next table groups adapters from the open-source
[`database.py`](https://github.com/snap-stanford/Biomni/blob/main/biomni/tool/database.py).

| Domain | Functions and sources | Data |
| --- | --- | --- |
| Protein and structure | `query_uniprot`, `query_alphafold`, `query_interpro`, `query_pdb`, `query_emdb` | sequence, function, predicted structures and confidence, domains, atomic structures, cryo-EM maps and metadata |
| Pathways and function | `query_kegg`, `query_reactome`, `query_quickgo` | pathways, reactions, compounds, events, GO terms, annotations, and evidence |
| Interaction and regulation | `query_stringdb`, `query_jaspar`, `query_regulomedb`, `query_remap`, `query_encode`, SCREEN helpers | protein links, motifs, variant evidence, binding sites, ENCODE files, cCREs, and nearby genes |
| Genome and variants | `query_ensembl`, `query_ucsc`, `query_clinvar`, `query_dbsnp`, `query_gnomad`, `query_gwas_catalog`, `blast_sequence` | genes, transcripts, coordinates, clinical variants, rsIDs, frequencies, GWAS links, and sequence hits |
| Expression and studies | `query_geo`, `query_cbioportal`, `query_pride`, `query_synapse`, `query_mpd` | GEO metadata, cancer studies and variants, proteomics files, Synapse assets, and mouse phenotypes |
| Disease and targets | `query_opentarget`, `query_monarch`, `query_gtopdb`, HPO helpers | target-disease evidence, phenotypes, pharmacology, and HPO names |
| Drugs and trials | `query_pubchem`, `query_chembl`, `query_unichem`, `query_openfda`, `query_dailymed`, `query_clinicaltrials` | compounds, bioactivity, cross-references, labels, adverse events, recalls, and trial records |
| Species and ecology | `query_iucn`, `query_paleobiology`, `query_worms` | threat status, fossils, taxa, and marine species records |

Biomni-E1 ships a local data lake. Its
[`env_desc.py`](https://github.com/snap-stanford/Biomni/blob/main/biomni/env_desc.py) lists these
groups:

| Group | Sources | Data |
| --- | --- | --- |
| Interactions | affinity capture, co-fractionation, proximity labeling, two-hybrid, reconstituted complexes, genetic interaction, P-HIPSTER | protein-protein, protein-RNA, genetic, and virus-host edges |
| Drugs and screens | BindingDB 2024-09, Broad Repurposing Hub, DDInter 2.0, Enamine, EveBio | affinity, SMILES, targets, mechanisms, interactions, assay points, and fitted curves |
| Cancer and perturbation | DepMap, human and mouse sgRNA sets, synthetic lethality, rescue, and growth screens | dependency, expression, guides, and interaction phenotypes |
| Genetics and disease | DisGeNET, GeneBass, GWAS Catalog, OMIM, HPO, variant tables, precision-medicine graphs, TxGNN | associations, disorders, phenotypes, ontologies, graphs, and predictions |
| Tissue, cell, and immunity | CZI Census index, GTEx, HPA, cell markers, McPAS-TCR | dataset metadata, tissue expression, cell markers, TCRs, and antigen specificity |
| Regulation and gene sets | GO Plus, miRDB, miRTarBase, MouseMine, MSigDB, GTRD | ontologies, miRNA targets, and gene-set collections |

A valid snapshot records the source URL, release, preprocessing script, row count, schema,
license, and SHA-256. A `data_lake_path` does not meet this contract.

Product pages report different counts:

- The [Biomni site](https://biomni.stanford.edu/) cites 150 tools, 59 databases, and 105 software
  packages for E1.
- The [Biomni Lab resource page](https://docs.biomni.phylo.bio/features/resources) cites more
  than 60 databases and names controlled or licensed sources.

Each record must name its surface: `open_source_e1`, `biomni_lab`, or a deployment. Without
runtime enumeration and a trace, mark it `ADVERTISED`.

### 2.4 BioMCP

BioMCP exposes a narrow entity model and typed sections.

```bash
uv tool install biomcp-cli
biomcp list
biomcp health --apis-only
biomcp search gene -q BRAF --limit 1 --json
biomcp get gene BRAF pathways hpa --json
biomcp search all --gene BRAF --disease melanoma --json
```

- Start stdio MCP with `biomcp serve`.
- Build a client config with `biomcp mcp-config --client codex --absolute-path`.
- Start a container with `docker run --rm -i ghcr.io/genomoncology/biomcp serve`.

See the [install guide](https://biomcp.org/getting-started/installation/),
[CLI reference](https://biomcp.org/user-guide/cli-reference/), and
[source matrix](https://biomcp.org/reference/data-sources/).

| Entity | Main sources | Data |
| --- | --- | --- |
| Gene | MyGene.info, UniProt, QuickGO, STRING, GTEx, HPA, DGIdb, Open Targets, ClinGen, gnomAD, optional DisGeNET | identity, coordinates, protein, GO, interactions, expression, druggability, disease validity, and constraint |
| Variant | MyVariant.info, ClinVar, gnomAD, GWAS Catalog, Cancerhotspots, Mutalyzer, VariantValidator, OncoKB, AlphaGenome | rsID/HGVS, clinical and population evidence, GWAS, hotspots, normalization, oncology evidence, and regulatory predictions |
| Article | PubTator3, Europe PMC, PubMed/PMC, Semantic Scholar, LitSense2, NCBI ID Converter, Figshare | metadata, entities, citations, summaries, open text, and attachments |
| Trial | ClinicalTrials.gov, optional NCI CTS | design, disease, intervention, eligibility, sites, status, and result metadata |
| Drug and diagnostic | MyChem, ChEMBL, Open Targets, CIViC, EMA, WHO, DDInter, CDC CVX/MVX, GTR, openFDA | identity, targets, mechanism, regulation, interactions, vaccines, diagnostics, and devices |
| Disease and phenotype | MyDisease, OLS4, UMLS, MedlinePlus, HPO, Open Targets, Reactome, Monarch, CIViC, DisGeNET, SEER | ontology maps, symptoms, genes, pathways, models, cancer survival, and evidence |
| Pathway | Reactome, KEGG, WikiPathways, g:Profiler, Enrichr | search, events, genes, and enrichment |
| Protein | UniProt, InterPro, STRING, ComplexPortal, PDB and AlphaFold links | protein cards, domains, interactions, complexes, and structure IDs |
| PGx | CPIC, PharmGKB | gene-drug pairs, guidelines, doses, frequencies, and label annotations |
| Safety | openFDA, FAERS, MAUDE, CDC WONDER VAERS | adverse events, recalls, labels, approvals, and vaccine summaries |
| Local cancer study | cBioPortal DataHub and API | study, sample, clinical, mutation, frequency, survival, co-occurrence, and plots |

Common keys include `ONCOKB_TOKEN`, `ALPHAGENOME_API_KEY`, `DISGENET_API_KEY`, and
`NCI_API_KEY`; `NCBI_API_KEY`, `OPENFDA_API_KEY`, and `S2_API_KEY` raise quotas. Apollo can adopt
the entity and section model, while Apollo's snapshot and artifact contracts govern execution.

### 2.5 ToolUniverse

```python
from tooluniverse import ToolUniverse

tu = ToolUniverse()
tu.load_tools(tool_type=["uniprot", "ChEMBL"])
result = tu.run({
    "name": "UniProt_get_entry_by_accession",
    "arguments": {"accession": "P04637"},
})
```

The [quick start](https://zitniklab.hms.harvard.edu/bioagent/quickstart.html) permits a full
catalog load; Apollo loads a task allowlist instead. MCP clients use this config:

```json
{
  "mcpServers": {
    "tooluniverse": {
      "command": "uvx",
      "args": ["--refresh", "tooluniverse"],
      "env": {"PYTHONIOENCODING": "utf-8"}
    }
  }
}
```

Remote HTTP or MCP workers host large models. The
[HTTP guide](https://zitniklab.hms.harvard.edu/ToolUniverse/en/guide/http_api.html) notes that
the service can run a Python executor, so protect every non-loopback endpoint with a bearer token.

| Domain | Sources and tools | Data or computation |
| --- | --- | --- |
| Literature | PubTator, Europe PMC, Semantic Scholar, OpenAlex, NCBI Entrez, MeSH, MedlinePlus | search, entities, citations, text leads, terms, and patient information |
| Genes, proteins, structures | MyGene, Ensembl, UniProt, GO, HPA, InterPro, STRING, RCSB PDB, AlphaFold | identity, function, sequence, ontology, expression, domains, interactions, and structures |
| Disease and targets | EFO/OLS, Monarch, Open Targets, HumanBase | ontology, phenotype links, target evidence, colocalization, and tissue networks |
| Drugs and chemistry | ChEBI, ChEMBL, PubChem, DrugBank, DailyMed, ADMET.ai | identity, structure, bioactivity, targets, labels, and predictions |
| Pathways | Reactome, KEGG, Enrichr | pathways, reactions, and enrichment |
| Trials and safety | ClinicalTrials.gov, openFDA, FAERS | trial records, labels, adverse events, and recalls |
| Perturbation | DepMap | CRISPR dependency, gene effect, expression, and model metadata |
| Models | Boltz, AlphaFold, COMPASS, and peers | structure and state predictions; these are model outputs, not observations |

Adopt `list/search/describe → load selected tools → typed run`. Do not send the full catalog into
a scored run.

### 2.6 OmicVerse MCP

```bash
pip install 'omicverse[mcp]'
python -m omicverse.mcp --phase P0+P0.5
```

Use stdio for the base setup; local streamable HTTP separates the process and logs. The
[start guide](https://omicverse.readthedocs.io/en/latest/Tutorials-llm/t_mcp_full_start.html)
documents both modes. Handles:

- AnnData stays on the server; clients pass `adata_id`.
- Plots and files use `artifact_id`.
- Class-backed P2 tools use `instance_id`.

| Phase | Tool group | Input | Output |
| --- | --- | --- | --- |
| P0 (15) | read, built-in data, QC, filter, log1p, HVG, scale, PCA, neighbors, UMAP, Leiden, Louvain | AnnData or bundled examples | `adata_id`, QC fields, layers, embeddings, graphs, and labels |
| P0.5 (13) | markers, COSG, pathway enrichment, embedding, violin, dot plot, heat map | `adata_id`, genes, or a prior result | tables and plot artifacts |
| P2 (5) | PyDEG, pySCSA, metacell, differential composition, LDA topics | matrices, groups, parameters, and instance state | DE, annotation, metacells, composition, and topics |
| Meta (25) | list, search, describe, inspect, session, persist, metrics, trace, manifest, health, limits, cleanup | tool, session, artifact, or handle IDs | availability, summaries, traces, references, and limits |

A listed P2 tool returns `tool_unavailable` when its optional dependency is absent. That result
captures the installation state; a static installed flag does not.

OmicVerse exports package helpers outside the MCP catalog:

| Sources | Data |
| --- | --- |
| Ensembl, UniProt, AlphaFold, InterPro | identity, protein records, structures, domains, and families |
| Cell Ontology, EFO, GO, HPA, PanglaoDB | ontologies, tissue and cell expression, and markers |
| Open Targets, Reactome, STRING | target-disease evidence, pathways, and protein associations |
| ChEBI, HMDB, KEGG, MetaboLights | chemicals, metabolites, pathways, and metabolomics studies |
| ClinicalTrials, drug and literature search, PRIDE | trials, drugs, papers, preprints, and proteomics projects |
| GDSC, CellPhoneDB | drug sensitivity and ligand-receptor references |

Mark a helper `MCP` when `ov.describe_tool` reports its registration. Otherwise mark it `HELPER`.

### 2.7 Paper2Agent

Paper2Agent turns a paper repository or tutorial into an isolated project. It writes:

- `src/<repo_name>_mcp.py` for the MCP server;
- `src/tools/*.py` for callable tools;
- `<repo_name>-env/` for the environment;
- executed notebooks, tests, coverage, and quality reports;
- benchmark questions and results when requested.

Examples target AlphaGenome, Scanpy, and TISSUE. Each project owns its input and output contract;
Paper2Agent has no shared database catalog.

```bash
fastmcp install claude-code <project_dir>/src/<repo_name>_mcp.py \
  --python <project_dir>/<repo_name>-env/bin/python

bash launch_remote_mcp.sh \
  --working_dir analysis_dir \
  --mcp_name alphagenome \
  --mcp_url https://Paper2Agent-alphagenome-mcp.hf.space
```

Apollo subjects each result to
`GENERATED → quarantine → code/license/schema gates → captured fixtures → sandbox/replay gates → allowlist`.

### 2.8 ChromSkills

The [Genome Biology paper](https://doi.org/10.1186/s13059-026-04263-z) and
[repository](https://github.com/TongjiZhanglab/ChromSkills) define one flow:

1. A coding agent reads Skill metadata and loads a matching `SKILL.md`.
2. It follows that Skill's Decision Tree.
3. It calls Python/FastMCP tools.

One Docker image holds the agent and 24 bioinformatics packages.

| Job | Software | Input and output |
| --- | --- | --- |
| Alignment and QC | Bowtie2, Bismark, MultiQC, SAMtools, BEDTools, Picard, phantompeakqualtools, deepTools | reads and BAM to alignments, filters, QC, and signal tracks |
| Peaks and annotation | MACS3, IDR, featureCounts, PyDESeq2, DiffBind, HOMER, ChIPseeker, ChromHMM | peaks, replicate agreement, counts, differential regions, motifs, annotations, and states |
| ATAC and WGBS | ataqv, TOBIAS, methylKit, metilene | ATAC QC, footprints, methylation profiles, DMCs, and DMRs |
| Hi-C | cooler, cooltools, HiCExplorer, OnTAD | matrices, normalization, compartments, TADs, loops, and nested domains |

The repository pins `yuxuan2001/chromskills:0429`. Install the coding-agent script inside the
container, then register its MCP servers. Apollo excludes this image: VCC uses a different data
plane, and the tag omits the digest and reference bindings that Apollo needs for exact replay.

Apollo adopts five parts:

- Each Skill contains `Overview`, `Inputs & Outputs`, and `Decision Tree`.
- The Skill states the scientific choice. A typed tool executes the bound command.
- Shared steps form units for workflow composition.
- Reports bind steps, tools, parameters, hashes, image/checkpoint/data digests, branches,
  failures, retries, seeds, and evaluator receipts.
- Each scored Decision Tree has a machine policy and contract fixtures. Both carry the same
  revision. Ambiguity or contract mismatch stops the run.

What the paper validates:

- It runs each of three tasks three times without chat history.
- It tests three difficulty levels in five runs with and without MCP.
- It compares model backends and trainees.
- It recovers the main qualitative patterns of GSE173676 from BAM inputs.

These tests measure the stability of domain rules and typed execution; they do not validate every
scientific choice in each Skill. Apollo tests VCC with the official `cell-eval` score and
separates Skill stability from STATE prediction quality.

## 3. Capability intake and execution classes

Before implementation, the task binding assigns each candidate package to one of four execution
classes. The sandbox receipt records that class.

| Class | Appropriate upstreams | Runtime rule |
| --- | --- | --- |
| Deterministic library backend | Scanpy, Scrublet, PyDESeq2, GSEApy, decoupler, PyRanges, RDKit | Run behind the accepted sandbox binding with a frozen recipe; keep it out of the Agent process |
| Pinned specialist worker | scvi-tools, scArches, STATE, GEARS, CellRank, cell2location, Cellpose, DiffDock, R/CLI tools | Use a digest-pinned image and fixed checkpoint/reference; no training or package installation during a call |
| Snapshot-backed knowledge connector | CELLxGENE Census, UniProt, Reactome, ClinVar, gnomAD, GWAS Catalog, Open Targets, ChEMBL, PubChem, AlphaFold DB | Query a task-approved snapshot or retain the bounded response and query digest; do not call live response drift exact replay |
| Workflow/adapter factory | Paper2Agent, nf-core, Snakemake-generated workflows | May propose an adapter and tests, but is not itself model-callable and cannot self-approve the generated tool |

Each reviewed connector governs its own source list, official access methods, license
boundaries, and minimum provenance fields. Section 2 owns the framework inventory, data coverage,
and call examples. This document governs model-visible contracts and execution acceptance.

The intake queue plans capabilities. It grants no acceptance or dependency authorization:

| Priority | Candidate capability | Upstream candidates | Admission evidence required |
| --- | --- | --- | --- |
| P0 | doublet detection | Scrublet | captured task-compatible AnnData; task-bound threshold policy; complete per-candidate dispositions |
| P0 | replicate-aware pseudobulk DE | PyDESeq2 or isolated DESeq2/edgeR | biological-replicate contract; fixed design/contrast; parity against an upstream-native run |
| P0 | cell-type annotation and reference mapping | CellTypist, popV, `SCANVI`, scArches | versioned reference and ontology; gene-space compatibility; explicit uncertain/unmapped outcomes |
| P0 | perturbation and CRISPR-screen analysis | Pertpy, MAGeCK | frozen controls/design matrix; task-appropriate null; hit-ranking parity and complete candidate coverage |
| P1 | trajectory and fate | scVelo, CellRank | declared root/topology policy; stability across accepted seeds; no causal claim from pseudotime alone |
| P1 | communication and regulation | LIANA+, CellPhoneDB, pySCENIC, decoupler | pinned interaction/regulon database; measured-gene universe; coverage and uncertainty rows |
| P1 | spatial analysis | SpatialData, Squidpy, cell2location, TISSUE | coordinate/image schema; reference compatibility; bounded spatial artifacts and region coverage |
| P2 | genomics and association | samtools/BCFtools/BEDTools, MACS2, HOMER, PLINK2, GCTA, cooler | pinned reference build; validated CLI image; coordinate-system and sample-identity checks |
| P2 | protein and compound analysis | Biotite, RDKit, OpenMM, AutoDock Vina, DiffDock | fixed structure/protonation policy; calibrated interpretation; asynchronous resource and timeout bounds |

Popularity, installation, and paper benchmarks do not earn admission. Intake requires all of:

- a task need and a bounded request;
- a native reference that another tool can check;
- a legal deployment mode;
- resource bounds measured on representative input;
- a declared replay profile.

## 4. Interface invariants

Every accepted tool obeys all of these rules:

1. Model-visible arguments are task-visible candidate/feature IDs, bounded semantic options, or
   artifact IDs returned by earlier visible tools.
2. The task binding, not the model, supplies matrix paths, reference cells, gene sets, databases,
   preprocessing recipes, random seeds, backend names, model/checkpoint paths, device IDs, and
   dependency environments.
3. Large matrices, embeddings, graphs, and per-cell tables remain content-addressed artifacts.
   Model-visible `data` contains bounded summaries plus new artifact references.
4. Each result records input digests, backend package/version, method/profile revision, random
   seed, coverage/dispositions, duration/cost, captured/constructed status, and the sandbox
   receipt.
5. Return `tool_unavailable` for a missing optional dependency, `invalid_arguments` for malformed
   input, and `invalid_tool_input` for incompatible artifacts or task bindings. Keep backend
   failure and malformed output distinct. Never report any of these states as a biological
   `no_match`.
6. The global catalog may contain all accepted tools, but a run grants only the task's small
   bundle. An unconfigured optional tool is absent from the Agent allowlist.
7. Every tool declares one execution class from section 3, an `exact` or `numerical` execution
   replay class, and whether the scientific-stability gate from section 5 applies. A backend with
   undeclared nondeterminism, mutable external data, or an unresolved reference is not grantable.
8. Reject a result that lacks a required disposition, digest, receipt, lineage edge, or replay
   record. Do not render, rank, or export it as an ordinary biological result.

The model never receives or submits `path`, `adata_id`, `model_id`, `checkpoint_path`,
`gene_set_path`, `reference_path`, arbitrary Python kwargs, or executable code.

## 5. Reproducible workflow and replay contract

Agent plans may change across runs, but recorded inputs must reconstruct each accepted tool
execution. Apollo does not create a second Bio-specific run manifest. It derives the run-level
reproducibility view from existing canonical authorities:

| Evidence | Canonical producer | Consumer and guarantee |
| --- | --- | --- |
| task/dataset/split identity and public/protected boundary | prepared task/package manifest | composition and protected evaluator refuse a different task identity |
| visible request, bound recipe, backend, seed, checkpoint/reference and sandbox limits | `ToolSpec`, task binding, and sandbox receipt | ToolBridge and replay identify the exact operation that was authorized and executed |
| ordered model/tool calls, observations, failures, retries and evolution decisions | append-only trajectory recorder | replay/debug readers reconstruct what the Agent observed and why the accepted head changed |
| input/output artifact digests and dependency edges | content-addressed artifact store and typed tool results | downstream tools and evaluator refuse missing, changed, or ungranted evidence |
| exported workspace, trajectory, referenced artifacts and warnings | canonical workspace export metadata | a reader distinguishes a complete captured run from a partial or constructed export |
| external knowledge response, query, source revision, timestamp and license disposition | retrieval adapter and task-approved snapshot binding | audit/replay identifies knowledge drift; label a live result as mutable evidence, not frozen evidence |

The projection preserves source digests and schema revisions. It does not copy mutable values
into a second configuration authority. It excludes secrets, protected outcomes, host paths, and
evaluator artifacts, even when those values would ease local replay.

Each accepted binding names one execution replay class. Interpretation and discovery tools also
state whether the scientific-stability gate applies:

| Replay profile element | Acceptance rule | Typical tools |
| --- | --- | --- |
| `exact` | a second run from the same frozen inputs produces byte-identical canonical JSON and artifact digests | inspection, feature resolution, fixed enrichment, many CPU descriptors |
| `numerical` | a preregistered tolerance and comparison statistic pass across the required seeds/hardware class; raw artifact hashes may differ | GPU inference, latent embeddings, probabilistic models |
| scientific-stability gate | in addition to `exact` or `numerical`, preregistered task-level conclusions remain stable: direction, coverage, ranking agreement, pathway/cell-state calls, and baseline relation | stochastic clustering, trajectory, learned annotation and discovery workflows |

Replay rules:

- A failed exact replay cannot switch to `numerical`.
- Scientific stability cannot replace execution replay.
- The task binding fixes tolerances, seeds, summary statistics, minimum coverage, and failure
  policy before it opens the protected result.
- A scientific-stability check retains the execution evidence. It cannot turn association,
  pseudotime, docking, or database retrieval into a causal claim.

A publishable tool call lets replay reconstruct the visible request, bound profile, input
lineage, execution receipt, typed output, retries, and failures without Agent memory or live
mutable state. A run raises an error, rather than producing an empty report, when no accepted
tool completes, required candidates are missing, or replay cannot resolve an artifact.

## 6. Tool bundles and implementation priority

| Bundle | Purpose | Tools | Delivery |
| --- | --- | --- | --- |
| Foundation | prove a virtual-cell (VC) response is readable and obtain first biological evidence | `response_matrix_inspect`, `feature_lookup`, `anndata_qc`, `differential_expression`, `pathway_enrich` | Implemented (canonical sandbox) |
| Drug chemistry | inspect task-visible structures without response labels | `compound_profile`, `compound_similarity` | Implemented (canonical sandbox) |
| Public retrieval | obtain cited published evidence for task-visible candidates | `bio_retrieve` | Implemented (canonical sandbox) |
| State structure | reveal response substructure and perturbation similarity | `cell_state_embed`, `cell_state_cluster`, `marker_genes`, `gene_set_score`, `response_similarity` | Planned (post-foundation) |
| Biological interpretation | turn state structure into cell-level mechanisms | `cell_type_annotate`, `cell_composition_compare`, `trajectory_infer`, `gene_program_discover`, `cell_cell_communication`, `regulatory_network_infer` | Planned (task-granted) |
| Probabilistic model | use one pinned scvi-tools model where deterministic analysis is insufficient | `latent_state_encode`, plus a task-bound `scvi_bayes` backend for `differential_expression` | Planned (specialist adapter) |

### 6.1 VCC 2025 frozen-analog task binding

This binding targets the Virtual Cell Challenge (VCC) 2025 data. It does not process raw reads:
it accepts the official AnnData/count manifest and emits a prediction H5AD. FASTQ preparation and
nf-core pipelines sit outside the execution graph.

H5AD holds arrays; it does not define the experiment. The binding therefore freezes:

- layer semantics;
- H1 context and control;
- the perturbation split;
- the identity and order of 18,080 genes;
- required cells per perturbation;
- sparse/dense representation;
- the protected-outcome boundary.

```text
official H1 AnnData + count manifest
  -> freeze split and matrix contract
  -> build a deterministic GO/STRING analog map
  -> run/cache digest-pinned STATE analog responses
  -> assemble complete predicted cell distributions
  -> write contract-valid prediction H5AD
  -> validate and score with pinned cell-eval
  -> lock ledger and generate the report from raw artifacts
```

The workflow owns every node above. Mapping, STATE inference, mixture construction, metric
selection, and test-once enforcement are not model tools. Tool access in this experiment:

- **Not granted:** free-form Scanpy, Python, shell, filtering, normalization, clustering,
  annotation, or nf-core access.
- **Reviewing a frozen prediction:** the Agent receives `response_matrix_inspect`,
  `feature_lookup`, and `anndata_qc`.
- **Secondary diagnostics:** after the official score path is fixed, the workflow may grant
  `differential_expression` and `pathway_enrich` as preregistered diagnostics. They cannot select
  analogs, tune the method, alter the prediction H5AD, or read protected test responses outside
  the evaluator.

Plotting, raw data loading, filtering, normalization, scaling, PCA, neighbor construction, and
model training remain recipe steps, not model tools. The task binding owns them because they
change results; this keeps artifacts comparable and blocks model-driven preprocessing changes.

### 6.2 ChromSkills pattern adapted to the VCC task

ChromSkills joins domain decisions, constrained execution, provenance, and empirical validation;
a set of `SKILL.md` files alone cannot make the same claim. Each VCC workflow Skill uses the same
three sections under a stricter runtime contract:

| Skill section | VCC content | Enforcement |
| --- | --- | --- |
| `Overview` | scientific objective, permitted claim, canonical steps, preregistered choices, and non-goals | reviewable specification; it cannot widen the frozen experiment |
| `Inputs & Outputs` | artifact kinds, AnnData layer semantics, split/context/control, 18,080-gene order, cell-count contract, protected-data visibility, and output schema | machine-validated manifests and typed artifacts |
| `Decision Tree` | branch predicates, fixed parameters, allowed evidence, missing-input dispositions, stop conditions, and failure codes | compiled into deterministic task policy and contract tests; prose is not the runtime authority |

The experiment reuses workflow-owned Skills, not new model-callable tools:

| Workflow Skill | Deterministic responsibility | Fail-closed conditions |
| --- | --- | --- |
| `vc-contract-preflight` | validate official H1 AnnData/count manifest and freeze the experiment contract without mutating data | unknown layer, split leakage, context/control mismatch, gene-axis/order mismatch, or wrong required cell count |
| `vc-checkpoint-compatibility` | verify the STATE image/checkpoint, training provenance, context, perturbation vocabulary, and output feature axis | missing digest/provenance or any incompatible axis; a 2,000-gene output is not padded or imputed into 18,080 genes |
| `vc-analog-map` | build the target-to-supported-analog map from versioned GO/STRING snapshots using deterministic normalization and tie-breaking | target or candidate ambiguity, unavailable snapshot, unsupported analog, or protected-response access |
| `vc-prediction-assembly` | combine cached analog responses with fixed `K`, `tau`, seed, weights, and sampling recipe; emit the exact prediction H5AD | unbound parameter, incomplete candidate distribution, non-finite values, or schema/count mismatch |
| `vc-official-evaluation` | run pinned `cell-eval`, isolate validation/test visibility, and enforce the locked-manifest/test-once rule | scorer drift, unlocked manifest, direct test-response access, or repeated test evaluation |
| `vc-result-review` | assemble the decision trace, receipts, raw metrics, limitations, and optional preregistered diagnostics | missing input/output hashes, rejected-branch evidence, or raw evaluator artifact |

The primary decision tree moves in one direction:

```text
official split, metric, and matrix contract verified?
  no  -> blocked
checkpoint emits the exact H1 18,080-gene axis?
  no  -> incompatible_checkpoint
frozen GO/STRING map resolves supported analogs without protected outcomes?
  no  -> unsupported_target or blocked
validation run and K/tau selected on validation?
  no  -> not_tuned
method manifest locked before test?
  no  -> manifest_unlocked
is this the first authorized test evaluation?
  no  -> test_once_violation
yes -> assemble prediction, validate H5AD, score, and seal the ledger
```

Validation measures evidence, not command completion:

- Run expert-labeled branch fixtures and stateless trials. Measure decision consistency across
  near-miss and stop cases.
- Exercise each structured executor against success, incompatibility, timeout, partial artifact,
  retry, and replay paths. Compare it with direct command generation when the research claim
  requires that test.
- Record backend-model portability and token cost as Agent-interface evidence. Do not present
  them as gains in biological prediction.
- Reproduce the public VCC task with the pinned official scorer and numeric acceptance criteria.
  Pathway agreement cannot rescue a failed primary metric.
- Publish the Skill revision, policy revision, image/checkpoint/data digests, visible request,
  selected and rejected branches, parameters, seeds, retries, raw artifacts, runtime, and cost. A
  rerunnable script without these bindings offers convenience, not exact replay.

Apollo keeps ChromSkills' inspectable expertise and removes free-form execution from the scored
path. The initial VCC phase has no manual approval state: the policy labels ambiguous scientific
interpretation `inconclusive` and contract incompatibility `blocked`. It does not guess or wait
for review.

## 7. Exact model-visible contracts

All request objects reject unknown fields. The `ToolSpec` owns the defaults shown below.
Task-bound configuration stays outside the request.

### 7.1 Foundation bundle

This table covers every implemented analysis, chemistry, and retrieval tool.

| Tool | Use | Exact model-visible input | Bounded typed output |
| --- | --- | --- | --- |
| `response_matrix_inspect` | confirm the VC result shape before analysis | `response_manifest_artifact_id: str` | verified matrix `n_cells`, `n_genes`, rank, dtype, and sparse/dense format; no values, feature names, cell metadata, or paths |
| `feature_lookup` | check whether task-visible genes/features exist before requesting an interpretation | `response_manifest_artifact_id: str`; unique `feature_ids: list[str]` of length 1–100 | one ordered `present|absent|ambiguous` disposition per requested feature and canonical resolved ID where unique |
| `anndata_qc` | decide whether predicted cells pass numeric checks | `response_manifest_artifact_id: str` | per-candidate cell counts/dispositions, gene count, library-size and detected-gene summaries, missing/non-finite fractions, failed checks and warnings |
| `differential_expression` | compare each perturbation with the bound basal/reference cells | `response_manifest_artifact_id: str`; `top_n: int = 100` in 1–500 | ordered gene rows with candidate, effect, statistic, adjusted p-value/posterior probability, direction and method revision; complete candidate dispositions; DE artifact ref |
| `pathway_enrich` | convert DE genes into pathway-level evidence | `differential_expression_artifact_id: str`; `top_n: int = 10` in 1–100 | ordered pathway rows with candidate, direction, score, adjusted p-value, leading-edge genes and dispositions; pathway artifact ref |
| `compound_profile` | derive label-free chemical evidence for frozen candidates | unique `candidate_ids: list[str]` of length 1–100 | ordered resolved/missing/invalid dispositions plus bounded RDKit descriptors and fixed fingerprint metadata |
| `compound_similarity` | compare a query compound with frozen references | `query_candidate_id: str`; unique `reference_candidate_ids: list[str]` of length 1–100 | ordered dispositions and Morgan radius-2, 2,048-bit Tanimoto similarities |
| `bio_retrieve` | obtain bounded, cited public context before choosing or revising perturbations | unique task-visible `candidate_ids: list[str]`; unique `evidence_kinds: list[str]`; `max_records_per_candidate: int = 5` in 1–20 | deterministically ordered cited records plus a `matched|no_match` disposition for every candidate/kind pair, retrieval scores, and bound snapshot/query digests |

Backend binding:

- Each run binds `differential_expression` to one backend; the first production backend is
  `scanpy_wilcoxon`. The output records the backend name; the model cannot choose it.
- Constructed DE fixtures serve as test inputs, not as another backend.
- A future `scvi_bayes` binding will use a pinned scvi-tools model.
- `pathway_enrich` binds its measured-gene universe and gene-set snapshot. It cannot derive the
  universe from returned top-DE rows.

### 7.2 State-structure bundle

Planned; see [section 6](#6-tool-bundles-and-implementation-priority).

| Tool | Use | Exact model-visible input | Bounded typed output |
| --- | --- | --- | --- |
| `cell_state_embed` | obtain a comparable low-dimensional response representation | `response_manifest_artifact_id: str` | embedding artifact ref, dimensions, explained-variance or latent diagnostics, per-candidate centroid rows and binding revision |
| `cell_state_cluster` | detect response subpopulations | `embedding_artifact_id: str`; `granularity: "coarse"|"default"|"fine" = "default"` | cluster-assignment artifact ref, ordered cluster sizes, candidate-by-cluster counts, stability/QC summaries and complete candidate dispositions |
| `marker_genes` | characterize clusters discovered from the VC response | `response_manifest_artifact_id: str`; `cluster_artifact_id: str`; `top_n: int = 50` in 1–500 | ordered cluster/gene rows with scores, log fold changes, adjusted p-values and detection fractions; marker artifact ref |
| `gene_set_score` | measure pathway activity per cell/candidate beyond DE-list overlap | `response_manifest_artifact_id: str`; `pathway_evidence_artifact_id: str`; `top_n: int = 20` in 1–100 | pathway-score matrix artifact ref and bounded candidate/pathway mean, dispersion, effect and coverage rows |
| `response_similarity` | find perturbations producing similar or opposing cell states | `embedding_artifact_id: str`; optional unique task-visible `candidate_ids: list[str]`; `top_k: int = 10` in 1–50 | ordered candidate pairs with finite similarity/distance, direction, uncertainty/coverage and embedding revision |

Backends:

- A frozen Scanpy PCA/neighbors recipe backs `cell_state_embed`. A task can bind
  `latent_state_encode` output as another embedding source.
- `gene_set_score` uses a fixed Scanpy `score_genes` or OmicVerse AUCell recipe. The preceding
  pathway artifact selects gene sets; the task binding supplies their contents.

### 7.3 Biological-interpretation bundle

Planned; see [section 6](#6-tool-bundles-and-implementation-priority).

| Tool | Use | Exact model-visible input | Bounded typed output |
| --- | --- | --- | --- |
| `cell_type_annotate` | determine whether a perturbation changes predicted cell identity/state | `response_manifest_artifact_id: str`; optional `cluster_artifact_id: str`; `top_n_labels: int = 3` in 1–10 | annotation artifact ref, label probabilities/scores, per-candidate label proportions, `annotated|uncertain|unmapped` dispositions and reference revision |
| `cell_composition_compare` | quantify perturbation-associated shifts in annotated states | `annotation_artifact_id: str`; `top_n: int = 20` in 1–100 | candidate/state abundance, bound-reference contrast, effect, uncertainty/adjusted p-value and coverage rows |
| `trajectory_infer` | test whether responses move along a bound biological progression | `embedding_artifact_id: str`; optional `annotation_artifact_id: str`; `top_n_lineages: int = 5` in 1–20 | pseudotime/branch artifact ref, candidate pseudotime summaries, lineage/fate rows, topology and root-policy revision |
| `gene_program_discover` | discover coordinated response programs not covered by known pathways | `response_manifest_artifact_id: str`; `program_scale: "compact"|"default"|"rich" = "default"` | program-score artifact ref, ordered program genes/loadings, candidate program effects, stability and coverage |
| `cell_cell_communication` | identify altered ligand-receptor signaling between predicted cell states | `response_manifest_artifact_id: str`; `annotation_artifact_id: str`; `top_n: int = 50` in 1–200 | ordered sender/receiver/ligand/receptor/pathway rows, score, adjusted p-value, coverage and database revision |
| `regulatory_network_infer` | identify candidate regulators explaining the VC response | `response_manifest_artifact_id: str`; optional `differential_expression_artifact_id: str`; `top_n: int = 50` in 1–200 | network artifact ref and ordered regulator/target/sign/weight/confidence rows with regulon activity and coverage |

Composition binds references, ontologies, ligand-receptor databases, roots, topology methods,
program counts, and network priors. A tool accepts an optional artifact ID only when a visible
tool produced it in the same run and the binding accepts its artifact kind.

### 7.4 Probabilistic scvi-tools adapter

Planned; see [section 6](#6-tool-bundles-and-implementation-priority).

| Tool | Use | Exact model-visible input | Bounded typed output |
| --- | --- | --- | --- |
| `latent_state_encode` | encode predicted cells with one pinned, task-compatible scvi-tools model | `response_manifest_artifact_id: str` | latent and normalized-expression artifact refs, latent dimensions, reconstruction/coverage diagnostics, per-candidate centroids and model/checkpoint/data-registry revisions |

- The binding pins the model class (`SCVI`, `SCANVI`, or another accepted adapter), checkpoint,
  AnnData registry, gene mapping, covariates, accelerator grant, and inference parameters.
- Gene-space or context incompatibility stops execution.
- An Agent call cannot train or fine-tune the model.
- A `SCANVI` label-transfer adapter can back `cell_type_annotate`; it does not create a second
  public tool ID.

## 8. Artifact dependency graph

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

This graph defines model-view closure: a visible upstream tool must produce each required
artifact ID. The initial prompt can expose the frozen task/candidate vocabulary and the first
response-manifest ID. It cannot inject later artifact IDs.

## 9. Implementation boundaries and acceptance

Code ownership (paths under `alphaapollo/domains/bio/tools/`; see its
[module map](../../../alphaapollo/domains/bio/tools/README.md)):

- The shared sandbox layer (`sandbox.py`, `vc.py`, `state_operation.py`) owns the sandbox
  contract, sandboxed `state_predict`, and response manifest/matrix handling. `response_matrix.py`
  holds the reference `response_matrix_inspect` operation.
- Implemented domain adapters and strict schemas live in `analysis.py` (backed by `_analysis/`),
  `retrieval.py`, and the chemistry, analysis, and retrieval `*_operation.py` / `*_sandbox.py`
  modules. Planned bundles (state structure, interpretation, the scvi-tools specialist) will add
  their own adapter modules. Adapters invoke the fixed sandbox binding runner; process and
  container launch stay outside them.
- `scientific.py` remains the catalog, allowlist, and dispatch authority. Adapter modules do not
  own MCP registration, artifact grants, candidate resolution, or ranking acceptance.

Per-tool acceptance:

- **Tests:** strict schema, model-view closure, artifact kind/grant, candidate coverage,
  determinism, non-finite/duplicate output, missing dependency, timeout, provenance, sandbox
  receipt, and MCP round trip.
- **External-model trace:** at least one trace must call the tool from the initial context and
  prior visible results.
- **Production evidence:** a constructed fixture tests shape only. Production acceptance requires
  a captured VC-derived artifact and a statement of the biological claims it cannot support.

Before Apollo admits an adapter, two runs must test its replay class:

- An `exact` tool compares canonical bytes and artifact digests.
- A `numerical` tool exercises the frozen tolerance and required seeds.
- A scientific-stability gate checks preregistered conclusions against the fixed baseline.
- Snapshot-backed connectors test source revision and query digests, and fail closed when the
  approved snapshot is absent.

Acceptance evidence records measured runtime and resource bounds plus the license decision. An
unrun check remains a risk, not a checked item.

## 10. Coverage gaps and intake order

Legend: `A` = API, `S` = snapshot, `M` = stable MCP, `H` = package helper, `G` = generated
adapter, and `—` = no public integration found at review time.

| Capability or source | Biomni | BioMCP | ToolUniverse | OmicVerse | Paper2Agent | Apollo action |
| --- | --- | --- | --- | --- | --- | --- |
| PubMed, PMC, Europe PMC | A / product | M | A/M | H | G | P0. Save the query, IDs, time, and legal text source. |
| GEO metadata | A / product | — | — | — | G | P0. Build accession, metadata, and manifest before SRA transfer. |
| SRA and ENA reads | product claim lacks detail | — | — | — | G | Shared gap. Use a manifest and bulk worker. Do not let the Agent fetch arbitrary files. |
| CELLxGENE Census and HCA | S / software / product | — | — | — | G | P0. Pin the Census version, SOMA filter, and artifact digest. |
| Ensembl and UniProt | A | M | A/M | H | G | Pin release, assembly, and identifier version. |
| GO, Reactome, KEGG | A/S | M | A/M | H | G | Pin the source and measured universe. Track KEGG license terms. |
| ClinVar, gnomAD, GWAS Catalog | A/S | M | some A/M | — | G | P1. Keep evidence and review status with each label. |
| Open Targets | A | M | A/M | H | G | P1. Keep evidence type and source. |
| ChEMBL and PubChem | A | M | A/M | H | G | P1/P2. Split structure, bioactivity, and regulation. |
| cBioPortal | A | M | some tools | — | G | P1. Bind study, panel, sample universe, and release. |
| PRIDE and MetaboLights | A for PRIDE | — | — | H | G | P2. Split project metadata from raw-file transfer. |
| OmicsPred and PGS Catalog | — | — | — | — | G | P0 gap. Add model search plus weight and covariance snapshots. |
| Single-cell QC, clusters, markers | software | — | some tools | M | G for Scanpy | Use server-side objects and fixed Apollo recipes. |
| Long-tail paper methods | manual environment | — | remote tool | — | G | Treat Paper2Agent as an adapter factory, not an authority. |

Gaps: no reviewed framework exposes an OmicsPred connector. Biomni reaches GEO metadata, but no
reviewed framework binds GEO → SRA/ENA → file checksum into one replayable contract.

Apollo admits connectors in this order:

1. **P0 identifiers and literature:** Identifiers.org, Ensembl/GENCODE, UniProt, PubMed/Europe
   PMC, GO, and Reactome.
2. **P0 data discovery and snapshots:** GEO with SRA/ENA, CELLxGENE Census/HCA, OmicsPred, and PGS
   Catalog.
3. **P1 variants, targets, and drugs:** ClinVar, gnomAD, GWAS Catalog, Open Targets, ChEMBL, and
   PubChem.
4. **P1/P2 study databases:** ENCODE, DepMap, GDC/cBioPortal, PRIDE, and MetaboLights.
5. **P2 long-tail methods:** Paper2Agent or a ToolUniverse worker can propose an adapter. Apollo
   gates it before use.

Apollo borrows one part from each framework:

- BioMCP: `search/get`, typed sections, and source errors.
- ToolUniverse: `list/search/describe`, scoped loading, and remote workers.
- OmicVerse: server-side objects, inspection, manifests, and health checks.
- Paper2Agent: adapter and test generation.
- Biomni: broad intake without open host-code execution.
- ChromSkills: three-part Skills and visible Decision Trees, backed by machine policy for scored
  runs.

## 11. Connector record and maintenance

Register each connector with this record:

```yaml
connector_id: "apollo canonical connector ID"
framework_evidence:
  framework: "biomni | biomcp | tooluniverse | omicverse | paper2agent | chromskills | native"
  surface: "api | snapshot | software | mcp | helper | generated | advertised"
  upstream_tool_name: "exact callable name"
source:
  source_id: "official database namespace"
  data_types: ["records returned"]
  endpoint: "official API or download URL"
  source_release: "release or null reason"
access:
  auth_env_names: []
  rate_limit: "documented bound"
  license_disposition: "approved | attribution_required | restricted | denied"
execution:
  request_schema_version: "..."
  response_schema_version: "..."
  worker_image_digest: "..."
  replay_class: "exact | numerical | captured"
provenance:
  query_digest: "..."
  response_or_file_sha256: "..."
  retrieved_at: "RFC 3339 UTC"
  snapshot_artifact_id: "..."
validation:
  fixtures: ["success", "no_match", "auth", "rate_limit", "schema_drift"]
  last_live_check: "YYYY-MM-DD"
```

Admission must answer these questions. Any unanswered question keeps the connector out of scored
runs.

- Does the runtime enumerate the tool?
- Does it return metadata, observation, association, or prediction?
- Does it separate no match from network, auth, and quota failures?
- Can Apollo freeze the source release and files?
- Does the license permit this deployment?
- Can the artifact replay without live mutable state?

Maintenance rules:

- Prefer runtime enumeration, source code, and traces over product counts.
- Date every count, and do not add counts from different versions.
- Do not label a package helper as an MCP tool.
- Keep keys, controlled data rights, and sample paths out of prompts, generated code, traces, and
  checked-in config.
- Treat clinical, drug-safety, and diagnostic output as research evidence, not medical advice.

This catalog grants no permission to install dependencies, download controlled data, mirror
licensed databases, or connect an unreviewed remote MCP server.

## 12. Task-bound knowledge graph queries

`bio_kg_query` returns supporting evidence from AlphaDiana-curated VCWorld, PrimeKG, Hetionet,
PertKGE, and BioKG snapshots. It does not infer cellular responses or produce a perturbation
score. The tool is optional and absent from the core tool set.

Setup:

1. Install an AlphaDiana build that provides
   `alphadiana.bio.knowledge_graph.KGFileReference`.
2. Prepare local publisher files with AlphaDiana's `prepare_knowledge_graph`.
3. Bind every frozen candidate to explicit curated `node_id` values after inspecting AlphaDiana's
   exact `lookup()` matches. Resolve aliases before the run; an empty list declares an unmapped
   candidate.

Similar gene, protein, or drug names are never silently equated, and missing bound nodes fail
during composition.

### 12.1 Function calls and MCP

Save the provider configuration as `provider.json`, with absolute paths and curated node IDs from
your snapshot:

```json
{
  "snapshot": {
    "path": "/data/kg/snapshot/manifest.json",
    "reference_path": "/data/kg/snapshot/manifest.reference.json"
  },
  "candidate_nodes": {
    "TASK_GENE_A": ["REPLACE_WITH_AN_EXACT_CURATED_NODE_ID"],
    "TASK_GENE_B": []
  },
  "artifact_root": "/data/kg/artifacts"
}
```

In the stdio server interpreter, install Core, `alphacore-cli`, `alphaapollo[cli,mcp]`, and a
compatible AlphaDiana as described in the [installation guide](../../INSTALL.md). The following
client (`python query_kg.py /path/to/provider.json`) launches Apollo's stdio server and queries
bound candidates:

```python
import asyncio
import json
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def main(config_path):
    server = StdioServerParameters(
        command=sys.executable,
        args=["-m", "alphaapollo.domains.bio.tools.mcp",
              "--factory", "alphaapollo.domains.bio.tools.knowledge_graph:make_kg_executor",
              "--config", str(config_path.resolve()), "--tools", "bio_kg_query",
              "--max-tool-calls", "1"],
    )
    async with stdio_client(server) as streams, ClientSession(*streams) as client:
        await client.initialize()
        reply = await client.call_tool(
            "bio_kg_query",
            {"candidate_ids": ["TASK_GENE_A", "TASK_GENE_B"], "max_hops": 2, "max_edges": 20},
        )
        if reply.isError:
            raise RuntimeError(str(reply.content))
        envelope = reply.structuredContent
        payload = json.loads(envelope["stdout"]) if "stdout" in envelope else envelope
        result = payload["result"]
        for candidate in result["candidates"]:
            print(candidate["candidate_id"], candidate["status"])
        print(json.dumps(result["edges"], indent=2))


asyncio.run(main(Path(sys.argv[1])))
```

In this example, `TASK_GENE_B` returns `unmapped` because its node list is empty. Mapped
candidates with matching edges return `subject`, `relation`, `object`, and source locators.

**Function-call composition.** For larger scientific compositions, pass a `KnowledgeGraphQuery`
backend as `knowledge_graph=` to `BioScientificToolExecutor` and add `bio_kg_query` to the allowed
tools. Binding keys must match frozen task candidates exactly. Bridge closure closes the backend;
close an unused backend yourself if later composition fails.

**Large snapshots.** The factory config accepts the operator-only `max_database_bytes`
(default 8 GiB). Startup verifies and copies the full database against approved references, so
provision scratch space and startup timeout for the admitted copy plus each active reader's
private copy.

**Query bounds.**

- Up to 50 distinct candidates, 50 starting nodes, 50 relation filters, 2 hops, and 100 edges per
  request; up to 10 bound nodes per candidate.
- The model cannot choose files, SQL, releases, mappings, or experimental outcome access.
- Function calls and MCP share one validated executor and result artifact.

**Result semantics.**

- Outputs retain source relations, directions, row locators, citations, source revisions, and
  mapped node IDs.
- Candidate statuses:

  | Status | Meaning |
  | --- | --- |
  | `evidence` | Matching edges were found |
  | `unmapped` | The candidate has no bound nodes |
  | `no_match` | No edge matched this snapshot and these filters; never a zero biological effect |
  | `coverage_limited` | Truncation prevents an absence claim |

- Traversal explores either endpoint while preserving edge direction. A neighborhood is not a
  causal path.
- Experimental/test and unclassified edges are always excluded.

### 12.2 Pi integration

On a task granted `bio_kg_query`, configure the operator-side bridge for the Pi agent harness:

```python
from alphaapollo.domains.bio.tools.mcp import bio_external_bridge

server = bio_external_bridge(
    factory="alphaapollo.domains.bio.tools.knowledge_graph:make_kg_executor",
    config="/data/kg/provider.json", tool_ids=["bio_kg_query"], max_tool_calls=10,
)
server["args"] += ["--session-id", "{task_session_id}"]
```

Then, on the public task:

1. Set this declaration as `tool_session.server`.
2. Allow `tool_session.tool_ids=["bio_kg_query"]`.
3. Grant `metadata.mcp_tool_grants=["bio_kg_query"]`.

Follow AlphaDiana's `docs/harnesses/pi-mcp-tools.md` for session budgets and provider-file
bindings. To combine STATE or analysis tools with the KG, use a trusted scientific executor
factory rather than the KG-only factory.

### 12.3 GraphRAG question retrieval

GraphRAG lets `bio_kg_query` rank KG relationships against a natural-language `question`.

1. On Python 3.11–3.13, install Apollo's `bio-graphrag` extra (pins `graphrag==3.3.0`) alongside
   the Bio/MCP dependencies.
2. Add a `graphrag` block to `provider.json`:

   ```json
   {
     "graphrag": {
       "profile": "graphrag_local_v1",
       "index_path": "/data/kg/task-index.json",
       "base_url": "https://embeddings.example.org/v1",
       "api_key_env": "KG_EMBEDDING_API_KEY",
       "embedding_model": "your-pinned-embedding-model",
       "dimension": 768
     }
   }
   ```

   The endpoint must support OpenAI-compatible `POST /embeddings` and return the configured model
   ID. Pass credentials only through `api_key_env`.
3. Build the index once, at a new path in a trusted directory:

   ```bash
   python -m alphaapollo.domains.bio.tools.graphrag --config /data/kg/provider.json
   ```

4. Start the KG server on that config and pass a `question`:

   ```python
   reply = await client.call_tool("bio_kg_query", {
       "candidate_ids": ["TASK_GENE_A"],
       "question": "Which records connect this candidate to Pathway P?",
       "max_hops": 2, "max_edges": 3,
   })
   ```

How it works:

- **Preparation** embeds public relationship descriptions (endpoint names/types and relation
  label) from up to 100 background edges within two hops of each bound root. The index is capped
  at 64 MiB for task subsets.
- **Startup** verifies source revisions, bindings, projected rows, vector keys, dimensions, and
  finite values. Rebuild at a new path if the task, projection, or embedding model changes.
- **Query time:** the question embedding ranks relationships in the permitted pool (up to 100
  edges after hop/relation filtering). The ranking seeds Microsoft GraphRAG 3.3.0's local
  relationship-context builder, and selected IDs are projected back to original source rows with
  connecting paths within `max_edges`.
- `retrieval` in the result records the profile, pool size, indexed count, and selected edge IDs.
- Calls without `question` keep neighborhood semantics. An unavailable embedding service fails the
  question call.

### 12.4 Open-search path ranking for the AlphaDiana RRS verifier

AlphaDiana's VCWorld verifier (`scripts/vcworld_kg/full_graph.py`, served by its RRS process)
owns free-text parsing, entity linking, directed SQLite search, and proof checks. For its
`bio_kg_verify` workflow, Apollo only ranks complete paths returned by SQLite, inside the RRS
process. Pi continues to send `text` and `context`.

1. Install the `bio-graphrag` extra in the RRS environment.
2. Build the relationship index offline on a read-only connection, using the admitted
   `FullSQLite` store, entity labels, and a local encoder (for example, RRS's SapBERT `semantic`
   instance):

   ```python
   from alphaapollo.domains.bio.tools.rrs_graphrag import (
       RRSPathRanker, build_rrs_index, iter_rrs_sqlite_edges,
   )

   options = dict(snapshot=sqlite.snapshot(), model_revision=semantic.revision,
                  dimension=semantic.model.config.hidden_size, encode=semantic.encode)
   build_rrs_index(index_path, iter_rrs_sqlite_edges(sqlite), names=entities.labels, **options)
   ```

   Size disk for one `float32` vector per distinct source/edge ID plus SQLite storage, or pass a
   bounded stream of RRS path records. The builder uses RRS's `path_record` conversion for proof
   IDs, fallback IDs, and `infores:` sources. Rebuild at a new path when the snapshot, labels, or
   encoder changes.
3. Bind the existing verification callable once during RRS service composition:

   ```python
   from functools import partial

   ranker = RRSPathRanker(index_path, **options)
   verify = partial(verify_text, store=sqlite, snapshot=sqlite.digest, entities=entities,
                    extract=extract, select=select, semantic=semantic, prefer_exact=True,
                    positional_extract=positional_extract)
   verify_input_text = ranker.bind_verifier(verify, path_search=sqlite.paths)
   # Pass verify_input_text to the existing serve(..., verify_input_text=...) call.
   ```

Ranking behaviour:

- Open-search requests rank local relationship vectors against the query text by worst-ranked
  hop, breaking ties by average hop rank and then original SQLite order.
- Unindexed paths keep their original slots.
- Hop order, evidence IDs, source, and search-limit flags are preserved. RRS attaches evidence
  checks after reordering.
- Supplied mechanisms follow the original claim-verification path without computing a query
  embedding.

## 13. Drug perturbation task and chemistry tools

### 13.1 Task contract and data

Given one cell context and a frozen library of Tahoe-100M compound-dose conditions, the Agent
ranks every condition by how urgently its virtual-cell prediction needs experimental
verification. A hidden positive is a condition where released `ST-HVG-Tahoe` predictions are no
better than the no-change baseline on measured differential expression (budgeted model-failure
retrieval):

| Biology | ML contract |
| --- | --- |
| cell context | query |
| compound + dose | gallery item |
| STATE predicted response | public candidate feature |
| measured Tahoe differential expression | evaluator-only target |
| STATE MSE ≥ no-change MSE | hidden positive |
| verification budget | top-k retrieval budget |

The workflow prioritizes experimental triage where the virtual cell is most likely to mislead,
without exposing measured response labels to the Agent. It evaluates perturbation-model
reliability, not therapeutic activity, and is distinct from the formal D1 drug-hit benchmark in
[design.md](design.md).

- **Data and model:** public Tahoe-100M drug metadata plus released per-condition
  measured/predicted DE summaries from Arc Institute `ST-HVG-Tahoe`. Task preparation pins the
  model revision and the model-artifact, result-table, and metadata digests.
- **Public vs. protected split:** `DrugPerturbationTask` exposes candidate ID, compound, dose,
  canonical SMILES/PubChem ID, and STATE prediction summaries. Candidate coverage and order are
  frozen before labels are attached. STATE loss, no-change loss, and the derived failure label
  remain evaluator-only.

### 13.2 Sandboxed RDKit chemistry tools

Two label-free chemistry tools run through the canonical `BioToolSandbox` with a
composition-bound chemical catalog and a digest-pinned RDKit image:

| Tool | Returns |
| --- | --- |
| `compound_profile` | canonical SMILES, molecular formula, bounded RDKit 2D SVG, molecular weight, LogP, TPSA, H-bond counts, rotatable bonds, rings, fraction Csp3, and Morgan fingerprint bit count |
| `compound_similarity` | Morgan radius-2, 2,048-bit Tanimoto similarity between task-visible candidates |

The Agent passes only frozen candidate IDs, never SMILES, paths, code, images, RDKit options, or
labels. Missing and invalid structures produce explicit dispositions. Every successful call
returns a standard Bio sandbox receipt and evidence artifact.

### 13.3 Real smoke test, recorded evolution run, and acceptance

1. **Smoke test.** Build the fixed RDKit image, then run the smoke test with the public STATE
   summary, Tahoe drug metadata, released model artifact, and the printed `@sha256:` image
   digest. It fails unless task preparation and both sandboxed RDKit operations pass.

   ```bash
   examples/bio/build_chemistry_image.sh
   python -m examples.bio.drug_perturbation_smoke \
     --state-results STATE_SUMMARY --drug-metadata DRUG_METADATA \
     --model-artifact MODEL_ARTIFACT --image 'IMAGE@sha256:DIGEST'
   ```

   `--context` selects the cell context (default `C32`).
2. **Recorded evolution run.** `python -m examples.bio.drug_evolution` runs the frozen task
   through the external-Agent ranking loop (required options: `--state-results`,
   `--drug-metadata`, `--model-artifact`, `--chemistry-image`, `--base-manifest`, `--run-dir`;
   see `--help`). The recorded `apollo-bio-drug-gpt56-high-15r-20260822` bundle used
   `gpt-5.6-sol` with high reasoning, 15 proposal rounds, public STATE summaries, RDKit tools,
   and aggregate Recall@5% feedback inside a digest-pinned, network-disabled evaluator. Rejected
   rounds were rolled back.

   | Method | Hidden failures recovered (top-37 budget) | Recall@5% |
   | --- | --- | --- |
   | Recorded evolution run | 6 of 11 | `0.545` |
   | VC-only effect-RMS baseline | 3 of 11 | `0.273` |

   The difference is +0.273 absolute (+100% relative).
3. **Acceptance criteria:**
   - Complete selected context in the public task with zero measured losses or labels.
   - Stable, recorded model/data/artifact digests.
   - Explicit failures or dispositions for unknown, duplicate, malformed, missing-structure, and
     non-finite inputs.
   - RDKit executes in a network-disabled, read-only, non-root canonical sandbox returning
     receipts.
   - Real-data smoke reports candidate, compound, and failure counts plus a reproducible
     baseline.
   - Any claimed AlphaApollo lift requires a complete recorded trajectory whose accepted score
     strictly exceeds the matched VC-only baseline.
