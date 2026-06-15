---
sidebar_label: "Tools"
sidebar_position: 4
---

# Tools

AlphaApollo includes an extensible tool system that allows models to execute actions in the real world — running code and retrieving knowledge. The tool framework is built around a **descriptor-based registration pattern**, and ships with three built-in tools: **Python Code** and **Local RAG**.

## Tool Framework

The framework is defined in `alphaapollo/core/tools/core.py` and provides two core abstractions:

### `tool` Descriptor

The `tool` class is a Python [descriptor](https://docs.python.org/3/howto/descriptor.html) that marks a method as a callable tool. When applied via the `@tool` decorator syntax, it stores the method’s `__name__` as the tool name and supports automatic discovery by `ToolGroup`:

```python
from alphaapollo.core.tools.core import tool

class MyToolGroup(ToolGroup):
    @tool
    def my_tool(self, input_text: str) -> dict:
        return {"text_result": "...", "score": 0}
```

:::info Implementation note
Unlike a simple function decorator, `tool` implements `__init__` and `__get__` — making it a descriptor rather than a wrapper. `ToolGroup._register_tools()` identifies tool methods by checking `isinstance(attr, tool)` on the class, not the instance.
:::

## KEGG Query Engine

**Public import path:** `alphaapollo.core.tools.kegg`

The Phase 1 KEGG query engine provides a small, testable access layer for KEGG REST operations, parsing helpers, cache primitives, and ranked gene-symbol resolution. The public package boundary re-exports the main entry points so contributors can import them directly from the package root:

```python
from alphaapollo.core.tools.kegg import KEGG_PHASE1_CASES, KeggClient, KeggSymbolResolver
```

### Phase 1 surface

- `KeggClient` — REST adapter for `info`, `list`, `find`, `get`, `conv`, `link`, and `ddi`
- `parse_kegg_record`, `parse_gene_section`, `parse_link_table`, `parse_drug_target_section` — flat-file and tabular parsing helpers
- `FileSystemKeggCache` and `build_cache_key` — deterministic raw/parsed persistence helpers
- `KeggSymbolResolver` — ranked gene-symbol disambiguation for live lookups
- `KEGG_PHASE1_CASES` — reusable T01-T08 benchmark metadata for smoke and regression checks

### Baseline T01-T08 cases

The benchmark catalog seeds the Phase 1 baseline cases described in the phase brief:

- **T01** pathway name by ID
- **T02** human pathway count/listing
- **T03** gene entry retrieval
- **T04** pathway-to-gene linking
- **T05** pathway `GENE` section parsing
- **T06** symbol disambiguation
- **T07** KO assignment handling
- **T08** approved-drug targeting

### Live smoke workflow

The live smoke suite lives at `alphaapollo/research/tests/test_kegg_smoke.py` and parametrizes over `KEGG_PHASE1_CASES`. It is intentionally skippable in offline environments.

Run the offline-safe check:

```bash
pytest alphaapollo/research/tests/test_kegg_smoke.py -q
```

Enable live KEGG checks by setting both environment variables:

```bash
export KEGG_LIVE=1
export KEGG_BASE_URL=https://rest.kegg.jp
pytest alphaapollo/research/tests/test_kegg_smoke.py -q
```

If either variable is missing, the smoke suite skips cleanly instead of failing the regular test run.

## KGML Graph Analysis

**Public import path:** `alphaapollo.core.tools.kegg`

Phase 2 extends the KEGG toolkit with KGML graph analysis: hub scoring, stable region/module identification, and topology-aware trace output. The public package boundary now re-exports the graph-analysis helpers so downstream code can import the surface directly:

```python
from alphaapollo.core.tools.kegg import (
    KgmlPathwayRegion,
    compute_hub_scores,
    identify_pathway_regions,
    trace_topology_question,
)
```

### Phase 2 surface

- `compute_hub_scores` — degree, in-degree, out-degree, betweenness, activation-weighted, and composite hub scoring
- `rank_hubs` — deterministic ordering for hub-score inspection
- `identify_pathway_regions` — stable, fixture-backed region/module identification with provenance-rich membership
- `trace_topology_question` — structured trace output with node, edge, region, and hub-score evidence
- `KgmlPathwayRegion` — region/module dataclass with deterministic membership and provenance

### Offline verification path

The Phase 2 smoke and centrality tests stay offline and deterministic:

- `alphaapollo/research/tests/test_kegg_centrality.py`
- `alphaapollo/research/tests/test_kegg_graph_smoke.py`

These tests use `alphaapollo/research/tests/fixtures/kgml/centrality_trace.kgml` to prove that the same pathway yields the same region/module identifier, representative names, relation/subtype context, and traceable node/edge provenance on every run.

### Discovery notes

- The KGML graph-analysis surface is separate from the live KEGG query-engine smoke checks in `alphaapollo/research/tests/test_kegg_smoke.py`.
- Region/module output is intentionally stable and offline-verifiable so later phases can build on it without relying on live KEGG access.

## Single-Cell and Multi-Omics Pipeline

**Public import path:** `alphaapollo.core.tools.omics`

Phase 3 adds a lightweight omics layer for deterministic single-cell-style preprocessing, differential expression, local enrichment, KGML-linked pathway activity, and spatial/multimodal artifact integration. The surface is intentionally offline-oriented: it uses NumPy, Pandas, and SciPy rather than mandatory Scanpy, AnnData, MuData, muon, or remote enrichment services.

```python
from alphaapollo.core.tools.omics import (
    OmicsDataset,
    SpatialMetadata,
    compute_differential_expression,
    integrate_modalities,
    run_gene_set_enrichment,
    run_single_cell_workflow,
    score_pathway_activity,
)
```

### Phase 3 surface

- `OmicsDataset` — observation-by-feature matrix contract with aligned `obs`/`var` metadata, optional normalized values, spatial metadata, provenance, warnings, and JSON-friendly `to_dict()` output
- `run_single_cell_workflow` — deterministic QC, library-size normalization, SVD/PCA-style embedding, nearest-neighbor summaries, and connected-component cluster labels
- `compute_qc_metrics`, `normalize_counts`, `compute_svd_embedding`, `find_nearest_neighbors`, and `stable_graph_clusters` — reusable preprocessing building blocks behind the workflow entry point
- `compute_differential_expression` — grouped Welch-style DEG helper with stable marker ranking, Benjamini-Hochberg adjusted p-values, direction labels, detection fractions, and structured result serialization
- `run_gene_set_enrichment` — local dictionary-backed over-representation/ranked enrichment for offline gene-set libraries
- `score_pathway_activity` — pathway activity scoring that can consume local gene sets and Phase 2 `KgmlPathwayRegion` evidence while preserving region IDs, pathway IDs, overlap genes, and provenance
- `integrate_modalities` — mapping-based multimodal/spatial integration that aligns shared observations across modality datasets and emits a `MultiOmicsArtifact` without requiring MuData-style packages

### Structured artifact shape

All public result envelopes expose stable `to_dict()` payloads so downstream agents can consume nested fields directly instead of reparsing prose. The common shape includes explicit table records, parameters, provenance, warnings, and linked artifacts:

- `SingleCellWorkflowResult.to_dict()` includes `dataset`, `normalized`, `qc`, `embedding`, `neighbors`, `clusters`, `config`, `provenance`, and `warnings`.
- `DifferentialExpressionResult.to_dict()` and `EnrichmentResult.to_dict()` include stable table columns plus method parameters and input gene-set provenance.
- `PathwayActivityResult.to_dict()` includes pathway activity rows plus `region_links` for KGML region provenance.
- `MultiOmicsArtifact.to_dict()` includes `modalities`, `shared_obs`, optional `spatial`, `embeddings`, `parameters`, `provenance`, and `warnings`.

### Offline verification path

The Phase 3 tests are synthetic and deterministic:

- `alphaapollo/research/tests/test_omics_preprocess.py`
- `alphaapollo/research/tests/test_omics_differential.py`
- `alphaapollo/research/tests/test_omics_enrichment.py`
- `alphaapollo/research/tests/test_omics_integration.py`
- `alphaapollo/research/tests/test_omics_smoke.py`

Run the omics smoke and integration checks with:

```bash
python -m pytest alphaapollo/research/tests/test_omics_integration.py alphaapollo/research/tests/test_omics_smoke.py -q
```

## Expanded Biology Tool Integrations

**Public import path:** `alphaapollo.core.tools.bio`

Phase 5 adds fixture-first evidence tools for literature, expression dataset metadata, protein annotation, target/disease associations, and drug/activity evidence. These tools are designed to complement the KEGG, KGML, omics, and agentic orchestration layers without requiring live provider availability in normal development or CI.

```python
from alphaapollo.core.tools.bio import (
    default_expanded_specialist_registry,
    expanded_biology_specialist_registry,
    lookup_drug_evidence,
    lookup_expression_dataset,
    lookup_protein,
    lookup_target_disease_evidence,
    search_literature,
)
```

### Phase 5 surface

- `search_literature` — PubMed/PMC-compatible literature evidence through deterministic fixtures by default.
- `lookup_expression_dataset` — GEO-style dataset metadata and download-reference evidence.
- `lookup_protein` — UniProt-style protein annotation evidence.
- `lookup_target_disease_evidence` — Open Targets-style target/disease association evidence.
- `lookup_drug_evidence` — ChEMBL-style molecule, mechanism, target, and activity evidence.
- `expanded_biology_specialist_registry` — Phase 5-only agentic specialists: `bio_literature`, `bio_expression`, `bio_protein`, `bio_target`, and `bio_drug`.
- `default_expanded_specialist_registry` — Phase 4 default specialists followed by the expanded biology specialists for audited agentic dispatch.

### Offline and provider behavior

The default provider is fixture-backed and does not require network access, credentials, PubMed, GEO, UniProt, Open Targets, or ChEMBL availability.

GEO evidence is metadata and download-reference evidence only; Phase 3 omics workflows remain responsible for expression analysis.

ChEMBL activity evidence is assay evidence, not an efficacy claim.

The fixture-backed path returns structured `BiologyEvidenceResult` payloads with normalized records, provider/status fields, provenance, warnings, errors, and JSON-safe `to_dict()` output. Live provider paths remain explicit opt-in service seams and should preserve the same structured result envelopes.

### Agentic dispatch

Use `default_expanded_specialist_registry()` when a Phase 4 orchestration run should dispatch expanded biology evidence steps:

```python
from alphaapollo.core.tools.agentic import orchestrate_biology_question
from alphaapollo.core.tools.bio import default_expanded_specialist_registry

run = orchestrate_biology_question(
    "Find PubMed and GEO evidence for EGFR expression and gefitinib activity",
    registry=default_expanded_specialist_registry(),
)
```

The planner remains deterministic and keyword-based. PubMed/PMC terms route to `bio_literature`; GEO/GSE/dataset terms route to `bio_expression`; UniProt/protein terms route to `bio_protein`; Open Targets/disease association terms route to `bio_target`; and ChEMBL/drug/activity terms route to `bio_drug`. Each dispatched step records `step_completed` audit evidence through the existing `AgenticAuditTrail`.

### Extension rules

- Keep new providers fixture-first so default tests stay offline and deterministic.
- Normalize provider-specific payloads into provider-neutral evidence records before exposing them to agentic synthesis.
- Preserve source identifiers, query parameters, fixture references, provenance, warnings, and errors for auditability.
- Add future provider specialists through an explicit registry composition instead of changing `default_specialist_registry()` behavior silently.

## Benchmarking and Validation

**Public import path:** `alphaapollo.core.tools.benchmarks`

Phase 6 adds a fixture-backed benchmark harness for local regression gates across the KEGG, KGML graph, omics, agentic, and expanded biology tool surfaces. The default benchmark mode is fixture-backed and does not require network access, credentials, KEGG, PubMed, GEO, UniProt, Open Targets, ChEMBL, RAG, or LLM availability.

```python
from alphaapollo.core.tools.benchmarks import (
    ALPHAAPOLLO_BENCHMARK_CASES,
    BenchmarkCase,
    BenchmarkCaseResult,
    BenchmarkRunReport,
    run_benchmark_case,
    run_benchmark_suite,
)

report = run_benchmark_suite(mode="smoke", run_id="docs-smoke")
```

### Phase 6 benchmark surface

- `ALPHAAPOLLO_BENCHMARK_CASES` — canonical T01-T20 benchmark catalog.
- `BenchmarkCase` — dataclass metadata contract for one benchmark case.
- `BenchmarkCaseResult` — per-case status, score, metrics, artifacts, warnings, provenance, and error contract.
- `BenchmarkRunReport` — aggregate report with run ID, mode, status counts, and result payloads.
- `run_benchmark_case` — executes one case by ID or `BenchmarkCase` through the fixture-backed executor registry.
- `run_benchmark_suite` — executes `smoke`, `local`, or explicit case-ID subsets and returns a structured report.

### Local CLI and report commands

Run the representative smoke gate as text:

```bash
python -m alphaapollo.core.tools.benchmarks.cli --mode smoke --format text
```

Run all 20 local cases and write JSON only when an output path is explicit:

```bash
python -m alphaapollo.core.tools.benchmarks.cli --mode local --format json --output benchmark-report.json
```

Run the pytest benchmark regression gate:

```bash
python -m pytest alphaapollo/research/tests/test_benchmark_*.py -q
```

Benchmark report files are written only when an explicit output path is provided.

### Fixture-proxy and support-boundary warnings

Cases T10, T12, T15, T17, T18, and T20 are fixture-reduced proxy or support-boundary quality signals, not broad biological truth claims. Their reports preserve `fixture_proxy` or `support_boundary` warnings so gate consumers can distinguish validated toolkit behavior from domain-wide biological interpretation.

### `ToolGroup` Base Class

A container for related tools:

| Method | Description |
| --- | --- |
| `__init__(name)` | Stores the group name and calls `_register_tools()` |
| `_register_tools()` | Auto-discovers all `@tool`-decorated methods on the class |
| `get_name()` | Returns the group’s name |
| `get_tool(name)` | Returns the callable for a single tool, or `None` if not found |
| `get_tool_names()` | Returns a list of all registered tool names |
| `execute_tool(name, *args, **kwargs)` | Dispatches a call to the named tool. If a single `dict` argument is passed, it is unpacked as `**kwargs` |
| `get_tool_to_group_mapping()` | Returns a `{tool_name: group_name}` mapping |

### InformalMathToolGroup

`alphaapollo/core/tools/manager.py` implements `InformalMathToolGroup(ToolGroup)`, which registers the three built-in tools:

```python
class InformalMathToolGroup(ToolGroup):
    def __init__(self, log_requests=True, vllm_cfg=None,
                 verifier_cfg=None, tool_config=None, rag_cfg=None): ...

    @tool
    def python_code(self, code: str) -> dict: ...

    @tool
    def local_rag(self, repo_name: str, query: str, top_k: int) -> dict: ...
```

**Constructor parameters:**

| Parameter | Type | Description |
| --- | --- | --- |
| `log_requests` | `bool` | Whether to log tool invocations (default: `True`) |
| `vllm_cfg` | `dict` | Deprecated — use `verifier_cfg` instead |
| `verifier_cfg` | `dict` | Configuration for the verifier agent (model name, base URL, etc.) |
| `tool_config` | `dict` | Controls tool behavior (see below) |
| `rag_cfg` | `dict` | RAG-specific configuration (overrides `tool_config["rag_cfg"]`) |

**`tool_config` keys:**

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `enable_python_code` | `bool` | `True` | Enable/disable Python code execution |
| `enable_local_rag` | `bool` | `True` | Enable/disable Local RAG retrieval |
| `python_code_timeout` | `int` | `30` | Timeout in seconds for code execution (at the ToolGroup level) |
| `rag_cfg` | `dict` | `{}` | RAG connection settings (see [RAG Infrastructure](#rag-infrastructure)) |

**Instance methods:**

- `set_ground_truth(ground_truth: str)` — the environment calls this on each `reset()` to inject the current problem’s answer.

## Python Code Tool

**File**: `alphaapollo/core/tools/python_code.py`

The Python Code tool allows the model to write and execute Python code during reasoning, enabling numerical computation, symbolic manipulation, and verification.

### How It Works

1. **Security check** — `check_forbidden_imports()` blocks dangerous modules:
   - `subprocess`, `multiprocessing`, `threading`, `socket`, `psutil`, `resource`, `ctypes`
   - Builtins: `input()`
2. **Code wrapping** — `wrap_python_code()` automatically adds `print()` around the last expression if it doesn't already produce output.
3. **f-string fix** — escapes literal newlines inside f-strings, which is a common issue in LLM-generated code.
4. **Indentation fix** — `fix_indentation()` corrects common indentation issues in LLM-generated code.
4. **Execution** — writes the code to a temporary file and runs it via `subprocess.run()` with configurable timeout.
5. **Pre-imports** — common libraries are pre-imported: `string`, `re`, `datetime`, `collections`, `heapq`, `bisect`, `copy`, `math`, `random`, `statistics`, `itertools`, `functools`, `operator`, `io`, `sys`, `json`, `builtins`, `typing`.

### Return Value

The low-level `execute_python_code()` function returns:

```python
{
    "stdout": "...",          # Standard output
    "stderr": "...",          # Standard error
    "returncode": 0,          # Exit code
    "run_status": "Finished"  # "Finished" | "Timeout" | "Error"
}
```

The `@tool python_code()` wrapper then re-packages this into the standard tool format:

```python
{
    "text_result": "{\"result\": \"...\", \"status\": \"success\", ...}",  # JSON string
    "score": 1       # 1 if "Finished", 0 otherwise
}
```

:::note Two timeout defaults
The raw `execute_python_code()` uses `DEFAULT_TIMEOUT = 3` seconds (in `python_code.py`), but `InformalMathToolGroup` defaults to `python_code_timeout = 30` seconds (in `manager.py`). The ToolGroup’s value takes precedence at runtime.
:::

### Tool Invocation Format

The model uses XML-style tags to invoke this tool:

```xml
<python_code>
import sympy
x = sympy.Symbol('x')
print(sympy.solve(x**2 - 4, x))
</python_code>
```

## Local RAG Tool

**File**: `alphaapollo/core/tools/rag/local_rag.py`

The Local RAG (Retrieval-Augmented Generation) tool allows the model to search documentation from mathematical and scientific Python libraries. For architecture and configuration context, see [Agent System](./agent-system.md) and [Evolving Config](../configuration/evolving.md).

### Supported Repositories

| Repository | Domain |
| --- | --- |
| `sympy` | Symbolic mathematics |
| `scipy` | Scientific computing |
| `numpy` | Numerical computing |
| `math` | Standard math library |
| `cmath` | Complex math |
| `fractions` | Rational arithmetic |
| `itertools` | Combinatorial iterators |

### Retrieval Flow

```text
Query → Rewrite (generalize/simplify)
          ↓
     RAG Retrieve (embedding search)
          ↓
     Summarize (distill relevant info)
          ↓
     Return results
```

1. **Query rewriting** — `rewrite_to_single_or_empty()` generalizes the query for better retrieval. If the query is already simple, it returns empty (skip rewriting).
2. **Retrieval** — `rag_retrieve()` calls the RAG API endpoint (`/rag/retrieve`) with the rewritten query and returns top-*k* document chunks.
3. **Summarization** — `summarize_or_empty()` condenses retrieved documents into a focused answer. If documents are already clear, returns empty (skip summarization).

### RAG Infrastructure

The RAG system consists of three services:

| Service | Default Port | Purpose |
| --- | --- | --- |
| vLLM Chat | 10089 | Query rewriting & summarization |
| vLLM Embed | 10088 | Embedding generation |
| RAG API | 10086 | Document retrieval |

Configuration is managed in `alphaapollo/core/tools/rag/rag_config.yaml`. The `InformalMathToolGroup.local_rag()` method reads connection settings from `rag_cfg` as full URLs:

| `rag_cfg` Key | Description | Example |
| --- | --- | --- |
| `rag_base_url` | RAG retrieval API endpoint | `http://localhost:10086` |
| `chat_base_url` | vLLM chat API endpoint | `http://localhost:10089/v1` |
| `chat_model` | Model name for rewriting/summarization | `Qwen/Qwen2.5-7B` |
| `chat_timeout` | Timeout for chat requests | `60` |

:::tip RAG file structure
The `alphaapollo/core/tools/rag/` directory contains:
- `local_rag.py` — retrieval + rewriting + summarization pipeline
- `rag_utils.py` — shared RAG utilities  
- `rag_config.py` / `rag_config.yaml` — default configuration
- `start_rag_server.sh` / `stop_rag_server.sh` — server lifecycle scripts
- `deepwiki_server/` — RAG server implementation
:::

See [Evolving Config](../configuration/evolving.md) for setup-related configuration details.

### RAG Service Setup

Use the following steps to set up Local RAG services.

#### 1) Install dependencies

```bash
pip install -r alphaapollo/core/tools/rag/requirements.txt
```

#### 2) Prepare DeepWiki cache

```bash
mkdir -p ~/.adalflow
```

If you have pre-existing cache data, extract it to `~/.adalflow`.

DeepWiki cache archive:
`https://drive.google.com/file/d/1QnORK_1Qcjstm4_DnrbIUX_rPd-AiGEx/view?usp=sharing`

Or download with `gdown`:

```bash
cd ~/.adalflow
# pip install gdown
gdown https://drive.google.com/uc?id=1QnORK_1Qcjstm4_DnrbIUX_rPd-AiGEx
```

```bash
unzip deepwiki_data.zip -d ~/.adalflow
# verify: should contain 'databases' and 'wikicache'
ls ~/.adalflow
```

#### 3) Edit RAG config

Edit `alphaapollo/core/tools/rag/rag_config.yaml`:

```yaml
ports:
  rag_api: 10086
  vllm_embed: 10088
  vllm_chat: 10089

models:
  chat:
    path: "/path/to/Qwen3-8B"
    max_model_len: 32768
    gpu_memory_utilization: 0.6
  embedding:
    path: "/path/to/Qwen3-Embedding-8B"

gpu:
  cuda_visible_devices: "5"
```

#### 4) Start services

```bash
bash alphaapollo/core/tools/rag/start_rag_server.sh
```

This starts:
1. vLLM Chat (10089)
2. vLLM Embed (10088)
3. RAG API (10086)

#### 5) Run a quick test

```bash
python -m alphaapollo.core.tools.rag.rag_test
```

#### 6) Stop services

```bash
bash alphaapollo/core/tools/rag/stop_rag_server.sh
```

#### 7) View logs

```bash
tail -f alphaapollo/core/tools/rag/logs/vllm_chat.log
tail -f alphaapollo/core/tools/rag/logs/vllm_embed.log
tail -f alphaapollo/core/tools/rag/logs/rag_api.log
```

### Tool Invocation Format

```xml
<local_rag>
repo_name: sympy
query: How to solve a system of linear equations?
top_k: 5
</local_rag>
```

## Agentic Biological Orchestration

Phase 4 adds the deterministic public package `alphaapollo.core.tools.agentic` for turning a biological question into a typed, auditable, offline tool workflow. The surface composes the Phase 1 KEGG query engine, Phase 2 KGML graph artifacts, and Phase 3 omics artifacts without requiring live services in the default path.

Public names:

| Name | Purpose |
| --- | --- |
| `decompose_biology_question` | Converts a natural-language biology question into ordered KEGG, graph, omics, and literature `AgenticToolStep` objects. |
| `dispatch_specialists` | Runs local specialist callables in deterministic step order and records `step_completed` audit events. |
| `synthesize_agentic_response` | Merges ordered `SpecialistResult` summaries, evidence, warnings, provenance, and primitive artifact conflicts into one `AgenticAnswer`. |
| `orchestrate_biology_question` | Runs decomposition, dispatch, synthesis, and final audit capture in one API call. |
| `AgenticAuditTrail` | Serializes the input plan, per-step events, and final answer payload with deterministic event IDs. |

Offline constraints:

- The default literature specialist is offline-capable and uses a caller-supplied local corpus.
- No live KEGG, PubMed, RAG, or LLM service is required for the default smoke path.

Example:

```python
from alphaapollo.core.tools.agentic import orchestrate_biology_question

run = orchestrate_biology_question(
    "Which KEGG pathway hubs connect GATA1 markers to apoptosis and what omics evidence supports them?",
    context={
        "genes": ["GATA1"],
        "pathways": ["hsa04210"],
        "graph_summary": {"nodes": 2, "edges": 1},
        "deg": {"top_gene": "GATA1", "direction": "up"},
        "pathway_activity": {"hsa04210": 0.75},
        "local_corpus": [
            {"id": "local-1", "title": "GATA1 apoptosis pathway evidence", "summary": "Offline corpus hit"},
        ],
    },
)

print(run.answer.answer)
print(run.audit_trail.to_dict()["events"][-1]["event_type"])
```

The synthesized answer is deterministic text assembled from specialist summaries, evidence/artifact keys, warnings, and conflict metadata. It does not call an LLM.

## How Tools Are Called

The environment's action parsing and tool execution flow:

```mermaid
sequenceDiagram
    participant LLM as LLM Model
    participant Proj as Projection
    participant Env as Environment (step)
    participant TG as ToolGroup
    participant Tool as Tool Function

    LLM->>Proj: Raw text with <tool_name>...</tool_name>
    Proj->>Proj: Extract first valid tag, truncate after close tag
    Proj->>Env: Structured action + validity mask
    Env->>Env: _parse_action() → identify tool name & input
    Env->>TG: _execute_tool(group, name, input)
    TG->>Tool: Dispatch by name (unpack dict args)
    Tool-->>TG: {text_result, score}
    TG-->>Env: Tool result
    Env-->>LLM: <tool_response>text_result</tool_response>
```

Detailed steps:

1. The model generates text containing tool-call tags (e.g., `<python_code>...</python_code>`).
2. **Projection** (`projection.py`) extracts the first valid tool call and truncates after the closing tag.
3. The environment's `step()` method invokes `_parse_action()` to identify the tool name and input.
4. `_execute_tool()` dispatches the call to the appropriate `ToolGroup` method.
5. The tool result (text + score) is returned as part of the observation.

Tool call priority: `<answer>` (terminates) > tool tags. If both appear in the same action, the action is marked invalid.

## Adding Custom Tools

For a complete step-by-step guide on adding custom tools — including implementation, registration, projection, prompt updates, configuration, and testing — see [new-tool.md](../contribution/new-tool.md).

## Agent Client

AlphaApollo includes **two `Agent` classes** that serve as OpenAI-compatible LLM clients:

| Agent | Location | Use Case |
| --- | --- | --- |
| `core/tools/agent.py` | Tool-level | Simple inference without retry/timeout; used for tool-based verification |
| `generation/evolving/utils/agent.py` | Evolution pipeline | Full-featured: `max_retries=5`, `timeout=300s`, handles `reasoning_content` from reasoning models |

The evolution `Agent` formats reasoning models’ output as `<think>...\n</think>\n{content}`, while the tool-level `Agent` returns raw content only.

## Configuration

Tools are enabled/disabled through the environment config in YAML files:

```yaml
env:
  config:
    enable_python_code: true
    enable_local_rag: false
    python_code_timeout: 30
    rag_cfg:
      rag_base_url: "http://localhost:10086"
      chat_base_url: "http://localhost:10089/v1"
      chat_model: "Qwen/Qwen2.5-7B"
      chat_timeout: 60
```

The `InformalMathToolGroup` reads these flags at initialization and only registers enabled tools.

## Security Model

The Python Code tool enforces a security sandbox via `check_forbidden_imports()`:

| Blocked Module | Reason |
| --- | --- |
| `subprocess` | Prevents arbitrary command execution |
| `multiprocessing` | Prevents process forking |
| `threading` | Prevents thread spawning |
| `socket` | Prevents network access |
| `psutil` | Prevents system introspection |
| `resource` | Prevents resource limit manipulation |
| `ctypes` | Prevents FFI / native code execution |
| `input()` builtin | Prevents stdin blocking |

Code is executed in a temporary file via `subprocess.run()` with a configurable timeout, providing process-level isolation.

## Troubleshooting

| Symptom | Cause | Fix |
| --- | --- | --- |
| `Tool 'X' not found in group 'Y'` | Tool method name doesn’t match the XML tag | Ensure `@tool` method name equals the tag name exactly |
| `Timeout` from `python_code` | Code runs longer than `python_code_timeout` | Increase timeout in YAML config or optimize the generated code |
| `Forbidden import detected` | Code uses a blocked module | Review generated code; this is expected security behavior |
| RAG returns empty results | RAG services not running | Start services with `bash alphaapollo/core/tools/rag/start_rag_server.sh` |
| `Connection refused` on RAG | Wrong `rag_base_url` or `chat_base_url` | Verify URLs and ports in `rag_cfg` match the running services |
