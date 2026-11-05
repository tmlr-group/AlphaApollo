# Minimal Deep Research

A simple research workflow: plan the investigation, research each subquestion,
collect evidence, and write a report with source references.

The flow is intentionally fixed and sequential:

```text
Question -> brief + up to 3 research questions
         -> researcher for each question (MCP search/visit ReAct)
         -> notes + observed webpage evidence
         -> report writer -> report.md + source references
```

Researchers have independent conversation histories. Their final answers are
compact notes for the writer, rather than introducing another compression-model
call. Planning and writing use the main model without tools. Researchers reuse
`examples.basic.react_mcp.run.react`; the MCP server and goal-directed page summarizer
are shared with the MCP web-tool example.

## Benchmark results

The 2026-10-13 DeepResearchBench run attempted all 100 tasks using
`gpt-5.6-terra` for research and page summaries, with Serper search.

| Generation outcome | Tasks |
| --- | ---: |
| Completed | 90 |
| Partial, with a report | 6 |
| Error, without a report | 2 |
| Insufficient evidence, without a report | 2 |

All 96 available reports, including the six partial reports, received RACE
scores. The following values are the official evaluator's normalized scores
multiplied by 100, averaged over those **96 reports only**:

| RACE metric | Score (0–100) |
| --- | ---: |
| Overall | 50.58 |
| Comprehensiveness | 48.73 |
| Insight / depth | 51.48 |
| Instruction following | 51.22 |
| Readability | 50.91 |

The four tasks without reports were not scored; these averages are not a
complete 100-task result or an accuracy metric. **FACT has not run** because
`JINA_API_KEY` was unavailable. Citation accuracy and effective-citation counts
are therefore unavailable, not zero.

Evaluation used the [official DeepResearchBench implementation](https://github.com/Ayanami0730/deep_research_bench)
at revision `f2735b5c3636759c22f9e936c0232de8bf545b67`, with `gpt-5.5` as the RACE
judge and `gpt-5.6-luna` for article cleaning through an OpenAI-compatible
endpoint. Reports were exported verbatim with their existing source references.
This was a local evaluation, not an official leaderboard submission.

The batch used four workers, up to three sequential researchers per task,
12 turns and 10 outer tool calls per researcher, an 8,192-token initial report
output budget, and a 1,800-second per-task deadline. The experiment increased
`max_report_input_chars` to 200,000 from the example's 80,000 default. The first
task exceeded the original limit; its saved research evidence was reused to
resume writing under the increased limit. Later tasks used the increased limit
from the start. The default example configuration remains unchanged.

Local evidence is retained under `runs/deepresearch-bench-20261013/`, including
`evaluation/summary.json`, `evaluation/configuration.json`,
`evaluation/full/race/raw_results.jsonl`, and per-task reports and trajectories.
These ignored experiment artifacts are not distributed with the example.
Generation orchestration and official scoring were run by experiment-specific
scripts; the standalone runner below does not automatically batch or grade.

## Run like the other examples

From the repository root, in your Python environment:

```bash
python -m pip install -e '.[api,mcp]'

# Already-running chat-completions endpoint with structured tool-call support.
export ALPHAAPOLLO_BASE_URL=http://127.0.0.1:8000/v1
export ALPHAAPOLLO_MODEL=your-tool-capable-model
export OPENAI_API_KEY=your-model-key

export ALPHAAPOLLO_WEB_SEARCH_PROVIDER=serper
export SERPER_API_KEY=your-search-key
export ALPHAAPOLLO_WEB_ARTIFACT_DIR="$PWD/runs/research-evidence"

# The page summarizer may share the main model/server.
export ALPHAAPOLLO_SUMMARY_BASE_URL="$ALPHAAPOLLO_BASE_URL"
export ALPHAAPOLLO_SUMMARY_MODEL="$ALPHAAPOLLO_MODEL"
export ALPHAAPOLLO_SUMMARY_API_KEY="$OPENAI_API_KEY"

bash examples/basic/deep_research/run_research.sh \
  --question 'Compare SQLite and PostgreSQL for a small self-hosted application. Discuss concurrency, deployment, backups and limitations using primary sources.' \
  --output-dir runs/research-001
```

`AA_PYTHON` selects the launcher's interpreter. Alternatively:

```bash
python -m examples.basic.deep_research.run \
  --config examples/basic/deep_research/config.yaml \
  --question 'Your research question' --output-dir runs/research-002
```

The runner starts/stops the configured MCP subprocess automatically; it does
not start a model service. Use Tavily/Exa by changing the provider environment
variable and corresponding API key as described in
[the Deep Search tool setup](../deep_search/README.md#tools-and-mcp-format). The planner and writer must return
valid JSON matching their supplied schemas. A surrounding Markdown code fence
is accepted; malformed or truncated output receives one bounded retry with a
larger output budget. Both attempts are saved. Persistent failure stops the run.

This entry point is standalone, not `alphaapollo.workflows.main`.
Both research entry points use the same owned MCP lifecycle. On POSIX, server
processes and their synchronous tool workers are stopped when their runner
exits, including when an enclosing batch terminates it at its deadline.

## Files and budgets

- `run.py`: plan, serial researchers, source collection, report validation/rendering,
  CLI and resource ownership.
- `config.yaml`: maximum questions, report output length and report-input limit.
  Its `researcher_config` resolves relative to this configuration file.
- `researcher.yaml`: MCP server, search/visit tools, prompt and per-topic budgets.
- `run_research.sh`: repository-root shell launcher following other examples.

The local `researcher.yaml` configures each researcher. By default there are
at most three questions, each
with 12 model turns and 10 attempted outer tool calls. Including planner/writer,
that is at most 38 main-model requests and 30 outer tool attempts. Each search
can issue up to three provider requests, and each successful visit can call the
summary model once. Summary calls are separate from main-model turns. There are
up to two SDK retries for transient main-model errors and one retry with a
larger output budget for each truncated ReAct response. There is no automatic
replanning or whole-run wall-clock deadline.

The shared ReAct runner applies `max_observation_bytes` (65,536 by default) after
removing duplicate MCP text/structured content. Oversized results become tool
errors so the researcher can request a smaller result within its remaining
budget.

Report input is capped at 80,000 characters; exceeding it fails after preserving
research artifacts. This is not a tokenizer-based context guarantee. The model
server must support the configured context/output lengths. For smaller budgets,
create a new researcher YAML and point a new research config at it; existing
files need not be edited.

## Artifacts and outcomes

The output directory must be new and is never overwritten:

| File | Content |
| --- | --- |
| `request.json` | Question, main model name and resolved configuration values; no API keys |
| `planner.json`, `plan.json` | Raw planner output/usage and validated brief/questions |
| `research-N.jsonl` | Incrementally flushed model/MCP events for one researcher |
| `notes.json` | Research outcomes, compact notes and source IDs |
| `sources.json` | Actual visited URLs, quotes, summaries, offsets and raw evidence artifact IDs |
| `writer.json` | Raw writer output and usage |
| `report.json`, `report.md` | Validated structured report and rendered Markdown |
| `result.json` | Overall status and available result metadata |

Some files are absent if an earlier stage fails. Raw webpage artifacts live in
`ALPHAAPOLLO_WEB_ARTIFACT_DIR` and should be retained with the report.

Successful MCP `visit` results containing verified quotes or a downloaded raw
page slice, together with an evidence artifact ID, are eligible sources. Raw
page fallbacks preserve their extraction warning and do not claim to be
model-selected relevant quotes. Search snippets and model-invented links are not added to the
source catalog. The writer cites catalog IDs (`S1`, `S2`, ...); unknown IDs fail
before `report.md` is published. Rendered source links come from that catalog.
This checks reference identity, not whether every claim is entailed by its source.
Web summaries and the report remain fallible. The reader's page-slice, HTML/text,
no-JavaScript and no-OCR limitations still apply. PDF text extraction requires
`examples/basic/react_mcp/requirements-web.txt`.

- `completed`: every researcher finished with evidence and the writer produced
  a structurally valid report. This is not a correctness grade.
- `partial`: a report exists, but one or more researchers failed, exhausted their
  budget or produced no evidence. The renderer explicitly lists these gaps.
- `insufficient_evidence`: no eligible sources; no writer call or report.
- `error`: planning/writing, transport/setup or validation failed. Prior artifacts
  remain; exception classes are saved without possibly secret exception strings.

Only `completed` exits zero. A partial report is still available for inspection.
There is no interactive clarification, dynamic supervisor delegation, parallel
execution, persistent memory, resume, official benchmark grading or training.

## Data preparation

Use `alphadiana.data_preprocess.prepare_deep_research_datasets` for all three
benchmarks. It prepares local exports without downloading data or running agents.
The original `prepare_deep_research` entry point remains compatible with Bench.

### DeepResearch Bench

Source: [official repository](https://github.com/Ayanami0730/deep_research_bench).
This is the original benchmark, not DeepResearch Bench II.

```bash
python -m alphacore_cli.evaluation.data_prepare_deep_research_datasets \
  --benchmark deepresearch-bench \
  --input-path /path/to/deep_research_bench/data/prompt_data/query.jsonl \
  --reference-path /path/to/deep_research_bench/data/test_data/raw_data/reference.jsonl \
  --dataset-version local-v1 \
  --output-root data/prepared \
  --output-format jsonl
```

The existing preparer joins by ID and requires matching prompts and ID sets.
The reference article is stored privately with `answer_type=reference_report`.

### DeepResearchGym

Source: [official benchmarking repository](https://github.com/cxcscmu/deepresearch_benchmarking).
The [project website](https://www.deepresearchgym.ai/) links to this repository.
Its research queries are based on Researchy Questions; the separate agentic search
logs dataset is not a substitute for these tasks.

```bash
python -m alphacore_cli.evaluation.data_prepare_deep_research_datasets \
  --benchmark deepresearchgym \
  --input-path /path/to/deepresearch_benchmarking/queries/researchy_queries_sample_doc_click.jsonl \
  --reference-path /path/to/deepresearch_benchmarking/key_point \
  --dataset-version local-v1 \
  --output-root data/prepared \
  --output-format jsonl
```

Each query requires `<id>_aggregated.json` containing `question` and a nonempty
`key_points` array. Each point needs a unique `point_number` and nonempty
`point_content`. The reference question must exactly match the query. The array,
including upstream point metadata, is serialized as JSON in private `answer`,
with `answer_type=key_points`; it is not a reference report or exact-match answer.

Extra files in the key-point directory are ignored so an explicit query subset
can be prepared. Only consumed files are hashed. Missing files fail the build;
the preparer never silently reduces the query set. To prepare the upstream
100-query subset, use `researchy_queries_sample_doc_click_100.jsonl` explicitly.

Preparing these queries does not configure the Gym search API or its fixed corpus,
and does not reproduce the full official evaluation environment.

### DeepConsult

Source: [official repository](https://github.com/youdotcom-oss/ydc-deep-research-evals).
Retrieve the actual CSV contents with Git LFS when needed; pointer files are
rejected with an explicit error.

```bash
python -m alphacore_cli.evaluation.data_prepare_deep_research_datasets \
  --benchmark deepconsult \
  --input-path /path/to/ydc-deep-research-evals/datasets/DeepConsult/queries.csv \
  --reference-path /path/to/ydc-deep-research-evals/datasets/DeepConsult/responses_OpenAI-DeepResearch_vs_ARI_2025-05-15.csv \
  --dataset-version local-v1 \
  --output-root data/prepared \
  --output-format jsonl
```

Queries are joined to references by exact question text, including whitespace.
Both files must describe the same unique questions. The query CSV has no official
ID, so `source_record_id` is the SHA-256 of the UTF-8 query, independent of row order.
Only `baseline_answer` becomes the private `reference_report`; the published
`candidate_answer` is discarded. Reference reports are pairwise comparison
material, not factual gold answers. CSV input supports quoted commas, multiline
reports, a UTF-8 BOM, and fields up to 32 MiB (or a higher existing CSV limit).

### Output and validation

The command prints a manifest path. All three benchmarks use the repository's
existing prepared-data builder and produce one `test` split:

- Public rows contain `statement`, identity fields, and `domain=deep_research`.
- Private rows contain evaluation material and source metadata. Only public rows
  should reach the research agent.
- The manifest hashes input files, records build options, and supports integrity
  checks through the existing prepared-data reader.
- Repeating identical inputs reuses a build. Changed inputs require
  `--if-exists refresh`, or a new dataset version/output root.

Queries and reference tables accept JSONL, JSON, and Parquet; the two new adapters
also accept CSV tables. Gym key-point files retain their upstream JSON-object
format. Output accepts `jsonl`, `json`, or `parquet` (default). Parquet requires
`pip install -e '.[data]'`; JSON/JSONL and CSV reading need no new dependencies.

The grader IDs `deepresearch_bench_official`, `deepresearchgym_official`, and
`deepconsult_official` are reserved for future evaluation adapters. They are not
registered executable graders. Each build records `evaluation_status` as
`grader_not_integrated`; exact-match grading would be inappropriate. Local-export
license metadata stays `unverified`.

The current Deep Research runner takes a single `--question`; this preparer does
not add batch report generation or a training integration.


## Verification

```bash
python -m pytest -q tests/integration/examples/test_deep_research.py \
  tests/integration/examples/test_react_mcp.py tests/integration/examples/test_react_web_tools.py \
  tests/contracts/diana_compatibility/test_deep_research.py \
  tests/contracts/diana_compatibility/test_deep_research_datasets.py
```

Deep Research tests exercise the real orchestration and ReAct loop with scripted
model and MCP replies; existing MCP tests also launch the actual calculator
server. Live web/model availability requires operator credentials and is not
proven by these offline tests.
