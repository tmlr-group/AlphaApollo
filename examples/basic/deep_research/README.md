# Minimal Deep Research

A simple research workflow: plan the investigation, research each subquestion,
collect evidence, and write a report with source references. The flow is
fixed and sequential:

```text
Question -> brief + up to 3 research questions
         -> researcher for each question (MCP search/visit ReAct)
         -> notes + observed webpage evidence
         -> report writer -> report.md + source references
```

## Run

From the repository root, with an already-running chat-completions endpoint
that supports structured tool calls:

```bash
python -m pip install -e '.[api,mcp]'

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

`AA_PYTHON` selects the launcher's interpreter. Equivalent direct call:

```bash
python -m examples.basic.deep_research.run \
  --config examples/basic/deep_research/config.yaml \
  --question 'Your research question' --output-dir runs/research-002
```

- For Tavily or Exa, change the provider variable and API key as described in
  the [Deep Search setup](../deep_search/README.md#run).
- PDF text extraction requires
  `pip install -r examples/basic/react_mcp/requirements-web.txt`.
- This is a standalone entry point, not `alphaapollo.workflows.main`. The
  runner starts and stops the configured MCP subprocess; it does not start a
  model service.
- The output directory must be new and is never overwritten.

## How it works

- **Planner and writer** use the main model without tools and must return
  valid JSON matching their schemas. A surrounding Markdown code fence is
  accepted. Malformed or truncated output gets one bounded retry with a larger
  output budget; both attempts are saved; a second failure stops the run.
- **Researchers** reuse `examples.basic.react_mcp.run.react` and share the MCP
  server and goal-directed page summarizer with the
  [MCP web-tool example](../react_mcp/README.md) (`web.yaml`). Each has an independent
  conversation history, and its final answer is a compact note for the writer
  (no extra compression-model call).
- **Process lifecycle:** Deep Research and Deep Search share the same owned MCP
  lifecycle. On POSIX, server processes and their synchronous tool workers stop
  when their runner exits, including when an enclosing batch terminates it at
  its deadline.

## Files and budgets

| File | Role |
| --- | --- |
| `run.py` | Plan, serial researchers, source collection, report validation/rendering, CLI and resource ownership |
| `config.yaml` | `max_questions` (3), `report_max_tokens` (8,192), `max_report_input_chars` (80,000); `researcher_config` resolves relative to this file |
| `researcher.yaml` | MCP server, search/visit tools, prompt and per-question budgets |
| `run_research.sh` | Repository-root shell launcher |

Default budgets:

- At most three research questions, each with 12 model turns and 10 attempted
  outer tool calls. Including the planner and writer, that is at most 38
  main-model requests and 30 outer tool attempts.
- Each search can issue up to three provider requests; each successful visit
  can call the summary model once. Summary calls are separate from main-model
  turns.
- Up to two SDK retries for transient main-model errors, and one
  larger-budget retry for each truncated ReAct response.
- The shared ReAct runner applies `max_observation_bytes` (65,536 by default)
  after removing duplicate MCP text/structured content. Oversized results
  become tool errors so the researcher can ask for less within its remaining
  budget.
- Report input is capped at 80,000 characters; exceeding it fails after
  research artifacts are saved. This is not a tokenizer-based context
  guarantee; the model server must support the configured context and output
  lengths.
- No automatic replanning and no whole-run wall-clock deadline.

For different budgets, create a new researcher YAML and a new research config
that points at it; existing files need not be edited.

## Artifacts and outcomes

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
`ALPHAAPOLLO_WEB_ARTIFACT_DIR`; keep them with the report.

### Source catalog

- Eligible sources are successful MCP `visit` results with verified quotes or a
  downloaded raw page slice, plus an evidence artifact ID.
- Raw-page fallbacks keep their extraction warning and do not claim to be
  model-selected relevant quotes.
- Search snippets and model-invented links are never added.
- The writer cites catalog IDs (`S1`, `S2`, ...); unknown IDs fail before
  `report.md` is published. Rendered links come from the catalog.
- This checks reference identity, not whether each claim is entailed by its
  source. Web summaries and the report remain fallible, and the reader's
  page-slice, HTML/text, no-JavaScript and no-OCR limits apply.

### Status values

| Status | Meaning |
| --- | --- |
| `completed` | Every researcher finished with evidence and the writer produced a structurally valid report. Not a correctness grade. |
| `partial` | A report exists, but one or more researchers failed, exhausted their budget or found no evidence. The report lists these gaps. |
| `insufficient_evidence` | No eligible sources; no writer call or report. |
| `error` | Planning/writing, transport/setup or validation failed. Prior artifacts remain; exception classes are saved without possibly secret exception strings. |

Only `completed` exits zero; a partial report is still available for
inspection. There is no interactive clarification, dynamic supervisor
delegation, parallel execution, persistent memory, resume, official benchmark
grading or training.

## Benchmark results

The reported DeepResearchBench run attempted all 100 tasks using
`gpt-5.6-terra` for research and page summaries, with Serper search.

| Generation outcome | Tasks |
| --- | ---: |
| Completed | 90 |
| Partial, with a report | 6 |
| Error, without a report | 2 |
| Insufficient evidence, without a report | 2 |

All 96 available reports, including the six partial ones, received RACE
scores. Values are the official evaluator's normalized scores multiplied by
100, averaged over those **96 reports only**:

| RACE metric | Score (0–100) |
| --- | ---: |
| Overall | 50.58 |
| Comprehensiveness | 48.73 |
| Insight / depth | 51.48 |
| Instruction following | 51.22 |
| Readability | 50.91 |

- The four tasks without reports were not scored; these averages are not a
  complete 100-task result or an accuracy metric.
- **FACT was not run** because `JINA_API_KEY` was unavailable, so citation
  accuracy and effective-citation counts are unavailable, not zero.
- Evaluation used the [official DeepResearchBench implementation](https://github.com/Ayanami0730/deep_research_bench)
  at revision `f2735b5c3636759c22f9e936c0232de8bf545b67`, with `gpt-5.5` as
  the RACE judge and `gpt-5.6-luna` for article cleaning through an
  OpenAI-compatible endpoint. Reports were exported verbatim with their source
  references. This was a local evaluation, not a leaderboard submission.
- Run settings: four workers, up to three sequential researchers per task, 12
  turns and 10 outer tool calls per researcher, an 8,192-token initial report
  output budget, and a 1,800-second per-task deadline.
- The run raised `max_report_input_chars` to 200,000 (example default: 80,000).
  The first task exceeded the default; its saved research evidence was reused
  to resume writing under the higher limit. The shipped configuration is
  unchanged.
- Generation orchestration and official scoring used separate experiment
  scripts; the standalone runner does not batch or grade. The run's
  `evaluation/summary.json`, `evaluation/configuration.json`,
  `evaluation/full/race/raw_results.jsonl`, and per-task reports and
  trajectories are not distributed.

## Data preparation

AlphaDiana's `prepare_deep_research_datasets` builder prepares local exports of
all three benchmarks below without downloading data or running agents. The
`prepare_deep_research` builder still prepares DeepResearch Bench alone.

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

Queries and references are joined by ID; prompts and ID sets must match. The
reference article is stored privately with `answer_type=reference_report`.

### DeepResearchGym

Source: [official benchmarking repository](https://github.com/cxcscmu/deepresearch_benchmarking),
linked from the [project website](https://www.deepresearchgym.ai/). Its
research queries are based on Researchy Questions; the separate agentic search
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

- Each query needs `<id>_aggregated.json` with `question` and a nonempty
  `key_points` array. Each point needs a unique `point_number` and nonempty
  `point_content`. The reference question must exactly match the query.
- The array, including upstream point metadata, is stored as JSON in private
  `answer` with `answer_type=key_points`. It is not a reference report or an
  exact-match answer.
- Extra files in the key-point directory are ignored so an explicit query
  subset can be prepared; only consumed files are hashed. Missing files fail
  the build; the query set is never silently reduced. For the upstream
  100-query subset, pass `researchy_queries_sample_doc_click_100.jsonl`.
- This does not configure the Gym search API or its fixed corpus, and does not
  reproduce the full official evaluation environment.

### DeepConsult

Source: [official repository](https://github.com/youdotcom-oss/ydc-deep-research-evals).
Fetch the actual CSV contents with Git LFS; pointer files are rejected with an
explicit error.

```bash
python -m alphacore_cli.evaluation.data_prepare_deep_research_datasets \
  --benchmark deepconsult \
  --input-path /path/to/ydc-deep-research-evals/datasets/DeepConsult/queries.csv \
  --reference-path /path/to/ydc-deep-research-evals/datasets/DeepConsult/responses_OpenAI-DeepResearch_vs_ARI_2025-05-15.csv \
  --dataset-version local-v1 \
  --output-root data/prepared \
  --output-format jsonl
```

- Queries are joined to references by exact question text, including
  whitespace; both files must describe the same unique questions.
- The query CSV has no official ID, so `source_record_id` is the SHA-256 of
  the UTF-8 query, independent of row order.
- Only `baseline_answer` becomes the private `reference_report`; the published
  `candidate_answer` is discarded. Reference reports are pairwise comparison
  material, not factual gold answers.
- CSV input supports quoted commas, multiline reports, a UTF-8 BOM, and fields
  up to 32 MiB (or a higher existing CSV limit).

### Output and validation

The command prints a manifest path. Every benchmark produces one `test` split
through the shared prepared-data builder:

- Public rows contain `statement`, identity fields, and `domain=deep_research`.
- Private rows contain evaluation material and source metadata. Only public
  rows should reach the research agent.
- The manifest hashes input files, records build options, and supports
  integrity checks through the prepared-data reader.
- Identical inputs reuse a build. Changed inputs need `--if-exists refresh`, or
  a new dataset version/output root.

Formats:

- Query and reference tables: JSONL, JSON, and Parquet; DeepResearchGym and
  DeepConsult also accept CSV. Gym key-point files keep their upstream
  JSON-object format.
- Output: `jsonl`, `json`, or `parquet` (default). Parquet requires
  `pip install -e '.[data]'`; JSON/JSONL and CSV need no extra dependencies.

Grading boundary: the grader IDs `deepresearch_bench_official`,
`deepresearchgym_official`, and `deepconsult_official` are reserved for future
evaluation adapters and are not registered executable graders. Each build
records `evaluation_status` as `grader_not_integrated`; exact-match grading
would be inappropriate. Local-export license metadata stays `unverified`.

The Deep Research runner takes a single `--question`; this preparer does not
add batch report generation or a training integration.

## Verification

```bash
python -m pytest -q tests/integration/examples/test_deep_research.py \
  tests/integration/examples/test_react_mcp.py tests/integration/examples/test_react_web_tools.py \
  tests/contracts/diana_compatibility/test_deep_research.py \
  tests/contracts/diana_compatibility/test_deep_research_datasets.py
```

The Deep Research tests run the real orchestration and ReAct loop with
scripted model and MCP replies; the MCP tests also launch the real calculator
server. Live web/model availability needs operator credentials and is not
proven by these offline tests.
