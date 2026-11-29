# Deep Search

A minimal search-and-read agent using structured model tool calls and a real MCP
server over stdio. [Deep Research](../deep_research/README.md) reuses the same
loop and tools.

```text
Question -> ReAct model -> MCP search / visit -> observation -> final answer
```

## Run

Run from the repository root with a chat-completions endpoint that supports
structured tool calls and `tool_choice=none`:

```bash
python -m pip install -e '.[api,mcp]'
# Optional text-based PDF support:
python -m pip install -r examples/basic/react_mcp/requirements-web.txt

export ALPHAAPOLLO_BASE_URL=http://127.0.0.1:8000/v1
export ALPHAAPOLLO_MODEL=your-tool-capable-model
export OPENAI_API_KEY=your-model-key
export ALPHAAPOLLO_SUMMARY_BASE_URL="$ALPHAAPOLLO_BASE_URL"
export ALPHAAPOLLO_SUMMARY_MODEL="$ALPHAAPOLLO_MODEL"
export ALPHAAPOLLO_SUMMARY_API_KEY="$OPENAI_API_KEY"
export ALPHAAPOLLO_WEB_SEARCH_PROVIDER=serper
export SERPER_API_KEY=your-search-key
export ALPHAAPOLLO_WEB_ARTIFACT_DIR="$PWD/runs/web-evidence"

python -m examples.basic.react_mcp.run \
  --config examples/basic/react_mcp/web.yaml \
  --question 'Find and compare the primary sources for your research question.' \
  --output-dir runs/search-001
```

- Search providers: `serper` + `SERPER_API_KEY`, `tavily` + `TAVILY_API_KEY`,
  or `exa` + `EXA_API_KEY`.
- The output directory must be new.

| Output | Contents |
| --- | --- |
| `events.jsonl` | Model and MCP events, usage |
| `result.json` | Final answer, status, call counts |
| `$ALPHAAPOLLO_WEB_ARTIFACT_DIR` | Raw page evidence |

A successful run means an answer was produced, not that it is factually
correct. There is no training, persistent memory, automatic grading, or hidden
gold-answer input.

### MCP server handling

- The runner starts and closes the MCP subprocess automatically; server
  command `python` uses the runner's interpreter.
- Only allowed discovered tools are exposed to the model.
- Only the extra variables listed in `server.env_keys` are forwarded to the
  server. List credential names there, never values.
- A stdio server is not a sandbox; use trusted server commands.

## Tools and MCP format

Model function calls map to MCP `tools/call`, not XML tags. Discovery uses
`tools/list`; the SDK manages JSON-RPC envelopes and request IDs.

```json
{"method":"tools/call","params":{"name":"search","arguments":{"query":["first query","complementary query"]}}}
{"method":"tools/call","params":{"name":"visit","arguments":{"url":"https://example.org","goal":"Verify the publication date"}}}
```

- `search` returns URLs and snippets from the configured provider.
- `visit` calls the shared page reader, then summarizes a page slice for the
  requested goal. Evidence quotes must occur verbatim in the page slice; this
  checks origin, not truth.
- On summary failure, `visit` returns bounded `page_text` with
  `extraction_status=raw_page`. On fetch failure it returns `isError=true`.
- Results preserve MCP `content`, `structuredContent`, and `isError`, plus the
  source URL, evidence artifact ID, offsets, truncation, and summary usage.

The underlying `web_search` / `web_fetch` implementations live in
`alphaapollo/tool_execution/tools/web/`:

- Responses are bounded to 2 MB; fetches have a 30-second deadline.
- Direct mode validates public destinations, TLS, and redirects.
  Authenticated provider requests do not follow redirects.
- Provider credentials and request headers are not stored in evidence.
- Web content is untrusted input.

### Limits

- **Search** accepts 1-3 queries, run sequentially with up to five results
  each. A batch is one outer tool call but up to three provider requests.
  Partial failures are reported per query; if all fail, `isError=true`.
- **Visit** reads one URL and at most 8,000 characters per call, then makes one
  summary-model call. It returns explicit offsets; pass another `start_char`
  to read a later slice. Each fetch is fresh, so offsets across calls assume
  the page has not changed.
- **Formats:** HTML/text and text-based PDFs (PDFs need
  `requirements-web.txt`). PDF parsing runs in a child process within the fetch
  deadline, with limits on bytes, pages, and text. Scanned PDFs without a text
  layer return `pdf_no_text`. JavaScript and OCR are not supported.
- **MCP timeout:** 120 seconds, enough for three 30-second searches or a fetch
  plus a 60-second summary call. Summary-model calls do not count as main-model
  turns; their usage is kept in tool results.
- **Observation size:** the runner removes duplicate MCP text/structured
  content, then applies `max_observation_bytes` (65,536 by default). An
  oversized observation becomes a recoverable tool error (for example, the
  model can request fewer queries); it does not end the run.
- **Context:** there are turn/tool limits and bounded observations, but no
  tokenizer-based context limit. Size the model's context accordingly;
  endpoint errors fail the run.

### Proxy and URL exclusions

- `ALPHAAPOLLO_WEB_PROXY_URL=http://127.0.0.1:7897` routes search and page
  requests through a trusted HTTP proxy. HTTPS uses CONNECT with certificate
  verification. The proxy then owns destination DNS and network policy;
  literal private IPs and localhost targets are still rejected. Use a proxy
  that blocks private destinations, including redirects and DNS rebinding.
- Without that setting, direct requests keep public-IP validation. Ambient
  `HTTP_PROXY` / `HTTPS_PROXY` are ignored by web tools.
- `ALPHAAPOLLO_WEB_BLOCKED_URL_PATTERNS` takes a JSON list of case-insensitive
  URL globs. Matching search results are removed before the model sees them;
  matching visits and redirects are refused.

## Batch runs

Run the first 10 text-only questions in a local GAIA JSONL export:

```bash
python -m examples.basic.deep_search.run_batch \
  --input-path /path/to/gaia.jsonl \
  --output-dir runs/gaia-10 \
  --limit 10 --workers 2 --attempts 2
```

Other flags: `--config` (default `examples/basic/react_mcp/web.yaml`),
`--env-file` (default `.env`), and `--timeout` (per task, default 1,200 s).

**Inputs.** Rows need `task_id` and `Question` (or `task_question`). Rows with
`file_name` or `file_path` attachments are excluded. Input order is preserved;
reference answers and metadata are never sent to the agent.

**Budget.** The default configuration allows 20 model turns and 18 tool calls
per attempt, with one larger-budget retry for truncated model responses. SDK
retries handle transient model errors.

**Outputs.** Each attempt has its own event journal and result. `answers.json`
is updated as tasks finish; `summary.json` reports completed and total counts.
A task is completed when it has a nonempty `FINAL ANSWER:` line other than
`UNKNOWN`. That means an answer was produced, not that it is correct; no
official GAIA grading is performed.

**Resume and retry.**

- Rerun the same command to reuse completed attempts; raise `--attempts` to
  retry unresolved tasks. Resumption continues with the next permitted attempt.
- Changing questions, model, or configuration requires a new output directory.
  The batch identity includes a digest of the forwarded server environment,
  the resolved command/interpreter, and generation settings, so credential
  rotation also requires a new directory. Environment values and credentials
  are not written to the manifest. Manifests without this identity cannot be
  resumed.
- Use only one batch process per output directory.

**Stopping.**

- The per-task timeout terminates that task's runner.
- Ctrl+C cancels queued tasks and retries, stops active attempts, and keeps
  completed attempt files for resumption. Incomplete attempt files stay for
  diagnosis.
- On POSIX, a shared process supervisor ties each runner to the batch and each
  MCP server to its runner. Losing either owner stops its process group, even
  during a synchronous tool call. Deep Research reuses this lifecycle.

**Contamination.** The batch excludes known GAIA answer repositories from
search results and page visits, and tells the agent not to seek benchmark
solutions. Exclusions are saved in `batch.json`. They reduce contamination but
do not guarantee against all public answer leakage; review trajectories before
reporting benchmark scores.

## Benchmark results

The reported run used `gpt-5.6-terra` for generation, page summaries, and
independent semantic judging, with Serper search and the MCP `search`/`visit`
tools.

| Benchmark | Evaluated scope | Correct / scored | Accuracy |
| --- | --- | ---: | ---: |
| GAIA | Local text-only validation export; no attachments | 58 / 103 | 56.31% |
| BrowseComp | Full public set | 566 / 1,266 | 44.71% |
| BrowseComp-ZH | Full public set | 167 / 289 | 57.79% |
| XBench-DS | 2505 public set | 86 / 100 | 86.00% |

- **Setup:** one complete attempt per task, at most 20 model turns and 18 outer
  tool calls, a 1,200-second deadline, eight workers. All 1,758 selected tasks
  were scored (40 from an initial pilot, kept including failures, plus 1,718
  more), with no judge errors.
- **Scoring:** UNKNOWN, empty answers, and execution failures stay in the
  denominator. GAIA uses the official answer-normalization rules locally; the
  others use the saved official judge prompts with an independent judge model.
  This differs from the original benchmark evaluations, so these are local
  baselines, not leaderboard submissions. GAIA is not the full multimodal set.
- **Artifacts:** the batch runner generates answers; scoring used separate
  experiment scripts that are not part of this example. The run's
  `accuracy.json`, `execution_summary.json`, `manifest.json`, and per-task
  predictions and grades are not distributed.

## Data preparation

Preparation supports BrowseComp, BrowseComp-ZH, GAIA validation, and xbench
DeepSearch. It reuses `alphadiana.data_preprocess.core` for validated rows,
stable identifiers, public/private files, fingerprints, manifests, and atomic
replacement. It does not install official graders or run agents.

```bash
python -m pip install -e . -r examples/basic/deep_search/requirements-data.txt
mkdir -p data/deep_search/raw
```

### Public encrypted sources

Download the official files into the ignored `data/` directory:

```bash
curl -fL https://openaipublic.blob.core.windows.net/simple-evals/browse_comp_test_set.csv \
  -o data/deep_search/raw/browsecomp.csv
curl -fL https://raw.githubusercontent.com/PALIN2018/BrowseComp-ZH/main/data/browsecomp-zh-encrypted.xlsx \
  -o data/deep_search/raw/browsecomp-zh.xlsx
curl -fL https://raw.githubusercontent.com/xbench-ai/xbench-evals/main/data/DeepSearch-2505.csv \
  -o data/deep_search/raw/xbench-ds-2505.csv
curl -fL https://raw.githubusercontent.com/xbench-ai/xbench-evals/main/data/DeepSearch-2510.csv \
  -o data/deep_search/raw/xbench-ds-2510.csv
```

These URLs can change. Preserve the downloaded bytes: each build records the
local file SHA-256, not an unverified Git or Hub revision. `--dataset-version`
is a required operator label, not proof of upstream origin. For repeatable
downloads, replace GitHub `main` with a verified commit.

```bash
python -m alphacore_cli.evaluation.data_prepare_deep_search \
  --benchmark browsecomp --input-path data/deep_search/raw/browsecomp.csv \
  --dataset-version local-v1 --output-root data/deep_search/prepared
python -m alphacore_cli.evaluation.data_prepare_deep_search \
  --benchmark browsecomp-zh --input-path data/deep_search/raw/browsecomp-zh.xlsx \
  --dataset-version local-v1 --output-root data/deep_search/prepared
python -m alphacore_cli.evaluation.data_prepare_deep_search \
  --benchmark xbench-ds --input-path data/deep_search/raw/xbench-ds-2505.csv \
  --dataset-version 2505 --output-root data/deep_search/prepared
python -m alphacore_cli.evaluation.data_prepare_deep_search \
  --benchmark xbench-ds --input-path data/deep_search/raw/xbench-ds-2510.csv \
  --dataset-version 2510 --output-root data/deep_search/prepared
```

- Encrypted input is the default for these three benchmarks. BrowseComp and
  BrowseComp-ZH use a SHA-256-derived XOR key; xbench uses the canary bytes
  directly, following the upstream decoding procedures. Malformed input fails
  the build.
- For an already decrypted export use `--encoding plaintext`; there is no
  heuristic decryption fallback. JSON/JSONL/Parquet exports with the same
  official column names are also accepted.
- Keep xbench editions separate. The public editions do not represent the
  continuously refreshed private evaluation pool or its current leaderboard.

### GAIA validation

Obtain access through the [official gated dataset](https://huggingface.co/datasets/gaia-benchmark/GAIA)
and download its **2023 validation** metadata with your authorized account.
The preparer accepts the official `metadata.parquet` or JSON/JSONL exports with
`task_id`, `Question`, `Final answer`, and `file_name`. It does not fetch gated
files or score hidden test answers as empty strings.

```bash
python -m alphacore_cli.evaluation.data_prepare_deep_search \
  --benchmark gaia --input-path /path/to/GAIA/2023/validation/metadata.parquet \
  --encoding plaintext --dataset-version 2023 \
  --output-root data/deep_search/prepared
```

The full validation export keeps levels, annotator metadata, and attachment
references in private `extra.source_metadata`. Attachments are **not** copied,
verified, or exposed to agents. A runnable full-GAIA application still needs
attachment staging and document/multimodal tools. Preserve the downloaded
official snapshot alongside its metadata.

For the current web-only tools, add `--gaia-subset text-only`:

```bash
python -m alphacore_cli.evaluation.data_prepare_deep_search \
  --benchmark gaia --input-path /path/to/GAIA/2023/validation/metadata.parquet \
  --encoding plaintext --gaia-subset text-only --dataset-version 2023 \
  --output-root data/deep_search/prepared
```

This writes `gaia-text-only`, filtering only on empty `file_name`. It is a
derived subset, not a full GAIA score; no-attachment questions can still need
capabilities beyond search. Input/selected counts are kept in private
`extra.preparation`; the manifest records output split counts.

### Output and evaluation boundary

- **Layout:** each dataset/version contains `public/`, `private/`, and
  `manifest.json`. Parquet is the default; `--output-format jsonl` or `json`
  is available.
- **Rebuilds:** identical builds reuse output. Changed input or options need a
  new version, or `--if-exists refresh` to replace that version atomically.
- **Public vs private:** only the question and task identity go into the public
  projection. Answers, reference steps, canaries, topics, and annotator
  information stay in private rows. The JSON-encoded `extra` column keeps
  benchmark-specific metadata for future evaluators. No train split is
  invented from these evaluation datasets.
- **Graders:** private `grader_id` values are `browsecomp_official`,
  `browsecomp-zh_official`, `gaia_official`, and `xbench-ds_official`. These
  are **not registered evaluators**; offline scoring cannot run until the
  adapters exist. Prepared questions also omit upstream evaluation prompt
  wrappers, so this output alone is not an official evaluation protocol.
- **Licensing:** licenses and ownership remain `unverified`; preparation does
  not grant redistribution rights.
- **Do not publish plaintext outputs**, including the questions in `public/`.
  Here `public` means visible to the agent, not suitable for Internet
  publication; upstream encrypts data to reduce search contamination. Real data
  lives only in ignored `data/`; tests use synthetic fixtures.

Sources:

- [BrowseComp evaluation/decryption](https://github.com/openai/simple-evals/blob/main/browsecomp_eval.py)
- [BrowseComp-ZH](https://github.com/PALIN2018/BrowseComp-ZH)
- [XBench](https://github.com/xbench-ai/xbench-evals)

## Alternative entry points

**Calculator-only MCP smoke.** Same runner with
`--config examples/basic/react_mcp/config.yaml --question 'Calculate (2 + 3) * 9.'`
and a fresh output directory. The server exposes `add` and `multiply`.

**Direct executor without MCP.** Uses the model/provider environment above:

```bash
python -m examples.basic.deep_search.run_search \
  --question 'Compare Python 3.12 and 3.13 using primary sources.' \
  --output-dir runs/search-direct-001 --max-turns 8 --max-tool-calls 6
```

It exits zero only after a successful search and fetch plus a nonempty final
answer, and has no batch or resume support.

**Native Workflow runtime.** `deep_search/web.yaml` uses the same
`web_search` / `web_fetch` tool specs and deployment environment:

```bash
python -m alphaapollo.workflows.main --config examples/basic/deep_search/web.yaml
```

- Native and external Workflow composition validate the selected provider
  before model construction. External bridges forward only that provider's
  credential.
- Mixed web and sandbox grants share one tool-call budget; web-only grants do
  not create a sandbox.
- Observation budget: this YAML sets
  `environment.options.max_observation_stream_bytes: 65536` for page evidence.
  Direct external runtimes can set
  `runtimes.<name>.options.max_observation_stream_bytes` for their local MCP
  bridge (direct-server flag: `--max-observation-stream-bytes`). Without an
  explicit setting the 1,024-byte projection default applies.
- An Environment or Runtime tool socket owns its own projection policy and
  rejects a competing direct-bridge limit. Structured JSON never bypasses the
  budget: an oversized response yields a recoverable projection error and
  keeps the full execution audit and evidence artifact references.

## Code map

| File | Responsibility |
| --- | --- |
| `examples/basic/react_mcp/run.py` | MCP discovery, ReAct loop, budgets, lifecycle |
| `examples/basic/react_mcp/web_server.py` | MCP search/visit and evidence summaries |
| `examples/basic/react_mcp/web.yaml` | Search prompt, server grants and budgets |
| `examples/basic/deep_search/run_batch.py` | Batch attempts, timeout, result reuse |
| `examples/basic/deep_search/run_search.py` | Direct executor example without MCP |
| `alphacore_cli.evaluation.data_prepare_deep_search` | Data preparation CLI over AlphaDiana's `prepare_deep_search` builder |

## Verification

```bash
python -m pytest -q tests/integration/examples/test_react_mcp.py \
  tests/integration/examples/test_react_web_tools.py tests/integration/examples/test_deep_search_runner.py \
  tests/integration/examples/test_deep_search_batch.py tests/contracts/diana_compatibility/test_deep_search.py
```

Tests use constructed model/provider responses and real local stdio transport.
They do not establish live endpoint availability or benchmark quality.
