# Deep Search

A minimal search-and-read agent using structured model tool calls and a real MCP
server over stdio. Deep Research reuses the same loop and tools; see its
[README](../deep_research/README.md).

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

For Tavily use `tavily` and `TAVILY_API_KEY`; for Exa use `exa` and `EXA_API_KEY`.
The runner starts and closes the MCP subprocess automatically. Server command
`python` uses the runner's interpreter. Only allowed discovered tools are exposed
to the model; only additional variables listed in `server.env_keys` are forwarded
to the server. Configure credential names there, never values. A stdio server is
not a sandbox; use trusted server commands.

The output directory must be new. `events.jsonl` records model/MCP events and
usage; `result.json` records the final answer, status, and call counts. Raw evidence
is stored in `ALPHAAPOLLO_WEB_ARTIFACT_DIR`. A successful run indicates an answer
was produced, not factual correctness. There is no persistent memory or learning.

## Tools and MCP format

Model function calls map to MCP `tools/call`, not XML tags. Discovery uses
`tools/list`; the SDK manages JSON-RPC envelopes and request IDs.

```json
{"method":"tools/call","params":{"name":"search","arguments":{"query":["first query","complementary query"]}}}
{"method":"tools/call","params":{"name":"visit","arguments":{"url":"https://example.org","goal":"Verify the publication date"}}}
```

`search` returns URLs and snippets from the configured provider. `visit` calls the
shared page reader, then summarizes a page slice for the requested goal. Results
preserve MCP `content`, `structuredContent`, and `isError` fields. Visit evidence
quotes must occur verbatim in the page slice. Summary failure returns bounded
`page_text` with `extraction_status=raw_page`; fetch failure returns `isError=true`.
Quote validation checks origin, not truth. Results retain the source URL, evidence
artifact ID, offsets, truncation, and summary usage.

The underlying `web_search` / `web_fetch` implementations live in
`alphaapollo/tool_execution/tools/web/`. Responses are bounded to 2 MB and fetches
have a 30-second deadline. Direct mode validates public destinations, TLS, and
redirects; authenticated provider requests do not follow redirects. Provider
credentials and request headers are not stored in evidence. Web content is
untrusted input.

### Limits


- Search accepts 1-3 queries, executed sequentially with up to five results each.
  A batch consumes one outer tool call but up to three provider requests.
  Partial failures are reported per query; all failures set `isError=true`.
- Visit reads one URL and at most 8,000 characters per call, then makes one summary
  model call. It returns explicit offsets; another `start_char` reads a later slice.
  Each fetch is fresh, so offsets across calls assume the page has not changed.
- The reader supports HTML/text and text-based PDFs. For PDF support, install
  `pip install -r examples/basic/react_mcp/requirements-web.txt`. PDF parsing runs in a
  child process within the fetch deadline, with limits on bytes, pages and text.
  Scanned PDFs without a text layer return `pdf_no_text`; JavaScript and OCR are
  not supported.
- The 120-second MCP timeout accommodates three 30-second searches or a fetch
  plus a 60-second summary call. The outer tool budget does not count
  summary-model calls as main-model turns; usage is retained in tool results.
- The runner removes duplicate MCP text/structured content before applying
  `max_observation_bytes` (65,536 by default). An oversized observation becomes
  a tool error the model can recover from, for example by requesting fewer
  queries. It does not end the whole run.
- This example has turn/tool
  limits and bounded tool observations, but no tokenizer-based context limit.
  Configure your model's context capacity accordingly; endpoint errors fail the run.
- There is no training, persistent memory, automatic grading or hidden gold
  answer input. `completed` means a final response, not a correct or verified answer.

### Proxy and URL exclusions


Set `ALPHAAPOLLO_WEB_PROXY_URL=http://127.0.0.1:7897` to use a trusted HTTP
proxy for search and page requests. HTTPS uses CONNECT with certificate
verification. Proxy mode delegates destination DNS and network access policy
to the proxy, while rejecting literal private IPs and localhost targets.
Use a proxy that blocks private destinations, including redirects and DNS
rebinding. Without this setting, direct requests retain public-IP validation.
Ambient `HTTP_PROXY` and `HTTPS_PROXY` variables are not used by web tools.

`ALPHAAPOLLO_WEB_BLOCKED_URL_PATTERNS` accepts a JSON list of case-insensitive
URL globs. Matching search results are excluded before the model sees them;
matching visits and redirects are refused. The GAIA batch runner sets exclusions
for known benchmark answer repositories.

## Batch runs

Run the first 10 text-only questions in a local GAIA JSONL export:

```bash
python -m examples.basic.deep_search.run_batch \
  --input-path /path/to/gaia.jsonl \
  --output-dir runs/gaia-10 \
  --limit 10 --workers 2 --attempts 2
```

The runner loads `.env`, uses the MCP search/visit configuration, and preserves
input order. Input rows need `task_id` and `Question` (or `task_question`). Rows
with `file_name` or `file_path` attachments are excluded. Reference answers and
metadata are never sent to the agent.

Each attempt has its own event journal and result. `answers.json` is updated as
tasks finish; `summary.json` reports completed and total counts. A completed task
must have a nonempty `FINAL ANSWER:` line other than `UNKNOWN`. This indicates an
answer was produced, not that it is correct; no official GAIA grading is performed.

Rerun the same command to reuse completed attempts. Increase `--attempts` to retry
unresolved tasks. Changing questions, model or configuration requires a new output
directory. The batch identity includes a digest of the effective forwarded server
environment, resolved command/interpreter and generation settings. Environment
values and credentials are not written to the manifest. This conservative check
also requires a new directory after credential rotation. Older manifests without
this runtime identity cannot be resumed by the updated runner.

Use only one batch process per output directory. A per-task timeout (default
1200 seconds) terminates the runner. Ctrl+C cancels queued tasks and retries,
stops active attempts, and preserves completed attempt files for resumption.
Incomplete attempt files remain available for diagnosis; resumption continues
with the next permitted attempt.
On POSIX, the shared process supervisor ties each runner to the batch and each
MCP server to its runner. Losing either owner stops its process group, including
during a synchronous tool call; both research entry points reuse this lifecycle.

Install dependencies with `pip install -e '.[api,mcp]'` and
`pip install -r examples/basic/react_mcp/requirements-web.txt` for PDF questions. The default configuration
uses up to 20 model turns and 18 tool calls per attempt, with one larger-budget
retry for truncated model responses. SDK retries handle transient model errors.

The batch excludes known GAIA answer repositories from search results and page
visits and tells the agent not to seek benchmark solutions. Exclusions are saved
in `batch.json`; they reduce contamination but are not a guarantee against all
public answer leakage. Review trajectories before reporting benchmark scores.

## Benchmark results


The 2026-10-11 run used `gpt-5.6-terra` for generation, page summaries, and
independent semantic judging, with Serper search and MCP `search`/`visit` tools.

| Benchmark | Evaluated scope | Correct / scored | Accuracy |
| --- | --- | ---: | ---: |
| GAIA | Local text-only validation export; no attachments | 58 / 103 | 56.31% |
| BrowseComp | Full public set | 566 / 1,266 | 44.71% |
| BrowseComp-ZH | Full public set | 167 / 289 | 57.79% |
| XBench-DS | 2505 public set | 86 / 100 | 86.00% |

All 1,758 selected tasks were scored, with no judge errors. UNKNOWN, empty answers,
and execution failures remain in the accuracy denominator. GAIA uses the official
answer-normalization rules locally; the other datasets use the saved official
judge prompts with an independent Terra judge. This judge configuration differs
from the original benchmark evaluations, so these are local baseline results,
not an official leaderboard submission. GAIA is not the full multimodal set.

Each task had one complete attempt, at most 20 model turns and 18 outer tool
calls, and a 1,200-second deadline; the batch used eight workers. The run retained
all 40 pilot outcomes, including failures, and executed 1,718 additional tasks.
The batch runner generates answers; scoring used experiment-specific scripts
and is not part of the single-question workflow.

Evidence is retained locally in `runs/terra-full-20261011/`: `accuracy.json`,
`execution_summary.json`, `manifest.json`, and per-task predictions and grades.
These ignored experiment artifacts and credential files are not distributed
with the example. See [Tools and MCP format](#tools-and-mcp-format) for the
search/visit interface.


## Data preparation

The first batch covers BrowseComp, BrowseComp-ZH, GAIA validation, and xbench
DeepSearch. Preparation reuses `alphadiana.data_preprocess.core` for validated
rows, stable identifiers, public/private files, fingerprints, manifests, and
atomic replacement. It does not install official graders or run agents.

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
local file SHA-256, not an unverified claim about a Git or Hub revision.
`--dataset-version` is a required operator label, not proof of upstream origin.
For repeatable downloads, replace GitHub `main` with a verified commit.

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

Encrypted input is the default for these three benchmarks. BrowseComp and
BrowseComp-ZH use a SHA-256-derived XOR key; xbench uses the canary bytes
directly, following the upstream decoding procedures. Malformed input fails
the build. For an already decrypted export use `--encoding plaintext`; there
is no heuristic decryption fallback. JSON/JSONL/Parquet exports retaining the
same official column names are also accepted.

Keep xbench editions separate. The downloaded public editions do not represent
the continuously refreshed private evaluation pool or its current leaderboard.

### GAIA validation

Obtain access through the [official gated dataset](https://huggingface.co/datasets/gaia-benchmark/GAIA)
and download its **2023 validation** metadata with your authorized account.
The preparer accepts the official `metadata.parquet` or JSON/JSONL exports with
`task_id`, `Question`, `Final answer`, and `file_name`. It does not fetch gated
files or treat hidden test answers as empty strings to score.

```bash
python -m alphacore_cli.evaluation.data_prepare_deep_search \
  --benchmark gaia --input-path /path/to/GAIA/2023/validation/metadata.parquet \
  --encoding plaintext --dataset-version 2023 \
  --output-root data/deep_search/prepared
```

The complete validation export retains levels, annotator metadata, and attachment
references in private `extra.source_metadata`. Attachments are **not** copied,
verified, or exposed to agents by this metadata preparer. A runnable full-GAIA
application still needs attachment staging and the relevant document/multimodal
tools. Preserve the downloaded official snapshot alongside its metadata.

For the current Web-only tools, an explicit subset is available:

```bash
python -m alphacore_cli.evaluation.data_prepare_deep_search \
  --benchmark gaia --input-path /path/to/GAIA/2023/validation/metadata.parquet \
  --encoding plaintext --gaia-subset text-only --dataset-version 2023 \
  --output-root data/deep_search/prepared
```

This writes `gaia-text-only`, filtering only on empty `file_name`. It is a
derived subset, not a full GAIA score, and no-attachment questions can still
require capabilities beyond search. Input/selected counts are retained in
private `extra.preparation`; the manifest records output split counts.

### Output and evaluation boundary

Each dataset/version contains `public/`, `private/`, and `manifest.json`.
Parquet is the default; `--output-format jsonl` or `json` is available.
Identical builds reuse output; changed input/options require a new version or
`--if-exists refresh` to replace that version atomically.

Only the question and task identity go into the public projection. Answers,
reference steps, canaries, topics, and annotator information stay in private
rows. The JSON-encoded `extra` column retains benchmark-specific metadata for
future evaluators. No train split is invented from these evaluation datasets.

Private `grader_id` values are `browsecomp_official`, `browsecomp-zh_official`,
`gaia_official`, and `xbench-ds_official`. These are **not registered evaluators**:
offline scoring cannot run until the corresponding adapters are implemented.
Plain prepared questions also omit upstream evaluation prompt wrappers; this
output alone is not an official evaluation protocol. Licenses and ownership
remain `unverified`; preparation does not grant redistribution rights.

Do not publish plaintext outputs, including the questions in `public/`.
Here `public` means visible to the agent, not suitable for Internet publication.
Upstream encrypts data to reduce search contamination. Real data lives only in
ignored `data/`; tests use synthetic fixtures.


### Sources

- [BrowseComp evaluation/decryption](https://github.com/openai/simple-evals/blob/main/browsecomp_eval.py)
- [BrowseComp-ZH](https://github.com/PALIN2018/BrowseComp-ZH)
- [XBench](https://github.com/xbench-ai/xbench-evals)

## Code map and alternative examples

| File | Responsibility |
| --- | --- |
| `examples/basic/react_mcp/run.py` | MCP discovery, ReAct loop, budgets, lifecycle |
| `examples/basic/react_mcp/web_server.py` | MCP search/visit and evidence summaries |
| `examples/basic/react_mcp/web.yaml` | Search prompt, server grants and budgets |
| `examples/basic/deep_search/run_batch.py` | Batch attempts, timeout, result reuse |
| `examples/basic/deep_search/run_search.py` | Direct executor example without MCP |
| Diana's `prepare_deep_search` builder | Benchmark data preparation through the versioned dataset-preparation catalog |

For a calculator-only MCP smoke, use the same runner with
`--config examples/basic/react_mcp/config.yaml --question 'Calculate (2 + 3) * 9.'`
and a fresh output directory. Its server exposes `add` and `multiply`.

For the direct executor variant, use the model/provider environment above:

```bash
python -m examples.basic.deep_search.run_search \
  --question 'Compare Python 3.12 and 3.13 using primary sources.' \
  --output-dir runs/search-direct-001 --max-turns 8 --max-tool-calls 6
```

That variant requires a successful search and fetch plus a nonempty final answer
for exit zero, and has no batch or resume support. The adjacent `web.yaml` uses
the native Workflow runtime with the same `web_search` / `web_fetch` tool specs
and deployment environment:

```bash
python -m alphaapollo.workflows.main --config examples/basic/deep_search/web.yaml
```

Native and external Workflow composition validate the selected provider before
model construction. Mixed web and sandbox grants share one tool-call budget;
web-only grants do not create a sandbox. External bridges forward only the
selected provider's credential.

The native YAML explicitly sets `environment.options.max_observation_stream_bytes`
to 65,536 for page evidence. Direct external runtimes can set
`runtimes.<name>.options.max_observation_stream_bytes` for their local MCP bridge;
the equivalent direct-server flag is `--max-observation-stream-bytes`. Without an
explicit setting, the existing 1,024-byte projection default remains in force.
An Environment or Runtime tool socket owns its own projection policy and rejects
a competing direct-bridge limit. Structured JSON never bypasses the selected
budget: an oversized response produces a recoverable projection error, preserving
the complete execution audit and evidence artifact references.

## Verification

```bash
python -m pytest -q tests/integration/examples/test_react_mcp.py \
  tests/integration/examples/test_react_web_tools.py tests/integration/examples/test_deep_search_runner.py \
  tests/integration/examples/test_deep_search_batch.py tests/contracts/diana_compatibility/test_deep_search.py
```

Tests use constructed model/provider responses and real local stdio transport.
They do not establish live endpoint availability or benchmark quality.
