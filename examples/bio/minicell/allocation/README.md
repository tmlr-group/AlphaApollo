# Mini_Cell allocation experiments

This runner tests whether an Agent spends a fixed STATE budget better than fixed or
greedy allocation. The Agent chooses where to buy more predicted cells; the
coordinator's frozen mapper owns the final ranking, and the Agent cannot replace
those final scores.

**Start with [the runbook](RUNBOOK.md)** for installation, input handoff, complete
execution commands, independent grading and acceptance gates. This page describes
the study contract, the CLI surfaces and their integrity guarantees.

> **Scope.** This runner implements F/G/A/T allocation. It is *not* an
> Agent-without-STATE versus Agent+STATE comparison: A already uses STATE, T adds
> analysis/database tools, and there is no Agent-only arm. For that two-arm
> comparison see [Agent versus Agent+STATE](../../agent_state_comparison/README.md).
> Tool ablation is a separate, optional study that the runbook's default flow does
> not schedule.

This is a new protocol. The historical R/S/T replay in the
[parent directory](../README.md) keeps its original prompts, `gpt-6-astra` prior,
five rounds, four candidates per round and LLM final scores. Neither that replay nor
the published [baseline operators](../baselines/README.md) change.

## Arms

| Arm | Allocation policy |
| --- | --- |
| F | Fixed: retains the scout's top five |
| G | Greedy: selects the current cumulative top five each round |
| A | Agent with the core tools and the research journal |
| T | A plus analysis and database tools |
| `A_analysis`, `A_database` | A plus only the analysis or only the database tool group (optional ablation) |

Allocation ties use canonical candidate order. Evaluation ties use the pinned native
evaluator.

## Frozen study

| Component | Contract |
| --- | --- |
| Evaluation subset | 100 frozen K562 split-1 TEST perturbations; 50 Hallmarks |
| STATE input | Retained 64 basal cells, 2,000 genes; eight target cells per independent block |
| Mapper | Existing native head: 60 TRAIN perturbations, 1,694 genes, Ridge alpha 10; no refit |
| Pairing | Three repeats map bijectively to the three retained RNG groups; the same candidate and purchase ordinal use the same block across arms |
| Scout | All 100 candidates receive one eight-cell block: 800 logical target cells |
| Append budget | Ten rounds, five distinct candidates per round, eight cells each: 400 further cells |
| Total | 1,200 logical target cells and eleven STATE calls per task; at most 88 cells per candidate |
| Final score | Frozen mapper applied to the mean of purchased, paired expression deltas; signed, higher means more activation |
| Model | Recipes use `gpt-6.1-sol` with `high` reasoning effort. Provider identity and token admission limits belong in the resolved config |
| Context | Same 1,353 measured TRAIN examples in each Agent arm; current STATE estimates and prior public round records; no historical LLM prior |
| Tool budget | At most twenty attempts per round, including plan, STATE, interpretation and rejected calls |
| Selection metric | Recall at 5% budget; top five of 100 |
| Secondary metric | Retrospective empirical Recall at 20% FDR; not a prospectively calibrated discovery guarantee |
| Ground truth | Native PerturbHD signed top-2% labels within these 100 candidates, including ties |

### Round protocol

Each Agent round uses `hypothesis_loop_v1`:

1. Record a plan.
2. Execute exactly one STATE purchase matching that plan.
3. Record an interpretation with exact observed values and the current response
   artifact ID.

A malformed five-candidate plan is rejected before it locks the round. Optional
tools remain optional; report actual calls even when the model does not use them.

## Inputs and isolation

`export-bank` verifies all 3,300 original independent prediction blocks and exports:

- a `(3, 100, 11, 1694)` tensor;
- the frozen head, axes and TRAIN prompts;
- a cell-file index.

The first six group-0 blocks must equal the retained historical bank. The eleven
entries are **independent blocks**, not eleven cumulative means.

**Capability boundary.** The coordinator can read this bank. The model receives only
tool schemas, public context, purchased evidence and artifact IDs. It receives no
shell, source paths, TEST-label reader or future-block tool. Cell analyses use the
actual purchased cell matrices, not the block-average tensor. This boundary is in the
tool interface; it is not a claim that the coordinator's operating-system account
cannot read its own files.

**Numerical parity.** The final cumulative score is also calculated directly from
cumulative expression and compared with the mean mapped block score (`atol=1e-12`,
`rtol=0`). The frozen linear head makes these paths equivalent.

**Cost accounting.** Logical STATE purchases incur no new GPU inference in replay
mode. Report logical cost and physical replay cost separately.

## YAML pipeline (recommended)

`study.yaml` and `grading.yaml` are separate executable recipes. Bind the listed
`BIO_*` variables to absolute paths and an image digest; all three runtime YAML files
use environment placeholders. The [runbook](RUNBOOK.md) shows every binding.

| Purpose | Entry from the repository root |
| --- | --- |
| Validate/prepare/check/matrix/run/transport/collect/audit | `python -m examples.bio.minicell.allocation.pipeline --config "$BIO_STUDY_CONFIG" --stage pilot <action>` |
| Independent full-matrix grading | `python -m examples.bio.minicell.allocation.grade --config examples/bio/minicell/allocation/grading.yaml --stage main` |
| Recipes | `examples/bio/minicell/allocation/{study,pilot.study,grading}.yaml` |

- The native `config.py` owns study and allocation fields. YAML rejects duplicate
  keys, unknown fields and secret bindings.
- `prepare` acquires public database evidence; later tools use offline replay.
- A single `run` can return `task_limit` or `awaiting_provider` with work still
  pending. Use the [runbook's execution loop](RUNBOOK.md#4-run-a-stage-to-completion)
  to alternate `run` and `transport` until `status: complete`, then collect and audit.
- Partial collections remain under `collection-snapshots/`; only complete collections
  receive the stable grading path.

**Token admission budgets.** Each stage has its own admission budget.

| Recipe | `planner.max_total_tokens` | Meaning |
| --- | ---: | --- |
| `study.yaml` | 2,500,000 | Bounded acceptance example; not an authorization or cost estimate for a full matrix |
| `pilot.study.yaml` | 40,000,000 | Reviewed 60-task pilot admission ceiling |

`pilot.study.yaml` uses the same Study parser/schema and differs from `study.yaml`
only in `planner.max_total_tokens`. Use a new run root and `--stage pilot`. The pilot
recipe has not been run; it does not authorize main/ablation or guarantee a
provider-side billing ceiling.

The JSON commands below still work and retain their scientific identities.

## JSON CLI

Run from a Linux repository checkout with the Bio analysis dependencies, NumPy,
pandas, PyArrow and pytest. These are source-checkout commands, not installed wheel
entry points. Use a digest-pinned analysis image built with the existing
`examples/bio/Containerfile.analysis` and the repository's tool image preparation
workflow. Retained data, checkpoints and credentials are not included here.

### Prepare and check

```bash
python -m examples.bio.minicell.allocation export-bank \
  --source "$STATE_SOURCE" --assets "$HISTORICAL_ASSETS" --output "$BANK"
python -m examples.bio.minicell.allocation select-pilot \
  --train "$TRAIN_ONLY_PARQUET" --output "$PILOT_SELECTION"
python -m examples.bio.minicell.allocation warm-cache \
  --retrieval-config "$LIVE_RETRIEVAL_CONFIG" --output "$DATABASE_PREPARATION"
python -m examples.bio.minicell.allocation configure \
  --bank "$BANK" --selection "$PILOT_SELECTION" --gmt "$HALLMARK_GMT" \
  --image "$ANALYSIS_IMAGE_DIGEST" --retrieval-config "$LIVE_RETRIEVAL_CONFIG" \
  --preparation "$DATABASE_PREPARATION" --model gpt-6.1-sol --reasoning-effort high \
  --provider "$PROVIDER_IDENTITY" --total-tokens "$TOKEN_LIMIT" \
  --request-tokens "$REQUEST_RESERVATION" --output "$CONFIG"
python -m examples.bio.minicell.allocation check \
  --config "$CONFIG" --bank "$BANK" --source "$STATE_SOURCE" \
  --pilot-selection "$PILOT_SELECTION"
```

**Resolved config.** `configure` uses the `Config` model in `config.py` to create and
validate the resolved JSON. Unknown fields fail validation.

- Required identity fields are hashes of `bank/manifest.json`, the
  [allocation template](../../../../alphaapollo/prompts/domains/bio/minicell/allocation.txt),
  the pilot-selection receipt and, when used, `cache_dir/retrieval.sqlite3`.
- `planner` requires model, provider identity, total token limit and per-request
  reservation.
- `analysis` uses the existing `AnalysisToolConfig`: digest-pinned image,
  `gene`/`cell_line` columns, `non-targeting` control and a frozen
  `PathwayEnrichmentProfile`. Intersect the hash-pinned Hallmark GMT with the
  2,000-gene universe and retain nonempty sets.
- `schema --output config.schema.json` exports the adjacent JSON Schema.
- These are experiment-local configuration fields; they do not change the shared
  component schemas or defaults.

**Model and effort.** `--reasoning-effort` accepts `medium` (the default) or `high`.
Model and effort are part of the run identity. Start a separate run when changing
either; saved provider responses from another identity cannot be resumed into it.

**Pilot selection.** The selector accepts only TRAIN rows and selects variance ranks
0, 12, 24, 36 and 49 after canonical tie ordering. On the retained TRAIN export these
are NOTCH_SIGNALING, HYPOXIA, ANDROGEN_RESPONSE, CHOLESTEROL_HOMEOSTASIS and
MYC_TARGETS_V1 (all with the `HALLMARK_` prefix). Pilot code never grades TEST.

**Database preparation.** Preparation probes each configured source and queries all
100 candidates.

- A source is admitted only when all candidate queries resolve to `matched` or
  `no_match`; `unavailable` is not evidence of no match. Record these exclusions.
- The study fixes five records per candidate and source.
- Copy the preparation's active-source list and snapshot hash into the run config
  and set retrieval mode to `replay`.
- `check` verifies complete offline coverage without modifying the snapshot.
  Runtime cache misses fail; they never trigger a live query.
- Reactome, GO and HPA are the intended sources. KEGG requires explicit license
  admission; it is not silently enabled.
- Database responses are untrusted evidence.

### Run and resume

```bash
python -m examples.bio.minicell.allocation matrix \
  --config "$CONFIG" --stage pilot --output "$TASKS"
python -m examples.bio.minicell.allocation run-batch \
  --config "$CONFIG" --bank "$BANK" --source "$STATE_SOURCE" \
  --tasks "$TASKS" --runs "$RUNS" --queue "$QUEUE" --limit 1
```

- The scheduler completes at most `--limit` new tasks per invocation and exits with
  `awaiting_provider` when a response is missing. It never starts a provider itself.
- The schedule records the resolved provider queue path. Resume and collection use
  that path, so `RUNS` and `QUEUE` can be separate directories. A different queue on
  resume is rejected.
- For a small integration check, freeze a task file containing only one
  TRAIN-selected Hallmark, repeat 0, arms A and T, with the same `config_sha256`.
- For deterministic checks use `run --arm F` or `run --arm G` with explicit
  `--phenotype`, `--repeat` and `--output`.

**Resume semantics.** Every model exchange and tool transaction has an on-disk
receipt. Resume the same command with the same inputs.

- An incomplete tool transaction fails closed for inspection of journal, ledger and
  artifacts; it is not blindly repeated.
- Completed rounds and sealed tasks are not recomputed.
- Failure receipts remain in place.

### Provider transport

Service a queue with `transport.serve_one(queue, config, send)`. The `send` callable
returns one public function call, status, actual model, provider identity and usage;
the strict receipt is checked before tool execution. `parse_stream` accepts Responses
SSE and retains public function calls/text and token usage, not hidden reasoning.

An HTTPS Responses endpoint can use this one-request CLI:

```bash
python -m examples.bio.minicell.allocation.transport \
  --config "$CONFIG" --queue "$QUEUE" --endpoint "$RESPONSES_ENDPOINT"
```

Supply `OPENAI_API_KEY` to the transport process only. Keep credentials off the
controller when using a local relay. Run the scheduler again after each saved
response.

Transport guarantees:

- Both scheduler tasks and the transport hold process locks. Queue identity binds
  the config.
- Saved responses are reused; a transfer failure does not permit another model call.
- A started request with no response reserves its stated token allowance and blocks
  retry pending inspection.
- The token limit is an admission limit, not a provider-enforced hard output cap. A
  response can exceed its reservation; its actual usage is charged.
- No automatic provider retries or hidden budget increases occur.

**Raising a stopped budget.** If the operator obtains explicit budget approval after
admission stops:

1. Retain the original config and preserve the original stop receipt.
2. Write `queue/budget-authorization.json` with `config_sha256`, `original_limit`,
   `approved_total_limit` and a nonempty `authorization` record. The transport never
   creates this record itself.
3. Resume the unchanged task. The transport uses the declared ceiling and reports it
   in `usage.json`.

This avoids relabeling completed scientific work or repeating paid requests just to
change an operational spending cap.

### Collect and grade

The generated matrices contain 60 pilot tasks, 600 main tasks and 300 new ablation
tasks. Full runs need separate compute and provider authorization. The main and
ablation phases must share the entire config identity for A/T reuse, including tool
image, database snapshot, prompts, bank, mapper, repeat mapping and provider.

```bash
python -m examples.bio.minicell.allocation collect \
  --config "$CONFIG" --runs "$RUNS" --stage main --output "$MAIN_COLLECTION"
python -m examples.bio.minicell.allocation collect \
  --config "$CONFIG" --runs "$ABLATION_RUNS" --stage ablation \
  --reuse-main "$MAIN_COLLECTION" --output "$ABLATION_COLLECTION"
python -m examples.bio.minicell.allocation grade \
  --config "$CONFIG" --collection "$MAIN_COLLECTION" \
  --evaluator "$NATIVE_EVALUATOR" --truth "$TEST_EFFECTS" --output "$GRADES"
```

**Collection** verifies episode hashes, axes and budgets and writes a collection seal.

- For direct runs without a schedule, pass `--queue "$QUEUE"` to `collect`.
- Collections retain queue paths for each stage, including reused main evidence.
  Collections using the canonical `<run_root>/<stage>/queue` layout remain readable.
- Missing/failed tasks stay visible.
- Ablation collects 300 new tasks plus 300 sealed main A/T tasks.

**Grading** rejects partial matrices, synthetic fixtures, pilot data and changed
hashes. Only this explicit command reads TEST labels; keep its output out of the
running Agent's filesystem and prompt. A started grading receipt is retained on
failure; repair collection/analysis separately rather than repeating inference.

**Reports** contain per-Hallmark/repeat metrics, equal-weight means and paired
differences with a seeded phenotype bootstrap.

- Episode `cost` records successful model tokens, tool attempts/rejections and
  failures; transport `usage.json` also charges unknown attempts. Do not sum reused
  A/T costs twice.
- Repeat seeds measure STATE sampling variation, not biological replication.
- This Mini_Cell subset has prior TEST exposure; new results remain exploratory.

## Evidence integrity and audit

- `runtime.py` fingerprints the actual source at preparation and checks it on reuse.
- `audit.py` verifies purchased STATE and analysis blobs on resume, on collection
  and before grading, including for the JSON CLI.
- Provider queues retain original SSE bytes, request and stream hashes, parsed calls
  and usage. Audits reparse streams and compare them with both queue and episode
  receipts.
- Audits preserve only content actually exposed by the provider; no private reasoning
  is reconstructed.
- Credentials and request authentication headers are not written to transcripts.
  Keep these files private; this CLI does not publish them.

Keep collection source episodes and provider queues available at their recorded
paths for grading. A summary JSON alone is not a complete evidence archive. Runs
without raw provider streams cannot satisfy the transcript audit; retain their
original validation record rather than inventing missing evidence.

## Engineering tool acceptance

`engineering_acceptance: tool_integration_v1` plus the SHA-256 of
`tool_acceptance.txt` create a distinct native config identity. This profile:

- permits only T / NOTCH_SIGNALING / repeat 0;
- adds a first-round instruction to call matrix inspection, differential expression
  and an admitted database source;
- leaves the base prompt and scientific budgets unchanged;
- is rejected by scientific collection and grading.

Tool coverage under this profile demonstrates integration, not a recall gain or
voluntary tool use. Never reuse this episode in a study matrix.

## Config field consumers

| Fields | Consumer |
| --- | --- |
| Protocol, mode, rounds, five candidates, eight cells, final owner, context/prior literals | Strict config rejects other protocols; episode and prompt implement the fixed values |
| Bank/prompt hashes, mapper tolerance, repeat map | Bank loader, episode admission, final numerical parity check |
| Pilot IDs and selection hash | Matrix generation and preflight receipt check |
| Model, reasoning, provider | Provider request and strict response receipt |
| Token limits, timeout | Serial transport admission and stream deadline |
| Analysis binding | Canonical sandbox suite and pathway profile |
| Retrieval binding, active sources, snapshot hash | Offline preflight and database tools |
| Tool attempt cap | Canonical journal plus round exchange limit |
| Bootstrap seed | Independent grader |

## Out of scope

The broader 7,200-task study across twelve dataset/context units is not implemented
by this runner. Those units still need eligible model/input manifests, budget policy,
baseline registration, licenses, source availability and an independent evaluation
contract. Mini_Cell defaults must not fill those gaps.

## Tests

```bash
python -m pytest tests/integration/examples/bio/test_minicell_allocation.py -q
```
