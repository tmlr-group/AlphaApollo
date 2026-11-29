# Agent versus Agent+STATE: API experiment instructions

This runner compares two methods on complete official PerturbHD tasks. The model
chooses tools and returns every candidate's final score. A separate protected
grader evaluates both methods after all predictions are locked.

The LLM uses a configurable OpenAI-compatible Chat Completions API. STATE runs
locally through its reviewed GPU/Podman binding. An LLM API key does not supply STATE compute or data assets.

The runtime can optionally keep a frozen model resident with `state_execution.mode`
set to `resident` or `resident_graph`. See [resident STATE execution](../../../docs/guides/bio/perturbhd-and-state.md#resident-state-execution)
for image binding, memory guards, exact-prediction checks and the engineering benchmark.
Several cell/model workers can share a GPU; their inference calls are serialized
by the existing per-GPU lock. The scientific recipe and one active STATE operation
per GPU remain unchanged. Each additional worker must pass memory admission while
the previously loaded models remain resident.
The older Mini_Cell allocation CLI uses a different recipe and protocol.

## 1. Choose the experiment

| Setting | `k562.yaml` | `four_cells.yaml` |
| --- | --- | --- |
| Cells | K562 | K562, RPE1, HepG2, Jurkat |
| Official split | 1 | 1 per cell |
| Hallmarks | All frozen 50 | All frozen 50 per cell |
| Candidates | Complete frozen index | Complete frozen index per cell |
| Methods | Agent, Agent+STATE | Agent, Agent+STATE |
| Episodes | 100 | 400 |
| Episode / request token ceilings | 120,000 / 60,000 | Same |
| Output token ceiling / LLM requests | 16,384 / 51 | Same |
| Agent tool attempts | 50, counting failure/rejection/cache hits | Same |
| STATE inference calls per STATE episode | One scout + at most ten appends | Same |
| Append size | At most five candidates, 64 cells each | Same |
| Basal / per-call controls | 64 / 64 | Same |
| Execution | Four episode workers; four LLM requests; one active STATE call per GPU | Same |

Keep official splits and full candidate axes. Each episode is one cell, Hallmark,
method and computation seed. Split selection does not randomly partition cells,
sgRNAs or replicates. Training and readout refitting are disabled.

Both methods share seven tools: `artifact_get`, `bio_database_retrieve`,
`response_matrix_inspect`, `feature_lookup`, `anndata_qc`,
`differential_expression`, and `pathway_enrich`. Agent+STATE additionally exposes
`state_predict`, `response_analyze`, and `effect_to_hit_rank`.

The scout is coordinator input. It consumes one STATE call, separately from
the 50 Agent tool attempts. Each append consumes one STATE call and one attempt.
The target-cell cap is `64*S+3200`, where S is the STATE-supported candidate count.
Analysis tools read existing predictions without requesting new STATE cells.

Partial STATE coverage retains a warning, ordered supported/unsupported lists,
the generic eligibility report and the `allow-partial-with-warning-v1` policy in
preflight/episode records. Scout, appends and STATE ranking use supported
candidates; both methods return and grade the complete frozen index. Unsupported
candidates may use shared TRAIN/database evidence and have no implied STATE
score. Context, split-leakage, input, projection, license and saved-readout checks
still apply.

The formal recipe requires a saved Diana readout decision (see AlphaDiana's bio-state readout precheck documentation).
Configuration, STATE budgets and grading use 64-cell quanta, recipe version 3 and
preflight/prediction lock version 2. Older recipes and locks require explicit
migration and new evidence; scientific execution requires a reviewed plan and
matching assets, not a relabeled version field.

One model reply may request several independent tools. Backends execute them
serially, counting each attempt. Dependent tools use IDs returned in earlier
replies. Token admission reserves a final answer before continued exploration.

## 2. Install on a compute host

Check out the reviewed PR revision with this directory present. The engineering test used Python 3.12 (any interpreter allowed by `requires-python` works).
The following host data versions were exercised in the engineering test:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]' \
  anndata==0.13.4 numpy==2.5.3 scipy==1.18.1 pyyaml
export PYTHON=python
export PYTHONPATH="$(pwd -P)"
comparison_dir="$(pwd -P)/examples/bio/agent_state_comparison"
```

Check the offline contracts before connecting the API:

```bash
"$PYTHON" -m unittest discover \
  -s examples/bio/agent_state_comparison -p test_experiments.py -q
```

The operator also needs rootless Podman with NVIDIA CDI, sufficient GPU memory,
and the locally available digest-pinned STATE and analysis images. STATE's
container supplies its own runtime. The analysis Containerfile bounds numerical
thread pools for the fixed sandbox resource limits.

On DAAI, first confirm the node role. Run installation, Python, data preparation
and inference only within a Slurm compute allocation.

## 3. Obtain and bind assets

The study owner provides these inputs. Source checkout alone cannot reconstruct
them or establish model eligibility.

| Binding | Required content |
| --- | --- |
| `freeze_root` | Complete canonical Ready freeze, public tasks/splits and grader bindings |
| `bindings_root`, `review_inventory` | Reviewed model bindings; no official TEST training overlap; explicit candidate support |
| Per-cell `basal` | 64 same-context non-targeting controls on the reviewed expression axis |
| Per-cell `readout` | Existing TRAIN-only frozen projection for every Hallmark, with reviewed digest |
| Per-cell `train_examples` | Public TRAIN perturbation/mean_diff examples for every Hallmark |
| Per-cell `train_prediction` | Released STATE TRAIN responses and controls, shared across methods |
| Per-cell `analysis` | Fixed image digest, metadata columns, control label and gene-set profile |
| Per-cell `precheck_spec` | Diana v2 specification plus an independent approved `reference_path` |
| Per-cell `precheck_decision` | Saved Ready decision plus its producer-written `decision.reference.json` |
| `database_snapshot` | Seven-source exact-query SQLite replay cache and its hashes |
| `evaluator_ledger_root` | Shared persistent protected TEST ledger |

Copy the chosen experiment recipe, `runtime.example.yaml` and
`unit_assets.example.yaml` into a new operator directory. Set `agent.model` to the
provider's actual tool-capable model ID. Replace API, asset and digest placeholders.
Paths resolve relative to the YAML file that contains them. The example model IDs
do not establish eligibility. A failing model must be replaced by an eligible
binding, preserving truthful training membership and the official split.

```bash
operator_root='/absolute/path/to/new-operator-directory'
mkdir "$operator_root"
cp "$comparison_dir/k562.yaml" "$operator_root/experiment.yaml" # Or four_cells.yaml
cp "$comparison_dir/runtime.example.yaml" "$operator_root/runtime.yaml"
cp "$comparison_dir/unit_assets.example.yaml" "$operator_root/unit_assets.yaml"
```

If the existing head needs JSON export, use `export_readout.py --help`. Export
preserves the fitted head algebraically; its projection must still be reviewed.
`analysis.example.yaml` documents the gene-set profile. Analysis uses retained DE
rows: `top_n<=5` bounds both output and the upstream evidence available to enrichment.
The original frozen Hallmark phenotype and hit labels remain owned by the benchmark.

For data preparation, the official split importer is:

```bash
bash "$comparison_dir/prepare_splits.sh" \
  /path/to/pinned-official-archive.zip /path/to/new-split-output
```

A split manifest is not a Ready freeze. Data owners complete the canonical
conform/build/freeze pipeline and supply the resulting Ready assets.

## 4. Prepare public database evidence

Required sources are PubMed, Open Targets, STRING, UniProt, Reactome, GO and HPA.
KEGG is disabled. An existing verified snapshot can be supplied instead.

```bash
"$PYTHON" "$comparison_dir/prepare_database.py" \
  --config "$operator_root/experiment.yaml" \
  --freeze-root /path/to/ready-freeze \
  --out "$operator_root/database"
```

Success writes `snapshot.yaml` and `acceptance.json` with `status=snapshot_ready`.
Bind the real snapshot path and file digest in runtime.yaml. Preparation uses
public network APIs; episode execution uses frozen replay with no live fallback.
Both methods use the same evidence. A missing required source blocks preparation.

Database responses include PubMed abstracts, UniProt functions and locations,
STRING partner protein context, Reactome mechanisms and participants, and HPA
field definitions. Partial context and transport failures retain explicit status
and error details. Automatic follow-up HTTP queries use the same cache and rate
limits; the complete chain is one Agent tool attempt.

Prepare the snapshot with this code revision so its replay cache includes the
follow-up responses. Verify the abstract/context status fields before freezing it.
The paired recipes select seven sources. The separate academic Gene Discovery
preset also enables KEGG; its pathway names use the shared human pathway list.

## 5. Configure the API and check the experiment

Configure the API base and key variable in `runtime.yaml`:

```yaml
api_base: https://your-provider.example/v1 # Replace with the actual API base.
api_key_env: LLM_API_KEY
```

Configure the model in your copied `experiment.yaml`:

```yaml
agent:
  model: REPLACE_WITH_MODEL_ID
  output_token_field: max_tokens # Or max_completion_tokens, if required.
  request_options: {} # Optional provider-supported parameters only.
  # Keep the remaining budget and experiment settings from the copied recipe.
```

The runner appends `/chat/completions`, preserving prefixes such as `/v1`.
The API must support function tool calls, `tool_choice=auto/none`, non-streaming
responses and `usage.total_tokens`. Other API protocols require a compatible gateway.
The runner sends no default thinking or reasoning-effort fields. If needed, place
supported fields such as `reasoning_effort` or `thinking` in `agent.request_options`.
These options cannot override model, messages, tools, response count or token limits.
Recipes use `schema_version: 2`; the old `agent.reasoning_effort` field has moved to
`agent.request_options`. Both methods use the same provider, model and options.
Their hashes are bound before grading. Provider changes require a new experiment.
Only the historical DeepSeek engineering run has been tested against a live API;
provider configuration and request forwarding are covered by offline regressions.

```bash
bash "$comparison_dir/run.sh" summary "$operator_root/experiment.yaml"
bash "$comparison_dir/run.sh" preflight \
  "$operator_root/experiment.yaml" "$operator_root/runtime.yaml" \
  "$operator_root/preflight"
```

Summary should report 100 episodes, 50 tools and 11 STATE calls per STATE episode.
Preflight validates Ready identity, model eligibility, readout, shared TRAIN
inputs, exact database queries and grader bindings. It does not call the LLM,
the protected grader. Native mode does not start STATE; resident modes load and
verify all configured workers, then close them without running prediction calls.
Require exit 0 and `status=preflight_passed`.
Saved-readout admission completes before resident workers start. Ordinary runs
and `--preflight` use the same read-only check without computing the held-out
metric; `preflight_passed` additionally requires completed worker attestation.
An already consumed TEST scope blocks preflight and inference before paid calls.
Preflight does not reserve TEST; grading retains the atomic claim.

## 6. Run inference

```bash
read -rsp 'LLM API key: ' LLM_API_KEY
export LLM_API_KEY
bash "$comparison_dir/run.sh" infer \
  "$operator_root/experiment.yaml" "$operator_root/runtime.yaml" \
  "$operator_root/inference"
```

The inference directory must be new and separate from preflight. API credentials
are read from the environment; this runner does not load `.env`. HTTP
authentication headers are excluded from stored requests. Model inputs contain
public TRAIN evidence, tool results and purchased prediction summaries.

Success writes `predictions.lock.json` with `status=complete`. Failed episodes
retain partial trajectories and receipts. The runner cancels queued work after
a failure and records outcomes of already-active work. It does not automatically
resume or retry uncertain API requests.

## 7. Retain every trajectory

Logging is automatic for every episode. No trace flag is required.

```text
inference/
  preflight.json
  predictions.lock.json              # complete studies only
  episodes/<episode-digest>/
    identity.json
    model-input.json                  # initial messages and tool schemas
    messages.json                     # latest complete conversation prefix
    request-0.json ...                # exact outgoing JSON; no auth headers
    api-0.raw ...                     # received body before JSON parsing
    api-0.json ...                    # parsed provider response and usage
    tool-1.json ...                   # call, raw local result, API observation, timing
    scout.json                       # STATE episode; started/completed/failed
    state-budget.json                # STATE episode purchase ledger
    artifacts/                       # content-addressed evidence, including local H5AD
    inflight.json                    # pending/settled request and token reservation
    scores.json                      # complete final candidate scores
    receipt.json                     # status, budgets, timing and hashes
```

Provider responses retain returned `reasoning_content` and tool calls. Tool
records link to the zero-based request turn and provider call ID. `messages.json`
also contains the budget-ending user instruction and final assistant reply.
Rejected calls are recorded. An interrupted tool can retain `state=started`.
Malformed candidate IDs return a counted error observation so the model can correct them.

An API timeout leaves its request and unknown reservation, but no response was
received to save. A fully received malformed body remains in `api-N.raw`.
Transport failure does not establish final provider billing. Preserve receipts
and the complete run tree, including failed runs and artifact stores. Large
expression artifacts and trajectories belong in experiment storage, not Git.

## 8. Grade and accept

Grading uses the locked readout snapshots and original specifications/evidence,
without reading mutable producer decisions or reevaluating the mapper/metric.
Retain the producer's published decision reference and complete `evidence/`
archive; grading compares the captured decision against that independent approval
and checks the evaluated evidence. Apollo also compares the actual runtime mapper
values against the evaluated mapper before inference starts.
Missing or altered evidence invalidates grading rather than producing a zero
score. Protected evaluator failures retain their consumed TEST claim.

Only grade after all episode receipts are completed and predictions are locked.
Use the same source revision, configurations, prompt, schemas, assets and TEST
ledger as inference.

```bash
bash "$comparison_dir/run.sh" grade \
  "$operator_root/experiment.yaml" "$operator_root/runtime.yaml" \
  "$operator_root/inference" "$operator_root/grade"
```

Grade verifies all predictions before claiming protected TEST scope. K562 consumes
one claim; four cells consume four. Do not replace/delete the ledger for regrading.
Outputs are `<cell>.json` and `acceptance.json`, containing both methods' metrics,
canonical receipts, macro means and paired differences.

Acceptance requires:

- All 100/400 episodes complete; every frozen Hallmark/candidate is covered.
- Final scores are finite. Episode tokens/requests/attempts obey the recipe.
- Agent-only has zero STATE purchases; STATE episodes obey the purchase/cell caps.
- Stored request/response pairs and tool IDs reproduce the conversation and
  include returned reasoning, errors, exact observations and final scores.
- `predictions.lock.json` is complete; grade `acceptance.json` has `status=graded`
  and one/four protected receipts.
- Report Recall@5% budget and Recall@20% FDR, per cell, macro means and paired
  Agent+STATE minus Agent differences. Completion does not require a positive gain.

For four cells, substitute `four_cells.yaml` throughout and fill all four asset
sections. Choose one formal scoring scope: both scales share K562 TEST identity.

## Validation status

A five-gene real DeepSeek/STATE engineering test completed with eight controls,
three database sources, two STATE calls and global expression effects: 237.78 s,
79,508 tokens, eight successful Agent tool calls across seven distinct tools.
It exercised autonomous DE-to-enrichment and additional STATE-to-DE dependencies.

Formal inference/grading remains blocked by incomplete Ready/eligible-model/readout
assets. The complete 100/400-episode study has not been executed. Subsequent exact
request/conversation retention is verified by offline regression tests, including
budget-ending instructions, rejected tools, API timeout and malformed responses.
The targeted suite has 23 tests, including consumed TEST scopes and malformed
candidate-ID recovery. It does not purchase model or STATE calls.

Saved readout admission v2 checks actual JSON/NPZ contents, arrays and ordered
axes against independent references. It does not recompute held-out metrics.
The content-aware prediction lock adds `content_version: 1`, a published
`capture_revision`, `preflight_content`, and each episode's `receipt_content` and
`scores_content`. Diana's offline `apollo_run` import uses `path` and
`reference_path` (normally `predictions.reference.json`) and checks these captured
values; older hash-only captures require explicit migration. These fields extend
the existing version-2 prediction lock; the existing grader's other protocol and
TEST protections remain in force.


The content capture has one shared 128 MiB serialized lock limit across producer,
grader and Diana import, and an 8 MiB episode limit. Publication checks the exact
serialized size before writing either complete lock; completed results are also
accounted for as they arrive. Oversized captures fail instead of reporting PASS.
Actual captured receipt and score values are checked again before consuming TEST.
