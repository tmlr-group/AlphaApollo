# Apollo-Bio example

This directory contains the STATE-backed Gene Discovery examples. Keep generated
data and model artifacts outside Git.

For API-backed Agent versus Agent+STATE experiments on complete official tasks,
use the [comparison operator guide](agent_state_comparison/README.md). Its YAML
defines 100 K562 episodes or 400 four-cell episodes and retains per-episode
requests, responses, tool observations, budgets and final predictions.

For a quick Agent-only / Agent+STATE comparison, prepare the
[small test subset](subsets/README.md): K562 has ten planned tasks, and all four
STATE contexts have forty. The entry point exports public TRAIN evidence and
separate private DEV/TEST tables without making model calls.

## Run the current demo

### Install from source

Start with the Apollo checkout on Linux x86-64. You need Git, GNU Bash, tar,
Node.js with npm, and CPython 3.11 with venv support. Use your GitHub access
to clone the Core and Diana source repositories. Ordinary dependencies come
from PyPI and npm. If you use [uv](https://docs.astral.sh/uv/getting-started/installation/)
to install Python, run `uv python install 3.11` and set
`export BIO_BUILD_PYTHON="$(uv python find 3.11)"`.

```bash
export BIO_WORK="$PWD/runs/bio/source-reproduction"
mkdir -p "$BIO_WORK"
apollo_remote=$(git remote get-url origin)
apollo_remote=${apollo_remote%/}
source_namespace=${apollo_remote%/*}
git clone -- "${BIO_CORE_SOURCE_URL:-$source_namespace/AlphaCore-dev.git}" "$BIO_WORK/AlphaCore-dev"
git clone -- "${BIO_DIANA_SOURCE_URL:-$source_namespace/AlphaDiana-dev.git}" "$BIO_WORK/AlphaDiana-dev"
bash install/bio/install_from_source.sh \
  "$BIO_WORK/AlphaCore-dev" "$BIO_WORK/AlphaDiana-dev" "$BIO_WORK/venv"
source "$BIO_WORK/venv/bin/activate"
```

The clone commands use the namespace of the Apollo checkout's `origin`. Set
`BIO_CORE_SOURCE_URL` and `BIO_DIANA_SOURCE_URL` to the corresponding Git URLs
if your Apollo remote is a fork or the repositories use different namespaces.

The installer builds the current Apollo commit and the Core and Diana revisions
from [the source revision lock](../../install/bio/source-revisions.env). It
installs the locked Node.js and Pi releases and records
the source revisions in `$VIRTUAL_ENV/share/alphaapollo-bio/source-revisions.txt`.
Production installations use the [approved package combination](../../docs/guides/environments/package-combinations.md).

### First run without experiment data

With the Bio environment active, generate the offline editor and validate the
checked-in Agent-only example without a dataset, STATE checkpoint or model key.

```bash
python -m examples.bio.workflow_settings --html bio-settings.html
python -m examples.bio.run_agent_only --config examples/bio/configs/agent_only_qwen.yaml --validate-config
```

To generate a solution for the two sample candidates, put Pi 1.5.0 on `PATH`
and set `BIO_PI_BASE_URL` and `POOL_API_KEY` for a gateway serving the
configured model, and omit `--validate-config`. The launcher writes
`solution.json` under `runs/bio/agent-only-qwen`. This exercise uses
constructed inputs. Use the released assets below to run the K562 benchmark.

The following smoke test uses a local simulated gateway and synthetic inputs.
It runs all 150 prediction tasks with Pi, then grades the sealed results.
It needs no gateway credentials, model checkpoint or experimental data.

```bash
ALPHAAPOLLO_FROZEN_SMOKE=1 python -m pytest -q -s \
  tests/integration/examples/bio/test_frozen_ranking_bundle.py::test_generated_bundle_predicts_and_grades_with_pi
```

### Workflow settings editor

Generate the offline configuration editor for the frozen K562 ranking,
multi-round Gene Discovery, and Agent-only workflows:

```bash
python -m examples.bio.workflow_settings --html bio-settings.html
```

Open the file in a browser and click a workflow node to inspect its inputs,
outputs, trigger and settings. The diagram follows the selected launcher. Use
search or the inactive-field toggle to access the full catalog.
The review panel shows changes against the selected workflow's example. Editing the
STATE call count also updates the round count. The seed repair requires an explicit
click. Retrieval presets change the database mode and synchronize the tool grant.
The editor defaults to native Pi 1.5.0 with the Qwen/vLLM gateway. Enter the
deployment URL in **Gateway**, or set `BIO_PI_BASE_URL` on the target host. The
bundle contains the launcher YAML and the Pi `settings.json` and `models.json`
that it references. Keep the files together. The target-host validation command
checks the bindings and loads the same profile the launcher will use.

### Prepare public K562 inputs

Download the PerturbHD analysis archive from Figshare and generate split
membership from its published assignments. Keep the archive on the
preparation or grading side. The split JSON files contain no outcomes.

```bash
python -m examples.bio.agent_state_comparison.prepare_public_splits \
  --cache-root "$BIO_WORK/cache" --output-root "$BIO_WORK/splits"
export BIO_SPLIT_DIR="$BIO_WORK/splits/split-build/splits"
export BIO_ARCHIVE="$BIO_WORK/cache/downloads/analysis-data/analysis_data.zip"
```

For live STATE, install uv, rootless Podman 5.8 or later, and NVIDIA container
support. Allow at least 10 GiB for the temporary image build, plus space for
the container store and model files. Set the example's BIO_GPU to an available device.
The script downloads the pinned public K562 model and real H5AD from
Hugging Face, installs the pinned STATE release, and builds a local image
and binding. Run it with the Bio environment active. The
[STATE release recipe](state-fewshot-k562-release.yaml) records the compatible
Python and PyTorch versions and CUDA backend.
The public checkpoint and control-cell file are listed in the
[Arc Institute K562 release](https://huggingface.co/arcinstitute/ST-HVG-Replogle/blob/main/README.md).

```bash
bash examples/bio/prepare_public_state.sh "$BIO_WORK/state"
export BIO_STATE_MODEL_DIR="$BIO_WORK/state/model/fewshot/k562"
export BIO_STATE_MODEL_BINDING="$BIO_WORK/state/state-model-binding.yaml"
export BIO_GPU=0
```

### Generate and run the frozen K562 ranking

Generate the STATE expression deltas and acquire the database features from
the seven public services in the recipe. Capture uses the benchmark gene IDs.
It records provider failures and excludes records that reference the benchmark
outcomes. Database collection can take hours. If interrupted, rerun
`capture_database` with `--resume` and the same output directory.

```bash
python -m examples.bio.frozen_ranking.capture_state \
  --split-dir "$BIO_SPLIT_DIR" --model-dir "$BIO_STATE_MODEL_DIR" \
  --binding "$BIO_STATE_MODEL_BINDING" --gpu "$BIO_GPU" \
  --out "$BIO_WORK/state-features.npz"
python -m examples.bio.frozen_ranking.capture_database \
  --split-dir "$BIO_SPLIT_DIR" --out "$BIO_WORK/database"
python -m examples.bio.frozen_ranking.fit_public \
  --archive "$BIO_ARCHIVE" --split-dir "$BIO_SPLIT_DIR" \
  --state-features "$BIO_WORK/state-features.npz" \
  --database-features "$BIO_WORK/database/database-features.npz" \
  --out "$BIO_WORK/frozen-k562"
```

Fitting uses only each split's TRAIN effects. It writes a launcher, evidence
bank, three fitted mappers, a TRAIN manifest and candidate indexes. The launcher
binds these files. It uses database weights of 0, 0.10 and 0.025 for splits 1,
2 and 3. Zero weight skips the database tool, and Evo2 is disabled.
Keep the STATE and database capture receipts with the generated bundle. Public
databases change over time, so each capture creates a new version of the input bank.

Set `POOL_API_KEY` and bind `BIO_PI_BASE_URL` to your Qwen gateway URL, or fill
in `baseUrl` in a copy of the Pi models file. Copy the launcher YAML and both
referenced Pi files if you need to change the defaults. The packaged profile
uses disabled automatic compaction, one retry, medium reasoning, and 32 workers.
Record the deployment's checkpoint revision in `runtime.served_checkpoint_revision`
if available. This value comes from the operator. Use a fresh output directory.

Paths resolve from the launcher YAML. Each split manifest path resolves from
the TRAIN manifest. The prepared bundle binds the artifacts automatically.
The predictor checks TEST membership for the declared source, ordered feature
IDs, and reported fit-row membership in TRAIN. Digests identify artifact bytes.

```bash
python -m examples.bio.frozen_ranking --config "$BIO_WORK/frozen-k562/frozen-ranking.yaml" --validate-config
python -m examples.bio.frozen_ranking --config "$BIO_WORK/frozen-k562/frozen-ranking.yaml" --predict-only
```

The default command also runs prediction only. It projects the bound evidence
once per split and runs Pi for each Hallmark. Apollo applies the frozen mapper
and the configured source weights to produce the scores. The run saves
`resolved-config.json`, three split prediction NPZs and `prediction-seal.json`
for the 150 tasks. Keep the candidate indexes with those files. Keep the Pi audit
directory too if you plan to publish the call traces in Diana Research.

On the protected grader, copy the YAML and point `output_directory` and the
three candidate index paths to the copied files. Preserve the prediction
settings and scoring policy. Set `evaluation.effects` to a mapping with `path`
and `sha256` for the official effects Parquet from the
[artifact manifest](../../docs/domains/bio/references/weighted-workflow.yaml).
For a ZIP, use the archive's digest and set `evaluation.parquet_member` to the
Parquet member's path. Set `evaluation.diana_results_dir: null` to produce the
metrics report without copying the Pi audits. To publish the sample's audited
results, copy the run's Pi audit directory along with the prediction files. Run:

```bash
python -m examples.bio.frozen_ranking --config frozen-ranking-grader.yaml --grade-only
```

The grader checks candidate and Hallmark order before reading the effects. It
writes `diana-results.json` with per-Hallmark metrics for Apollo and the STATE
mapper baseline, the effects binding, and the Diana scoring entry points and
source file identities. You can correct the effects path or binding before the
first successful grade without rerunning prediction. Set `evaluation.diana_results_dir`
to publish to Diana Research. If index publication fails, rerun `--grade-only`
with the same scoring inputs to publish the saved report.

### Configure the Diana evaluation protocol

Open **Diana evaluation** in the workbench to edit the PerturbHD budget fraction, FDR
target, validation-call cap and evaluator sandbox limits. The workbench
synchronizes the task's proposal budget with the evaluator's budget. The
default proposal size is computed as `ceil(candidate_count * budget_fraction)`.
An explicit `proposal_top_k` takes precedence.

Exports with the packaged defaults retain `experiment.grading: bio_perturb_hd`.
Overrides export the complete Diana `type` and `options` recipe in that field.
The launcher validates the recipe with Diana's typed grader contract, builds
the evaluator image, and records the effective grading digest in the result.
The adaptive launcher runs one final aggregate evaluation after successful
STATE rounds. The protected evaluator entrypoint is fixed.

When an edit affects another component, the workbench offers links to related
fields. Broken dependencies surface on the affected workflow node. A repair
that changes seed choices or budget caps requires a click. The audit node is
where the launcher configures Diana's results directory. Diana administrators
configure service workspaces, evaluator scheduling and Langfuse targets.

### Inspect Gene Discovery runs in Diana

Open **Pi audit and Diana export** in the editor to enable `pi_audit`. It records
provider requests and responses, reported token usage, raw tool responses, the
tool messages delivered to the model, and Pi compaction events. These records
support debugging and evidence inspection. Ranking and scoring use the same
logic with the audit enabled or disabled.

The optional Gene Discovery YAML block uses the existing Qwen/vLLM route.

```yaml
runtime:
  agent: pi
  session:
    timeout_s: 600
  audit:
    enabled: true
    directory: null
    diana_results_dir: ./diana-results
```

Relative paths are resolved from the YAML file. A null `directory` stores raw
session files under the run directory's `pi-audit/`. A custom audit directory
must be owned by the launcher user and have mode `0700`. A null
`diana_results_dir` keeps the raw audit locally. Auditing requires Pi's
`openai-completions` API, as used by the Qwen preset.

A successful launcher prints the exported Diana results file. Open that results
directory in Diana Research (verified with Diana 0.2.3), select the run, and open
**Workflow & information flow**. In the call tree, each request shows its saved
messages and its request kind. Its response shows Pi's provider-reported usage.
The report compares the produced tool output with the tool-role messages
actually supplied to the model. A compact request can also contain a serialized
excerpt in a user message. Inspect that request's messages to check the excerpt.
The evidence files and their digests stay local. An interrupted launcher retains
its Pi audit. A completed run writes a completion marker before attempting
export. If export fails, use the `gene-discovery-*` audit directory printed
by the launcher to retry it:

```bash
python -m examples.bio.run_gene_discovery \
  --export-audit "$AUDIT_RUN_DIR" --diana-results-dir "$DIANA_RESULTS_DIR"
```

Call counts represent logical Pi requests. Pi can retry a provider transport
attempt within one logical request.

To index an exported run, use the Diana server's configured Langfuse project.
Select **Remote indexing**, create the index stream, collect a source batch,
and publish or reconcile it. The run index uses the saved source identity.
Diana retains the per-call messages and tool payloads.

Invoke the command without `--html` to print the field catalog. It includes the
optional analysis, retrieval, research protocol, and target-scoring blocks.
Gene Discovery requires the model directory, model binding, and data path on
the target host. Set those environment variables or enter the paths in the editor.

### Native Pi with Qwen/vLLM

The [Gene Discovery Qwen](configs/gene_discovery_qwen.yaml) and
[Agent-only Qwen](configs/agent_only_qwen.yaml) examples select `agent: pi` and
`qwen-gateway/qwen3.8-27b-fp8`. Their launcher YAMLs reference
[`pi_qwen_settings.json`](configs/pi_qwen_settings.json) and
[`pi_qwen_models.json`](configs/pi_qwen_models.json). Set `BIO_PI_BASE_URL` or
fill in `baseUrl` in a copy of the models file. AlphaCore gateway URLs end in
`/v1`. Set `POOL_API_KEY` in the execution environment and check the model
through `/v1/models` before requesting generation. Both launchers also support
using an existing native Pi directory when both profile paths are absent.
Pi sends a stable `X-Conversation-ID` for the lifetime of each invocation.

To serve the published Qwen checkpoint yourself, install vLLM in a separate
environment and use a GPU configuration that supports the model. Set
`POOL_API_KEY` to a key you choose before starting the local server. Point the
Bio shell's `BIO_PI_BASE_URL` to `http://127.0.0.1:8000/v1` and set the
same key there. [Qwen model and serving instructions](https://huggingface.co/Qwen/Qwen3.8-27B-FP8/blob/017b9c7af6b5689d5dd426a76e0bc077eb5ca20a/README.md)

```bash
vllm serve Qwen/Qwen3.8-27B-FP8 \
  --revision 017b9c7af6b5689d5dd426a76e0bc077eb5ca20a \
  --served-model-name qwen3.8-27b-fp8 --host 127.0.0.1 --api-key "$POOL_API_KEY"
```

### Public database retrieval

The Gene Discovery YAML grants `bio_database_retrieve` and configures its sources under
`retrieval`. Before preparing STATE inputs or starting the Agent, the coordinator
executes a real TP53 query against each enabled source and writes
`database-preflight.json`. The Agent receives only the activated sources. If all
sources are unavailable, the coordinator removes the retrieval grant and records
the source-specific reasons in the preflight report.

```yaml
experiment:
  tools: [state_predict, artifact_get, response_analyze, effect_to_hit_rank, bio_database_retrieve]
retrieval:
  cache_dir: ../../../runs/bio/database-cache
  mode: live
  species: 9606
  timeout_s: 10.0
  max_attempts: 3
  cache_ttl_s: 86400.0
  max_retry_delay_s: 30.0
  sources:
    pubmed: {requests_per_second: 2.0, api_key_env: null}
    opentargets: {requests_per_second: 1.0}
    string: {requests_per_second: 1.0}
    uniprot: {requests_per_second: 1.0}
    reactome: {requests_per_second: 1.0}
    go: {requests_per_second: 1.0}
    hpa: {requests_per_second: 1.0}
    kegg: {requests_per_second: 1.0, usage: academic, license_accepted: true}
```

`cache_dir` resolves relative to the YAML file. Use one persistent cache directory
across runs and MCP workers to share responses, rate limits, and server cooldowns.
Each source supports `enabled: false`. Only frozen task gene identifiers may be
queried; the Agent can select active `sources` and `max_records_per_candidate`
(1–20), with at most 20 candidates per tool call. Omit `sources` to query all active
databases. Results carry citations, retrieval time, response digest, cache-hit
status, attempts, and UniProt release headers when provided. They are retained as
ordinary scientific tool artifacts and Agent tool observations.
The cache retains complete decoded payloads and raw UTF-8 responses; tool artifacts
retain normalized evidence and request/response digests. `mode: replay` uses saved
responses even after their TTL, verifies raw-response digests when available, and
never accesses the network. A missing replay entry reports `replay_cache_miss`.
Archive the cache directory with the run before live refreshes overwrite entries;
replay uses the contents of that archived cache. Preflight also runs from cache in
replay mode. KEGG license checks apply in both modes.
Set `retrieval.probe_candidate` to a known gene for the configured organism when
using a species other than human; the default is `TP53`.

| Source | Access and configuration | Returned evidence |
| --- | --- | --- |
| [PubMed E-utilities](https://www.ncbi.nlm.nih.gov/books/NBK25501/) | Public access; optional `api_key_env: NCBI_API_KEY` reads a key from the environment. Maximum configured rate is 3/s without a key or 10/s with a key. A missing declared key disables this source. | Article metadata and EFetch abstracts, including section labels and explicit abstract availability. |
| [Open Targets](https://platform-docs.opentargets.org/data-access/graphql-api) | Public GraphQL endpoint; human species 9606. Exact target resolution precedes target/disease queries. | Target identity and disease associations. |
| [STRING](https://string-db.org/help/api/) | Public version-12-5 API; species is explicit. The implementation enforces at most 1 request/s and resolves STRING identifiers before querying partners. | Association scores plus automatically resolved UniProt names, functions and locations for both proteins. |
| [UniProt](https://www.uniprot.org/help/api_queries) | Public UniProtKB REST API; exact gene and organism filters. | Protein annotation, cited function descriptions, subcellular locations, gene identity, organism, cross-references and accession links. |
| [Reactome](https://reactome.org/dev/content-service) | UniProt accession mapping to pathways; conservative local ceiling 2/s. | Pathway identity, curated mechanism summaries, reaction steps, participants and literature references. |
| [GO / QuickGO](https://www.ebi.ac.uk/QuickGO/api/index.html) | UniProt accession and explicit taxon filters; local ceiling 2/s. | Annotation-level GO terms, qualifiers (including NOT), evidence codes, references, and annotation dates. |
| [Human Protein Atlas](https://www.proteinatlas.org/about/help/dataaccess) | Human-only; exact Ensembl gene filtering; local ceiling 1/s. | Expression specificity and locations with definitions, measurement notes and source links. Missing values remain null; unknown labels retain their original spelling. |
| [KEGG](https://www.genome.jp/kegg/rest/) | Human-only gene/pathway adapter; published ceiling 3/s. Requires explicit usage and license acceptance before any query. | GeneID mapping and pathway IDs; names come from the shared cached human pathway list. |

Functional sources share cached UniProt identity resolution, including Ensembl
GeneId properties and NCBI GeneID cross-references. Mapping first queries reviewed
proteins and falls back to unreviewed records only when no reviewed entry matches.
`go` is the YAML source name;
it retrieves annotations, while enrichment is owned by the separate analysis tools.
The Gene Discovery example enables KEGG for academic research with
`usage: academic` and `license_accepted: true`. Use this preset for eligible
academic use. The configuration model still defaults license acceptance to false
for new source bindings. For an approved license, declare `usage: licensed`,
`license_accepted: true`, and a non-empty `license_reference` identifying approval
(not a credential). A retriever cannot activate KEGG without this gate.

The retrieval tool composes these evidence queries automatically. Original
record fields remain available. Abstract retrieval failures and protein/pathway
context failures are recorded beside the metadata or association that succeeded;
missing abstracts have `abstract_status: not_provided`. Reactome returns at most
20 events and 20 participants per pathway, with counts for the complete lists.
STRING context resolves provider-returned gene symbols in the requested species,
prefers reviewed UniProt records, and falls back when no reviewed record matches.
These dependent queries use the same rate limits, response cache and offline replay.

Open Targets and UniProt use conservative local rate ceilings of 2 requests/s.
HTTP clients request gzip and enforce the response-size limit after decompression.
UniProt exports wrapped in HTTP gzip are decoded with at most two gzip layers.
Transport failures retain `network_error` and include a sanitized kind, request
stage and attempt count in `error_details`; exception text and credentials are
excluded. The wire digest and decoded UTF-8 response digest are retained separately.
HTTP 429, 5xx, and connection failures receive bounded exponential retries with
jitter. Both numeric and HTTP-date `Retry-After` values are honored. A server delay
longer than `max_retry_delay_s` is persisted as a cooldown and returned as a
failure, so the tool does not sleep past that budget. Permanent HTTP errors and
invalid provider responses fail immediately. Only successful validated responses
are cached; partial source failures remain visible alongside successful records,
and a repeated tool request reuses successful cached queries while retrying failed
ones. If every queried source fails, the tool returns a failure.

The demo requires a real Replogle STATE checkpoint, compatible basal-control
cells, and the prepared PerturbHD-derived task inputs described by the CLI:

```bash
python examples/bio/run_gene_discovery.py --help
```

### Build the Bio VC runtime image

One runtime image packages the existing `arc-state` environment, one frozen
Replogle checkpoint, fixed Bio entrypoint, STATE operation, response-matrix
inspection, and analysis operations. It does not copy the model's evaluation
outputs. Use Podman 5.8 or newer and keep the build temporary directory on a
volume with at least 10 GiB free:

```bash
STATE_RUNTIME_DIR=/path/to/arc-state \
STATE_MODEL_DIR=/path/to/ST-HVG-Replogle/fewshot/k562 \
STATE_BINDING=alphaapollo/configs/bio/state/models/state-fewshot-k562.yaml \
STATE_PYTHON=/path/to/alphaapollo-python \
BUILD_TMP_ROOT=/path/to/large-temporary-volume \
PODMAN_BIN=/path/to/podman \
bash examples/bio/build_vc_image.sh
```

For a fresh K562 setup, [prepare the public K562 inputs](#prepare-public-k562-inputs).
`STATE_MODEL_DIR` supplies the asset location. The builder checks the model
against `STATE_BINDING`.

Set `PODMAN_ROOT`, `PODMAN_RUNROOT`, and `PODMAN_RUNTIME` when the upgraded
rootless Podman uses dedicated storage or an explicit OCI runtime.

The build fails if the checkpoint, config, public mapping, ordered perturbation
or gene axis, model-spec digest, tool contract, model ID/mode/context, or
`arc-state` version differs from the reviewed binding. It prints the sole
runtime reference, `localhost/alphaapollo-bio-vc-<release>@sha256:<digest>`.
Composition passes that immutable reference to every `BioToolSandbox` binding;
mutable tags are rejected before Podman starts. Containers run with a read-only
root, network
disabled, UID/GID `65532`, all capabilities dropped, `no-new-privileges`, and
size-bounded writable tmpfs paths.

The RDKit chemistry image remains separate because it has a different Python and
native dependency boundary. It is not a second VC runtime and cannot execute
STATE or response-matrix operations.

Verify the resulting image with both dense and sparse H5AD representations:

```bash
python -m examples.bio.response_matrix_sandbox_smoke \
  --image localhost/alphaapollo-bio-vc@sha256:<digest>
```

Run captured basal cells and a candidate manifest through real STATE. The smoke
retains the verified raw matrix at the same stable path consumed by replay and
UI code, and writes the sandbox receipt beside it:

```bash
python -m examples.bio.state_sandbox_smoke \
  --basal /path/to/basal.h5ad \
  --candidates /path/to/candidates.tsv \
  --out /path/to/large-volume/runs/bio/state-smoke \
  --binding alphaapollo/configs/bio/state/models/<model-id>.yaml \
  --gpu 0
```

The binding shape is shown in `state-fewshot-k562.example.yaml`. Use the
generated binding or supply the immutable image digest printed by the builder.

Both the Apollo loop and VC-only baseline run STATE through the Bio VC runtime. Inputs
are copied into a network-disabled rootless-Podman sandbox, verified by SHA-256,
and the complete baked model identity is reverified inside the container before
every inference.
The predicted h5ad is copied out only after all checks and inference succeed. An
adjacent receipt records the immutable image digest plus checkpoint, input, and
output hashes. Existing output is reused only when that complete receipt still
matches. The host `state` executable is retained as a CLI compatibility identity;
it is not run.

The Gene and Drug experiment profiles live in `alphaapollo/configs/bio/`; both
reference the protected grading recipe in `alphaapollo/configs/grader/`. The
Gene launcher composes its complete run config from
`examples/bio/configs/gene_discovery.yaml`. Use the exported model directory,
binding and GPU from [public K562 preparation](#prepare-public-k562-inputs).

```bash
BIO_PERTURBHD_DATASET_ID=replogle_k562_essential_full \
BIO_PERTURBHD_PARQUET=/path/to/replogle_k562_essential_full-h.all-all.pq \
python examples/bio/run_gene_discovery.py \
  --config examples/bio/configs/gene_discovery.yaml \
  --validate-config
```

Use the original Parquet member name from the
[official archive manifest](../../docs/domains/bio/references/dev10/dataset.yaml).
The STATE directory must contain the bound `checkpoints/best.ckpt` and the
release's `eval_best.ckpt/adata_real.h5ad` for basal controls. For default
`train_ridge` scoring, place the release's prediction file in the model
directory at `eval_best.ckpt/adata_pred.h5ad`.
When launching an editor export outside the checkout, use the absolute path to
your generated binding. To run the Qwen preset, select `gene_discovery_qwen.yaml` and
provide the Pi gateway environment described earlier.

Remove `--validate-config` to run. Config mode writes `resolved-config.yaml`
and `config-digest.txt`; `demo_run.json` retains the same digest. Its
`inference_budget` block fixes candidate-cells, STATE calls, per-candidate cells,
and one seed per call. Config version 3 defines `experiment.task.rounds` as the
**total STATE forward calls, including the initial all-candidate scout**. It must
equal `inference_budget.max_state_calls`. One continuous Agent session uses the
remaining calls; other granted tools have no call-count limit and consume no
STATE rounds. The call ledger, rather than the number of model messages, verifies
completion. `inference-budget.json` records every
reservation, result, and failure. The evaluator receives the scout ranking and
final Agent ranking in one invocation after the last round. The legacy
arguments remain available, but cannot mix with `--config`.

Target scoring and the submitted prefix are independently configurable:

```yaml
target_scoring:
  method: train_ridge
  # Optional positive RidgeCV alpha candidates. Omit for the existing 16-value grid.
  alphas: [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0]
experiment:
  task:
    proposal_top_k: null  # Derive from grading budget; 125 candidates -> 7.
```

The packaged Gene Discovery run enables TRAIN-only calibration. Set
`target_scoring: null` in the budgeted launcher to score raw global response
magnitude. Configuration validation and input preparation can then skip
`eval_best.ckpt/adata_pred.h5ad`. Running without that file requires an AlphaDiana
build that supports `require_released_prediction` in `prepare_gene_discovery_inputs`.
The legacy argument-based runner still requires both H5AD files.

The calibrated mode fits the existing StandardScaler/RidgeCV recipe on released
TRAIN predictions and TRAIN phenotype values, freezes coefficients before the scout, and
applies them to each live STATE matrix with a verified feature axis. No validation
or test targets enter fitting or Agent input. `effects` then means signed target
prediction (higher is better); `global_abs_effects` retains the original magnitude.
The run saves `frozen-target-mapping.json` with its digest, feature axis, TRAIN IDs,
alpha and training-fit R²; that R² is not held-out performance.

#### Run Gene Discovery from split membership

Use the split-3 membership, model directory and binding from
[Prepare public K562 inputs](#prepare-public-k562-inputs). The launcher
intersects validation candidate IDs with the bound STATE perturbation axis.
Its inputs are the split JSON, checkpoint, and real H5AD for the control cells.

```bash
export BIO_SPLIT_MANIFEST="$BIO_SPLIT_DIR/replogle_k562_essential_full-seed3.json"
python -m examples.bio.run_gene_discovery \
  --config examples/bio/configs/gene_discovery_inference.yaml --validate-config
```

Set the Pi gateway URL and credential as above, then omit `--validate-config`
to produce a ranking. The preset runs the same adaptive STATE budget and writes
`demo_run.json` with the final ranking, split manifest digest, and call ledger.
It skips calibration, external database lookup, and scoring.

You can check the CLI, split preparation, and adaptive control flow without
model files, GPU, or a gateway by running the integration fixture. The fixture
uses synthetic STATE responses and a scripted Agent to execute all four calls.

```bash
python -m pytest -q tests/integration/examples/bio/test_adaptive_vc.py -k inference_only
```

Each STATE manifest includes cumulative means, variation and observation counts.
`effect_to_hit_rank.score_scope` accepts `auto` (default), `cumulative`, or `latest`.
`auto` selects accumulated `effect_mean` when present and otherwise uses the single
response's effects. The returned `score_scope` states which evidence was ranked;
explicit `cumulative` fails if accumulated evidence is missing.
`response_analyze` accepts only a STATE response manifest. `effect_to_hit_rank`
accepts only the analysis artifact returned by `response_analyze`; sandbox evidence
receipts are rejected even if their JSON happens to contain an `effects` mapping.
Wrong-kind inputs return `expected_state_response_manifest` or
`expected_response_analysis_artifact`, rather than silently using another score.
Signed scoring and
the frozen mapping digest survive both analysis and ranking. This prevents a last-call
ranking from being presented alongside four-call statistics as if they were identical.
Final evaluation compares Agent output with an automatic descending cumulative-score
ranking on the identical acquired evidence. A higher result than the old magnitude
baseline alone does not establish an Agent benefit over calibrated STATE. If Agent
allocations differ among candidates, the automatic comparison is conditional on
those allocations, rather than an independently scheduled STATE baseline.

Final `rationale` accepts text or a nonempty JSON object; structured objects are
serialized losslessly into the coordinator's canonical text field. Ranking length,
uniqueness, candidate membership and the final `solution` envelope remain validated.
Original model output is retained in the audit even if postprocessing rejects it.

Agent instructions are owned by `alphaapollo/configs/bio/prompts.yaml` and can be
overridden under `experiment.prompts` in the run YAML. For example:

```yaml
experiment:
  prompts:
    system: >-
      You are an Apollo-Bio discovery agent. Use only the supplied scientific
      evidence and granted tools. Respect the frozen candidates and evaluation boundary.
    evidence_only_instruction: >-
      Compare the selection boundary and sampling stability before allocating.
      Explain the selected-versus-alternative tradeoff before calling STATE.
      No evaluation feedback is available during this episode.
    adaptive_tool_instruction: >-
      Complete the remaining STATE calls in this session under the frozen budget.
      Analysis tools may be called as often as needed between STATE calls.
```

The same prompt resolver supplies the adaptive and legacy Gene entry points and
the shared Drug proposer. `user_template`, `aggregate_feedback_instruction`, and
`fixed_tool_instruction` are also configurable. `user_template` must retain the
five named placeholders in the packaged template; invalid templates or unknown
keys fail during config loading. Resolved prompt text is included in the Gene
run's configuration digest, so editing instructions changes the run identity.
Tool descriptions and argument schemas currently remain in
`alphaapollo/domains/bio/tools/scientific.py`: `_TOOL_DEFINITIONS` owns
descriptions and the Pydantic input models generate `BIO_TOOL_SPECS`. YAML selects
registered tools and their bindings; it cannot redefine executable argument types.
Tool argument validation, candidate coverage, output parsing, and protected
evaluation boundaries remain enforced by code even when prompt text changes.

The adaptive Gene launcher accepts `state_predict`, `artifact_get`, `response_analyze`,
`effect_to_hit_rank`, and the five matrix/biological analysis tools. Select them in
`experiment.tools`; selecting matrix inspection, feature lookup, QC, DE, or pathway
enrichment also requires `analysis` bindings (see below). Missing bindings fail
before STATE runs. Biological results are returned in full over Bio MCP, without
the shared 1 KB text projection or a per-candidate top-three projection. The archived
#508 runner remains separate; its own projection is not modified by this checkout.
Version-2 run YAMLs are rejected with migration guidance; preserve the intended total
STATE budget when updating `version` and `task.rounds`.

For example, enable DE and access to its full saved artifact by selecting
`[state_predict, differential_expression, artifact_get]` and setting:

```yaml
analysis:
  image: registry.example/bio-analysis@sha256:<actual-64-character-digest>
  max_result_bytes: 16777216  # 16 MiB; default is 1 MiB, oversized results fail.
  candidate_column: gene
  cell_context_column: cell_line
  control_label: non-targeting
  pathway_profile:
    revision: registered-profile-v1
    gene_sets: {example_pathway: [GENE_A, GENE_B]}
    universe_gene_ids: [GENE_A, GENE_B, GENE_C]
    genes_per_direction: 50
    min_overlap: 1
```

The profile above is illustrative: use the registered gene sets and matrix axes.
Bio pi sessions disable discovered extensions, skills, prompt templates, and context
files; the explicitly loaded Bio MCP bridge is retained. Adaptive runs save the
model input and complete returned trajectory under `agent-audit/`.

The executor receives both the scout manifest and matrix grants, allowing analysis
before the first Agent-selected STATE call. All inference failures remain charged;
an incomplete/failed STATE episode is not sent to the evaluator.

### Agent-only solution completion

`examples/bio/configs/agent_only.yaml` is the separate public-task entry point:

```bash
python -m examples.bio.run_agent_only --config examples/bio/configs/agent_only.yaml --validate-config
```

Replace the constructed candidates/evidence before running, then omit
`--validate-config`. There is no `rounds` field. One continuous external-agent
session may use granted tools as often as needed and finishes successfully only
with `{"solution":{"ranking":[...],"rationale":"..."}}` covering the frozen
candidates. Timeouts, provider failures, and malformed final answers fail rather
than producing a solution. `model`, `reasoning_effort`, `timeout_s`, `prompts`, and
`tools` are YAML-controlled. A nonempty tool list requires a trusted `tool_factory`
and its `tool_config`; STATE and benchmark evaluation cannot be granted. Tool-free
solutions are allowed. The entry point saves the resolved configuration and final
solution; it does not run the protected benchmark evaluator.

`BIO_PERTURBHD_DATASET_ID` must name the dataset for the binding's cell context:
`replogle_k562_essential_full`, `replogle_rpe1_essential_full`,
`nadig_hepg2_essential_full`, or `nadig_jurkat_essential_full`. Both fewshot and
zero-shot bindings are accepted. A context mismatch fails during config
validation, before STATE inference starts.

```bash
python examples/bio/run_gene_discovery.py \
  --state-model-dir /path/to/state-checkpoint \
  --perturbhd-parquet /path/to/perturbhd.parquet \
  --out runs/bio/gene-demo
```

Then inspect the evidence trail in the shared read-only UI. The compatibility
launcher keeps the historical ``--runs`` option:

```bash
python examples/bio/run_ui.py --runs runs/bio
```

The canonical launcher uses the self-contained checked-in bundles:

```bash
python examples/basic/replay/serve.py
```

To substitute a local BIO run while retaining the bundled VLA and MATH replays:

```bash
python examples/basic/replay/serve.py --bio-runs runs/bio
```

The compatibility launcher can also receive explicit cross-domain recordings:

```bash
python examples/bio/run_ui.py \
  --runs runs/bio \
  --vla-bundle /path/to/robotics/viewer \
  --math-data /path/to/alphaapollo-math/scale-run-data.js
```

`examples/basic/replay/` is the only UI owner: `examples/basic/replay/adapters/` validates recorded domain data,
and `examples/basic/replay/ui/` owns rendering, static assets, and HTTP serving. This directory
only produces Apollo-Bio runs and retains `run_ui.py` as a thin compatibility
entry point. The shared Workbench shell provides separate BIO, VLA, and MATH pages. BIO shows
the task, scientific workflow, and accepted-head loop summary. VLA reads the
normalized comparison bundle, serves only its declared episode videos, and
keeps historical-reference warnings visible. MATH reads the real replay's
per-round proposal text, validation state, timing, candidate score, and
best-so-far statistics without copying its large geometry payload. Only the
selected domain page is rendered at a time. Without ``--vla-bundle`` the VLA
page remains in an explicit data-pending state.

The default Agent grant is `state_predict`; configured analysis tools may also be granted.
Apollo starts from the exact VC-only
ranking so measured lift is attributable to evolution. Each next round receives
the tested rankings paired with aggregate validation feedback, enabling controlled
batch exploration without exposing candidate labels. Hidden measured responses
remain owned by the isolated evaluator and never enter the Agent context.

This is a compatibility demo, not the final VC loop. `run_state_inference` runs
once in the rootless-Podman sandbox before the Agent starts, and `state_predict`
serves the same precomputed effects to each proposal round. It also returns a
`response_manifest_artifact_id` and `predicted_cells_artifact_id`; later Bio
tools can accept the manifest ID and resolve the full predicted-cell H5AD
without asking the model for a host path. The Agent changes a ranking; it does
not yet select a new perturbation and trigger a new sandboxed VC response.

The example is the composition root: every proposal runs through the shared
`WorkflowExecutor`. Apollo solving policies and semantic STATE tools live in
`alphaapollo.domains.bio`; Core owns reusable execution contracts, Diana owns
benchmark authority, and Hebe owns optimization. A run where every external
proposal fails raises an error instead of publishing a locked seed as a result.

## Pathway tool model-call smoke

The experimental pathway slice can be exercised with one real model call:

```bash
python -m examples.bio.pathway_enrich_smoke \
  --out /path/to/large-volume/tmp/apollo-bio-pathway-smoke \
  --image localhost/alphaapollo-bio-vc@sha256:<digest> \
  --model gpt-5.6-sol
```

The model receives only the ID of a preceding differential-expression artifact
and `top_n`; gene sets and analysis policy remain task-bound and are staged into
the canonical network-disabled analysis sandbox.
The command writes `model_result.json`, including the exact tool-call arguments
and final interpretation.
The constructed gene-level DE fixture exercises the model and MCP tool calls.
Full Bio VC acceptance requires captured VC evidence and its sandbox receipt.

## Drug perturbation reliability smoke

`drug_perturbation_smoke.py` prepares a real Tahoe compound-dose verification
task from released `ST-HVG-Tahoe` outputs, then runs `compound_profile` and
`compound_similarity` through the canonical Bio sandbox. See
`docs/guides/bio/drug-perturbation.md` for the task, label boundary, and exact
inputs.

For a bounded hardware acceptance check, `run_tahoe_gpu_smoke.py` runs the full
Tahoe checkpoint on one explicitly selected host GPU and writes a receipt only
after the STATE log confirms CUDA placement. `render_drug_gpu_run.py` then joins
that fresh output to the frozen task and the sandboxed RDKit profiles. Both are
module entry points so repository imports resolve consistently:

```bash
python -m examples.bio.run_tahoe_gpu_smoke --help
python -m examples.bio.render_drug_gpu_run --help
```

The checked-in `apollo-bio-drug-state-gpu4-20260822` bundle records a six-
condition GPU acceptance panel. Its basal input is the official C32 control
reference projected to the checkpoint's 2,000 features; repeated pseudobulk
rows validate execution and provenance but do not represent single-cell
variation or an independent biological benchmark. Hidden failure labels are
joined only by the offline renderer and are never part of STATE or Agent input.
The GPU-only bundle reports the released STATE-signal baseline without claiming
AlphaApollo improvement. The separate `apollo-bio-drug-gpt56-high-15r-20260822`
bundle records a 15-round `gpt-5.6-sol` high-reasoning loop: the matched top-37
Recall@5% improves from 3/11 (0.273) to 6/11 (0.545). Candidate-level labels stay
inside the protected evaluator; rejected proposals roll back.

```text
run_gene_discovery.py
→prepare_gene_discovery_inputs
→run_state_inference through the rootless-Podman compatibility adapter, once
→load and cache gene-discovery evidence
→WorkflowExecutor / ExternalAgentRuntime / Bio MCP state_predict
→return cached effects to each ranking-proposal round
→protected validation / evolution
→demo_run.json
```

## Interpretation

The current 76-candidate compatibility-filtered run proves that the real model,
model/tool transport, 15-round ranking loop, sandboxed VC, sandboxed aggregate evaluation,
rollback, provenance, and UI compose. It does not prove an observation-driven loop that chooses a
new perturbation and reruns VC each round, and it is not a PerturbHD leaderboard result. Formal G1
claims require the frozen official task units, checkpoint-leakage audit, pinned
evaluator reproduction, and registered baselines documented in
`docs/guides/bio/plan.md`.

`bio_retrieve` reads a staged JSONL snapshot rather than a predicted matrix, so it
ships in its own slim image instead of the STATE-derived one. That image needs no
STATE base and is built independently:

```bash
bash examples/bio/build_retrieval_image.sh
```

The result is `localhost/alphaapollo-bio-retrieval:v1`; set `BIO_RETRIEVAL_IMAGE_TAG`
to change it. Pass the printed `name@sha256:<digest>` reference to
`create_retrieval_sandbox`, which rejects mutable tags. Prepare the snapshot it reads
with `python -m alphacore_cli.evaluation.bio_snapshot`; that step
reaches the network once during preparation and never at Agent time.

The snapshot format requires at least one record. If acquisition returns zero records,
the preparation CLI exits 2 with `empty_capture_unsupported` on stderr and leaves the
output files unchanged. An absent candidate/kind in a nonempty snapshot remains
`no_match`; provider failures do not use either outcome.
The builder returns PubMed bibliographic metadata, not abstracts or full text.
Malformed identifiers, failed summaries, and invalid snapshot field types are errors,
not evidence. The broader six-tool integration is tracked separately in #507.

For real-image acceptance, set `BIO_RETRIEVAL_IMAGE` to the built digest reference
and run `python -m pytest -q tests/unit/common/execution/tools/bio/test_retrieval.py`.
This includes two native-content comparisons and three corrupt-capture cases.

On the tested Ubuntu 22.04 rootless deployment, system Podman 3.4.4 lacks the
container `ImageDigest` inspection field used by the shared backend. An isolated
Podman 5.8.0 installation supplies that interface. Its shared-memory locking path
stalled during exec cleanup on that host; a fresh isolated store using
`[engine] lock_type = "file"` in a scoped `CONTAINERS_CONF` resolved the stall.
The tested configuration uses `cgroup_manager = "cgroupfs"`, `events_logger = "file"`,
and the matching distribution's crun/conmon binaries. It retains the canonical
no-network, capability, memory, and process limits; no timeout increase is needed.
Use separate storage/runroot/tmp directories for such a deployment test. Do not
switch an existing store's lock type without following the
[Podman configuration instructions](https://github.com/containers/common/blob/main/docs/containers.conf.5.md)
or change the shared system installation for this test.


## Scientific tool bundle (#507, in development)

`python -m examples.bio.tool_bundle_smoke --check-config bundle.yaml` validates
the separate engineering composition's grants and captured artifact digests.
It reports `configuration_validated` with `runtime_acceptance: not_run`; this
does not launch an Agent or certify the six tools. Configuration lives in
`tool_bundle_config.py`; existing experiment defaults and scored grants are unchanged.
`tool_bundle_runtime.run_tool_bundle_episode` composes the selected phase-A tools
through `ExternalAgentRuntime` and a task-local canonical Bio Environment. The
runtime owns the socket; the child does not construct another Bio executor. It
returns the canonical `AgentResult` and retains artifact bytes under the run root.
The function requires a new run directory and a registered external session.
`run_retrieval_episode` remains an alias for callers of the earlier draft.
Foundation bindings supply both a captured `response_manifest` and a
`response_matrix` (each with `path` and `digest`). The manifest must name the
matrix's content ID and preserve the configured candidate order/count. The
existing analysis suite also requires a captured `pathway_profile`, even for
a subset of its operations. Matrix decoding remains inside the sandbox.
The initial AgentTask receives the validated manifest ID and candidate IDs;
enrichment receives the DE artifact ID returned by the preceding tool call.

The bundle declares a bounded observation-stream budget (default 2 MiB) so typed
scientific JSON can reach the model intact. Other Environments retain their 1 KiB
default. Socket/Environment tests use a backend double and a test session; they
are not real-model acceptance evidence. Six-tool socket tests cover the chained
DE-to-enrichment call, foreign DE refusal, forged endpoint credentials, and
post-termination refusal before another backend call. Constructed-input native,
actual-image, replay and registered DeepSeek/Pi checks are recorded in
[the review validation record](../../docs/guides/bio/tool-bundle-review-validation.md).
Captured-task admission remains pending.
Retrieval reuses the source commits from #320; neither PR is merged by this integration.

### Build and verify without a model

The optional analysis image packages the existing five fixed foundation operations
without a STATE checkpoint. It uses the same operation bindings and interpreter
path; it does not grant inference or change the VC image. Both builders accept
`PODMAN_BIN` for an isolated rootless deployment.

```bash
bash examples/bio/build_analysis_image.sh
bash examples/bio/build_retrieval_image.sh
```

Copy `configs/tool_bundle_smoke.yaml` to an operator-owned location and replace
every placeholder using approved input identities and the printed image digests.
Paths resolve from that YAML's directory. The manifest must already reference
the matrix's bare SHA-256 content ID; the importer does not rewrite it. The pathway
JSON follows `PathwayEnrichmentProfile.to_payload()`. Use `input_origin: constructed`
for manufactured test inputs; a successful run does not promote them to captures.

```bash
python -m examples.bio.tool_bundle_smoke --check-config /path/to/bundle.yaml
python -m examples.bio.tool_bundle_smoke \
  --check-tools /path/to/bundle.yaml --run-dir /path/to/new-check-directory
```

`--check-tools` requires all six tools. It runs the fixed chain twice through
runtime-owned sockets, with new transport IDs and separate artifact stores.
It retains original observations and artifacts in `replay-0` and `replay-1` and
writes `checks.json` only after exact scientific replay passes. The comparison
retains domain data, image/policy/output digests, envelope kind/revision/source,
coverage and input lineage. Generated DE wrapper IDs are replaced in the comparison
by the verified parent's scientific digest, never in the original evidence.
Malformed input, backend failure or changed science exits 2; an existing output
directory is not reused. This mode reports `model_acceptance: not_run`.

The opt-in `tests/integration/examples/bio/test_tool_bundle_real.py` also compares results with
direct NumPy/Scanpy/SciPy calculations, using `rtol=1e-6` and `atol=1e-8` for numeric
values. Set `BIO_BUNDLE_ANALYSIS_IMAGE` and `BIO_BUNDLE_RETRIEVAL_IMAGE` to digest
references. It uses constructed inputs by default. Set `BIO_TOOL_BUNDLE_CONFIG`
to validate approved captured inputs instead; never substitute protected outcomes.

### Model execution is a separate gate

Only the following explicit mode launches a model. Obtain permission to use the
configured model account and captured inputs before running it:

```bash
python -m examples.bio.tool_bundle_smoke \
  --run-model /path/to/bundle.yaml --run-dir /path/to/new-model-directory \
  --agent claude_code --model <model-id> --prompt-file /path/to/task-prompt.txt
```

Supported sessions use the canonical exclusive Environment mode: `claude_code`,
`pi`, or `codex_via_pi`. Native Codex execution is not accepted because that adapter
cannot disable every native tool. The composition resolves MCP discovery and native
tool isolation through the existing Workflow resource owner. It retains the full
Agent trajectory with `IncrementalWorkflowRecorder` under `trajectory/`. A final
answer without successful calls to every selected tool returns an incomplete status,
not a model-execution pass. No command here claims scientific understanding or
automatically changes the capability-readiness table. When one model reply contains
several calls, acceptance checks each retained Environment step, including its
model-visible JSON; the last call does not stand in for the earlier calls.

For DeepSeek through Pi, register the provider using Pi's supported model configuration
and select it with `--agent pi --model <provider>/<model>`. Keep authentication in
the process environment. Pi model files use an environment reference such as
`"apiKey": "$OPENAI_API_KEY"`, never the literal key or a bare variable name.
The tool-bundle CLI does not implicitly load `.env`.

## Mini_Cell historical experiment

See [Mini_Cell frozen replay](minicell/README.md) for the TRAIN prompt builder,
R/S/T saved-response replay, pinned STATE bank and independent PerturbHD scoring.
This offline entry point preserves the historical protocol and makes no model calls.
