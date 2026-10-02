# Apollo-Bio example

This directory is reserved for local inputs and outputs used by the current
STATE-backed gene-discovery demo. Generated data and model artifacts must stay
out of Git.

## Module map

| Entry point | Implementation | Responsibility |
| --- | --- | --- |
| `patch_cell_load.py` | Image build only | Honor named/categorical source cell indices |
| `gene_discovery.py` | `_gene_discovery/run.py` | Compose and execute fixed or adaptive runs |
| `gene_discovery.py` | `_gene_discovery/preparation.py` | Freeze the TRAIN readout and retain diagnostics |
| `gene_discovery.py` | `_gene_discovery/report.py` | Render retained evidence |
| `adaptive_vc.py` | `alphaapollo/common/execution/bio/inference_budget.py` | Reserve and settle inference budget |
| `adaptive_vc.py` | `alphaapollo/common/execution/tools/bio/budgeted_state_predictor.py` | Execute STATE and bind its evidence |
| `gene_discovery.py` | `alphaapollo/common/grader/bio/ranking_evaluator.py` | Build the protected evaluator and grade rankings |
| `tool_bundle_smoke.py` | `tool_bundle_inputs.py` | Load grants and verify bound input files |
| `tool_bundle_smoke.py` | `tool_bundle_runtime.py` | Compose the Environment and external Agent |
| `tool_bundle_smoke.py` | `tool_bundle_replay.py` | Compare retained scientific results across replays |
| `vcc2025_frozen_vc_analog.py` | `_vcc2025/preflight.py` | Inspect assets and runtime identity |
| `vcc2025_frozen_vc_analog.py` | `_vcc2025/acquisition.py` | Acquire pinned assets |
| `vcc2025_frozen_vc_analog.py` | `_vcc2025/cli.py` | Dispatch protocol stages |

Public imports keep their identity. Private tests patch the implementation owner.
`TargetScoringConfig`, fitting, coefficient export, and scoring belong to
`alphaapollo.common.execution.bio.target_scoring`. The preparation module and
`tool_config.py` retain their established imports as compatibility exports.
`adaptive_vc.py` owns task configuration assembly. Its budget and predictor
exports refer directly to the shared execution owners. Tool runtime and replay
use the input module's preflight; the smoke command delegates to those modules.

Bio runtime composition uses `workflows.resources.compose_external_runtime`.
The domain adapter owns exclusive Bio tool grants. The shared composer validates
and constructs the runtime. The coordinator closes it even if evaluator setup fails.

Python callers can load a `GeneDiscoveryRunConfig` and call
`run_gene_discovery_config(config)`. The YAML CLI calls the same function.
Optional `inputs.phenotype` and `inputs.split_column` select the task. Existing
version-3 recipes retain their default target and split. The resolved recipe records
both values, so changing either changes the run digest. Memory identity also includes
the split column. Benchmark hit fraction and control labels remain protocol constants.

Frozen target mappings now require schema 2. Refit older mappings. The mapper records
the actual ordered TRAIN features; equal feature counts alone do not establish identity.
STATE validates the mapper before inference and verifies the returned matrix before scoring.

See [the repair report and current workflow](../../docs/apollo-bio/repair-report.md) for failure handling,
DeepSeek V4.1 smoke results, and validation limits. The earlier structural changes
are recorded in [the optimization record](../../docs/apollo-bio/structure-optimization-plan.md).

## Run the current demo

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

On the canonical A100-2 server, `examples/bio/build_vc_image_a100.sh` is the
reviewed path: it starts from `localhost/alphaapollo-state-apollo:v3`, which
already contains the pinned runtime and all eight Replogle checkpoints, and
keeps exactly the model selected by `STATE_BINDING` at `/models/state-model`.
`STATE_MODEL_DIR` supplies only the asset location; every model identity is
derived from and checked against that binding.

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

The binding shape is shown in `state-fewshot-k562.example.yaml`; a real binding
must use the immutable digest printed by the build script. On A100-2, the
reviewed K562 runtime is rebuilt with `build_vc_image_a100.sh` and
`PODMAN5_BIN` set to the installed Podman 5 binary.

`bio_retrieve` reads a staged JSONL snapshot rather than a predicted matrix, so it
ships in its own slim image instead of the STATE-derived one. That image needs no
STATE base and is built independently:

```bash
bash examples/bio/build_retrieval_image.sh
```

The result is `localhost/alphaapollo-bio-retrieval:v1`; set `BIO_RETRIEVAL_IMAGE_TAG`
to change it. Pass the printed `name@sha256:<digest>` reference to
`create_retrieval_sandbox`, which rejects mutable tags. Prepare the snapshot it reads
with `python -m alphaapollo.data_preprocess.bio.build_evidence_snapshot`; that step
reaches the network once during preparation and never at Agent time.

The snapshot format requires at least one record. If acquisition returns zero records,
the preparation CLI exits 2 with `empty_capture_unsupported` on stderr and leaves the
output files unchanged. An absent candidate/kind in a nonempty snapshot remains
`no_match`; provider failures do not use either outcome.
The builder returns PubMed bibliographic metadata, not abstracts or full text.
Malformed identifiers, failed summaries, and invalid snapshot field types are errors,
not evidence. The broader six-tool integration is tracked separately in #507.

For real-image acceptance, set `BIO_RETRIEVAL_IMAGE` to the built digest reference
and run `python -m pytest -q tests/common/execution/tools/bio/test_retrieval.py`.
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
`examples/bio/configs/gene_discovery.yaml`:

```bash
BIO_STATE_MODEL_DIR=/path/to/state-checkpoint \
BIO_STATE_MODEL_BINDING=alphaapollo/configs/bio/state/models/state-fewshot-k562.yaml \
BIO_PERTURBHD_DATASET_ID=replogle_k562_essential_full \
BIO_PERTURBHD_PARQUET=/path/to/perturbhd.parquet \
BIO_GPU=6 \
python examples/bio/run_gene_discovery.py \
  --config examples/bio/configs/gene_discovery.yaml \
  --validate-config
```

Remove `--validate-config` to run. Config mode writes `resolved-config.yaml`
and `config-digest.txt`; `demo_run.json` retains the same digest. Its
`inference_budget` block fixes candidate-cells, STATE calls, per-candidate cells,
and one seed per call. Config version 3 defines `experiment.task.rounds` as the
**STATE call limit, including the initial all-candidate scout**. It must equal
`inference_budget.max_state_calls`. `call_policy: up_to` allows the Agent to finish
before that limit. The packaged run uses this policy and exposes `state_predict`,
`artifact_get`, `response_analyze`, and `effect_to_hit_rank`. Omitting `call_policy`
or setting it to `exact` preserves the legacy requirement to complete every call.
One continuous Agent session chooses subsequent candidates and tools. Other granted
tools consume no STATE rounds; the session timeout still bounds the episode.
The initial scout is coordinator-selected and counts toward the budget.
`inference-budget.json` records every reservation, result, and failure. Completion
is checked against this ledger. Failed or unfinished inference blocks evaluation
under both policies. The evaluator receives the scout, accumulated automatic, and
final Agent rankings in one invocation after the final answer. The legacy
arguments remain available, but cannot mix with `--config`.
An allocation beyond a call, total-cell or per-candidate cap returns
`state_budget_exceeded` before inference or charging. The Agent can reduce an
allocation if capacity remains. This differs from a failed, already charged forward.

See [the optimization and validation report](../../docs/apollo-bio/structure-optimization-report.md) for measured behavior and limitations.

The workflow is: validate inputs and freeze the task → charge the shared scout →
give the Agent the input summary, evidence and budget → let it choose analysis,
new inference or a final answer → freeze the ranking → evaluate hidden outcomes.
The report records the call policy, actual call count and whether the Agent stopped
before the call limit. This protocol does not expose hidden evaluation feedback
during the episode.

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
`target_scoring: null` to reproduce raw global response magnitude. The calibrated
mode selects Ridge regularization with the scaler fitted inside each TRAIN CV fold,
records outer-fold predictions, freezes numeric coefficients before the scout, and
applies them to each live STATE matrix with a verified feature axis. No validation
or test targets enter fitting or Agent input. `effects` then means signed target
prediction (higher is better); `global_abs_effects` retains the original magnitude.
The run saves `frozen-target-mapping.json` with its digest, feature axis, TRAIN IDs,
alpha, training-fit R² and aggregate outer-fold metrics. Training R² is not held-out
performance. Full TRAIN OOF predictions stay in private-preparation/mapper-validation.json.
The input manifest and candidate policy are described in
[the validation workflow](../../docs/apollo-bio/readout-validation.md).

Each STATE manifest includes cumulative means, variation and observation counts.
`effect_std` is dispersion across completed calls. With one observation, zero does
not establish repeatability. Repeated model samples do not measure biological
confidence. Tool replies expose their existing input-artifact provenance; analysis
of the same matrix remains one shared prediction source, not independent validation.
DE on generated cells and downstream enrichment describe those simulations.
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
STATE replies declare `execution_mode`: `fresh_inference` or `cached_response`.
`response_analyze` summarizes existing scores; it does not analyze the cell matrix.
Ranking now requires an explicit `score_direction` (`higher_is_better` or
`absolute_magnitude`). Older artifacts without it receive
`missing_or_invalid_score_direction`; regenerate them with a declared scoring
contract rather than assuming that absolute magnitude matches the task.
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
      Follow task_context.state_call_policy: exact requires every call;
      up_to allows early completion. Read the remaining budget after inference.
      Choose analysis tools when they address a decision-relevant question.
```

The same prompt resolver supplies the adaptive and legacy Gene entry points and
the shared Drug proposer. `user_template`, `aggregate_feedback_instruction`, and
`fixed_tool_instruction` are also configurable. `user_template` must retain the
five named placeholders in the packaged template; invalid templates or unknown
keys fail during config loading. Resolved prompt text is included in the Gene
run's configuration digest, so editing instructions changes the run identity.
Tool descriptions and argument schemas currently remain in
`alphaapollo/common/execution/tools/bio/tool_executor.py`: `_TOOL_DEFINITIONS` owns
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

### Adaptive Agent decisions

The Agent owns the tool loop: read the task and scout, choose a question and action,
inspect the response, then continue or answer. It may use analysis before or after
STATE. There is no required sequence of tools. Hidden evaluation runs after its final
answer and never supplies feedback during this evidence-only episode.

The default window is 64 cells per candidate. The default per-candidate cap is now
256, leaving room for the scout and three follow-ups; the total cell budget still
limits allocations. `vc_evidence.budget` and STATE `remaining_budget` expose
`remaining_cells_by_candidate`, `eligible_candidate_ids`, and `max_candidates_next_call`.
A zero maximum means no further batch is affordable, even if call slots remain.

For an important STATE experiment, supply a concise `question`. The response manifest
and trajectory retain it. Omission remains supported by legacy callers. Analysis of
the same predicted matrix shares its evidence source; it is not a second biological
observation. Enable the task-bound analysis tools above when their image and reference
bindings are ready. Broader tool delivery remains tracked in
[PR #590](https://github.com/tmlr-group/AlphaApollo/pull/590).

Adaptive answers contain `ranking`, `rationale`, and a non-empty `evidence_refs` array.
Cite artifact IDs next to the conclusions they support, explain conflicts and why
investigation stopped. The coordinator rejects missing, duplicate, or unavailable
IDs. Reports retain `cited_artifact_refs` separately from all returned artifacts.
This checks evidence availability, **not** whether every interpretation is correct.
`response_analyze` also reports full cumulative coverage and the counts of candidates
with one or repeated observations. Missing observation counts remain null. A batch
shift in resampled candidates does not establish the behavior of untested candidates.
Legacy/fixed and Agent-only callers may omit citations. Adaptive report version 5
adds these citation records; the stored budget ledger remains version 1 because the
new capacity fields are derived, not persisted.

Compare allocation policies under one frozen scorer and maximum cell budget. A
same-evidence automatic ranking measures reranking only; it does not isolate allocation
benefits. Record actual cells, early stops, failures and independent policy arms.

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
python demo/serve.py
```

To substitute a local BIO run while retaining the bundled VLA and MATH replays:

```bash
python demo/serve.py --bio-runs runs/bio
```

The compatibility launcher can also receive explicit cross-domain recordings:

```bash
python examples/bio/run_ui.py \
  --runs runs/bio \
  --vla-bundle /path/to/robotics/viewer \
  --math-data /path/to/alphaapollo-math/scale-run-data.js
```

`demo/` is the only UI owner: `demo/adapters/` validates recorded domain data,
and `demo/ui/` owns rendering, static assets, and HTTP serving. This directory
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
`WorkflowExecutor`, while reusable evolution, STATE execution, evaluation, and
MCP contracts remain under `alphaapollo/common/`. A run where every external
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
and final interpretation. Its input is a deliberately constructed gene-level DE
fixture, so this validates model/MCP/tool callability but is not captured VC
evidence and does not replace Ruiqiu's sandbox receipt or the full BIO-PR-21
acceptance trace.

## Drug perturbation reliability smoke

`drug_perturbation_smoke.py` prepares a real Tahoe compound-dose verification
task from released `ST-HVG-Tahoe` outputs, then runs `compound_profile` and
`compound_similarity` through the canonical Bio sandbox. See
`docs/apollo-bio/drug-perturbation.md` for the task, label boundary, and exact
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
`docs/apollo-bio/plan.md`.

## External agent and provider

The default remains `codex_via_pi`. For a configured Pi provider, the fixed-path
CLI accepts `--agent pi --provider bio-deepseek --model deepseek-flash`.
The Gene Discovery YAML uses `runtime.agent: pi` and
`runtime.session.provider: bio-deepseek`. Agent-only uses top-level `agent` and
`provider`. Both entry points validate the session before executing it.

Register the provider in Pi's `models.json` (or an isolated directory selected by
`PI_CODING_AGENT_DIR`):

```json
{"providers":{"bio-deepseek":{
  "baseUrl":"https://api.deepseek.com",
  "api":"openai-completions",
  "apiKey":"$OPENAI_API_KEY",
  "models":[{"id":"deepseek-flash"}]
}}}
```

Load your local `.env` into the calling process with `load_dotenv` before invoking
the Python entry point. The CLI does not load an arbitrary `.env` implicitly.
The provider name must match Pi's registration. A conflicting provider for
`codex_via_pi` is rejected; it is not silently replaced.

Explicit `proposal_top_k` values must fit the candidate set. Report hydration
verifies stored bytes against their artifact ID and fails on a hash mismatch.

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
[the review validation record](../../docs/apollo-bio/tool-bundle-review-validation.md).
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

The opt-in `tests/examples/bio/test_tool_bundle_real.py` also compares results with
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
