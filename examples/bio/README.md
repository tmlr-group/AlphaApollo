# Apollo-Bio example

This directory is reserved for local inputs and outputs used by the current
STATE-backed gene-discovery demo. Generated data and model artifacts must stay
out of Git.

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
and one seed per call. The coordinator runs one all-candidate scout. Each Agent
round selects one candidate batch. `inference-budget.json` records every
reservation, result, and failure. The evaluator receives the scout ranking and
final Agent ranking in one invocation after the last round. The legacy
arguments remain available, but cannot mix with `--config`:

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

The Agent is granted only `state_predict`. Apollo starts from the exact VC-only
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
