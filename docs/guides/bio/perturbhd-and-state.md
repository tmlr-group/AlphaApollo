# PerturbHD and STATE Operations

This guide covers how Apollo-Bio prepares the PerturbHD benchmark and runs Arc Institute STATE
virtual-cell (VC) inference against it:

1. [Canonical PerturbHD task freeze](#canonical-perturbhd-task-freeze): offline reconstruction,
   the `Ready` freeze handoff, trust boundaries, commands, and real-data validation gates.
2. [STATE checkpoint eligibility](#state-checkpoint-eligibility): offline compatibility and
   leakage audit of STATE checkpoints against a `Ready` PerturbHD freeze.
3. [Resident STATE execution](#resident-state-execution): persistent GPU workers, CUDA Graph
   mode, memory guards, and the engineering benchmark.
4. [Evidence-checked STATE research rounds](#evidence-checked-state-research-rounds): an opt-in
   multi-round hypothesis, allocation, and interpretation protocol.

## Canonical PerturbHD task freeze

This pipeline reconstructs and freezes the model-independent PerturbHD benchmark. It does not
select a STATE checkpoint, shrink an index to model coverage, run an Agent, or claim a formal
result before the final decision is `Ready`.

To run it, set up the [environments](#environments), run the [commands](#commands) in order, and
follow the [validation gates](#validate-the-pipeline-with-real-data).

### End-to-end data flow

PerturbHD has one offline preparation flow and three runtime trust boundaries. The protected
evaluator never receives a VC matrix: it scores only the final ranking submitted by the Agent.

```text
Raw PerturbHD sources
  -> source verification and canonical splits
  -> raw reconstruction
     |-> public task contract + candidate index -> Ready freeze
     `-> protected effects + labels -> digest-pinned evaluator image

Ready freeze -> PerturbHD dataloader -> Agent sandbox
Agent --state_predict(candidate_ids)--> trusted tool broker -> VC sandbox
Agent <--effects + response-manifest artifact id-------------'
Agent --analysis tool(artifact id)--> Analysis sandbox -> bounded evidence
Agent -> RankingSubmission -> trusted grader -> Evaluator sandbox
Agent/final report <- aggregate metrics <--------------------'
```

Sandboxes:

- **Minimum runtime:** Agent, VC, and Evaluator sandboxes.
- **Analysis sandbox:** added when a run grants `anndata_qc`, `differential_expression`,
  `pathway_enrich`, or related scientific tools.
- VC and Analysis reuse the canonical `BioToolSandbox` transport with separate images and
  resource profiles. STATE requires a GPU and a pinned checkpoint; analysis is normally CPU-only
  and called multiple times.
- The Evaluator sandbox is always separate because its image contains protected labels.

Only the trusted preprocessing job inspects raw source bytes. Reconstruction publishes two
projections:

- **Public projection:** task identity, complete ordered candidate index, split provenance, and
  label-free public task rows.
- **Protected projection:** measured effects, hit labels, and the evaluator build manifest,
  sealed with canonical grader code and the grading recipe into a digest-pinned OCI image.

The `Ready` freeze copies only public task files. The evaluator image stays in trusted Podman
storage, and `evaluator_binding.json` records its immutable `image@sha256:digest` reference.
Copying a freeze to another host does not copy the image; deployment must preload the exact image
under the trusted grader account.

The freeze keeps task identity independent of any STATE model and publishes no basal H5AD.
Downstream runtime composition must therefore bind the task-visible basal artifact that
`state_predict` requires. A missing binding fails before an Agent starts; it never silently
disables VC calls.

### Runtime handoff

**Dataloader to Agent.**

- The PerturbHD dataloader accepts a freeze root only after the decision and manifest prove
  `Ready`.
- It verifies every unit binding and returns twelve ranking tasks (one per dataset/seed unit).
  Candidate rows belong to a ranking task and are not independent workflow inputs.
- The trusted composition root gives the Agent only the current task's public projection. It
  never mounts the freeze root, protected unit directory, evaluator binding, or Podman storage
  into the Agent sandbox.

**Agent to VC and analysis tools.** The Agent calls `state_predict` with candidate identifiers,
never host paths, model paths, images, or container arguments:

```json
{"tool":"state_predict","arguments":{"candidate_ids":["TP53","MYC"]}}
```

1. The trusted tool broker resolves the composition-bound basal artifact, generates the candidate
   TSV from the frozen vocabulary, verifies `ArtifactStore` hashes, and copies both inputs into
   the VC sandbox.
2. The STATE checkpoint is baked into the digest-pinned VC image. Host and container SHA-256
   checks must agree before inference.
3. The response exposes bounded effects plus a response-manifest artifact ID; the predicted-cell
   H5AD stays in `ArtifactStore`:

   ```json
   {
     "effects":{"TP53":0.82,"MYC":0.41},
     "response_manifest_artifact_id":"artifact-state-response-123"
   }
   ```

4. When granted, the Agent passes that manifest ID to `anndata_qc`, `differential_expression`,
   or other analysis tools; `pathway_enrich` consumes the DE artifact.
5. The executor accepts only artifacts granted to the current run, copies verified bytes into a
   fresh Analysis sandbox, and returns bounded JSON evidence and new artifact IDs without host
   paths.

Only the final complete `RankingSubmission` crosses the evaluator boundary.

**Agent to protected evaluator.** The trusted grader revalidates that the ranking covers the
frozen evaluation index exactly once with finite scores, consumes the validation budget or
test-once claim, and pipes label-free JSON over stdin to a fixed command:

```json
{
  "schema_version":1,
  "submissions":{"validation":[{"pert":"TP53","pheno":"P1","hit_score":0.9}]}
}
```

The digest-pinned evaluator image joins scores with internal protected labels under
`--network=none`, with no host mounts, no capabilities, and a read-only root filesystem. Stdout
may contain only the aggregate schema:

```json
{
  "schema_version":1,
  "aggregates":{"validation":{"recall_at_budget":0.61,"recall_at_fdr":0.48}}
}
```

Failure handling:

- The host rejects extra fields, mismatched submission names, non-finite or out-of-range
  metrics, oversized output, and malformed JSON.
- Evaluator stderr is discarded and failures are redacted.
- Bounded validation metrics may return to the Agent. Final metrics go directly to the durable
  result and cannot inform another optimization round.

### Sandbox access matrix

| Boundary | Reads | Returns | Must not access |
| --- | --- | --- | --- |
| Agent sandbox | Current public task and granted tool results | Tool calls and ranking | Protected files, container socket, evaluator storage |
| VC sandbox | Bound public basal artifact, host-generated candidates, baked checkpoint | Effects and predicted-cell artifact | Benchmark labels and evaluator image |
| Analysis sandbox | Granted VC/analysis artifacts | Bounded QC, DE, pathway evidence | Arbitrary host paths and benchmark labels |
| Evaluator sandbox | Ranking on stdin and image-internal labels | Aggregate metrics on stdout | Network, host mounts, Agent workspace |

Python objects and module boundaries are not security boundaries. The Agent and trusted grader
must not share an OS account, Podman/Docker socket, container storage, or Python process.

### Configuration authority and trust boundaries

| Config | Role |
| --- | --- |
| `alphaapollo/configs/domains/bio/dataset/perturbhd.yaml` | Identifies the `Ready` freeze consumed by the domain dataloader. Deployments must override its unresolved path and never commit machine-specific absolute paths. |
| `alphaapollo/configs/domains/bio/grader/bio_perturb_hd.yaml` | The single grading recipe. Reconstruction records its resolved metric values; evaluator-image construction embeds them and binds the grading-config digest; freeze acceptance and runtime composition reject a digest mismatch before Podman starts. Recorded values are provenance, not a second override path. |

Module ownership (all under `alphadiana`, the AlphaDiana package):

| Module | Owns |
| --- | --- |
| `alphadiana.data_preprocess.bio.task_package` | model-independent task identity and checkpoint coverage/leakage checks |
| `alphadiana.data_preprocess.bio.perturbhd.contracts` | versioned public, coordinator-only, protected, evidence, and freeze contracts |
| `alphadiana.data_preprocess.bio.perturbhd.conformance` | official-archive Gate A replay |
| `alphadiana.data_preprocess.bio.perturbhd.source_and_splits` | source verification and derived split evidence |
| `alphadiana.data_preprocess.bio.perturbhd.split_generation` | content-bound official `cell-gears` split generation and receipt |
| `alphadiana.data_preprocess.bio.perturbhd.reconstruction` | raw Gate B and twelve-unit reconstruction |
| `alphadiana.data_preprocess.bio.perturbhd.evaluator_image` | sealing protected labels into a digest-pinned OCI evaluator |
| `alphadiana.data_preprocess.bio.perturbhd.freeze` | the final decision and `Ready`-only public handoff |
| `alphadiana.data_preprocess.bio.perturbhd.dataloader` | loading twelve public ranking tasks from a `Ready` freeze |
| `alphadiana.data_preprocess.bio.perturbhd.evaluator` | binding tasks to the canonical protected grader |
| `alphadiana.scorer.bio` | canonical aggregate-only grader and Podman isolation boundary |

Agents receive only the task contract, ordered candidate identities, and public task rows.
`resolve_ready_task_handoff()` verifies coordinator bindings against the `Ready` freeze manifest
before composing a model or Agent run.

### Environments

Gate A (official aggregate-metric replay) is reproducible with Python 3.12.12 and:

```bash
python -m pip install -e ".[perturbhd-conformance]"
```

Raw Gate B (reconstruction from raw data) and official GEARS split generation require a separate
reviewed Linux environment. Do not install their Torch, CUDA, `cell-gears`, Scanpy, or pySCENIC
dependencies into a runtime-only or macOS AlphaApollo environment.

### Commands

Let `OUT` be an external output directory, `CACHE` an external source cache, and `ARCHIVE` the
pinned official `analysis_data.zip`.

```bash
python -m alphacore_cli.evaluation.bio_perturbhd verify \
  --scope gate-b --cache-root "$CACHE" --output-root "$OUT"

python -m alphacore_cli.evaluation.bio_perturbhd conform \
  --archive "$ARCHIVE" --output-root "$OUT" --strategy tabpfn_100pcs

python -m alphacore_cli.evaluation.bio_perturbhd build splits \
  --archive "$ARCHIVE" --output-root "$OUT/split-reference"

# Run only inside the exact reviewed cell-gears environment. The runner derives
# its code/environment identities and rebuilds the reference from the pinned
# analysis archive in CACHE; callers cannot provide any provenance identity.
python -m alphacore_cli.evaluation.bio_perturbhd build owned-splits \
  --cache-root "$CACHE" \
  --output-root "$OUT"

python -m alphacore_cli.evaluation.bio_perturbhd build unit \
  --unit nadig_hepg2_essential_full-seed1 \
  --cache-root "$CACHE" \
  --split-build "$OUT/split-build" \
  --conformance-report "$OUT/reports/conformance-gate-a.json" \
  --archive "$ARCHIVE" --output-root "$OUT"

python -m alphacore_cli.evaluation.bio_perturbhd build all-units \
  --cache-root "$CACHE" \
  --split-build "$OUT/split-build" \
  --conformance-report "$OUT/reports/conformance-gate-a.json" \
  --archive "$ARCHIVE" --output-root "$OUT"
```

After all twelve unit bundles pass, build each evaluator image with that unit's private directory
as the output root:

```bash
python -m alphacore_cli.evaluation.bio_perturbhd build image \
  --unit-root "$OUT/scale/units/UNIT_ID" \
  --base-image "REGISTRY/IMAGE@sha256:DIGEST" \
  --base-image-license PSF-2.0 \
  --image-name "localhost/perturbhd-evaluator:UNIT_ID" \
  --output-root "$OUT/scale/units/UNIT_ID/private"
```

Then decide readiness:

```bash
python -m alphacore_cli.evaluation.bio_perturbhd freeze \
  --conformance-report "$OUT/reports/conformance-gate-a.json" \
  --split-build "$OUT/split-build" \
  --reconstruction-report "$OUT/reconstruction/reports/reconstruction-gate-b.json" \
  --scale-report "$OUT/scale/reports/scale-report.json" \
  --units-root "$OUT/scale/units" \
  --output-root "$OUT"
```

Exit codes for report-producing commands:

| Code | Meaning |
| --- | --- |
| `0` | passed or `Ready` |
| `1` | failed or `Not ready` |
| `2` | `Inconclusive`: names missing external evidence; not a failed scientific comparison |

### Output layout

```text
OUT/
├── reports/
│   ├── source-verification.json
│   └── conformance-gate-a.json
├── split-build/
│   ├── splits/{dataset}-seed{n}.json
│   └── reports/
│       ├── source-verification.json
│       ├── split-build.json
│       └── split-generation-receipt.json   # official owned runner only
├── reconstruction/
│   └── reports/reconstruction-gate-b.json
├── scale/
│   ├── reports/
│   │   ├── source-verification.json
│   │   └── scale-report.json
│   └── units/{dataset}-seed{n}/
│       ├── public/
│       │   ├── task_contract.json
│       │   ├── candidate_index.json
│       │   ├── split_manifest.json
│       │   └── public_tasks.jsonl
│       └── private/
│           ├── effects.parquet
│           ├── labels.parquet
│           ├── evaluator_build_manifest.json
│           ├── reconstruction_report.json
│           └── evaluator-image/
│               ├── evaluator_binding.json
│               └── evaluator_image_report.json
└── freeze/
  ├── reports/
  │   ├── freeze-decision.json
  │   └── freeze-manifest.json            # present only when Ready
  └── units/{dataset}-seed{n}/             # present only when Ready
    ├── task_binding.json                # portable paths relative to this unit
    └── public/
      ├── task_contract.json
      ├── candidate_index.json
      ├── split_manifest.json
      └── public_tasks.jsonl
```

All generation directories are staged and atomically published. Non-passing scale output is
report-only; protected partial units are removed.

### Reference Hallmark lineage

Official PerturbHD artifacts use MSigDB `2023.1.Hs` Hallmark bytes, and the task contract pins
those bytes.

- The pinned upstream script sets `MSIGDB_VER = "2026.1.Hs"`, but `gseapy==1.1.11` implements
  `get_gmt()` as a class method, so calling it through that instance uses the default `2023.1.Hs`
  argument.
- Raw replay with the pinned `2023.1` bytes matches official effects exactly.
- Moving to `2026.1` would define a new benchmark version rather than reproduce this one.

### Current limitation

Two gaps keep source verification `Inconclusive`. Neither may be bypassed to publish a `Ready`
freeze.

- **License.** The source registry pins observed public raw-data, analysis-archive, and Hallmark
  bytes, but the upstream repository has no root license. Its metrics package declares MIT, while
  the reconstruction analysis code has no reviewed license grant. Source verification remains
  `Inconclusive` until reviewed.
- **Split provenance.** All twelve generated `cell-gears==0.1.2` memberships match
  artifact-derived references exactly, but imported manifests remain `Inconclusive` until a
  content-bound owned generation receipt exists.

### Validate the pipeline with real data

Validate sequentially through independent gates before running any Agent:

1. **Pin and verify every source.** Review identities and licenses in `source_registry_v1.json`,
   populate `$CACHE`, and run
   `python -m alphacore_cli.evaluation.bio_perturbhd verify --scope all --cache-root "$CACHE" --output-root "$OUT"`.
   Accept only a `passed` report whose observed sizes, revisions, and SHA-256 values match the
   registry. Do not patch `Inconclusive` reports.
2. **Reproduce official aggregate metrics (Gate A).** Run
   `conform --archive "$ARCHIVE" --output-root "$OUT" --strategy tabpfn_100pcs`. Require exact
   agreement across all 12 evaluated streams and 56 dataset/method/metric cells before sealing
   metric code into any evaluator image.
3. **Reproduce official GEARS splits.** Run `build owned-splits` inside the reviewed Linux
   environment with `cell-gears==0.1.2`. Require exact membership parity against the pinned
   reference and an owned split-generation receipt.
4. **Run raw Gate B before scaling out.** Reconstruct `nadig_hepg2_essential_full-seed1` via
   `build unit`. Verify exact candidate-index/hit-assignment digests and reconstructed-effect
   tolerances before generating the remaining eleven units.
5. **Build all twelve units and evaluator images.** Run `build all-units`, then `build image` per
   unit under the trusted evaluator OS account. Require:
   - a digest-pinned, license-reviewed base image;
   - verified task, candidate-index, labels, grader-bundle, and grading-config digests;
   - matching OCI labels (`podman image inspect`);
   - a passing in-image smoke comparison against the host grader;
   - removal of the temporary label-bearing build context.
6. **Publish and reload the `Ready` handoff.** Run `freeze`, then load through an external
   dataset YAML (`type: perturbhd` and `freeze_root: /absolute/deployment/path/to/freeze`).
   Verify twelve tasks in canonical order. Relocate the public freeze directory and reload to
   confirm portability, then mutate one public byte to confirm fail-closed loading.
7. **Compare the protected evaluator to an independent oracle.** Score fixed archive rankings in
   trusted staging and verify `Recall@Budget` and `Recall@FDR` against both Gate A and an
   independent reference across all covered cells. Run negative probes (incomplete, duplicate,
   extra, and non-finite scores; mutable image tag; mismatched binding/config digest; oversized
   output; output containing a `labels` field). Every probe must fail without exposing stderr,
   paths, or candidate-level truth.

## STATE checkpoint eligibility

This workflow is an offline compatibility and leakage audit. It does not run STATE, score a
model, read protected PerturbHD outcomes, or modify a frozen candidate index.

The formal report evaluates the reviewed eight-model STATE inventory against the twelve tasks
from one `PerturbHDFreezeDecision` v1 with status `Ready`. Tasks are loaded strictly through the
public PerturbHD loaders:

```python
dataset_config = load_perturbhd_dataset_config(path)
tasks = load_perturbhd_tasks(dataset_config)
```

It then loads all eight packaged STATE bindings and their digest-verified public mappings, and
produces one `StateEligibilityReport` v1 with exactly 96 ordered model/task rows.

### Eligibility command and external gate

```bash
python scripts/run_state_eligibility.py \
  --dataset-config /path/to/perturbhd.yaml \
  --review-inventory /path/to/state-eligibility-reviews.json \
  --output-dir /path/to/evidence
```

The dataset YAML contains only:

```yaml
type: perturbhd
freeze_root: /path/to/ready-freeze
```

- The review inventory binds each model to a `model_spec_digest`, one optional
  `phenotype_projection_digest`, and four independent license reviews (`code`, `model_weights`,
  `input_data`, `output`).
- Omitting the inventory leaves the projection and all four license checks `unresolved`.
- The command writes `state-eligibility-report.json` atomically without using a GPU or launching
  inference.
- Formal consumption refuses any freeze whose real decision is not `Ready` with twelve verified
  units. Legacy manifests with machine-local paths, protected-label references, or no matching
  `Ready` decision are rejected.

### Row decisions

Each row checks and records:

- complete perturbation coverage without filtering or reordering;
- train/validation overlap and reviewed test membership;
- cell-context and fixed `X_hvg` input compatibility;
- ordered STATE gene and PerturbHD phenotype identities;
- independent `code`, `model_weights`, `input_data`, and `output` license dispositions;
- immutable evidence identities and one explicit reason.

| Row status | Meaning |
| --- | --- |
| `eligible` | every check passed |
| `ineligible` | at least one reviewed incompatibility exists; takes precedence over `unresolved` |
| `unresolved` | no incompatibility is established, but required evidence is missing |

Structural failures (non-`Ready` freeze, incomplete model inventory, digest drift, or fewer than
twelve tasks) halt generation before any report is written.

Axis compatibility is fail-closed: a reviewed `phenotype_projection_digest` must link the ordered
STATE gene axis to the ordered PerturbHD phenotype axis. Without that evidence, an otherwise
compatible row stays `unresolved`; matching dimensions or names never prove compatibility.

## Resident STATE execution

The Agent versus Agent+STATE runner can keep one resident worker per cell/model binding, and
several workers can stay loaded on the same operator-bound GPU. This removes repeated container
startup, runtime imports, and checkpoint loading across episodes. The packaged native TSV padding
also expands observation metadata with a single concatenation instead of row-by-row insertion.

The scientific recipe is unchanged:

- four episode workers, four LLM requests, and one active STATE operation per GPU;
- every call still runs fresh inference with newly staged inputs, predictions, artifact hashes,
  and a sandbox receipt;
- the TRAIN-only readout, call budget, native sampling, candidate order, `B=1` windows, clipping,
  and gene-axis restoration stay on the canonical STATE path.

### Enabling resident execution

1. Build the VC image with `examples/bio/build_vc_image.sh` or
   `examples/bio/build_vc_image_a100.sh`. Both package the resident worker and native patch.
2. Review the built image and update the immutable runtime binding to its `@sha256:` digest,
   keeping the checkpoint and model spec unchanged. Complete eligibility and asset checks.
3. Configure `state_execution` in the operator runtime YAML (`mode` is `native`, `resident`, or
   `resident_graph`; both limits default to 12):

   ```yaml
   state_execution:
     mode: resident
     gpu_memory_limit_gib: 12
     min_free_gib: 12
   ```

4. Run experiment preflight. Resident preflight starts and verifies every configured worker,
   records `state-runtime.json`, and tears the workers down. Execution runs keep workers until all
   active episodes finish, then tear them down.

Omitting `state_execution` or setting `mode: native` keeps per-call execution.

### Lifecycle, memory guards, and evidence

**Admission and GPU sharing.**

- Each resident worker requires one visible GPU with free memory of at least
  `gpu_memory_limit_gib + min_free_gib`.
- `gpu_memory_limit_gib` caps per-worker PyTorch allocations (an allocator ceiling, not reserved
  memory). `min_free_gib` enforces shared-card headroom before each forward pass and after each
  request.
- To share a card, assign the same `gpu` across cell sections in `unit_assets.yaml`. The runner
  routes workers by task unit ID with separate containers and workspaces, loads models
  sequentially before LLM requests (tearing down already-started workers on failure), and
  serializes inference through the per-GPU lock.
- The runtime manifest uses `schema_version: 2`, keyed under `workers[unit_id].gpu` and
  `workers[unit_id].manifest`.

**CUDA Graph mode (`resident_graph`).**

- Captures native `B=1` forward passes for 8-cell target windows and 64-cell control windows,
  with FP32 arithmetic and TF32 disabled, keeping the trained `cell_sentence_len=64`.
- Every first capture verifies predictions bit-for-bit against eager execution; any mismatch
  fails the worker. Shapes outside the 8/64 windows are rejected.
- Enable it per reviewed model only after that model's paired engineering benchmark passes.

**Isolation and transport.**

- Network access and host mounts stay disabled; the image is digest-pinned, root is read-only,
  and the worker runs as the unprivileged Bio user. Only STATE can hold the resident lease.
- Files stream through fixed allowlisted worker argv over `podman exec` stdin/stdout, with
  bounded buffers and per-call deadlines. Fixed input/output/request/result paths are cleared
  before staging and after verified publication.
- **conmon requirement.** Check the active monitor with
  `podman info --format '{{.Host.Conmon}}'`. With Podman 5.8.3, system `conmon` 2.0.25 truncated
  binary exec downloads (caught by output hash checks), while `conmon` 2.2.1 passed consecutive
  8 MiB byte-exact transfers. Configure a matching `conmon` through `containers.conf` or
  `--conmon` before benchmarking.

**Provenance and failure handling.**

- Sandbox policy digests also bind the worker manifest, worker entrypoint, binary transport, and
  persistent lifecycle.
- `backend_revision` records the manifest digest, which captures the checkpoint, Torch version,
  mode, FP32/TF32 settings, memory guards, CPU threads, and the absence of prediction caching.
  Preflight receipts bind the runtime manifest file hash.
- The resident process has an 86,400-second cumulative CPU limit. Per-call wall timeouts honor
  the VC profile limit and shorter execution-context deadlines, and kill the container on
  timeout.
- Any execution, validation, or cleanup failure invalidates the worker (no reuse), cancels queued
  episodes, and lets active episodes record actual consumption.

**Measured A100 verification.** On one 40 GiB A100, two independent workers on the released K562
checkpoint (one `resident`, one `resident_graph`) passed eight native comparisons (scout 100,
append 5, reordered append with new seed, singleton in each mode) with bit-exact prediction
matrices, observation metadata, gene axes, and effects. Minimum observed free memory was
38,103 MiB, returning to 40,465 MiB after teardown. Four-cell deployments still require per-model
real-image and aggregate-memory validation.

### Engineering benchmark

Inputs: reviewed public or released data, namely a candidate TSV with at least 100 unique rows
(`num_cells=8`) and basal AnnData with 64 controls on the checkpoint's gene axis. The native
binding may reference the prior image; the optimized image must hold the same model with a
freshly reviewed runtime.

```bash
python examples/bio/benchmark_state_runtime.py \
  --binding state-binding.yaml \
  --optimized-image 'registry/state-resident@sha256:REPLACE_WITH_DIGEST' \
  --basal basal.h5ad --candidates candidates.tsv \
  --gpus GPU_UUID_1 GPU_UUID_2 --agents 4 --repeats 3 \
  --out state-runtime-benchmark
```

Workloads:

1. Four cold native oracle requests: 100-candidate scout, 5-candidate append, reordered append
   with new seed, and singleton.
2. For both `resident` and `resident_graph`: 100 serial singletons, one 100-candidate bulk call,
   and concurrent simulated agents. Each agent runs three dependent rounds (scout 100, then two
   5-candidate appends), sharing the session/artifact store with distinct call IDs and receipts.

The benchmark compares prediction matrices, observation metadata, gene axes, and effects across
paired requests and fails on any difference. `summary.json` times the full sandbox path (staging,
verification, publication, queue wait). It separates startup from call latency and reports
serial/bulk time, target-cell throughput, and concurrent latency alongside image/input digests.
No LLM API or protected TEST grader is invoked.

## Evidence-checked STATE research rounds

This opt-in protocol (`hypothesis_loop_v1`) makes the Agent lock a hypothesis before each STATE
call and cite exact evidence when interpreting it. Run it with:

```bash
python -m examples.bio.run_gene_discovery --config examples/bio/configs/research_protocol.yaml
```

The example runs one scout plus two Agent-directed STATE calls. Keep `experiment.task.rounds`,
`inference_budget.max_state_calls`, and its unique `seed_schedule` aligned; the scout counts as
one round. The inference ledger still enforces candidate-cell and per-candidate caps.

### Tool budgets and grants

- `research_protocol.max_tool_calls_per_inference` defaults to `20` (valid range `3–1000`).
- Each Agent round opens a fresh external session. Planning, STATE, interpretation, and rejected
  attempts share this budget; raising it never increases STATE calls.
- Configure adaptive tools in `experiment.tools` (artifact access, response analysis, ranking,
  matrix inspection, feature lookup, QC, DE, pathway enrichment, database retrieval) alongside
  `state_predict`. The two record tools (`record_experiment_plan`,
  `record_experiment_interpretation`) are added automatically without duplicates.
- Analysis and retrieval tools require their existing bindings and may run before planning or
  after STATE. Fresh sessions receive prior completed STATE artifact grants for cross-round
  analysis.
- Unknown and evaluator tools are rejected before execution.
- The example inherits its database config from `gene_discovery.yaml`.

### Round contract

1. Research prompts enforce evidence-only feedback and declare the discovery-budget count.
2. Before STATE runs, the Agent locks a hypothesis, ordered candidate allocation, expected
   observation, and falsification condition. Only one STATE claim succeeds per round.
3. The interpretation must cite `1–20` distinct allocated candidates, the current response
   manifest, and exact finite numeric effects. Incorrect claims may be corrected within the
   remaining tool budget.
4. A completed interpretation closes the round before the next session starts. Incomplete rounds
   block final evaluation.

### Notebook limits and accounting

- The single private `research-rounds.json` is locked and atomically replaced. Public notebooks
  strip transport nonces and execution claims.
- Limits: `2,000` characters per explanatory field, `16 KiB` per private round, and `128 KiB` for
  the full notebook. Oversized updates fail without truncating history.
- Successful inference stays charged even if response publication fails. Unknown outcomes require
  manual inspection rather than automatic STATE replay.
- Gene Discovery run configs (`version: 3`) without `research_protocol` keep their existing
  projection and digest.

### Retained run evidence

| Content | Owner / retained file |
| --- | --- |
| Resolved configuration and identity | `resolved-config.yaml`, `config-digest.txt`; six-tool runs retain `resolved-tool-bundle.json` |
| Model input, requests, responses, available reasoning, usage, and runtime metadata | `agent-audit/**/trajectory/workflow-step-*.json`, canonical Workflow recorder |
| Complete tool calls, responses, and artifact references | Canonical Agent turns and Environment transitions; scout in `scout-trajectory.json` |
| STATE input/output hashes, receipts, matrices, and effects | `tool-artifacts/`, `inference-budget.json`, and bound round records |
| Accepted plans and checked interpretations | `research-rounds.json`; sanitized records in `demo_run.json` |
| Complete final ranking and aggregate results | `demo_run.json` → `final_prediction`, `comparison` |

- Trajectories are written before proposal parsing, preserving timeout and invalid-answer runs.
- Provider-exposed reasoning is retained when present and omitted when absent.
- Environment/auth variables are never copied into exported configs, operator evidence stays
  local, and protected evaluator labels never enter Agent inputs.
