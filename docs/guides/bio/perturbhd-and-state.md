# PerturbHD and STATE Operations

This guide covers the operational lifecycle for PerturbHD and Arc Institute STATE in Apollo-Bio:

1. [Canonical PerturbHD task freeze](#canonical-perturbhd-task-freeze): offline reconstruction, Ready freeze handoff, trust boundaries, commands, and real-data validation gates.
2. [STATE checkpoint eligibility](#state-checkpoint-eligibility): offline compatibility and leakage audit of STATE checkpoints against a Ready PerturbHD freeze.
3. [Resident STATE execution](#resident-state-execution): persistent GPU worker execution, CUDA Graph mode, memory guards, and the engineering benchmark.
4. [Evidence-checked STATE research rounds](#evidence-checked-state-research-rounds): opt-in multi-round hypothesis, allocation, and interpretation protocol.

## Canonical PerturbHD task freeze

This pipeline reconstructs and freezes the model-independent PerturbHD benchmark. It does not select a STATE checkpoint, shrink an index to model coverage, run an Agent, or claim a formal result before the final decision is `Ready`.

### End-to-end data flow

PerturbHD has one offline preparation flow and three runtime trust boundaries. The protected evaluator never receives a Virtual Cell matrix: it scores only the final ranking submitted by the Agent.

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

The minimum runtime uses Agent, VC, and Evaluator sandboxes. Runs that grant `anndata_qc`, `differential_expression`, `pathway_enrich`, or related scientific tools also use an Analysis sandbox. VC and Analysis reuse the canonical `BioToolSandbox` transport with separate images and resource profiles: STATE requires a GPU and a pinned checkpoint, while analysis is normally CPU-only and called multiple times. The Evaluator sandbox is always separate because its image contains protected labels.

Raw source bytes are inspected only by the trusted preprocessing job. Reconstruction publishes two projections:

- **Public projection**: task identity, complete ordered candidate index, split provenance, and label-free public task rows.
- **Protected projection**: measured effects, hit labels, and the evaluator build manifest, sealed with canonical grader code and the grading recipe into a digest-pinned OCI image.

The Ready freeze copies only public task files. The evaluator image stays in trusted Podman storage, and `evaluator_binding.json` records its immutable `image@sha256:digest` reference. Copying a Ready freeze to another host does not copy the image; deployment must preload the exact image under the trusted grader account.

Because the freeze keeps task identity independent of any STATE model, downstream runtime composition must bind the task-visible basal artifact required by `state_predict`. No basal H5AD is published by the freeze; absence of that binding fails before an Agent starts rather than silently disabling VC calls.

### Runtime handoff

- **Dataloader to Agent**: The PerturbHD dataloader accepts a freeze root only after the decision and manifest prove `Ready`. It verifies every unit binding and returns twelve ranking tasks (one per dataset/seed unit). Candidate rows belong to a ranking task and are not independent workflow inputs. The trusted composition root gives the Agent only the current task's public projection and never mounts the freeze root, protected unit directory, evaluator binding, or Podman storage into the Agent sandbox.
- **Agent to VC and analysis tools**: The Agent calls `state_predict` with candidate identifiers, never host paths, model paths, images, or container arguments:

```json
{"tool":"state_predict","arguments":{"candidate_ids":["TP53","MYC"]}}
```

The trusted tool broker resolves the composition-bound basal artifact, generates the candidate TSV from the frozen vocabulary, verifies `ArtifactStore` hashes, and copies both inputs into the VC sandbox. The STATE checkpoint is baked into the digest-pinned VC image, and host/container SHA-256 checks must agree before inference. The response exposes bounded effects plus a response-manifest artifact ID while the predicted-cell H5AD stays in `ArtifactStore`:

```json
{
  "effects":{"TP53":0.82,"MYC":0.41},
  "response_manifest_artifact_id":"artifact-state-response-123"
}
```

When granted, the Agent passes that manifest ID to `anndata_qc`, `differential_expression`, or other analysis tools; `pathway_enrich` consumes the DE artifact. The executor accepts only artifacts granted to the current run, copies verified bytes into a fresh Analysis sandbox, and returns bounded JSON evidence and new artifact IDs without host paths. Only the final complete `RankingSubmission` crosses the evaluator boundary.

- **Agent to protected evaluator**: The trusted grader revalidates that the ranking covers the frozen evaluation index exactly once with finite scores, consumes the validation budget or test-once claim, and pipes label-free JSON over stdin to a fixed command:

```json
{
  "schema_version":1,
  "submissions":{"validation":[{"pert":"TP53","pheno":"P1","hit_score":0.9}]}
}
```

The digest-pinned evaluator image joins scores with internal protected labels under `--network=none`, no host mounts, no capabilities, and a read-only root filesystem. Stdout may contain only the aggregate schema:

```json
{
  "schema_version":1,
  "aggregates":{"validation":{"recall_at_budget":0.61,"recall_at_fdr":0.48}}
}
```

The host rejects extra fields, mismatched submission names, non-finite or out-of-range metrics, oversized output, and malformed JSON. Evaluator stderr is discarded and failures are redacted. Bounded validation metrics may return to the Agent; final metrics go directly to the durable result and cannot inform another optimization round.

### Sandbox access matrix

| Boundary | Reads | Returns | Must not access |
| --- | --- | --- | --- |
| Agent sandbox | Current public task and granted tool results | Tool calls and ranking | Protected files, container socket, evaluator storage |
| VC sandbox | Bound public basal artifact, host-generated candidates, baked checkpoint | Effects and predicted-cell artifact | Benchmark labels and evaluator image |
| Analysis sandbox | Granted VC/analysis artifacts | Bounded QC, DE, pathway evidence | Arbitrary host paths and benchmark labels |
| Evaluator sandbox | Ranking on stdin and image-internal labels | Aggregate metrics on stdout | Network, host mounts, Agent workspace |

Python objects and module boundaries are not security boundaries. The Agent and trusted grader must not share an OS account, Podman/Docker socket, container storage, or Python process.

### Configuration authority and trust boundaries

- `alphaapollo/configs/domains/bio/dataset/perturbhd.yaml` identifies the Ready freeze consumed by the domain dataloader; deployments must override its unresolved path and never commit machine-specific absolute paths.
- `alphaapollo/configs/domains/bio/grader/bio_perturb_hd.yaml` is the single grading recipe. Reconstruction records its resolved metric values, evaluator-image construction embeds them and binds the grading-config digest, and both freeze acceptance and runtime composition reject a digest mismatch before Podman starts. Recorded values are provenance, not a second override path.

Module ownership:

- `alphadiana.data_preprocess.bio.task_package`: model-independent task identity and checkpoint coverage/leakage checks.
- `alphadiana.data_preprocess.bio.perturbhd.contracts`: versioned public, coordinator-only, protected, evidence, and freeze contracts.
- `alphadiana.data_preprocess.bio.perturbhd.conformance`: official-archive Gate A replay.
- `alphadiana.data_preprocess.bio.perturbhd.source_and_splits`: source verification and derived split evidence.
- `alphadiana.data_preprocess.bio.perturbhd.split_generation`: content-bound official `cell-gears` split generation and receipt.
- `alphadiana.data_preprocess.bio.perturbhd.reconstruction`: raw Gate B and twelve-unit reconstruction.
- `alphadiana.data_preprocess.bio.perturbhd.evaluator_image`: seals protected labels into a digest-pinned OCI evaluator.
- `alphadiana.data_preprocess.bio.perturbhd.freeze`: emits the final decision and Ready-only public handoff.
- `alphadiana.data_preprocess.bio.perturbhd.dataloader`: loads twelve public ranking tasks from a Ready freeze.
- `alphadiana.data_preprocess.bio.perturbhd.evaluator`: binds tasks to the canonical protected grader.
- `alphadiana.scorer.bio`: canonical aggregate-only grader and Podman isolation boundary.

Agents receive only the task contract, ordered candidate identities, and public task rows. `resolve_ready_task_handoff()` verifies coordinator bindings against the Ready freeze manifest before composing a model or Agent run.

### Environments

Gate A is reproducible with Python 3.12.12 and:

```bash
python -m pip install -e ".[perturbhd-conformance]"
```

Raw Gate B and official GEARS split generation require a separate reviewed Linux environment. Do not install their Torch, CUDA, `cell-gears`, Scanpy, or pySCENIC dependencies into a runtime-only or macOS AlphaApollo environment.

### Commands

Let `OUT` be an external output directory, `CACHE` an external source cache, and `ARCHIVE` the pinned official `analysis_data.zip`.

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

After all twelve unit bundles pass, build each evaluator image with that unit's private directory as the output root:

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

Exit codes for report-producing commands: `0` = passed or `Ready`, `1` = failed or `Not ready`, `2` = `Inconclusive` (names missing external evidence; not a failed scientific comparison).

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

All generation directories are staged and atomically published. Non-passing scale output is report-only; protected partial units are removed.

### Reference Hallmark lineage

Official PerturbHD artifacts use MSigDB `2023.1.Hs` Hallmark bytes. Although the pinned upstream script sets `MSIGDB_VER = "2026.1.Hs"`, `gseapy==1.1.11` implements `get_gmt()` as a class method, so calling it through that instance uses the default `2023.1.Hs` argument. Raw replay with the pinned `2023.1` bytes matches official effects exactly, so the task contract pins those bytes. Moving to `2026.1` would define a new benchmark version rather than reproduce this one.

### Current limitation

The source registry pins observed public raw-data, analysis-archive, and Hallmark bytes, but the upstream repository still has no root license (its metrics package declares MIT, while the reconstruction analysis code has no reviewed license grant). Source verification therefore remains `Inconclusive` until reviewed. Likewise, all twelve generated `cell-gears==0.1.2` memberships match artifact-derived references exactly, but imported manifests remain `Inconclusive` until a content-bound owned generation receipt exists. Neither gap may be bypassed to publish a Ready freeze.

### Validate the pipeline with real data

Validate sequentially through independent gates before running any Agent:

1. **Pin and verify every source**: Review identities and licenses in `source_registry_v1.json`, populate `$CACHE`, and run `python -m alphacore_cli.evaluation.bio_perturbhd verify --scope all --cache-root "$CACHE" --output-root "$OUT"`. Accept only a `passed` report whose observed sizes, revisions, and SHA-256 values match the registry. Do not patch `Inconclusive` reports.
2. **Reproduce official aggregate metrics (Gate A)**: Run `conform --archive "$ARCHIVE" --output-root "$OUT" --strategy tabpfn_100pcs`. Require exact agreement across all 12 evaluated streams and 56 dataset/method/metric cells before sealing metric code into any evaluator image.
3. **Reproduce official GEARS splits**: Run `build owned-splits` inside the reviewed Linux environment with `cell-gears==0.1.2`. Require exact membership parity against the pinned reference and an owned split-generation receipt.
4. **Run raw Gate B before scaling out**: Reconstruct `nadig_hepg2_essential_full-seed1` via `build unit` and verify exact candidate-index/hit-assignment digests and reconstructed-effect tolerances before generating the remaining eleven units.
5. **Build all twelve units and evaluator images**: Run `build all-units` and `build image` per unit under the trusted evaluator OS account. Require a digest-pinned, license-reviewed base image; verified task, candidate-index, labels, grader-bundle, and grading-config digests; matching OCI labels (`podman image inspect`); a passing in-image smoke comparison against the host grader; and removal of the temporary label-bearing build context.
6. **Publish and reload the Ready handoff**: Run `freeze`, then load through an external dataset YAML (`type: perturbhd` and `freeze_root: /absolute/deployment/path/to/freeze`). Verify twelve tasks in canonical order, relocate the public freeze directory and reload to confirm portability, and mutate one public byte to confirm fail-closed loading.
7. **Compare the protected evaluator to an independent oracle**: Score fixed archive rankings in trusted staging and verify `Recall@Budget` and `Recall@FDR` against both Gate A and an independent reference across all covered cells. Run negative probes (incomplete, duplicate, extra, and non-finite scores; mutable image tag; mismatched binding/config digest; oversized output; output containing a `labels` field) and verify every probe fails without exposing stderr, paths, or candidate-level truth.

## STATE checkpoint eligibility

This workflow is an offline compatibility and leakage audit. It does not run STATE, score a model, read protected PerturbHD outcomes, or modify a frozen candidate index.

The formal report evaluates the reviewed eight-model STATE inventory against the twelve tasks from one `PerturbHDFreezeDecision` v1 with status `Ready`, loaded strictly through the public PerturbHD loaders:

```python
dataset_config = load_perturbhd_dataset_config(path)
tasks = load_perturbhd_tasks(dataset_config)
```

It then loads all eight packaged STATE bindings and their digest-verified public mappings, producing one `StateEligibilityReport` v1 containing exactly 96 ordered model/task rows.

### Row decisions

Each row checks and records:

- complete perturbation coverage without filtering or reordering;
- train/validation overlap and reviewed test membership;
- cell-context and fixed `X_hvg` input compatibility;
- ordered STATE gene and PerturbHD phenotype identities;
- independent `code`, `model_weights`, `input_data`, and `output` license dispositions;
- immutable evidence identities and one explicit reason.

Row statuses are strictly:

- `eligible`: every check passed;
- `ineligible`: at least one reviewed incompatibility exists (takes precedence over `unresolved`);
- `unresolved`: no incompatibility is established, but required evidence is missing.

Structural failures (non-Ready freeze, incomplete model inventory, digest drift, or fewer than twelve tasks) halt generation before any report is written. Axis compatibility is fail-closed: a reviewed `phenotype_projection_digest` must link the ordered STATE gene axis to the ordered PerturbHD phenotype axis. Without that evidence, an otherwise compatible row stays `unresolved`; matching dimensions or names never prove compatibility.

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

The review inventory binds each model to a `model_spec_digest`, one optional `phenotype_projection_digest`, and four independent license reviews (`code`, `model_weights`, `input_data`, `output`). Omitting the inventory leaves the projection and all four license checks `unresolved`. The command writes `state-eligibility-report.json` atomically without using a GPU or launching inference.

Formal consumption refuses any freeze whose real decision is not `Ready` with twelve verified units. Legacy manifests with machine-local paths, protected-label references, or no matching `Ready` decision are rejected.

## Resident STATE execution

The Agent versus Agent+STATE runner keeps one resident worker per cell/model binding, allowing multiple workers to stay loaded on the same operator-bound GPU. This eliminates repeated container startup, runtime imports, and checkpoint loading across episodes. The packaged native TSV padding also expands observation metadata with a single concatenation instead of row-by-row insertion.

The scientific recipe remains unchanged: four episode workers, four LLM requests, and one active STATE operation per GPU. Every call still runs fresh inference with newly staged inputs, predictions, artifact hashes, and a sandbox receipt. The TRAIN-only readout, call budget, native sampling, candidate order, `B=1` windows, clipping, and gene-axis restoration stay on the canonical STATE path.

### Enabling resident execution

1. Build the VC image with `examples/bio/build_vc_image.sh` or `examples/bio/build_vc_image_a100.sh` (both package the resident worker and native patch).
2. Review the built image, update the immutable runtime binding to its `@sha256:` digest while keeping the checkpoint and model spec unchanged, and complete eligibility/asset checks.
3. Configure `state_execution` in the operator runtime YAML:

```yaml
state_execution:
  mode: resident
  gpu_memory_limit_gib: 12
  min_free_gib: 12
```

4. Run experiment preflight. Resident preflight starts and verifies every configured worker, records `state-runtime.json`, and tears workers down. Execution runs retain workers until all active episodes finish, then tear them down.

Omitting `state_execution` or setting `mode: native` retains per-call execution.

### Lifecycle, memory guards, and evidence

- **Admission and GPU sharing**: Each resident worker requires one visible GPU with free memory at least `gpu_memory_limit_gib + min_free_gib`. `gpu_memory_limit_gib` caps per-worker PyTorch allocations (allocator ceiling, not reserved memory), while `min_free_gib` enforces shared-card headroom before each forward pass and after each request. Assign the same `gpu` across cell sections in `unit_assets.yaml` to share a card; the runner routes workers by task unit ID with separate containers and workspaces, loads models sequentially before LLM requests (tearing down already-started workers on failure), and serializes inference via the per-GPU lock. The runtime manifest uses `schema_version: 2`, keyed under `workers[unit_id].gpu` and `workers[unit_id].manifest`.
- **CUDA Graph mode (`resident_graph`)**: Captures native `B=1` forward passes for 8-cell target windows and 64-cell control windows with FP32 arithmetic and TF32 disabled, retaining the trained `cell_sentence_len=64`. Every first capture verifies predictions bit-for-bit against eager execution (any mismatch fails the worker), and shapes outside 8/64 windows are rejected. Enable per reviewed model only after its paired engineering benchmark passes.
- **Isolation, transport, and conmon**: Network access and host mounts remain disabled; the image is digest-pinned, root is read-only, and the worker runs as the unprivileged Bio user. Only STATE can hold the resident lease. Files stream through fixed allowlisted worker argv over `podman exec` stdin/stdout using bounded buffers and per-call deadlines, clearing fixed input/output/request/result paths before staging and after verified publication. Check the active monitor with `podman info --format '{{.Host.Conmon}}'`: Podman 5.8.3 with system `conmon` 2.0.25 truncated binary exec downloads (caught by output hash checks), whereas `conmon` 2.2.1 passed consecutive 8 MiB byte-exact transfers. Configure the matching `conmon` via `containers.conf` or `--conmon` before benchmarking.
- **Provenance and failure handling**: Sandbox policy digests additionally bind the worker manifest, worker entrypoint, binary transport, and persistent lifecycle; `backend_revision` records the manifest digest (capturing checkpoint, Torch version, mode, FP32/TF32 settings, memory guards, CPU threads, and no prediction caching), and preflight receipts bind the runtime manifest file hash. The resident process carries an 86,400-second cumulative CPU limit; per-call wall timeouts honor the VC profile limit and shorter execution-context deadlines and kill the container on timeout. Any execution, validation, or cleanup failure invalidates the worker (preventing reuse), cancels queued episodes, and lets active episodes record actual consumption.
- **Measured A100 verification**: On one 40 GiB A100, two independent workers on the released K562 checkpoint (one `resident`, one `resident_graph`) passed eight native comparisons (scout 100, append 5, reordered append with new seed, singleton in each mode) with bit-exact prediction matrices, observation metadata, gene axes, and effects. Minimum observed free memory was 38,103 MiB, returning to 40,465 MiB after teardown. Four-cell deployments still require per-model real-image and aggregate-memory validation.

### Engineering benchmark

Use reviewed public/released inputs: a candidate TSV with at least 100 unique rows (`num_cells=8`) and basal AnnData with 64 controls on the checkpoint's gene axis. The native binding may reference the prior image; the optimized image must hold the same model with a freshly reviewed runtime.

```bash
python examples/bio/benchmark_state_runtime.py \
  --binding state-binding.yaml \
  --optimized-image 'registry/state-resident@sha256:REPLACE_WITH_DIGEST' \
  --basal basal.h5ad --candidates candidates.tsv \
  --gpus GPU_UUID_1 GPU_UUID_2 --agents 4 --repeats 3 \
  --out state-runtime-benchmark
```

The benchmark runs four cold native oracle requests (100-candidate scout, 5-candidate append, reordered append with new seed, singleton), followed by `resident` and `resident_graph` workloads: 100 serial singletons, one 100-candidate bulk call, and concurrent simulated agents (three dependent rounds per agent: scout 100, then two 5-candidate appends, sharing session/artifact store with distinct call IDs and receipts). It compares prediction matrices, observation metadata, gene axes, and effects across paired requests and fails on any difference. `summary.json` times the full sandbox path (staging, verification, publication, queue wait), separating startup from call latency, serial/bulk time, target-cell throughput, and concurrent latency alongside image/input digests. No LLM API or protected TEST grader is invoked.

## Evidence-checked STATE research rounds

Run the opt-in version 3 research composition with:

```bash
python -m examples.bio.run_gene_discovery --config examples/bio/configs/research_protocol.yaml
```

The example runs one scout plus two Agent-directed STATE calls. Keep `experiment.task.rounds`, `inference_budget.max_state_calls`, and its unique `seed_schedule` aligned (the scout counts as one round). Candidate-cell and per-candidate caps remain enforced by the inference ledger.

- **Tool budgets and grants**: `research_protocol.max_tool_calls_per_inference` defaults to `20` (valid range `3–1000`). Each Agent round opens a fresh external session; planning, STATE, interpretation, and rejected attempts share this budget, and raising it never increases STATE calls. Configure adaptive tools in `experiment.tools` (artifact access, response analysis, ranking, matrix inspection, feature lookup, QC, DE, pathway enrichment, database retrieval) alongside `state_predict`; the two record tools are resolved automatically without duplicates. Analysis and retrieval tools require their existing bindings and may run before planning or after STATE; fresh sessions receive prior completed STATE artifact grants for cross-round analysis. Unknown and evaluator tools are rejected before execution. The example inherits database config from `gene_discovery.yaml`.
- **Evidence-checked round contract**: Research prompts enforce evidence-only feedback and declare the discovery-budget count. Before STATE runs, the Agent locks a hypothesis, ordered candidate allocation, expected observation, and falsification condition. Only one STATE claim succeeds per round. Interpretation must cite `1–20` distinct allocated candidates, the current response manifest, and exact finite numeric effects; incorrect claims may be corrected within the remaining tool budget. A completed interpretation closes the round before the next session starts; incomplete rounds block final evaluation.
- **Notebook limits and accounting**: The single private `research-rounds.json` is locked and atomically replaced; public notebooks strip transport nonces and execution claims. Limits: `2,000` characters per explanatory field, `16 KiB` per private round, and `128 KiB` for the full notebook. Oversized updates fail without truncating history. Successful inference remains charged even if response publication fails; unknown outcomes require manual inspection rather than automatic STATE replay. Configurations without `research_protocol` retain their existing version 3 projection and digest.

### Retained run evidence

| Content | Owner / retained file |
| --- | --- |
| Resolved configuration and identity | `resolved-config.yaml`, `config-digest.txt`; six-tool runs retain `resolved-tool-bundle.json` |
| Model input, requests, responses, available reasoning, usage, and runtime metadata | `agent-audit/**/trajectory/workflow-step-*.json`, canonical Workflow recorder |
| Complete tool calls, responses, and artifact references | Canonical Agent turns and Environment transitions; scout in `scout-trajectory.json` |
| STATE input/output hashes, receipts, matrices, and effects | `tool-artifacts/`, `inference-budget.json`, and bound round records |
| Accepted plans and checked interpretations | `research-rounds.json`; sanitized records in `demo_run.json` |
| Complete final ranking and aggregate results | `demo_run.json` → `final_prediction`, `comparison` |

Trajectories are written before proposal parsing, preserving timeout and invalid-answer runs. Provider-exposed reasoning is retained when present and omitted when absent. Environment/auth variables are never copied into exported configs, operator evidence stays local, and protected evaluator labels never enter Agent inputs.
