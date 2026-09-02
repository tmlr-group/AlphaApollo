# Canonical PerturbHD task freeze

This pipeline reconstructs and freezes the model-independent PerturbHD benchmark owned by issue #336. It does not select a STATE checkpoint, shrink an index to model coverage, run an Agent, or claim a formal result before the final decision is `Ready`.

## End-to-end data flow

PerturbHD has one offline preparation flow and three runtime trust boundaries. The
protected evaluator never receives a Virtual Cell matrix: it scores only the final
ranking submitted by the Agent.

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

The minimum runtime uses Agent, VC, and Evaluator sandboxes. Runs that grant
`anndata_qc`, `differential_expression`, `pathway_enrich`, or related scientific
tools also use an Analysis sandbox. VC and Analysis reuse the canonical
`BioToolSandbox` transport but retain separate images and resource profiles: STATE
needs a GPU and a pinned checkpoint, while analysis is normally CPU-only and may be
called several times. The Evaluator sandbox is always separate because its image
contains protected labels.

### Offline preparation outputs

Raw source bytes are inspected only by the trusted preprocessing job. Reconstruction
publishes two projections:

- The public projection contains task identity, the complete ordered candidate index,
  split provenance, and label-free public task rows.
- The protected projection contains measured effects, hit labels, and the evaluator
  build manifest. Those bytes are sealed with the canonical grader code and grading
  recipe into a digest-pinned OCI image.

The Ready freeze copies only public task files. The evaluator image itself remains in
trusted Podman storage, and `evaluator_binding.json` records its immutable
`image@sha256:digest` reference. Copying a Ready freeze to another host does not copy
the image; deployment must preload the exact image under the trusted grader account.

PR #405 deliberately keeps task identity independent of a STATE model. A downstream
#339 composition must bind the task-visible basal artifact required by `state_predict`.
No basal H5AD is currently published by this freeze, so the absence of that binding
must fail before an Agent starts rather than silently disabling VC calls.

## Runtime handoff

### Dataloader to Agent

The PerturbHD dataloader accepts a freeze root only after the decision and manifest
prove `Ready`. It verifies every unit binding and returns exactly twelve ranking tasks,
one for each dataset/seed unit. Candidate rows are members of a ranking task; they are
not independent Workflow inputs.

The trusted composition root gives the Agent only the current task's public
projection. It does not mount the freeze root, protected unit directory, evaluator
binding, or Podman storage into the Agent sandbox.

### Agent to VC and analysis tools

The Agent calls `state_predict` with candidate identifiers, never host paths, model
paths, images, or container arguments:

```json
{"tool":"state_predict","arguments":{"candidate_ids":["TP53","MYC"]}}
```

The trusted tool broker resolves the composition-bound basal artifact, creates the
candidate TSV from the frozen vocabulary, verifies ArtifactStore hashes, and copies
both inputs into the VC sandbox. The STATE checkpoint is baked into the digest-pinned
VC image. Host and container SHA-256 checks must agree before inference.

The response exposes bounded effects plus a response-manifest artifact id. The large
predicted-cell H5AD stays in ArtifactStore:

```json
{
  "effects":{"TP53":0.82,"MYC":0.41},
  "response_manifest_artifact_id":"artifact-state-response-123"
}
```

When granted, the Agent can pass that manifest id to `anndata_qc`,
`differential_expression`, or other analysis tools. `pathway_enrich` consumes the
artifact produced by differential expression. The executor accepts only artifacts
granted to the current run, resolves their real files outside the model context, and
copies verified bytes into a fresh Analysis sandbox. Tool responses contain bounded
JSON evidence and new artifact ids, never host filesystem paths.

The model may combine VC effects, QC, differential-expression, and pathway evidence
to choose scores. Only its final complete `RankingSubmission` crosses the evaluator
boundary; VC and analysis artifacts do not.

### Agent to protected evaluator

The trusted grader revalidates that the ranking covers the frozen evaluation index
exactly once and contains only finite scores. It consumes the validation budget or
test-once claim before invoking the evaluator. It then sends label-free JSON over
stdin to a fixed command:

```json
{
  "schema_version":1,
  "submissions":{"validation":[{"pert":"TP53","pheno":"P1","hit_score":0.9}]}
}
```

The digest-pinned evaluator image joins those scores with its internal protected
labels. It has no network, host mounts, capabilities, or writable root filesystem.
Its stdout may contain only the aggregate response schema:

```json
{
  "schema_version":1,
  "aggregates":{"validation":{"recall_at_budget":0.61,"recall_at_fdr":0.48}}
}
```

The host rejects additional fields, mismatched submission names, non-finite metrics,
out-of-range metrics, oversized output, and malformed JSON. Evaluator stderr is
discarded and failures are redacted. Bounded validation metrics may return to the
Agent; final metrics normally go directly to the durable result and cannot be used
for another optimization round.

## Sandbox access matrix

| Boundary | Reads | Returns | Must not access |
| --- | --- | --- | --- |
| Agent sandbox | Current public task and granted tool results | Tool calls and ranking | Protected files, container socket, evaluator storage |
| VC sandbox | Bound public basal artifact, host-generated candidates, baked checkpoint | Effects and predicted-cell artifact | Benchmark labels and evaluator image |
| Analysis sandbox | Granted VC/analysis artifacts | Bounded QC, DE, pathway evidence | Arbitrary host paths and benchmark labels |
| Evaluator sandbox | Ranking on stdin and image-internal labels | Aggregate metrics on stdout | Network, host mounts, Agent workspace |

Python objects and module boundaries are not security boundaries. The Agent and
trusted grader must not share an OS account, Podman/Docker socket, container storage,
or Python process. Otherwise an Agent could inspect or export evaluator image layers
regardless of the evaluator container's own flags.

## Configuration authority

`alphaapollo/configs/dataset/perturbhd.yaml` identifies the Ready freeze consumed by
the domain dataloader; deployments must override its unresolved path and must not
commit a machine-specific absolute path. `alphaapollo/configs/grader/bio_perturb_hd.yaml`
is the single grading recipe. Reconstruction records its resolved metric values,
evaluator-image construction embeds those values and binds the grading-config digest,
and both freeze acceptance and runtime composition reject a different digest before
Podman starts. Recorded values are provenance, not a second override path.

## Contract and trust boundaries

- `alphaapollo.data_preprocess.bio.task_package` owns model-independent task identity and checkpoint coverage/leakage checks.
- `alphaapollo.data_preprocess.bio.perturbhd.contracts` owns the versioned public, coordinator-only, protected, evidence, and freeze contracts.
- `alphaapollo.data_preprocess.bio.perturbhd.conformance` owns official-archive Gate A replay.
- `alphaapollo.data_preprocess.bio.perturbhd.source_and_splits` owns source verification and the split evidence built from it.
- `alphaapollo.data_preprocess.bio.perturbhd.reconstruction` owns raw Gate B and twelve-unit reconstruction.
- `alphaapollo.data_preprocess.bio.perturbhd.evaluator_image` seals protected labels into a digest-pinned OCI evaluator.
- `alphaapollo.data_preprocess.bio.perturbhd.freeze` emits the final decision and the Ready-only public handoff.
- `alphaapollo.data_preprocess.bio.perturbhd.dataloader` loads twelve public ranking tasks from a Ready freeze.
- `alphaapollo.data_preprocess.bio.perturbhd.evaluator` binds those tasks to the canonical protected grader.
- `alphaapollo.common.grader.bio` is the canonical aggregate-only grader and Podman isolation boundary.

Agents may receive only the task contract, ordered candidate identities, and public task rows. Source paths, artifact bindings, measured effects, hit labels, and evaluator build inputs remain coordinator-only or protected. `resolve_ready_task_handoff()` verifies a coordinator binding against the Ready freeze manifest before #339 composes a model or Agent run.

## Environments

Gate A is reproducible with Python 3.12.12 and the exact optional environment:

```bash
python -m pip install -e ".[perturbhd-conformance]"
```

Raw Gate B and official GEARS split generation require a separate reviewed Linux environment. Do not install their Torch, CUDA, `cell-gears`, Scanpy, or pySCENIC dependencies into a runtime-only or macOS AlphaApollo environment.

## Commands

Let `OUT` be an external output directory, `CACHE` an external source cache, and `ARCHIVE` the pinned official `analysis_data.zip`.

```bash
python -m alphaapollo.data_preprocess.bio.perturbhd verify \
  --scope gate-b --cache-root "$CACHE" --output-root "$OUT"

python -m alphaapollo.data_preprocess.bio.perturbhd conform \
  --archive "$ARCHIVE" --output-root "$OUT" --strategy tabpfn_100pcs

python -m alphaapollo.data_preprocess.bio.perturbhd build splits \
  --archive "$ARCHIVE" --output-root "$OUT"

# In the isolated cell-gears==0.1.2 environment, import generated pickles
# against the artifact-derived reference. This remains Inconclusive until an
# owned runner produces a content-bound generation receipt.
python -m alphaapollo.data_preprocess.bio.perturbhd build splits \
  --split-root "$GENERATED_SPLITS" \
  --source-verification-report "$OUT/reports/source-verification.json" \
  --reference-split-build "$OUT/split-reference/split-build" \
  --environment-digest "$SPLIT_ENVIRONMENT_DIGEST" \
  --output-root "$OUT/split-import"

python -m alphaapollo.data_preprocess.bio.perturbhd build unit \
  --unit nadig_hepg2_essential_full-seed1 \
  --cache-root "$CACHE" \
  --split-build "$OUT/split-build" \
  --conformance-report "$OUT/reports/conformance-gate-a.json" \
  --archive "$ARCHIVE" --output-root "$OUT"

python -m alphaapollo.data_preprocess.bio.perturbhd build all-units \
  --cache-root "$CACHE" \
  --split-build "$OUT/split-build" \
  --conformance-report "$OUT/reports/conformance-gate-a.json" \
  --archive "$ARCHIVE" --output-root "$OUT"
```

After all twelve unit bundles pass, build each evaluator image with that unit's private directory as the image-report output root:

```bash
python -m alphaapollo.data_preprocess.bio.perturbhd build image \
  --unit-root "$OUT/scale/units/UNIT_ID" \
  --base-image "REGISTRY/IMAGE@sha256:DIGEST" \
  --base-image-license PSF-2.0 \
  --image-name "localhost/perturbhd-evaluator:UNIT_ID" \
  --output-root "$OUT/scale/units/UNIT_ID/private"
```

Then decide readiness:

```bash
python -m alphaapollo.data_preprocess.bio.perturbhd freeze \
  --conformance-report "$OUT/reports/conformance-gate-a.json" \
  --split-build "$OUT/split-build" \
  --reconstruction-report "$OUT/reconstruction/reports/reconstruction-gate-b.json" \
  --scale-report "$OUT/scale/reports/scale-report.json" \
  --units-root "$OUT/scale/units" \
  --output-root "$OUT"
```

For report-producing commands, exit code `0` means passed or `Ready`, `1` means failed or `Not ready`, and `2` means `Inconclusive`. An `Inconclusive` result names missing external evidence; it is not a failed scientific comparison.

## Output layout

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

## Reference Hallmark lineage

The official PerturbHD artifacts use the MSigDB 2023.1.Hs Hallmark bytes. The pinned
upstream script assigns `MSIGDB_VER = "2026.1.Hs"`, but `gseapy==1.1.11` implements
`get_gmt()` as a class method; calling it through that configured instance uses the
method's default `2023.1.Hs` argument. A raw replay with the pinned 2023.1 bytes matches
the official effects exactly. The task contract therefore records the bytes actually
used by the reference. Moving to the intended 2026.1 collection would define a new
benchmark version rather than reproduce this one.

## Current limitation

The source registry pins the observed public raw-data, analysis-archive, and Hallmark
bytes. The upstream repository still has no root license: its metrics package declares
MIT, while the analysis code used for reconstruction has no reviewed license grant.
Source verification must therefore remain `Inconclusive` until that disposition is
reviewed. All twelve generated `cell-gears==0.1.2` memberships match the
artifact-derived references exactly, but those imported manifests remain `Inconclusive`
until a content-bound owned generation receipt exists. Neither gap may be bypassed to
publish a Ready freeze.

## Validate the pipeline with real data

Real-data validation is a sequence of independent gates. Do not begin with an Agent
run: an end-to-end score cannot distinguish a wrong split, a wrong label projection,
and a weak ranking method.

### 1. Pin and verify every source

Review the identities and licenses in `source_registry_v1.json`, then acquire the
declared bytes into an external cache. Run on an appropriate Linux compute node when
the operation is not lightweight:

```bash
python -m alphaapollo.data_preprocess.bio.perturbhd verify \
  --scope all --cache-root "$CACHE" --output-root "$OUT"
```

Accept only a `passed` report whose observed sizes, revisions, and SHA-256 values match
the reviewed registry. A missing or unreviewed source must remain `Inconclusive`; do
not patch the report or relax the contract to continue.

### 2. Reproduce official aggregate metrics independently

Run Gate A against the pinned official analysis archive:

```bash
python -m alphaapollo.data_preprocess.bio.perturbhd conform \
  --archive "$ARCHIVE" --output-root "$OUT" --strategy tabpfn_100pcs
```

The report must cover all 12 evaluated streams and 56 dataset/method/metric cells,
with every cell matching the official value. This proves the canonical metric code
before it is sealed into any evaluator image.

### 3. Reproduce the official GEARS splits

Use the reviewed isolated Linux environment with `cell-gears==0.1.2`. Record the
environment digest and owned split-generation receipt. Each generated manifest must
match the pinned reference membership exactly; imported or archive-derived membership
is useful for diagnosis but cannot become official evidence.

### 4. Run raw Gate B before scaling out

Reconstruct the representative HepG2 seed-1 unit from raw data:

```bash
python -m alphaapollo.data_preprocess.bio.perturbhd build unit \
  --unit nadig_hepg2_essential_full-seed1 \
  --cache-root "$CACHE" \
  --split-build "$OUT/split-build" \
  --conformance-report "$OUT/reports/conformance-gate-a.json" \
  --archive "$ARCHIVE" --output-root "$OUT"
```

Require exact candidate-index and hit-assignment digests and the declared tolerance
for reconstructed effects. Diagnose a mismatch at this gate instead of producing
eleven more copies of it.

### 5. Build all twelve units and evaluator images

After Gate B passes, run `build all-units`, then build one evaluator image per unit.
For every image require:

- a digest-pinned and license-reviewed base image;
- verified task, candidate-index, labels, grader-bundle, and grading-config digests;
- matching OCI labels after `podman image inspect`;
- a passing in-image smoke comparison against the canonical host grader;
- removal of the temporary label-bearing build context.

The trusted evaluator account, not the Agent account, must own the resulting Podman
storage.

### 6. Publish and reload the Ready handoff

Run `freeze`, then load the resulting dataset through a resolved external config:

```yaml
type: perturbhd
freeze_root: /absolute/deployment/path/to/freeze
```

The dataloader must return exactly twelve tasks in canonical order. Move or copy the
public freeze to a new directory and reload it to prove that no binding contains a
machine-specific path. Mutate one copied public byte and confirm loading fails before
an Agent starts.

### 7. Compare the protected evaluator to an independent oracle

In a trusted staging environment, evaluate fixed rankings whose official aggregate
values are already present in the analysis archive. Compare the protected image's
`Recall@Budget` and `Recall@FDR` with both Gate A and a separately executed reference
implementation. The values must agree for all covered cells, not only one smoke row.

Also run negative probes: incomplete, duplicate, extra, and non-finite scores; a
mutable image tag; a mismatched binding/config digest; oversized output; and an output
containing a `labels` field. Every probe must fail without exposing stderr, paths, or
candidate-level truth.

The pipeline is correct only when data lineage, official metric parity, isolation
failures, and the protected evaluator checks all pass. A plausible final score by
itself is not evidence that the pipeline is correct.
