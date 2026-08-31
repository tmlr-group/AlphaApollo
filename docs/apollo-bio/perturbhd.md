# Canonical PerturbHD task freeze

This pipeline reconstructs and freezes the model-independent PerturbHD benchmark owned by issue #336. It does not select a STATE checkpoint, shrink an index to model coverage, run an Agent, or claim a formal result before the final decision is `Ready`.

## Contract and trust boundaries

- `alphaapollo.data_preprocess.bio.task_package` owns model-independent task identity and checkpoint coverage/leakage checks.
- `alphaapollo.data_preprocess.bio.perturbhd.contracts` owns the versioned public, coordinator-only, protected, evidence, and freeze contracts.
- `alphaapollo.data_preprocess.bio.perturbhd.artifacts` owns official-archive Gate A replay.
- `alphaapollo.data_preprocess.bio.perturbhd.reconstruct` owns source verification and provisional/imported split evidence.
- `alphaapollo.data_preprocess.bio.perturbhd.reconstruction` owns raw Gate B and twelve-unit reconstruction.
- `alphaapollo.data_preprocess.bio.perturbhd.evaluator_image` seals protected labels into a digest-pinned OCI evaluator.
- `alphaapollo.data_preprocess.bio.perturbhd.freeze` emits the final decision and the Ready-only public handoff.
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

## Current limitation

The checked-in source registry deliberately leaves unreviewed raw identities/licenses unresolved. Artifact-derived and imported split manifests remain `Inconclusive`; neither can impersonate official `cell-gears==0.1.2` output. A Ready freeze therefore still requires the isolated Linux split-generation run, raw Gate B, twelve accepted units, and twelve verified evaluator images.
