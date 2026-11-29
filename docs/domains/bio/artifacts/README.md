# External evaluation artifacts

This directory is where operators stage the large data and model files used by external Bio
evaluations. Git stores only this layout; the files themselves stay in the operator's working
copy.

## Before you start

- Install Node.js on `PATH`; it runs the Pi coding agent staged under `node_modules/`.
- Use [the Dev10 manifest](../references/dev10/dataset.yaml) for the official archive URL,
  member, checksums, and task counts. Verify the archive bytes before materializing public inputs
  and protected grading data.
- To download and prepare public inputs from scratch, follow the
  [checkout-first K562 workflow](../../../../examples/bio/README.md#prepare-public-k562-inputs).
  It downloads the public model and benchmark, captures STATE and database features, and fits the
  split-specific heads using TRAIN effects. Each new database capture has its own provenance
  because provider records change over time.

## Layout

| Relative location | Required contents |
|---|---|
| `perturbhd-dev10-20261112/` | Four cell-specific candidate tables, Dev10 task indexes, all permitted TRAIN examples, matched controls, predictions and readouts |
| `prepared/` | Frozen current-split public TRAIN data, candidate axes and feature bindings |
| `source-bundle/` | Database, STATE and Evo2 feature artifacts, provenance and missing-source masks |
| `calibration/` | TRAIN-only source readouts, calibration and mixture artifacts |
| `node_modules/@earendil-works/pi-coding-agent/` | Pi coding agent, version 1.5.0 by default |
| `models/` | Models identified by repository, revision and digest in the reference recipes |
| `runs/` | Retained predictions, traces and usage receipts referenced by evidence records |

Rules:

- Freeze the artifact manifest and mapper preflight evidence before execution.
- Keep TEST effects, hit labels, and replicate outcomes in the isolated grader. The model
  receives only permitted public inputs.
- Dataset preparation is not a completed runtime qualification.

## Frozen K562 replay

If you have access to the retained `k562-frozen-ranking.tar.gz`, run it with the
[environment setup instructions](../../../../examples/bio/README.md#environment-setup). The
archive's SHA-256 is `eeac7ec190ab5bd4ddae1aedc39535684ec8b562e8e9dcd582ecf6847988e1a9`.

The replay archive contains the prediction inputs:

- the original November 21, 2026 STATE/database bank;
- three fitted mappers;
- split membership and candidate indexes;
- the TRAIN manifest and launcher YAML;
- `historical-provenance.json`, which records the comparison of training membership, feature
  order, masks, coefficients, and all 150 ranking columns against the retained experiment.

The [pinned official archive](../references/weighted-workflow.yaml) provides effects for the
independent grader.

### Split membership sources

| Source | `membership_source` / `evidence_source` | How to obtain |
|---|---|---|
| Pinned published analysis archive (used by the retained replay) | `artifact-derived` | Recorded in the replay manifests and launcher. The comparison guide's `prepare_splits.sh` imports archive membership this way. |
| Owned GEARS membership (new runs) | `official` | Obtain the official split manifests from the data coordinator, who generates them with `build owned-splits` in the [canonical GEARS workflow](../../../guides/bio/perturbhd-and-state.md#commands). That command uses the reviewed Linux environment and reads the verified benchmark inputs. |

The raw GEARS reconstruction has its own
[admission checks](../../../guides/bio/perturbhd-and-state.md#current-limitation).

### Build a versioned launcher bundle

1. Create a `sources.yaml` beside the frozen exports (example paths are relative to that file).
   Each split supplies an AlphaDiana split manifest and its original fitted heads:

   ```yaml
   test_outcomes_read: false
   state_features: ./frozen/state-features.npz
   database_features: ./frozen/database-features.npz
   splits:
     split-1:
       split_manifest: ./official/seed1-split.json
       state: {head: ./frozen/state-1.npz, axes: ./frozen/state-1-axes.json}
     split-2:
       split_manifest: ./official/seed2-split.json
       state: {head: ./frozen/state-2.npz, axes: ./frozen/state-2-axes.json}
       database: {head: ./frozen/db-2.npz, axes: ./frozen/db-2-axes.json}
     split-3:
       split_manifest: ./official/seed3-split.json
       state: {head: ./frozen/state-3.npz, axes: ./frozen/state-3-axes.json}
       database: {head: ./frozen/db-3.npz, axes: ./frozen/db-3-axes.json}
   ```

   Options:

   - The builder requires `official` split manifests by default. Set
     `membership_source: artifact-derived` to bind released archive membership for a historical
     replay.
   - By default, the builder generates candidate indexes from each manifest's TEST IDs and the
     original STATE head's sorted Hallmark IDs. To keep an existing candidate order, add
     `candidate_index` with the path to the corresponding AlphaDiana JSON file containing ordered
     `rows`.

2. Build and validate the bundle:

   ```bash
   python -m examples.bio.frozen_ranking.build_bundle \
     --inputs sources.yaml --out frozen-k562-bundle
   python -m examples.bio.frozen_ranking \
     --config frozen-k562-bundle/frozen-ranking.yaml --validate-config
   ```

   The builder exports the launcher YAML, Pi profiles, bank, mapper NPZs, ordered candidate axes,
   and pinned TRAIN manifest. It uses the checked-in launcher template by default; pass
   `--template` to reuse an existing frozen experiment's launcher with different settings. It
   preserves the original fit and leaves protected effects for separate grading.

With the development dependencies installed, you can exercise both commands on synthetic sources
before obtaining the frozen exports:

```bash
python -m pytest -q tests/integration/examples/bio/test_frozen_ranking_bundle.py
```

### Source file formats

The upstream feature and fit exports must come from the same run.

| File | Contents |
|---|---|
| Source feature NPZ | `genes`, ordered `feature_ids`, a numeric `features` matrix (genes × features), and a boolean `available` row mask. The builder aligns sources by gene ID and marks absent rows as unavailable. |
| Fitted head NPZ | `coefficients` (Hallmarks × features) and `intercept`, in the order given by its axes JSON. If the head used a StandardScaler, keep the original `x_mean` and `x_scale` arrays with it; the builder folds the scaler into the linear weights. |
| Axes JSON | Ordered `feature_ids`, ordered `phenotype_ids`, and the actual `train_ids` used for fitting. |

### Launcher bundle format

| Artifact | Required contents |
|---|---|
| Candidate index JSON | `split` (integer 1, 2 or 3), `candidate_ids` (502 unique TEST perturbations in the intended submission order), and `hallmarks` (50 unique `HALLMARK_*` IDs). The runner sorts the Hallmark axis and preserves candidate order. |
| Evidence bank NPZ | `genes`, `state_feature_ids`, `state_features` (genes × features) and boolean `state_available` (genes). Include `database_feature_ids`, `database_features` and boolean `database_available` for any split with a nonzero database weight. Export each feature ID in the exact order of its numeric column. |
| Split mapper NPZ | Sorted `hallmarks`, `state_feature_ids` in coefficient-column order, `state_train_candidate_ids` containing the actual fit rows, `state_coefficients` (Hallmarks × features), and `state_intercept` (Hallmarks). For nonzero database weight, include the corresponding four `database_*` members. |
| TRAIN manifest JSON | `schema_version: 2`, `test_outcomes_read: false`, `source_sha256`, and `splits` with keys `"1"`, `"2"` and `"3"`. Each entry contains its integer `split`, `heads_sha256`, and `split_manifest` with `path` and `sha256`. The referenced AlphaDiana `PerturbHDSplitManifest` identifies K562, the matching seed, and the configured `membership_source`. |
| Protected effects | The official effects Parquet or its ZIP archive and exact Parquet member. Store it on the grading host and bind it in the grading YAML after prediction. |

### Exporting from existing models

- Export feature IDs and fit rows from the original fitted models and feature pipeline. The
  [comparison guide](../../../../examples/bio/agent_state_comparison/README.md) describes
  exporting an existing STATE readout without changing its projection.
- Keep the fitted weights, preprocessing order, training membership, and source revision
  together.
- When adapting an upstream export to the NPZ layout, compare its projection with the original
  implementation on the same features, including availability masks.
- SHA-256 records the exact bytes. The launcher independently checks feature order and declared
  fit membership, but provenance still depends on exporting the actual feature and fit metadata.
