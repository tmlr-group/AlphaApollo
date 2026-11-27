# External evaluation artifacts

Stage large data and model files here in the operator's working copy. Only this layout is stored in Git; install Node.js on `PATH`. Use [the Dev10 manifest](../references/dev10/dataset.yaml) for the official archive URL, member, checksums and task counts; verify its bytes before materializing public inputs and protected grading data.

| Relative location | Required contents |
|---|---|
| `perturbhd-dev10-20261112/` | Four cell-specific candidate tables, Dev10 task indexes, all permitted TRAIN examples, matched controls, predictions and readouts |
| `prepared/` | Frozen current-split public TRAIN data, candidate axes and feature bindings |
| `source-bundle/` | Database, STATE and Evo2 feature artifacts, provenance and missing-source masks |
| `calibration/` | TRAIN-only source readouts, calibration and mixture artifacts |
| `node_modules/@earendil-works/pi-coding-agent/` | Pi coding agent, version 1.5.0 by default |
| `models/` | Models identified by repository, revision and digest in the reference recipes |
| `runs/` | Retained predictions, traces and usage receipts referenced by evidence records |

Freeze the artifact manifest and mapper preflight evidence before execution. Keep TEST effects, hit labels and replicate outcomes in the isolated grader; the model receives only permitted public inputs. Dataset preparation is not a completed runtime qualification.

The [checkout-first K562 workflow](../../../../examples/bio/README.md#prepare-public-k562-inputs)
downloads the public model and benchmark, captures STATE and database features,
and fits the split-specific heads using TRAIN effects. Each new database capture
has its own provenance because provider records change over time.

## Historical frozen K562 replay

If you have access to the retained `k562-frozen-ranking.tar.gz`, use the
[source installation instructions](../../../../examples/bio/README.md#install-from-source)
to run it. The replay archive contains the original November 21, 2026 STATE/database bank,
three fitted mappers, split membership, candidate indexes, TRAIN manifest and
launcher YAML. Its `historical-provenance.json` records the comparison of
training membership, feature order, masks, coefficients and all 150 ranking
columns against the retained experiment. The archive's SHA-256 is
`eeac7ec190ab5bd4ddae1aedc39535684ec8b562e8e9dcd582ecf6847988e1a9`.

This experiment used split membership from the pinned published analysis archive.
Its manifests declare `artifact-derived`, and the launcher records that source.
The raw GEARS reconstruction has its own [admission checks](../../../guides/bio/perturbhd-and-state.md#current-limitation).
The [pinned official archive](../references/weighted-workflow.yaml) provides
effects for the independent grader. The replay archive contains prediction inputs.

For new runs that use owned GEARS membership, obtain the official split manifests
from the data coordinator. The coordinator can generate them using `build owned-splits` in the
[canonical GEARS workflow](../../../guides/bio/perturbhd-and-state.md#commands). That command
uses the reviewed Linux environment and reads the verified benchmark inputs.
The comparison guide's `prepare_splits.sh` imports archive membership with
`evidence_source: artifact-derived`.

### Build a versioned launcher bundle

Create a `sources.yaml` beside the frozen exports. The example paths are
relative to that file. Each split supplies a Diana split manifest and its original
fitted heads. The builder requires `official` split manifests by default. Set
`membership_source: artifact-derived` to bind released archive membership for
a historical replay. By default, the builder generates candidate
indexes from the manifest's TEST IDs and the original STATE head's sorted
Hallmark IDs. To keep an existing candidate order, add `candidate_index`
with the path to the corresponding Diana JSON file containing ordered `rows`.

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

Each source feature NPZ contains `genes`, ordered `feature_ids`, a numeric
`features` matrix (genes × features), and a boolean `available` row mask.
The builder aligns sources by gene ID and marks absent rows as unavailable.
Each fitted head NPZ contains `coefficients` (Hallmarks × features) and
`intercept` in the order given by its axes JSON. The axes JSON contains ordered
`feature_ids`, ordered `phenotype_ids`, and the actual `train_ids` used for fitting.
Keep the original `x_mean` and `x_scale` arrays together if the fitted head used
a StandardScaler. The builder folds that scaler into the linear weights.

```bash
python -m examples.bio.frozen_ranking.build_bundle \
  --inputs sources.yaml --out frozen-k562-bundle
python -m examples.bio.frozen_ranking \
  --config frozen-k562-bundle/frozen-ranking.yaml --validate-config
```

The builder exports the launcher YAML, Pi profiles, bank, mapper NPZs, ordered
candidate axes and pinned TRAIN manifest. It uses the checked-in launcher
template by default. Pass `--template` for an existing frozen experiment's
launcher with different settings. The upstream feature and fit exports must
come from the same run. The builder preserves this fit and leaves protected
effects for separate grading.

With the development dependencies installed, you can exercise both commands
using synthetic sources before obtaining the frozen exports:

```bash
python -m pytest -q tests/integration/examples/bio/test_frozen_ranking_bundle.py
```

### Launcher bundle format

| Artifact | Required contents |
|---|---|
| Candidate index JSON | `split` (integer 1, 2 or 3), `candidate_ids` (502 unique TEST perturbations in the intended submission order), and `hallmarks` (50 unique `HALLMARK_*` IDs). The runner sorts the Hallmark axis and preserves candidate order. |
| Evidence bank NPZ | `genes`, `state_feature_ids`, `state_features` (genes × features) and boolean `state_available` (genes). Include `database_feature_ids`, `database_features` and boolean `database_available` for any split with a nonzero database weight. Export each feature ID in the exact order of its numeric column. |
| Split mapper NPZ | Sorted `hallmarks`, `state_feature_ids` in coefficient-column order, `state_train_candidate_ids` containing the actual fit rows, `state_coefficients` (Hallmarks × features), and `state_intercept` (Hallmarks). For nonzero database weight, include the corresponding four `database_*` members. |
| TRAIN manifest JSON | `schema_version: 2`, `test_outcomes_read: false`, `source_sha256`, and `splits` with keys `"1"`, `"2"` and `"3"`. Each entry contains its integer `split`, `heads_sha256`, and `split_manifest` with `path` and `sha256`. The referenced Diana `PerturbHDSplitManifest` identifies K562, the matching seed, and the configured `membership_source`. |
| Protected effects | The official effects Parquet or its ZIP archive and exact Parquet member. Store it on the grading host and bind it in the grading YAML after prediction. |

Export feature IDs and fit rows from the original fitted models and feature
pipeline. The [comparison guide](../../../../examples/bio/agent_state_comparison/README.md)
describes exporting an existing STATE readout without changing its projection.
Keep the fitted weights, preprocessing order, training membership, and source
revision together. When adapting an upstream export to the NPZ layout, compare
its projection with the original implementation on the same features, including
availability masks. SHA-256 records the exact bytes. The launcher independently
checks feature order and declared fit membership, but provenance still depends on
exporting the actual feature and fit metadata.
