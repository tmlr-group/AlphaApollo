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

The official archive and gene sets have public URLs. Frozen database/STATE/Evo2 features, fitted calibration and mapper artifacts still require a downloadable release with hashes. Their release is required for execution on a new host.

## Frozen K562 ranking

Ask the experiment artifact owner for one versioned bundle with the bank,
three fitted mappers, three official split manifests, candidate indexes,
TRAIN manifest and a populated launcher YAML from the same frozen run.
The repository supplies the launcher and schemas. This bundle has no published
download location. The [pinned official archive](../references/weighted-workflow.yaml)
provides the effects for the grader and reference split membership.

The bundle producer can generate official split manifests using `build owned-splits`
in the [canonical GEARS workflow](../../../guides/bio/perturbhd.md#commands).
This command uses the reviewed Linux environment and verified raw inputs. The
comparison guide's `prepare_splits.sh` imports reference membership from the archive
and sets `evidence_source: artifact-derived`. This launcher requires the separate
GEARS output with `evidence_source: official`. A Diana candidate index contains
ordered perturbation–Hallmark rows. The bundle producer must export the same axes
in the launcher JSON shape below.

| Artifact | Required contents |
|---|---|
| Candidate index JSON | `split` (integer 1, 2 or 3), `candidate_ids` (502 unique TEST perturbations in the intended submission order), and `hallmarks` (50 unique `HALLMARK_*` IDs). The runner sorts the Hallmark axis and preserves candidate order. |
| Evidence bank NPZ | `genes`, `state_feature_ids`, `state_features` (genes × features) and boolean `state_available` (genes). Include `database_feature_ids`, `database_features` and boolean `database_available` for any split with a nonzero database weight. Export each feature ID in the exact order of its numeric column. |
| Split mapper NPZ | Sorted `hallmarks`, `state_feature_ids` in coefficient-column order, `state_train_candidate_ids` containing the actual fit rows, `state_coefficients` (Hallmarks × features), and `state_intercept` (Hallmarks). For nonzero database weight, include the corresponding four `database_*` members. |
| TRAIN manifest JSON | `schema_version: 2`, `test_outcomes_read: false`, `source_sha256`, and `splits` with keys `"1"`, `"2"` and `"3"`. Each entry contains its integer `split`, `heads_sha256`, and `split_manifest` with `path` and `sha256`. The referenced split membership uses the Diana `PerturbHDSplitManifest` contract with the K562 dataset, matching seed, and `evidence_source: official`. |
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
