# External evaluation artifacts

Stage large data and model files here in the operator's working copy. Only this layout is stored in Git; install Node.js on `PATH`. Use [the Dev10 manifest](../references/dev10/dataset.yaml) for the official archive URL, member, checksums and task counts; verify its bytes before materializing public inputs and protected grading data.

| Relative location | Required contents |
|---|---|
| `perturbhd-dev10-20261112/` | Four cell-specific candidate tables, Dev10 task indexes, all permitted TRAIN examples, matched controls, predictions and readouts |
| `prepared/` | Frozen current-split public TRAIN data, candidate axes and feature bindings |
| `source-bundle/` | Database, STATE and Evo2 feature artifacts, provenance and missing-source masks |
| `calibration/` | TRAIN-only source readouts, calibration and mixture artifacts |
| `node_modules/@earendil-works/pi-coding-agent/` | Pi package at the version pinned by the selected workflow or archived run |
| `models/` | Models identified by repository, revision and digest in the reference recipes |
| `runs/` | Retained predictions, traces and usage receipts referenced by evidence records |

Freeze the artifact manifest and mapper preflight evidence before execution. Keep TEST effects, hit labels and replicate outcomes in the isolated grader; the model receives only permitted public inputs. Dataset preparation is not a completed runtime qualification.

The official archive and gene sets have public URLs. Frozen database/STATE/Evo2 features, fitted calibration and mapper artifacts still require a downloadable release with hashes. Their release is required for execution on a new host.
