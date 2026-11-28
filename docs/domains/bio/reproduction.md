# Four-cell PerturbHD launch and evaluation commands

For the tested release entry points, start with [four-cell zero-shot startup](release-startup.md).
The historical commands below identify the eight-method archives; they are not the current release startup commands. Every command on this page reads the retained archives, which are not distributed with this repository. Without them, use the [runnable public routes](results.md#run-bio-without-the-archives).

Use this guide for the eight-method four-cell comparison in [Biology results](results.md). It lists the original STATE capture, Qwen/Pi baseline, dynamic DB-on, scoring, and aggregation entry points.

## Environment and inputs

Obtain the source archives listed in the [archive inventory](#archive-inventory), including their resolved configurations and matching execution and scoring environments. The archive root is configurable through `BIO_ARCHIVE_ROOT`; the archived scripts also retain their original internal path bindings. Bind a separate run directory before launching new inference or scoring.

The experiment used Pi 1.5.0, Qwen3.8-27B-FP8 with medium reasoning, zero-shot STATE evidence at 64 predicted cells and 64 controls, and TRAIN-fitted readouts and database weights. See the [evaluation settings](results.md#evaluation-and-workflow) for append limits and split-specific weights. Supply model endpoints and credentials through the archived launcher's deployment configuration.

Use the [installation guide](../../INSTALL.md) and [Bio environment prerequisites](../../../examples/bio/README.md#environment-setup) to identify dependencies, while retaining the versions pinned by the selected archive. Workflows reading released STATE H5AD files use `pandas==2.2.3`. Set `BIO_GPU` to an allocated GPU and `BIO_SCORE_PYTHON` to the original qualified scoring executable. Keep model files, datasets, and run outputs outside Git.

## Archived experiment launchers

These entry points identify the original experiments. Their source trees, environments, locks, credential injection, and resolved configurations belong to the retained archives. Obtain the named archive before reproducing it. Preserve completed outputs and use a separately bound run directory for new inference.

Set `BIO_ARCHIVE_ROOT` to the directory containing the archive IDs listed in the [archive inventory](#archive-inventory). Use these original entry points in their matching archived environment.

### K562 zero-shot VC64 and dynamic append

```bash
: "${BIO_ARCHIVE_ROOT:?Set the retained archive root}"
: "${BIO_GPU:?Set the allocated GPU device}"
bash "$BIO_ARCHIVE_ROOT/k562-vc64-zero-shot-20261121/launch.sh" "$BIO_GPU"

bash "$BIO_ARCHIVE_ROOT/k562-apollo-vc64-zero-shot-20261121/dynamic/launch.sh" "$BIO_GPU"
```

The initial STATE capture used seed 42 and 64 predicted cells per candidate with 64 controls. Persistent STATE workers served task-time appends. Each accepted append covered at most five candidates, with 64 additional predicted cells per candidate. A task allowed at most three accepted appends. Database weights were 0.10 / 0.10 / 0.20.

The actual resolved settings are in `dynamic/audit/resolved-run.yaml`.

### RPE1, HepG2, and Jurkat: evidence and baselines

```bash
cd "$BIO_ARCHIVE_ROOT/perturbhd-vc64-other-lines-20261122"
bash run_cells.sh check RPE1 HepG2 Jurkat
bash run_cells.sh capture "$BIO_GPU" RPE1 HepG2 Jurkat
bash run_no_tool.sh RPE1
bash run_no_tool.sh HepG2
bash run_no_tool.sh Jurkat
bash run_public_baselines.sh
```

The baseline script consumes released baseline predictions. It does not retrain every published baseline. The DB-on stage follows in its separate archive below.

### RPE1, HepG2, and Jurkat: DB-on

```bash
: "${BIO_SCORE_PYTHON:?Set the original qualified scoring executable}"
cd "$BIO_ARCHIVE_ROOT/perturbhd-vc64-db-aligned-20261123"
"$BIO_SCORE_PYTHON" freeze_database.py
"$BIO_SCORE_PYTHON" fit_database_apollo.py RPE1
"$BIO_SCORE_PYTHON" fit_database_apollo.py HepG2
"$BIO_SCORE_PYTHON" fit_database_apollo.py Jurkat
bash run_apollo.sh
```

The deployment-specific DB-on launcher obtains its GPU through the resource manager. Its archived recovery script is `resume-20261124/resume.sh`; a new execution needs a new allocation and output binding.

## Scoring and aggregation

| Purpose | Archived entry point | Output |
|---|---|---|
| Three-cell matched scoring | `perturbhd-vc64-db-aligned-20261123/score_matched.py --mode complete` | `matched-comparison/final/` |
| Four-cell aggregation | `perturbhd-four-cell-db-on.VzE7jbtn/build_table.py` | Summary, split, and per-Hallmark tables |
| Protocol and append-stage audit | Same archive, `audit_protocol.py` | Audit JSON and before/after CSV |
| Plot the published summary | [plot_perturbhd.py](assets/plot_perturbhd.py) | Figure PNG and PDF |

The original scorers import the archived PerturbHD implementation under `bio-benchmark-archive/k562-2026-11-21/few-shot/code/upstream/`. This dependency supplies the scoring implementation; preserve it when rescoring sealed predictions.

```bash
cd "$BIO_ARCHIVE_ROOT/perturbhd-vc64-db-aligned-20261123"
"$BIO_SCORE_PYTHON" score_matched.py --mode complete

cd "$BIO_ARCHIVE_ROOT/perturbhd-four-cell-db-on.VzE7jbtn"
"$BIO_SCORE_PYTHON" build_table.py
"$BIO_SCORE_PYTHON" audit_protocol.py
```

The scorer reads sealed predictions, official TEST outcomes, and common candidate axes. It writes the matched comparison before four-cell aggregation. The audit checks saved rankings and tool evidence. These archived scripts retain their original path bindings; configure a separate output location before a new scoring run.

To regenerate the figure with NumPy and Matplotlib installed:

```bash
python docs/domains/bio/assets/plot_perturbhd.py
```

The plotting script reads the adjacent CSV and writes PNG/PDF beside it. The statistical calculation and plotted values follow the original source. The script retains its explanatory footer; the supplied figure uses a compact layout.

## Archive inventory

Archives are retained outside Git. Their IDs identify the original source trees, resolved configurations, and output records. Obtain the matching archives before running the historical commands.

| Archive ID | Contents |
|---|---|
| `perturbhd-four-cell-db-on.VzE7jbtn` | Final table, `summary.csv`, `by-split.csv`, `per-hallmark.csv`, `common-axes.json`, `build_table.py`, and `audit_protocol.py` |
| `k562-vc64-zero-shot-20261121` | STATE-only `launch.sh` and `state-only.yaml` |
| `k562-apollo-vc64-zero-shot-20261121/dynamic` | Dynamic `launch.sh`, `audit/resolved-run.yaml`, and protocol audit |
| `perturbhd-vc64-other-lines-20261122` | Initial evidence, Qwen/Pi baselines, released baselines, and `RUN.md` |
| `perturbhd-vc64-db-aligned-20261123` | Database preparation, TRAIN fitting, DB-on launch, matched scoring, and `RUN.md` |
| Previous archive, `resume-20261124/` | Recovery launcher and completion record |
| `bio-benchmark-archive/k562-2026-11-21/few-shot/code/upstream/` | Pinned PerturbHD scoring implementation used by the original scorers |

The checked-in [summary CSV](assets/matched-summary.csv) contains all 32 cell/method rows used in the main table. The four-cell archive also contains `protocol-audit.json`, `protocol-audit.log`, and `apollo-before-after-by-split.csv` for the ranking reconstruction and append-stage audit.

## Historical verification scope

The command inventory was checked against the retained experiment records on November 28, 2026. This document records the original completed four-cell evaluation. The experiment was not rerun against the latest source for this update.
