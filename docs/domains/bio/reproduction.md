# Bio reproduction and launch commands

Use this guide to select a Bio entry point, prepare its inputs, and connect predictions to grading. [Biology results](results.md) reports completed experiments. [Archive inventory](#archive-inventory) identifies the main table's source files.

## Select an entry point

| Purpose | Entry point |
|---|---|
| Start an Apollo Bio task | [Current Apollo entry points](#current-apollo-entry-points) |
| Start Diana Bio scheduling and scoring | [Run directly through Diana](#run-directly-through-diana) |
| Reproduce the four-cell main table | [Archived experiment launchers](#archived-experiment-launchers), then [scoring and aggregation](#scoring-and-aggregation) |

The current startup commands and the archived experiment have separate resolved configurations. Reproducing the main table requires its archived dynamic STATE launchers and scorer.

## Environment

Start in an Apollo source checkout. Follow the [installation guide](../../INSTALL.md) and [Bio example prerequisites](../../../examples/bio/README.md#environment-setup) for the supported Python, Node.js, container, and GPU environment. Install the matching Diana Bio companion when grading.

The wheelhouse must contain the matching first-party packages. Set the following paths for the actual checkout and a new run directory:

```bash
: "${APOLLO_ROOT:?Set the Apollo source checkout}"
: "${BIO_WORK:?Set a new run directory}"
: "${ALPHA_WHEELHOUSE:?Set the matching wheelhouse}"
cd "$APOLLO_ROOT"

bash install/setup.sh \
  --alpha-wheelhouse "$ALPHA_WHEELHOUSE" \
  --venv "$BIO_WORK/venv" \
  --extras cli,evaluation,mcp,data-parquet,bio
source "$BIO_WORK/venv/bin/activate"
npm install -g @earendil-works/pi-coding-agent@1.5.0
```

Workflows reading released STATE H5AD files use `pandas==2.2.3` for the documented string compatibility. Keep models, datasets, caches, and run outputs outside Git.

## Current Apollo entry points

Generate the settings editor and validate an Agent-only configuration:

```bash
python -m examples.bio.workflow_settings --html "$BIO_WORK/bio-settings.html"
python -m examples.bio.run_agent_only \
  --config examples/bio/configs/agent_only_qwen.yaml --validate-config
```

```bash
BIO_PERTURBHD_DATASET_ID=replogle_k562_essential_full \
BIO_PERTURBHD_PARQUET=/path/to/replogle_k562_essential_full-h.all-all.pq \
python -m examples.bio.run_gene_discovery \
  --config examples/bio/configs/gene_discovery_qwen.yaml --validate-config

```

Replace the input path and bind the model, analysis image, tools, and deployment. Remove `--validate-config` to execute. Successful runs retain their predictions and task records.

Gene Discovery grants tools through its selected configuration. Its general tool chain and the archived VC64 experiment have separate resolved settings. Preserve the selected launcher's seed, context length, compaction settings, budgets, and recovery configuration when reproducing a run.

## Run directly through Diana

Install the Bio companion with the matching [AlphaDiana](https://github.com/tmlr-group/AlphaDiana) package. Run the example in its configured environment:

```bash
: "${DIANA_BIO_EXAMPLE_OUT:?Set a directory that does not exist}"
python -m alphadiana.workflows.bio_example --output "$DIANA_BIO_EXAMPLE_OUT"
```

The constructed example contains two targets, 20 candidates, and five methods: `train_mean`, `artifact`, `gears`, `celloracle`, and `gwas_prior`. It exercises scheduling, scoring, and reporting.

To inspect generated configurations before execution:

```bash
: "${DIANA_BIO_CLI_OUT:?Set another directory that does not exist}"
python -m alphadiana.workflows.bio_example \
  --prepare-only --output "$DIANA_BIO_CLI_OUT"

alphadiana validate "$DIANA_BIO_CLI_OUT/train_mean.yaml"
alphadiana compute "$DIANA_BIO_CLI_OUT/train_mean.yaml"
alphadiana compute "$DIANA_BIO_CLI_OUT/artifact.yaml"
alphadiana report "$DIANA_BIO_CLI_OUT/results"
```

The completed four-cell comparison in [results.md](results.md) uses its archived inputs and predictions. This constructed example exercises the current Diana entry point.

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

### RPE1, HepG2, and Jurkat: baselines and DB-off

```bash
cd "$BIO_ARCHIVE_ROOT/perturbhd-vc64-other-lines-20261122"
bash run_cells.sh check RPE1 HepG2 Jurkat
bash run_cells.sh capture "$BIO_GPU" RPE1 HepG2 Jurkat
bash run_no_tool.sh RPE1
bash run_no_tool.sh HepG2
bash run_no_tool.sh Jurkat
bash run_apollo.sh
bash run_public_baselines.sh
```

The baseline script consumes released baseline predictions. It does not retrain every published baseline. The original append stage used 12 concurrent Pi episodes and four resident STATE workers per cell line, with prediction caching disabled.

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

The deployment-specific launcher obtains its GPU through the resource manager. The completed recovery run used up to 48 concurrent Pi sessions and retained the first 41 RPE1 rankings and receipts. Its `resume-20261124/resume.sh` records the original resource request; a new run needs a new allocation.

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
| `perturbhd-vc64-other-lines-20261122` | Initial evidence, Qwen/Pi baselines, DB-off launchers, released baselines, and `RUN.md` |
| `perturbhd-vc64-db-aligned-20261123` | Database preparation, TRAIN fitting, DB-on launch, matched scoring, and `RUN.md` |
| Previous archive, `resume-20261124/` | Recovery launcher and completion record |
| `bio-benchmark-archive/k562-2026-11-21/few-shot/code/upstream/` | Pinned PerturbHD scoring implementation used by the original scorers |

The checked-in [summary CSV](assets/matched-summary.csv) contains all 32 cell/method rows used in the main table. The four-cell archive also contains `protocol-audit.json`, `protocol-audit.log`, and `apollo-before-after-by-split.csv` for the ranking reconstruction and append-stage audit.

## Source versions and verification scope

The current command inventory was checked against Apollo revision `75bf0ab3f10a3c235a8d78ffcf76d9e7d6632e0e` and Diana revision `cbdaed54b9ee863049f164778cf3e2efee7af9f6` on November 28, 2026. Apollo owns task execution and ranking; Diana owns benchmark scheduling, scoring, and reports. The Diana Bio implementation resides in its `extensions/bio/` companion package.

This documentation records existing completed results and their launch commands. The four-cell experiment was not rerun against the latest source for this update.
