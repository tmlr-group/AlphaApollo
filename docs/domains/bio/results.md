# Biology Results

Completed PerturbHD evaluation across K562, RPE1, HepG2, and Jurkat. The eight-method comparison below uses archived predictions and scoring code from November 2026. [Historical launch and evaluation commands](reproduction.md) identify the archived entry points and environments. Use the [tested release startup commands](release-startup.md) for current Apollo and Diana. Both require the retained archives, which are not distributed with this repository; [runnable public routes](#run-bio-without-the-archives) use only public data.

## Updating this record

Append dated results using the [shared entry format](../README.md#add-or-update-a-result).
Retain existing tables, their settings and unsuccessful outcomes. Use the same
run ID for corresponding Diana evaluations, and link scored coverage and
artifacts that the intended readers can access.

## PerturbHD Four-Cell Comparison

Each displayed method completed **150/150 tasks per cell line**: three official TEST splits and 50 Hallmarks per split. Values are **mean ± sample SD (%) across the three split means**. The error bars describe split variation.

| Method | K562 Recall@5% | K562 Recall@FDR20% | RPE1 Recall@5% | RPE1 Recall@FDR20% | HepG2 Recall@5% | HepG2 Recall@FDR20% | Jurkat Recall@5% | Jurkat Recall@FDR20% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Random | 5.11 ± 0.17 | 0.27 ± 0.02 | 5.25 ± 0.06 | 0.23 ± 0.02 | 5.22 ± 0.09 | 0.21 ± 0.01 | 5.19 ± 0.11 | 0.20 ± 0.01 |
| Mean | 5.09 ± 0.12 | 0.26 ± 0.03 | 5.14 ± 0.07 | 0.21 ± 0.04 | 5.15 ± 0.02 | 0.25 ± 0.03 | 5.17 ± 0.04 | 0.21 ± 0.02 |
| GenePT-linear | 32.84 ± 4.91 | 6.28 ± 3.72 | 31.28 ± 0.62 | 7.53 ± 1.18 | 34.25 ± 1.23 | 6.96 ± 1.40 | 20.40 ± 2.01 | 2.45 ± 0.72 |
| GEARS | 33.54 ± 4.51 | 8.13 ± 1.09 | 28.45 ± 4.31 | 6.31 ± 2.46 | 27.07 ± 4.80 | 5.96 ± 1.93 | 19.06 ± 1.11 | 1.77 ± 1.04 |
| Virtual Cell (STATE-only) | 33.04 ± 5.45 | 7.23 ± 0.86 | 33.77 ± 0.76 | 6.68 ± 0.35 | 34.07 ± 3.57 | 6.40 ± 0.65 | 28.53 ± 1.32 | 5.34 ± 0.83 |
| Qwen-only | 11.36 ± 3.55 | 2.76 ± 1.68 | 7.45 ± 0.46 | 0.46 ± 0.26 | 11.81 ± 1.14 | 3.17 ± 0.92 | 6.86 ± 1.05 | 0.64 ± 0.28 |
| Pi + Qwen | 10.49 ± 2.30 | 2.25 ± 1.28 | 7.49 ± 2.63 | 0.67 ± 0.59 | 11.72 ± 0.73 | 2.39 ± 0.42 | 7.28 ± 0.53 | 0.58 ± 0.74 |
| **AlphaApollo (DB-on)** | **37.03 ± 3.96** | **13.23 ± 2.18** | **39.79 ± 4.06** | **11.85 ± 2.61** | **40.66 ± 3.62** | **7.56 ± 0.91** | **35.29 ± 2.00** | **7.42 ± 0.75** |

Within a cell and split, all methods use the same candidates with genuine predictions. Candidate sets remain fixed after omitting PRESAGE from the display.

| Cell line | Split 1 candidates | Split 2 candidates | Split 3 candidates |
|---|---:|---:|---:|
| K562 | 420 | 417 | 421 |
| RPE1 | 466 | 461 | 473 |
| HepG2 | 447 | 445 | 468 |
| Jurkat | 488 | 481 | 482 |

### Evaluation and workflow

Hits are defined from the top 2% of signed Hallmark effects on the full TEST axis, including ties at the threshold. Scoring then restricts those labels to the common candidate set. Recall denominators and the 5% inspection budget use that common set. Recall@FDR20% retrospectively uses TEST outcomes to select the highest-recall ranked prefix with empirical FDR at most 20%.

Apollo used Pi 1.5.0 and Qwen3.8-27B-FP8 with medium reasoning. Initial zero-shot STATE evidence used 64 predicted cells per supported candidate and 64 controls. Each TEST episode queried the frozen database and completed at least one QC-passing STATE append before finalization. Each append selected at most five candidates and generated 64 additional predicted cells per selected candidate, with at most three accepted appends per task. TRAIN-fitted readouts and database weights remained frozen during TEST. Evo2 was disabled.

| Cell line | DB weight, split 1 | Split 2 | Split 3 |
|---|---:|---:|---:|
| K562 | 0.10 | 0.10 | 0.20 |
| RPE1 | 0.20 | 0.20 | 0.10 |
| HepG2 | 0.10 | 0.10 | 0.20 |
| Jurkat | 0.025 | 0.025 | 0.10 |

Jurkat split 2 used the predeclared positive TRAIN weight 0.025 for the required DB-on arm; the standard K562 selection rule selected zero.

### Interpretation

AlphaApollo exceeds STATE-only on both mean Recall metrics in all four cell lines. The differences are 3.99–6.76 percentage points for Recall@5% and 1.16–6.00 points for Recall@FDR20%.

The audit reconstructed all 600 Apollo rankings from saved evidence. All 600 episodes queried the database, completed a QC-passing append, and finalized. Rankings changed in 597 episodes. Of 1,405 accepted appends, 1,403 matched a retained Pi tool return. The two HepG2 exceptions had verified raw matrices and merge records.

Most of the advantage over STATE-only was present in the fused initial ranking. These results do not isolate Pi's candidate-selection benefit; that requires a control with the same append budget.

This is a retrospective comparison on previously evaluated public TEST splits. The archive includes TRAIN/TEST membership checks and database exclusion checks. Indirect database overlap and model pretraining exposure remain unresolved.

### Figures and evidence

![PerturbHD comparison across four cell lines](assets/perturbhd-results.png)

The left panel reports Recall@5% budget; the right reports Recall@FDR20%. Bars show three-split means and error bars show sample SD. Both metrics use each split's common candidate set. The lower error bars are clipped at zero.

[Vector PDF](assets/perturbhd-results.pdf) · [Plot source](assets/plot_perturbhd.py) · [Plot data](assets/matched-summary.csv)

![AlphaApollo single-task workflow](assets/alphaapollo-single-task-workflow.png)

[Workflow HTML](assets/alphaapollo-single-task-workflow.html)

The workflow summarizes TRAIN calibration, initial ranking, evidence acquisition and reranking, sealing, and independent scoring. The VC weight is fixed at one; database weights are fitted on TRAIN and frozen.

The source records include the summary CSV, split-level CSV, per-Hallmark CSV, frozen common candidate axes, protocol audit, and append-stage comparisons. [Archive inventory](reproduction.md#archive-inventory) identifies the supporting files and original launchers.

## Launch and evaluation

Use the [tested Apollo and Diana commands](release-startup.md) for current four-cell zero-shot startup. The [historical reproduction inventory](reproduction.md) retains the original eight-method launch, scoring and aggregation scripts with their matching archives.

## Run Bio without the archives

The table above, the [release startup](release-startup.md) and the
[historical reproduction](reproduction.md) commands all read the retained
archives in the [inventory](reproduction.md#archive-inventory) (initial VC64
features, TRAIN-fitted heads, frozen database, resolved configurations). They are
not published, so those commands cannot run from a fresh checkout. The following
routes use only public PerturbHD data, the public Arc STATE release and the
documented setup. They exercise the same components on one task; they do not
reproduce the table's numbers.

| Route | What runs | Guide |
|---|---|---|
| Gene Discovery, one task | K562, `HALLMARK_TNFA_SIGNALING_VIA_NFKB`: Pi 1.5.0 + Qwen at `medium`, live database tool, STATE scout plus adaptive appends on one GPU, Diana-protocol grading | [Gene Discovery](../../../examples/bio/README.md#gene-discovery-vc-baseline-and-replay-ui) |
| Frozen K562 ranking | Pi 1.5.0 + Qwen at `medium` over frozen public STATE/database evidence; a `subset:` selects one split and Hallmark for a single-episode check | [Frozen K562 ranking](../../../examples/bio/README.md#run-the-frozen-k562-ranking) |
| AlphaDiana, one task | Diana's `apollo` agent with its task-owned Bio MCP session, scored by the `perturbhd` scorer on a constructed task; `direct_bio` baselines through the same CLI | [Evaluate through AlphaDiana](../../../examples/bio/README.md#evaluate-through-alphadiana) |

Gene Discovery from a fresh environment ([setup](../../../examples/bio/README.md#environment-setup),
[STATE prerequisites](../../../examples/bio/README.md#host-prerequisites-for-state-containers)):

```bash
python -m examples.bio.agent_state_comparison.prepare_public_splits \
  --cache-root "$BIO_WORK/cache" --output-root "$BIO_WORK/splits"
bash examples/bio/prepare_public_state.sh "$BIO_WORK/state"
python - <<'PY'
import os, zipfile
archive = os.path.expandvars("$BIO_WORK/cache/downloads/analysis-data/analysis_data.zip")
member = "analysis_data/mean_effects_aucell/replogle_k562_essential_full-h.all-all.pq"
target = os.path.expandvars("$BIO_WORK/replogle_k562_essential_full-h.all-all.pq")
open(target, "wb").write(zipfile.ZipFile(archive).read(member))
PY
export BIO_STATE_MODEL_DIR="$BIO_WORK/state/model/fewshot/k562"
export BIO_STATE_MODEL_BINDING="$BIO_WORK/state/state-model-binding.yaml"
export BIO_PERTURBHD_DATASET_ID=replogle_k562_essential_full
export BIO_PERTURBHD_PARQUET="$BIO_WORK/replogle_k562_essential_full-h.all-all.pq"
export BIO_RUN_DIR="$BIO_WORK/gene-discovery" BIO_GPU=0   # an allocated GPU index
export BIO_PI_BASE_URL=https://your-gateway/v1 POOL_API_KEY=...   # Qwen endpoint
python -m examples.bio.run_gene_discovery \
  --config examples/bio/configs/gene_discovery_qwen.yaml --validate-config
python -m examples.bio.run_gene_discovery \
  --config examples/bio/configs/gene_discovery_qwen.yaml
```

The run writes `demo_run.json` (rounds, final prediction, Recall@5% budget and
Recall@20% FDR from the sealed evaluator image), `inference-budget.json` (STATE
calls), `database-preflight.json` and the Pi audit under `agent-audit/`.

## Release startup validation

Apollo **0.3.0**, Core **0.1.5**, Diana and its Bio extension **0.2.4** were
checked through the two installed-package entry points in the
[release startup guide](release-startup.md). Separate Python 3.10.12 environments
were created empty for this task. The live deployment used Pi 1.5.0,
Qwen3.8-27B-FP8, rootless Podman 5.8.3 and the four original zero-shot checkpoints.

Both entry points completed one real HALLMARK_ADIPOGENESIS episode in official
TEST split 1 for every cell. All eight episodes queried the frozen database,
generated new STATE H5AD files, passed raw-matrix QC and finalized. Initial
VC64 features, TRAIN-fitted readouts, DB weights, axes and seeds stayed frozen.
These live startup runs use no fixture predictions.

| Cell line | Full TEST candidates, split 1 | Apollo fresh appends | Diana fresh appends |
| --- | ---: | ---: | ---: |
| K562 | 502 | 3 | 3 |
| RPE1 | 547 | 3 | 2 |
| HepG2 | 536 | 3 | 3 |
| Jurkat | 563 | 2 | 2 |

Apollo single-task commands exited zero. Diana's normal runner checked four
units and exited zero with `startup_only_unscored`. Each unit stopped after its
first Hallmark and retained no score or correctness value. The remaining
49 Hallmarks per cell were not run. These runs verify startup; the archived
Recall table above is unchanged.

The startup commands and required runtime versions are documented in the
[release startup guide](release-startup.md). Each run retains
configuration/profile hashes, model and image identity, raw artifacts,
tool receipts and Pi trajectories. Installed-source fingerprints are recorded
separately for each environment. The Apollo four-cell CLI run preceded final
formatting and the session-factory lambda-to-partial binding change. Diana's
four-cell run used the exact reviewed wheels and exercised the final Apollo
runtime in all four cells. The validation records also identify the merged
wheel checks.

Affected regression checks passed: Core 91, Apollo 56 and Diana 9. Core and
Apollo full lint/format checks passed; Diana's changed files passed, while its
existing full-repository lint/format issues remain outside this change.
The scorer separately reproduced all 600 archived Hallmark metrics within
1e-14; that conformance check is separate from the fresh startup evidence.
