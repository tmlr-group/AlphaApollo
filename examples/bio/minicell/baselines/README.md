# Mini_Cell baseline operators

These operators publish the code behind the completed independent Mini_Cell
baselines: Random, Mean, GenePT Linear and PRESAGE (the last three with RidgeCV and
TabPFN branches). They reuse the Mini_Cell axes and evaluator identity from
[the frozen experiment](../README.md). Importing a module or opening its help does
not start training.

## Entry points

| Module | Work performed when invoked |
| --- | --- |
| `cpu` | Generate 100 seeded Random rankings, Mean branches and GenePT Linear + RidgeCV |
| `linear_tabpfn` | Regenerate GenePT gene effects, check the retained Ridge predictions, then fit PCA + TabPFN |
| `presage_prepare` | Verify source assets, apply the pinned official preprocessing and retain TRAIN/VAL/control cells |
| `presage_train` | Train with VAL early stopping, select the best checkpoint and infer TRAIN and Mini_Cell IDs |
| `presage_mapper` | Fit RidgeCV and PCA + TabPFN on predicted TRAIN gene effects |
| `grade` | Re-score 106 pinned historical prediction files into seven method rows |

The first five entry points perform computation only when explicitly invoked and
require Linux.

- GPU operators (`linear_tabpfn`, `presage_train`, `presage_mapper`) require a
  physical GPU index (`--gpu`) and a shared lock path (`--gpu-lock`).
- They refuse a device using 1 GiB or more and never stop other processes.
- All cooperating jobs must use the same lock for that GPU. The occupancy check does
  not reserve a device against jobs that ignore the lock.
- No download or credential relay is included. TabPFN uses a supplied, hash-checked
  v2.5 checkpoint offline.

## Assets

Paths are operator arguments, not server defaults. Obtain the retained bundles
from the experiment owner. No matrices, embeddings, weights or measured effects
are committed here. `identities.json` pins the input packet, upstream code, raw
PRESAGE data/cache and TabPFN checkpoint. Source revision:
`snap-stanford/perturb-hd@36620ca45f18fb088dd894cea5336744524dff0a`.

| Root | Contents | Written by operators |
| --- | --- | --- |
| `$CPU` | `protocol.json`, `input-receipt.json`, `gene-train.pq`, `hallmark-train.pq`, `embeddings.pq`, `official-axis.json`, `official_linear.py`, `official_conversion.py` | `fresh-predictions/` (including `GenePT-Linear-RidgeCV.pq`) |
| `$PRESAGE` | Pinned `PRESAGE/` source tree, `protocol.json`, `official_preprocess.py`, `official_conversion.py`, `official-splits.json`, `reference-metadata.json`, `gene-val-reference.pq`, raw `K562_essential_raw_singlecell_01.h5ad` and `cache.tar.gz` with their two `.receipt.json` files, and the TabPFN checkpoint | Preparation: `prepared/`, `knowledge-inputs.json`; training: `training/`; mapping: `mapped-predictions/` |
| `$LINEAR` | Separate output directory containing the TabPFN checkpoint | GenePT Linear + TabPFN outputs; reads `$CPU/fresh-predictions/GenePT-Linear-RidgeCV.pq` for its parity check |

- The `$CPU` code files are retained upstream sources; the operator extracts their
  named numerical functions after checking their hashes. Unrelated upstream cache
  imports are not executed.
- The TabPFN checkpoint belongs in each GPU mapper's `--root` directory.
- Use fresh working copies of input bundles: completed outputs are not overwritten.
- PRESAGE training can resume an incomplete run from its own `last.ckpt`.

## Commands

Run from the repository root. These are reproduction instructions; they were not
run as part of this publication. Set the paths and GPU index explicitly.

```bash
python -m examples.bio.minicell.baselines.cpu --root "$CPU"

python -m examples.bio.minicell.baselines.linear_tabpfn \
  --root "$LINEAR" --prior "$CPU" --gpu "$GPU" --gpu-lock "$GPU_LOCK"

python -m examples.bio.minicell.baselines.presage_prepare \
  --root "$PRESAGE" --prior "$CPU"
python -m examples.bio.minicell.baselines.presage_train \
  --root "$PRESAGE" --gpu "$GPU" --gpu-lock "$GPU_LOCK"
python -m examples.bio.minicell.baselines.presage_mapper \
  --root "$PRESAGE" --prior "$CPU" --gpu "$GPU" --gpu-lock "$GPU_LOCK"
```

Use the recorded scientific environment:

| Run | Versions |
| --- | --- |
| CPU | NumPy 2.5.1, sklearn 1.9.0 |
| PRESAGE and TabPFN | NumPy 1.26.4, sklearn 1.6.1, torch 2.7.1, TabPFN 6.4.1 |

PRESAGE also requires its pinned environment's Scanpy, PyG and PyTorch Lightning
dependencies. Each operator records its runtime versions. This publication does not
install or resolve those GPU environments and does not claim bitwise training parity
across versions.

For **historical re-scoring**, place the files listed in `predictions.json` into
`$PREDICTIONS`: 100 Random files, Mean-RidgeCV, Mean-constant, both GenePT branches
and both PRESAGE branches. All predictions and axes are validated before reading
TEST effects. Use an absent output directory:

```bash
python -m examples.bio.minicell.baselines.grade \
  --predictions "$PREDICTIONS" --evaluator "$EVALUATOR" \
  --truth "$SOURCE" --output "$GRADES"
```

This grader intentionally accepts only the retained prediction identities. A new
training run needs its own reviewed output seal; do not change hashes to present
it as the historical run. `Mean-full-TRAIN` is an extra scope control emitted by
the CPU operator and is excluded from the seven-row historical catalog.

## Settings and comparison

| Part | Baseline setting | Difference from Agent / STATE |
| --- | --- | --- |
| Test | 100 K562 split-1 TEST candidates × 50 Hallmarks | Same evaluation problem |
| Random | Seeds 0–99, uniform scores, average per-seed metrics | No model, cells or mapper |
| Mean | 1,328 eligible TRAIN perturbations; constant outputs | Does not use the 64 STATE basal cells |
| GenePT gene stage | 1,343 TRAIN, 1,536 embedding dimensions, 4,998 gene targets | RidgeCV alphas 0.01/0.1/1/10; scale TRAIN targets and invert predictions |
| PRESAGE gene stage | 1,353 TRAIN, 151 VAL; ID/knowledge representations; 5,000 measured gene outputs | Uses its own TRAIN/VAL/control data; no measured TEST responses in model input |
| Hallmark mapper | 1,328 TRAIN × 4,223 genes; RidgeCV or TRAIN PCA up to 100 components + TabPFN | STATE uses 60 TRAIN × 1,694 genes; weights are not shared |
| Agent context | Not applicable to these learned baselines | Astra sees 1,353 measured TRAIN examples per Hallmark and uses no expression mapper for its final scores |
| Compute | Separate training and inference recipes | Not matched to STATE logical cell allocations or LLM token budgets |

`presage-config.json` records the full effective configuration, including seed 42,
batch 16, learning rate 0.001 and a maximum of 1,000 epochs. The operator rejects
scientific changes while allowing the two local data paths to move. VAL early
stopping uses patience 10 and min_delta `1e-6`. The retained run completed 20 epochs
and selected epoch index 9. These are historical observations, not a fixed 20-epoch
training schedule.

PRESAGE preparation applies the original full-benchmark preprocessing and verifies
its feature panel, then filters model inputs to TRAIN/VAL/control cells. This is
not a claim that feature selection was recomputed from TRAIN cells alone. TEST
Hallmark effects are read only by the separate grader after prediction validation.

## Reproduced historical results

| Method | Recall@5% Budget | Recall@20% FDR |
| --- | ---: | ---: |
| Random, 100 seeds | 5.17% | 1.11% |
| Mean + RidgeCV | 5.00% | 0.93% |
| Mean + TabPFN constant branch | 5.00% | 0.93% |
| GenePT Linear + RidgeCV | 19.00% | 3.00% |
| GenePT Linear + TabPFN | 28.00% | 9.00% |
| PRESAGE + RidgeCV | 33.00% | **14.00%** |
| PRESAGE + TabPFN | **34.00%** | 13.00% |

Mean's TabPFN branch returns a TRAIN mean for constant features; it does not train
a candidate discriminator. These rows come from independent generation, not a
re-score of the official released predictions. GEARS independent reproduction is
outside this contribution. Equal candidate sets and scoring rules do not isolate
the effect of training data, mapper or model. Mini_Cell is an engineering set
used in repeated analysis, not an untouched final holdout.

Validation for publication re-scored the retained files and exercised input,
configuration, CLI and grading boundaries. No new GPU training, TabPFN fitting or
PRESAGE preparation was run. Historical operator digests are provenance;
input/code/checkpoint digests are enforced by the reproduction entry points.
