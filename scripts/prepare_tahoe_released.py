"""Turn Arc's released Tahoe eval CSVs into the h5ad pair the loop reads.

    python scripts/prepare_tahoe_released.py \
        --release .../st_hvg_tahoe_small/fewshot/state_generalization_X_hvg/eval_best.ckpt \
        --cell-line C32 \
        --model-dir /data2/xuan/tahoe_dl/model/fewshot/state_generalization_X_hvg \
        --out examples/bio/data

The release ships `<cell_line>_{pred,real}_de.csv` rather than AnnData, so
`--vc released` cannot read it as it stands. Each row is one (condition, gene)
pair carrying `target_mean` and `reference_mean` -- already the mean expression
the loop would compute itself, so pivoting to one row per condition is exact
rather than an approximation: `mean_expression` over a single labelled row
returns that row.

What is lost is the gene names. The CSVs identify genes by an integer index
into the 2,000-HVG space, so `var` carries that index and nothing else. Scoring
is unaffected -- `score()` compares index-aligned vectors -- but these files
cannot be joined to anything by gene symbol.

Every check runs before anything is written, and a failure stops the script
(design.md 5.3).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import date
from pathlib import Path

import anndata
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from alphaapollo.workflows.bio.task import PRESETS  # noqa: E402
from scripts.bio_weights import checkpoint_perturbations  # noqa: E402

PERT_COL = PRESETS["molecular"]["pert_col"]
CONTROL = PRESETS["molecular"]["control"]
COLUMNS = ["target", "reference", "feature", "target_mean", "reference_mean"]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_side(release: Path, cell_line: str, side: str) -> pd.DataFrame:
    path = release / f"{cell_line}_{side}_de.csv"
    if not path.is_file():
        raise SystemExit(f"no {path}")
    return pd.read_csv(path, usecols=COLUMNS)


def to_matrix(frame: pd.DataFrame, cell_line: str, side: str) -> tuple[list[str], np.ndarray]:
    """One row per condition, preceded by the control, in a stable order."""
    references = frame.reference.astype(str).unique()
    if list(references) != [CONTROL]:
        raise SystemExit(
            f"{cell_line} {side}: reference is {list(references)}, expected [{CONTROL}]"
        )

    features = np.sort(frame.feature.unique())
    if not np.array_equal(features, np.arange(len(features))):
        raise SystemExit(f"{cell_line} {side}: feature index is not a complete 0..N-1 range")

    # The control is only well defined if every condition reports the same
    # reference_mean for a gene. Arc's own scoring assumes this; check it rather
    # than trust it, because a per-condition control would silently change every
    # delta the loop computes.
    spread = frame.groupby("feature").reference_mean.nunique().max()
    if spread != 1:
        raise SystemExit(
            f"{cell_line} {side}: reference_mean is not constant per gene ({spread} values)"
        )

    wide = frame.pivot(index="target", columns="feature", values="target_mean").sort_index()
    if wide.isna().to_numpy().any():
        raise SystemExit(f"{cell_line} {side}: not every condition covers every gene")

    control = (
        frame.drop_duplicates("feature").sort_values("feature").reference_mean.to_numpy(np.float32)
    )
    labels = [CONTROL, *(str(target) for target in wide.index)]
    matrix = np.vstack([control, wide.to_numpy(np.float32)])
    return labels, matrix


def write(path: Path, labels: list[str], matrix: np.ndarray) -> Path:
    adata = anndata.AnnData(
        X=matrix,
        obs=pd.DataFrame({PERT_COL: labels}, index=[f"cond{i}" for i in range(len(labels))]),
        var=pd.DataFrame(index=[str(i) for i in range(matrix.shape[1])]),
    )
    adata.write_h5ad(path)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, required=True, help="the eval_best.ckpt directory")
    parser.add_argument("--cell-line", required=True, help="e.g. C32; names the CSV pair")
    parser.add_argument("--model-dir", type=Path, help="checked against, if its pert map is there")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    real = read_side(args.release, args.cell_line, "real")
    pred = read_side(args.release, args.cell_line, "pred")

    real_labels, real_x = to_matrix(real, args.cell_line, "real")
    pred_labels, pred_x = to_matrix(pred, args.cell_line, "pred")
    if real_labels != pred_labels:
        raise SystemExit("real and predicted cover different conditions; they cannot be compared")
    if real_x.shape != pred_x.shape:
        raise SystemExit(f"real {real_x.shape} and predicted {pred_x.shape} disagree on shape")

    conditions = real_labels[1:]
    trained = checkpoint_perturbations(args.model_dir) if args.model_dir else None
    scorable = len(conditions) if trained is None else sum(c in trained for c in conditions)
    if trained is not None and scorable == 0:
        raise SystemExit(
            "no condition here is in the checkpoint's pert map; the loop has no candidates"
        )

    args.out.mkdir(parents=True, exist_ok=True)
    stem = f"tahoe_{args.cell_line.replace(' ', '_')}"
    # released_predict finds the prediction by swapping _real_ for _pred_.
    real_path = write(args.out / f"{stem}_real_mini.h5ad", real_labels, real_x)
    pred_path = write(args.out / f"{stem}_pred_mini.h5ad", pred_labels, pred_x)

    manifest = {
        "prepared_on": f"{date.today():%Y-%m-%d}",
        "source": "arcinstitute/ST-HVG-Tahoe state_generalization_X_hvg released eval outputs",
        "source_dir": str(args.release),
        "note": (
            "One pseudo-cell per condition, pivoted from the released *_de.csv. The values are "
            "Arc's own released predictions and measurements, so this is a lookup rather than an "
            "inference run and does not satisfy the S3 gate. Genes are identified by their index "
            "in the 2,000-HVG space; the release does not carry symbols."
        ),
        "cell_line": args.cell_line,
        "pert_col": PERT_COL,
        "control": CONTROL,
        "shape": list(real_x.shape),
        "conditions": len(conditions),
        "in_checkpoint_map": scorable,
        "real_sha256": sha256(real_path),
        "pred_sha256": sha256(pred_path),
    }
    (args.out / f"{stem}_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
