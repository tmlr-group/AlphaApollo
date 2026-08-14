"""Cut a T2 mini subset out of one downloaded Tahoe plate.

**Blocked, and it says so rather than working around it.** Checked 2026-08-14
against the real plate3: the plate carries all 62,710 genes and an empty
``obsm``, while the checkpoint reads a 2,000-gene HVG space, and *which* 2,000 is
not published -- not in ``var_dims.pkl`` (it names all 62,710), not in the eval
CSVs (features are indices 0..1999), not in the atlas bucket, and the training
config points at a path inside Arc. ``state tx preprocess_train`` selects HVGs
from whatever adata it is handed, so running it here would pick a different
2,000 and produce a subset that loads, runs and scores the wrong thing. So
``hvg_matrix`` below refuses, and ``scripts/prepare_tahoe_eval.py`` is the route
that works: the released eval AnnData is already in the checkpoint's space.

What this script is still for: cells Arc did not evaluate on, once the HVG
identity is recovered.


    # Look before cutting. Prints the structure and exits.
    python scripts/prepare_tahoe_subset.py --plate /data2/xuan/tahoe_dl/plate3.h5ad \
        --model-dir /data2/xuan/tahoe_dl/model/fewshot/state_generalization_X_hvg --inspect

    python scripts/prepare_tahoe_subset.py --plate /data2/xuan/tahoe_dl/plate3.h5ad \
        --model-dir /data2/xuan/tahoe_dl/model/fewshot/state_generalization_X_hvg \
        --cell-line C32 --out examples/bio/data

A plate is ~13 GB and the loop needs a few thousand cells, so this is the T2
counterpart of prepare_bio_data.py: check first, write second, and refuse rather
than produce a subset that merely looks runnable.

Nothing about the plate's layout is assumed. Three facts in particular are
read off the file rather than hardcoded, because the two sources we have
disagree or are silent:

  * **the control label.** The checkpoint's config.yaml says `control_pert:
    DMSO_TF`, a bare name, while its pert map is keyed by the full literal
    `[('DMSO_TF', 0.0, 'uM')]`. Whichever the plate's own obs column uses is the
    one that matches cells, so it is taken from there and reported.
  * **where the 2,000-HVG matrix lives.** config.yaml sets `embed_key: X_hvg`,
    so it is expected in `obsm`, but `X` on a released plate may already be the
    HVG space. `var_dims.pkl` pins the width at 2,000 either way, which is what
    decides it.
  * **the cell-line column.** config.yaml calls it `cell_name`; plates in the
    wild have used `cell_line`. Both are looked for.

Guessing any of these produces a file that loads, runs, and silently scores the
wrong thing (plan.md 2.3 is a record of exactly that happening once already).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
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
# A candidate space smaller than this is not worth a run: the loop cannot show
# selection behaviour when there is almost nothing to select from (plan.md 7).
MIN_CONDITIONS = 20
CELL_LINE_COLUMNS = ("cell_name", "cell_line")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def hvg_width(model_dir: Path) -> int:
    """What the checkpoint will be handed, from its own var_dims.pkl."""
    dims = pickle.loads((model_dir / "var_dims.pkl").read_bytes())
    return int(dims["hvg_dim"])


def cell_line_column(obs: pd.DataFrame) -> str:
    for name in CELL_LINE_COLUMNS:
        if name in obs:
            return name
    raise SystemExit(f"no cell-line column; looked for {CELL_LINE_COLUMNS}, have {list(obs)}")


def control_label(labels: pd.Series) -> str:
    """The control as this plate spells it, not as either source predicts."""
    found = sorted({value for value in labels.unique() if "DMSO_TF" in str(value)})
    if not found:
        raise SystemExit(f"no DMSO_TF control in {PERT_COL}; the loop would have no baseline")
    if len(found) > 1:
        raise SystemExit(f"several DMSO_TF spellings: {found}; pick one before cutting")
    return str(found[0])


def hvg_matrix(adata: anndata.AnnData, width: int) -> tuple[str, np.ndarray]:
    """The 2,000-dim matrix the checkpoint expects, wherever this plate keeps it."""
    for key, matrix in adata.obsm.items():
        if matrix.shape[1] == width:
            return f"obsm[{key!r}]", np.asarray(matrix)
    if adata.X.shape[1] == width:
        return "X", np.asarray(adata.X)
    have = {key: value.shape[1] for key, value in adata.obsm.items()}
    raise SystemExit(f"no {width}-wide matrix: X is {adata.X.shape[1]}, obsm widths are {have}")


def inspect(plate: Path, model_dir: Path) -> None:
    adata = anndata.read_h5ad(plate, backed="r")
    width = hvg_width(model_dir)
    print(f"plate     : {plate}  {adata.shape[0]:,} cells x {adata.shape[1]:,} genes")
    print(f"obs       : {list(adata.obs.columns)}")
    print(f"obsm      : {{k: v.shape for ...}} -> { {k: v.shape for k, v in adata.obsm.items()} }")
    print(f"hvg width : {width} (from var_dims.pkl)")
    if PERT_COL not in adata.obs:
        print(f"!! no {PERT_COL!r} column -- cannot cut this plate")
        return
    labels = adata.obs[PERT_COL].astype(str)
    print(f"control   : {control_label(labels)!r}")
    line_col = cell_line_column(adata.obs)
    trained = checkpoint_perturbations(model_dir) or set()
    print(f"\ncoverage by {line_col} (conditions also in the checkpoint's pert map):")
    frame = pd.DataFrame({"line": adata.obs[line_col].astype(str), "pert": labels})
    for line, group in frame.groupby("line"):
        conditions = set(group.pert.unique())
        print(f"  {line:20s} {len(group):>8,} cells  {len(conditions & trained):>4d} scorable")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plate", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--inspect", action="store_true", help="print the layout and stop")
    parser.add_argument("--cell-line", help="required unless --inspect; see its coverage table")
    parser.add_argument("--cells", type=int, default=60, help="cap per condition")
    parser.add_argument("--conditions", type=int, default=24, help="how many to keep")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    if args.inspect:
        inspect(args.plate, args.model_dir)
        return
    if not args.cell_line or not args.out:
        raise SystemExit("--cell-line and --out are required unless --inspect")

    width = hvg_width(args.model_dir)
    adata = anndata.read_h5ad(args.plate)
    line_col = cell_line_column(adata.obs)
    adata = adata[adata.obs[line_col].astype(str) == args.cell_line]
    if not adata.shape[0]:
        raise SystemExit(f"no cells for {args.cell_line!r} in this plate")

    labels = adata.obs[PERT_COL].astype(str)
    control = control_label(labels)
    trained = checkpoint_perturbations(args.model_dir)
    if trained is None:
        raise SystemExit(f"no pert_onehot_map.pt in {args.model_dir}; cannot check the candidates")

    counts = labels[labels != control].value_counts()
    keep = [value for value in counts.index if value in trained][: args.conditions]
    if len(keep) < MIN_CONDITIONS:
        raise SystemExit(
            f"only {len(keep)} of this line's conditions are in the checkpoint's map, "
            f"below the {MIN_CONDITIONS} floor -- try another cell line or plate"
        )

    rows = [
        index
        for label in [control, *keep]
        for index in adata.obs.index[labels == label][: args.cells]
    ]
    subset = adata[rows].copy()
    source, matrix = hvg_matrix(subset, width)
    # STATE reads the expression it was trained on from X, so the HVG matrix has
    # to be X here even when the plate keeps it in obsm.
    written = anndata.AnnData(
        X=np.asarray(matrix, dtype=np.float32),
        obs=subset.obs[[PERT_COL, line_col]].copy(),
        var=pd.DataFrame(index=[str(i) for i in range(width)]),
    )

    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"tahoe_{args.cell_line.replace(' ', '_')}_plate_real_mini.h5ad"
    written.write_h5ad(path)

    manifest = {
        "prepared_on": f"{date.today():%Y-%m-%d}",
        "source": str(args.plate),
        "note": (
            "Cut from a downloaded Tahoe plate, so the cells are real and unseen by any "
            "released prediction. Unlike the released-eval route there is no paired "
            "prediction file: this subset is for --vc real."
        ),
        "cell_line": args.cell_line,
        "cell_line_column": line_col,
        "pert_col": PERT_COL,
        "control": control,
        "hvg_source": source,
        "shape": list(written.shape),
        "conditions": len(keep),
        "cells_per_condition_cap": args.cells,
        "sha256": sha256(path),
    }
    (args.out / f"tahoe_{args.cell_line.replace(' ', '_')}_plate_manifest.json").write_text(
        json.dumps(manifest, indent=2)
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
