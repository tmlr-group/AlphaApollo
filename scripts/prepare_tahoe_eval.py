"""Cut a T2 mini subset out of Arc's released Tahoe eval AnnData.

    python scripts/prepare_tahoe_eval.py \
        --model-dir /data2/xuan/tahoe_dl/model/fewshot/state_generalization_X_hvg \
        --cell-line C32 --out examples/bio/data

This is the T2 counterpart of prepare_bio_data.py, and the same idea: the
release ships its eval cells, so the subset the loop runs on comes from the
release rather than from anything we preprocessed. What differs is size. The
Tahoe pair is 69 GB per file, so the rows are chosen first and only those are
read -- h5py over ranged HTTP reads, a few tens of MB rather than the file.

Why not cut the same subset from a downloaded plate: the checkpoint eats a
2,000-gene HVG space, and which 2,000 is not published anywhere in the release
(the plate carries all 62,710 genes, var_dims.pkl names all 62,710, the eval CSVs
index features 0..1999, and the training config points at a path inside Arc).
Selecting our own 2,000 would produce a subset that loads, runs, and scores
something else. The eval AnnData is already in that space, so it sidesteps the
question rather than guessing at it -- at the cost that these cells are the ones
Arc evaluated on, not unseen ones.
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
import h5py
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from alphaapollo.workflows.bio.task import PRESETS  # noqa: E402
from scripts.bio_weights import checkpoint_perturbations  # noqa: E402

RELEASE = (
    "https://huggingface.co/arcinstitute/ST-HVG-Tahoe/resolve/main/"
    "fewshot/state_generalization_X_hvg/eval_best.ckpt"
)
PERT_COL = PRESETS["molecular"]["pert_col"]
CONTROL = PRESETS["molecular"]["control"]
# Below this the loop cannot show selection behaviour (plan.md 7).
MIN_CONDITIONS = 20


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def open_h5(source: str) -> h5py.File:
    """The released file, wherever it is. Small blocks: metadata is many small reads."""
    if not source.startswith("http"):
        return h5py.File(source, "r")
    import fsspec

    filesystem = fsspec.filesystem("https", client_kwargs={"trust_env": True})
    return h5py.File(filesystem.open(source, "rb", block_size=256 * 1024), "r")


def categorical(obs: h5py.Group, name: str) -> tuple[np.ndarray, list[str]]:
    group = obs[name]
    categories = [
        value.decode() if isinstance(value, bytes) else str(value)
        for value in group["categories"][:]
    ]
    return group["codes"][:], categories


def read_rows(dataset: h5py.Dataset, rows: np.ndarray) -> np.ndarray:
    """Read the given rows as slices of consecutive runs, not one request each."""
    edges = np.flatnonzero(np.diff(rows) != 1)
    blocks = np.split(rows, edges + 1)
    return np.concatenate([dataset[block[0] : block[-1] + 1] for block in blocks])


def pick(
    codes: np.ndarray,
    names: list[str],
    line_rows: np.ndarray,
    trained: set[str],
    *,
    conditions: int,
    cells: int,
) -> tuple[np.ndarray, list[str]]:
    """Control cells plus the busiest scorable conditions, taking consecutive cells."""
    here = codes[line_rows]
    counts = {names[code]: int((here == code).sum()) for code in np.unique(here)}
    if CONTROL not in counts:
        raise SystemExit(f"no {CONTROL} cells for this line; the loop would have no control")

    scorable = [name for name in counts if name != CONTROL and name in trained]
    if len(scorable) < MIN_CONDITIONS:
        raise SystemExit(
            f"only {len(scorable)} of this line's conditions are in the checkpoint's map, "
            f"below the {MIN_CONDITIONS} floor"
        )
    keep = [CONTROL, *sorted(scorable, key=lambda name: -counts[name])[:conditions]]

    rows, labels = [], []
    for name in keep:
        found = line_rows[here == names.index(name)]
        rows.append(found[:cells])
        labels += [name] * len(found[:cells])

    # Read order is ascending, so the labels are carried with the rows rather
    # than kept in selection order. Sorting one and not the other writes a file
    # where every cell has someone else's condition on it.
    chosen = np.concatenate(rows)
    order = np.argsort(chosen)
    return chosen[order], [labels[index] for index in order]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", default=RELEASE, help="URL or directory of eval_best.ckpt")
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--cell-line", default="C32")
    parser.add_argument("--conditions", type=int, default=24)
    parser.add_argument("--cells", type=int, default=60, help="cap per condition")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    trained = checkpoint_perturbations(args.model_dir)
    if trained is None:
        raise SystemExit(f"no pert_onehot_map.pt in {args.model_dir}; cannot check the conditions")
    width = int(pickle.loads((args.model_dir / "var_dims.pkl").read_bytes())["hvg_dim"])

    real = open_h5(f"{args.release}/adata_real.h5ad")
    lines, line_names = categorical(real["obs"], "cell_name")
    if args.cell_line not in line_names:
        raise SystemExit(f"no {args.cell_line!r} in the release; it has {line_names}")
    line_rows = np.flatnonzero(lines == line_names.index(args.cell_line))

    perts, pert_names = categorical(real["obs"], PERT_COL)
    rows, labels = pick(
        perts, pert_names, line_rows, trained, conditions=args.conditions, cells=args.cells
    )
    print(f"{len(rows):,} cells over {len(set(labels)):,} conditions", flush=True)

    if real["X"].shape[1] != width:
        raise SystemExit(f"release is {real['X'].shape[1]} wide, checkpoint wants {width}")
    real_x = read_rows(real["X"], rows)

    # The predicted file must be row-aligned with the real one or the pair means
    # nothing; its labels at these rows are the check that costs one read.
    pred = open_h5(f"{args.release}/adata_pred.h5ad")
    if pred["X"].shape != real["X"].shape:
        raise SystemExit(f"pred {pred['X'].shape} and real {real['X'].shape} disagree")
    pred_perts, pred_names = categorical(pred["obs"], PERT_COL)
    if [pred_names[code] for code in pred_perts[rows]] != labels:
        raise SystemExit("predicted rows carry different conditions; the files are not aligned")
    pred_x = read_rows(pred["X"], rows)

    for name, matrix in (("real", real_x), ("pred", pred_x)):
        if np.isnan(matrix).any():
            raise SystemExit(f"{name} subset contains NaN")

    args.out.mkdir(parents=True, exist_ok=True)
    stem = f"tahoe_{args.cell_line.replace(' ', '_').replace('/', '-')}"
    written = {}
    for name, matrix in (("real", real_x), ("pred", pred_x)):
        adata = anndata.AnnData(
            X=matrix.astype(np.float32),
            obs=pd.DataFrame({PERT_COL: labels}, index=[f"cell{i}" for i in range(len(labels))]),
            var=pd.DataFrame(index=[str(i) for i in range(width)]),
        )
        path = args.out / f"{stem}_{name}_mini.h5ad"
        adata.write_h5ad(path)
        written[name] = path

    manifest = {
        "prepared_on": f"{date.today():%Y-%m-%d}",
        "source": f"{args.release}/adata_{{real,pred}}.h5ad",
        "note": (
            "Cells from Arc's released eval for this checkpoint, already in the 2,000-HVG "
            "space the model reads. adata_pred holds Arc's own predictions for the same "
            "rows, so --vc released and --vc real can be compared on identical cells."
        ),
        "cell_line": args.cell_line,
        "pert_col": PERT_COL,
        "control": CONTROL,
        "shape": [len(labels), width],
        "conditions": len(set(labels)) - 1,
        "cells_per_condition_cap": args.cells,
        "real_sha256": sha256(written["real"]),
        "pred_sha256": sha256(written["pred"]),
    }
    (args.out / f"{stem}_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
