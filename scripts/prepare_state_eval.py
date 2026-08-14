"""Cut a mini subset out of a STATE release's eval AnnData.

    # T2 molecular: Tahoe, held out by cell line
    python scripts/prepare_state_eval.py --task molecular --group C32 \
        --model-dir /data2/xuan/tahoe_dl/model/fewshot/state_generalization_X_hvg \
        --out examples/bio/data

    # T3 cytokine: Parse, held out by cell type
    python scripts/prepare_state_eval.py --task cytokine --group CD4_Naive \
        --model-dir /data2/xuan/parse_dl/model/split_0 --out examples/bio/data

Every STATE release ships its eval cells as ``eval_best.ckpt/adata_{real,pred}.h5ad``,
already in the HVG space the checkpoint reads -- the same files T1 uses from the
Replogle release. They are large (69 GB for Tahoe, 1.9 GB for Parse), so the rows
are chosen from ``obs`` first and only those are read, over ranged HTTP requests.
A subset costs a few tens of MB.

Nothing about the release's layout is assumed:

  * **the column holding the held-out group** comes from the checkpoint's own
    ``config.yaml`` (``cell_type_key``) -- ``cell_name`` for Tahoe,
    ``cell_type_clean`` for Parse, and neither is guessable from the other.
  * **the control label** is resolved against the categories actually in the file.
    Tahoe's config says ``control_pert: DMSO_TF`` while its data says
    ``[('DMSO_TF', 0.0, 'uM')]``, so a config is a hint, not the answer.
  * **which conditions are scorable** comes from the checkpoint's perturbation map.

A group name that only appears in a filename, a control that only appears in a
config, or a subset that quietly drops the conditions the checkpoint knows all
produce a file that loads, runs, and scores the wrong thing.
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
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from alphaapollo.workflows.bio.task import PRESETS  # noqa: E402
from scripts.bio_weights import checkpoint_perturbations  # noqa: E402

HF = "https://huggingface.co/arcinstitute"
# Where each task's released eval lives, and the filename prefix it is known by.
RELEASES = {
    "molecular": (
        "tahoe",
        f"{HF}/ST-HVG-Tahoe/resolve/main/fewshot/state_generalization_X_hvg/eval_best.ckpt",
    ),
    "cytokine": (
        "parse",
        f"{HF}/ST-HVG-Parse/resolve/main/fewshot/split_0/eval_best.ckpt",
    ),
}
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
    if name not in obs:
        raise SystemExit(f"the release has no {name!r} column; it has {list(obs)}")
    group = obs[name]
    categories = [
        value.decode() if isinstance(value, bytes) else str(value)
        for value in group["categories"][:]
    ]
    return group["codes"][:], categories


def control_label(hint: str, categories: list[str]) -> str:
    """The control as this release spells it, not as the preset predicts."""
    if hint in categories:
        return hint
    near = [name for name in categories if hint in name]
    if len(near) != 1:
        raise SystemExit(f"cannot resolve the control {hint!r}: it matched {near or 'nothing'}")
    return near[0]


def read_rows(dataset: h5py.Dataset, rows: np.ndarray) -> np.ndarray:
    """Read the given rows as slices of consecutive runs, not one request each."""
    edges = np.flatnonzero(np.diff(rows) != 1)
    blocks = np.split(rows, edges + 1)
    return np.concatenate([dataset[block[0] : block[-1] + 1] for block in blocks])


def pick(
    codes: np.ndarray,
    names: list[str],
    group_rows: np.ndarray,
    trained: set[str],
    control: str,
    *,
    conditions: int,
    cells: int,
    control_cells: int,
) -> tuple[np.ndarray, list[str]]:
    """Control cells plus the busiest scorable conditions, taking consecutive cells.

    The control gets its own, larger budget because it is not one condition among
    many: every metric is measured against it, and STATE is handed it as the
    basal state it predicts from. Measured on the cytokine subset, cutting the
    control from 60 cells to 30 moved pearson_delta by up to 0.16 and inflated
    effect_real from 2.53 to 2.91 -- distance from a noisy mean is biased upward
    by that noise, so a thin control makes every perturbation look bigger than it
    is (plan.md 2.7).
    """
    here = codes[group_rows]
    counts = {names[code]: int((here == code).sum()) for code in np.unique(here)}
    if control not in counts:
        raise SystemExit(f"no {control!r} cells in this group; the loop would have no control")

    scorable = [name for name in counts if name != control and name in trained]
    if len(scorable) < MIN_CONDITIONS:
        raise SystemExit(
            f"only {len(scorable)} of this group's conditions are in the checkpoint's map, "
            f"below the {MIN_CONDITIONS} floor"
        )
    keep = [control, *sorted(scorable, key=lambda name: -counts[name])[:conditions]]

    rows, labels = [], []
    for name in keep:
        found = group_rows[here == names.index(name)]
        take = found[: control_cells if name == control else cells]
        rows.append(take)
        labels += [name] * len(take)

    # Read order is ascending, so the labels are carried with the rows rather
    # than kept in selection order. Sorting one and not the other writes a file
    # where every cell has someone else's condition on it.
    chosen = np.concatenate(rows)
    order = np.argsort(chosen)
    return chosen[order], [labels[index] for index in order]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=tuple(RELEASES), required=True)
    parser.add_argument("--group", required=True, help="the held-out cell line or cell type")
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--release", help="URL or directory of eval_best.ckpt; per-task default")
    parser.add_argument("--conditions", type=int, default=24)
    parser.add_argument("--cells", type=int, default=60, help="cap per condition")
    parser.add_argument(
        "--control-cells",
        type=int,
        default=256,
        help="cap for the control alone; every score is measured against it, so it gets "
        "more than a condition does. 256 is the checkpoint's own cell_set_len",
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    prefix, default_release = RELEASES[args.task]
    release = args.release or default_release
    preset = PRESETS[args.task]

    trained = checkpoint_perturbations(args.model_dir)
    if trained is None:
        raise SystemExit(f"no pert_onehot_map.pt in {args.model_dir}; cannot check the conditions")
    width = int(pickle.loads((args.model_dir / "var_dims.pkl").read_bytes())["hvg_dim"])
    config = yaml.safe_load((args.model_dir / "config.yaml").read_text())["data"]["kwargs"]
    group_col = config["cell_type_key"]
    if config["pert_col"] != preset["pert_col"]:
        raise SystemExit(
            f"the checkpoint reads {config['pert_col']!r} but the {args.task} preset says "
            f"{preset['pert_col']!r}; the loop would label cells the model cannot match"
        )

    real = open_h5(f"{release}/adata_real.h5ad")
    groups, group_names = categorical(real["obs"], group_col)
    if args.group not in group_names:
        raise SystemExit(f"no {args.group!r} in {group_col!r}; the release has {group_names}")
    group_rows = np.flatnonzero(groups == group_names.index(args.group))

    perts, pert_names = categorical(real["obs"], preset["pert_col"])
    control = control_label(preset["control"], pert_names)
    if control != preset["control"]:
        raise SystemExit(
            f"the release spells the control {control!r} but the preset says "
            f"{preset['control']!r}; fix the preset before cutting"
        )
    rows, labels = pick(
        perts,
        pert_names,
        group_rows,
        trained,
        control,
        conditions=args.conditions,
        cells=args.cells,
        control_cells=args.control_cells,
    )
    print(f"{len(rows):,} cells over {len(set(labels)):,} conditions", flush=True)

    if real["X"].shape[1] != width:
        raise SystemExit(f"the release is {real['X'].shape[1]} wide, the checkpoint wants {width}")
    real_x = read_rows(real["X"], rows)

    # The predicted file must be row-aligned with the real one or the pair means
    # nothing; its labels at these rows are the check that costs one read.
    pred = open_h5(f"{release}/adata_pred.h5ad")
    if pred["X"].shape != real["X"].shape:
        raise SystemExit(f"pred {pred['X'].shape} and real {real['X'].shape} disagree")
    pred_perts, pred_names = categorical(pred["obs"], preset["pert_col"])
    if [pred_names[code] for code in pred_perts[rows]] != labels:
        raise SystemExit("predicted rows carry different conditions; the files are not aligned")
    pred_x = read_rows(pred["X"], rows)

    for name, matrix in (("real", real_x), ("pred", pred_x)):
        if np.isnan(matrix).any():
            raise SystemExit(f"the {name} subset contains NaN")

    args.out.mkdir(parents=True, exist_ok=True)
    stem = f"{prefix}_{args.group.replace(' ', '_').replace('/', '-')}"
    written = {}
    for name, matrix in (("real", real_x), ("pred", pred_x)):
        adata = anndata.AnnData(
            X=matrix.astype(np.float32),
            obs=pd.DataFrame(
                {preset["pert_col"]: labels}, index=[f"cell{i}" for i in range(len(labels))]
            ),
            var=pd.DataFrame(index=[str(i) for i in range(width)]),
        )
        path = args.out / f"{stem}_{name}_mini.h5ad"
        adata.write_h5ad(path)
        written[name] = path

    manifest = {
        "prepared_on": f"{date.today():%Y-%m-%d}",
        "source": f"{release}/adata_{{real,pred}}.h5ad",
        "note": (
            "Cells from Arc's released eval for this checkpoint, already in the HVG space "
            "the model reads. adata_pred holds Arc's own predictions for the same rows, so "
            "--vc released and --vc real can be compared on identical cells. These are the "
            "cells Arc evaluated on, not unseen ones."
        ),
        "task": args.task,
        "group": args.group,
        "group_column": group_col,
        "pert_col": preset["pert_col"],
        "control": control,
        "shape": [len(labels), width],
        "conditions": len(set(labels)) - 1,
        "cells_per_condition_cap": args.cells,
        "control_cells_cap": args.control_cells,
        "real_sha256": sha256(written["real"]),
        "pred_sha256": sha256(written["pred"]),
    }
    (args.out / f"{stem}_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
