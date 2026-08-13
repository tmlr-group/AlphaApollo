"""Check the STATE K562 release and cut a mini subset the loop can run on.

    python scripts/prepare_bio_data.py \
        --release /data0/models/STATE/ST-HVG-Replogle/fewshot/k562 \
        --out examples/bio/data

Every check runs before anything is written, and a failure stops the script.
A subset that "looks like it runs" because a column was quietly reordered or a
perturbation quietly dropped is worse than no subset at all (design.md 5.3).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import date
from pathlib import Path

import anndata

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

CHECKPOINT_SHA256 = "c2958735362cbef308ba1de407ba02c1e771c729a96e106cbde75ed3ddde4f41"
PERT_COL = "gene"
CONTROL = "non-targeting"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def checkpoint_perturbations(release: Path) -> set[str]:
    import torch

    mapping = torch.load(release / "pert_onehot_map.pt", map_location="cpu", weights_only=False)
    return {str(key) for key in mapping}


def check(release: Path) -> tuple[anndata.AnnData, anndata.AnnData, dict]:
    """Refuse to go on unless the release is the pinned one and internally consistent."""
    checkpoint = release / "checkpoints" / "best.ckpt"
    digest = sha256(checkpoint)
    if digest != CHECKPOINT_SHA256:
        raise SystemExit(f"checkpoint sha256 is {digest}, expected {CHECKPOINT_SHA256}")

    real = anndata.read_h5ad(release / "eval_best.ckpt" / "adata_real.h5ad")
    pred = anndata.read_h5ad(release / "eval_best.ckpt" / "adata_pred.h5ad")

    if PERT_COL not in real.obs:
        raise SystemExit(f"released real data has no {PERT_COL!r} column")
    if real.shape != pred.shape:
        raise SystemExit(f"real {real.shape} and predicted {pred.shape} disagree on shape")
    if not (real.obs["pert_cell_barcode"].values == pred.obs["pert_cell_barcode"].values).all():
        raise SystemExit("real and predicted rows are not aligned; they cannot be compared")

    labels = set(real.obs[PERT_COL].astype(str))
    if CONTROL not in labels:
        raise SystemExit(f"no {CONTROL!r} cells in the released data; the loop has no control")
    outside = labels - checkpoint_perturbations(release)
    if outside:
        raise SystemExit(f"{len(outside)} perturbations are absent from the checkpoint map")

    return real, pred, {"checkpoint_sha256": digest, "perturbations": len(labels) - 1}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--perturbations", type=int, default=24)
    parser.add_argument("--cells", type=int, default=60, help="cap per perturbation")
    args = parser.parse_args()

    real, pred, facts = check(args.release)

    counts = real.obs[PERT_COL].astype(str).value_counts()
    keep = [CONTROL] + [g for g in counts.index if g != CONTROL][: args.perturbations]
    rows = [
        index
        for label in keep
        for index in real.obs.index[real.obs[PERT_COL].astype(str) == label][: args.cells]
    ]

    args.out.mkdir(parents=True, exist_ok=True)
    real_path = args.out / "k562_real_mini.h5ad"
    pred_path = args.out / "k562_pred_mini.h5ad"
    real[rows].copy().write_h5ad(real_path)
    pred[rows].copy().write_h5ad(pred_path)

    manifest = {
        "prepared_on": f"{date.today():%Y-%m-%d}",
        "source": "arcinstitute/ST-HVG-Replogle fewshot/k562 released eval outputs",
        "source_dir": str(args.release),
        "note": (
            "adata_pred.h5ad holds Arc's own released predictions for this checkpoint. "
            "Serving them is not a live inference run and does not satisfy the S3 gate."
        ),
        "pert_col": PERT_COL,
        "control": CONTROL,
        "shape": list(real[rows].shape),
        "perturbations_kept": len(keep) - 1,
        "cells_per_perturbation_cap": args.cells,
        "checkpoint_sha256": facts["checkpoint_sha256"],
        "perturbations_in_release": facts["perturbations"],
        "real_sha256": sha256(real_path),
        "pred_sha256": sha256(pred_path),
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2))

    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
