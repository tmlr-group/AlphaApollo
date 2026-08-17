"""Virtual Cell prediction: one fake function and one real one.

``--vc fake|real`` picks which of the two the loop is handed. That is the whole
extent of the polymorphism here, so neither needs a class.
"""

from __future__ import annotations

import hashlib
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import anndata
import numpy as np

from alphaapollo.workflows.bio.legacy.task import Task


@dataclass(frozen=True)
class Prediction:
    pert: str
    values: np.ndarray
    meta: dict


def mean_expression(adata_path: Path, pert_col: str, label: str) -> np.ndarray:
    """Mean expression vector over the cells carrying one ``pert_col`` label."""
    adata = anndata.read_h5ad(adata_path)
    cells = adata[adata.obs[pert_col].astype(str) == label].X
    return np.asarray(cells.mean(axis=0)).ravel()


def _seed(pert: str) -> int:
    # hashlib, not hash(): PYTHONHASHSEED would make runs irreproducible.
    return int.from_bytes(hashlib.sha256(pert.encode()).digest()[:8], "big")


def fake_predict(task: Task, pert: str, out_dir: Path) -> Prediction:
    """Deterministic stand-in: the control profile nudged by a per-pert offset."""
    control = mean_expression(task.adata, task.pert_col, task.control)
    rng = np.random.default_rng(_seed(pert))
    values = control + rng.normal(0, 0.5, control.shape)
    path = out_dir / f"pred_{_seed(pert):016x}.npy"
    np.save(path, values)
    return Prediction(pert=pert, values=values, meta={"backend": "fake", "path": str(path)})


def released_predict(task: Task, pert: str, out_dir: Path) -> Prediction:
    """Serve Arc's own released predictions for this checkpoint, from a file next to the data.

    Real STATE output, so the loop runs on genuine model behaviour with no GPU --
    but it is a lookup, not an inference run, and does not satisfy the S3 gate.
    """
    predicted = task.adata.with_name(task.adata.name.replace("_real_", "_pred_"))
    values = mean_expression(predicted, task.pert_col, pert)
    return Prediction(
        pert=pert,
        values=values,
        meta={"backend": "released", "path": str(predicted), "model_dir": str(task.model_dir)},
    )


def state_predict(task: Task, pert: str, out_dir: Path) -> Prediction:
    """Call the official `state tx infer` CLI and read back its predicted AnnData."""
    # Flags verified against `state tx infer --help` (arc-state 2026-08-14): they are
    # hyphenated, --output is a file rather than a directory, and --checkpoint defaults
    # to checkpoints/final.ckpt -- so the pinned best.ckpt has to be named explicitly.
    output = out_dir / f"state_{_seed(pert):016x}.h5ad"
    argv = [
        "state",
        "tx",
        "infer",
        "--model-dir",
        str(task.model_dir),
        "--checkpoint",
        str(task.model_dir / "checkpoints" / "best.ckpt"),
        "--adata",
        str(task.adata),
        "--pert-col",
        task.pert_col,
        "--control-pert",
        task.control,
        "--output",
        str(output),
    ]
    started = time.monotonic()
    done = subprocess.run(argv, capture_output=True, text=True)
    elapsed_ms = round((time.monotonic() - started) * 1000)

    values = mean_expression(output, task.pert_col, pert)
    return Prediction(
        pert=pert,
        values=values,
        meta={
            "backend": "state",
            "argv": argv,
            "exit_code": done.returncode,
            "stdout": done.stdout[-2000:],
            "stderr": done.stderr[-2000:],
            "path": str(output),
            "elapsed_ms": elapsed_ms,
        },
    )
