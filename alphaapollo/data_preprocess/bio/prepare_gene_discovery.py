"""Prepare the real STATE-compatible PerturbHD gene-discovery demo inputs."""

from __future__ import annotations

import hashlib
import math
import os
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DATASET_ID = "replogle_k562_essential_full"
PHENOTYPE = "HALLMARK_TNFA_SIGNALING_VIA_NFKB"
SPLIT_COLUMN = "split-3"
SPLIT_NAME = "val"
CONTROL = "non-targeting"
PERTURBHD_REVISION = "36620ca45f18fb088dd894cea5336744524dff0a"


@dataclass(frozen=True, slots=True)
class GeneDiscoveryInputs:
    """Operator-owned paths needed to prepare one frozen demo task."""

    state_model_dir: Path
    perturbhd_parquet: Path
    run_dir: Path
    state_cli: Path = Path("state")
    gpu: str = "0"
    cells_per_perturbation: int = 64


@dataclass(frozen=True, slots=True)
class PreparedGeneDiscovery:
    """Public STATE evidence plus coordinator-only validation labels."""

    candidates: tuple[str, ...]
    effects: Mapping[str, float]
    labels: Mapping[str, bool]
    checkpoint_sha256: str
    train_count: int
    calibration_r2: float
    state_output: Path


def prepare_gene_discovery(
    paths: GeneDiscoveryInputs,
    *,
    reuse_state_output: bool = True,
) -> PreparedGeneDiscovery:
    """Run STATE on basal cells and calibrate outputs on public train labels."""

    import anndata as ad
    import numpy as np
    import pandas as pd
    from sklearn.linear_model import RidgeCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    model_dir = paths.state_model_dir.resolve()
    checkpoint = model_dir / "checkpoints" / "best.ckpt"
    released_prediction = model_dir / "eval_best.ckpt" / "adata_pred.h5ad"
    released_real = model_dir / "eval_best.ckpt" / "adata_real.h5ad"
    for required in (checkpoint, released_prediction, released_real, paths.perturbhd_parquet):
        if not Path(required).is_file():
            raise FileNotFoundError(f"required demo input is missing: {required}")
    if paths.cells_per_perturbation < 1:
        raise ValueError("cells_per_perturbation must be positive")

    paths.run_dir.mkdir(parents=True, exist_ok=True)
    private = paths.run_dir / "private-preparation"
    private.mkdir(parents=True, exist_ok=True)
    private.chmod(0o700)
    benchmark = pd.read_parquet(paths.perturbhd_parquet)
    task_rows = benchmark[benchmark["pheno"] == PHENOTYPE].copy()

    released = ad.read_h5ad(released_prediction, backed="r")
    released_labels = released.obs["gene"].astype(str).to_numpy()
    supported = set(released_labels) - {CONTROL}
    validation_genes = set(task_rows.loc[task_rows[SPLIT_COLUMN] == SPLIT_NAME, "pert"].astype(str))
    candidates = tuple(sorted(validation_genes & supported))
    if len(candidates) < 2:
        raise ValueError("STATE and PerturbHD do not share enough validation candidates")

    full_validation = task_rows[task_rows[SPLIT_COLUMN] == SPLIT_NAME]
    hit_count = max(1, math.floor(0.02 * len(full_validation)))
    hit_threshold = float(full_validation["mean_diff"].nlargest(hit_count).iloc[-1])
    full_hits = set(full_validation.loc[full_validation["mean_diff"] >= hit_threshold, "pert"])
    if not full_hits.issubset(candidates):
        raise ValueError("chosen compatibility slice drops an official validation hit")
    labels = {gene: gene in full_hits for gene in candidates}

    basal_path = private / "basal.h5ad"
    candidate_tsv = private / "candidates.tsv"
    state_output = private / "state-predicted.h5ad"
    if not reuse_state_output or not state_output.is_file():
        real = ad.read_h5ad(released_real, backed="r")
        control_rows = np.flatnonzero(real.obs["gene"].astype(str).to_numpy() == CONTROL)
        if len(control_rows) < paths.cells_per_perturbation:
            raise ValueError("released data has too few basal control cells")
        basal = real[control_rows[: paths.cells_per_perturbation]].to_memory()
        basal.write_h5ad(basal_path)
        pd.DataFrame(
            {
                "perturbation": candidates,
                "num_cells": [paths.cells_per_perturbation] * len(candidates),
            }
        ).to_csv(candidate_tsv, sep="\t", index=False)
        _run_state(paths, checkpoint, basal_path, candidate_tsv, state_output)

    released_means = _mean_by_label(released, released_labels)
    released_control = released_means[CONTROL]
    train = task_rows[
        (task_rows[SPLIT_COLUMN] == "train") & task_rows["pert"].astype(str).isin(released_means)
    ]
    train_x = np.stack(
        [released_means[gene] - released_control for gene in train["pert"].astype(str)]
    )
    train_y = train["mean_diff"].to_numpy(float)
    calibration = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 5, 16))).fit(
        train_x, train_y
    )

    live = ad.read_h5ad(state_output, backed="r")
    live_labels = live.obs["gene"].astype(str).to_numpy()
    live_means = _mean_by_label(live, live_labels)
    live_control = live_means[CONTROL]
    live_x = np.stack([live_means[gene] - live_control for gene in candidates])
    predicted = calibration.predict(live_x)
    effects = {gene: float(value) for gene, value in zip(candidates, predicted, strict=True)}
    return PreparedGeneDiscovery(
        candidates=candidates,
        effects=effects,
        labels=labels,
        checkpoint_sha256=_sha256(checkpoint),
        train_count=len(train),
        calibration_r2=float(calibration.score(train_x, train_y)),
        state_output=state_output,
    )


def _run_state(
    paths: GeneDiscoveryInputs,
    checkpoint: Path,
    basal_path: Path,
    candidate_tsv: Path,
    output: Path,
) -> None:
    env = dict(os.environ)
    env.update(CUDA_VISIBLE_DEVICES=paths.gpu, WANDB_MODE="disabled")
    command = [
        str(paths.state_cli),
        "tx",
        "infer",
        "--model-dir",
        str(paths.state_model_dir),
        "--checkpoint",
        str(checkpoint),
        "--adata",
        str(basal_path),
        "--pert-col",
        "gene",
        "--celltype-col",
        "cell_line",
        "--batch-col",
        "gem_group",
        "--control-pert",
        CONTROL,
        "--tsv",
        str(candidate_tsv),
        "--output",
        str(output),
        "--seed",
        "42",
        "--quiet",
    ]
    completed = subprocess.run(command, capture_output=True, text=True, env=env, timeout=1800)
    if completed.returncode != 0 or not output.is_file():
        raise RuntimeError("STATE inference failed")


def _mean_by_label(adata: Any, labels: Any) -> dict[str, Any]:
    import numpy as np

    return {
        label: np.asarray(adata.X[np.flatnonzero(labels == label)]).mean(axis=0)
        for label in np.unique(labels)
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


__all__ = [
    "CONTROL",
    "DATASET_ID",
    "GeneDiscoveryInputs",
    "PERTURBHD_REVISION",
    "PHENOTYPE",
    "PreparedGeneDiscovery",
    "prepare_gene_discovery",
]
