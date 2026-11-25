"""Capture K562 expression deltas from the public STATE checkpoint."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import yaml
from alphacore.environments.bio.state_model import load_state_model_binding
from alphadiana.data_preprocess.bio.state_mapping import load_state_public_mapping
from pydantic import Field

from alphaapollo.domains.bio.tools.state_runtime import ResidentStateRuntime, StateExecutionSettings
from alphaapollo.domains.bio.tools.vc import SandboxedVCPredictor
from alphaapollo.tool_execution import ArtifactStore, ExecutionContext, ToolRequest
from alphaapollo.tool_execution.sandbox.base import VC_SANDBOX_PROFILE

from .config import Settings
from .public_inputs import k562_genes, load_k562_splits

_RECIPE = Path(__file__).resolve().parents[1] / "configs/frozen_ranking_k562_capture.yaml"
_CONTROL = "non-targeting"
_OBS_COLUMNS = ["gene", "cell_line", "gem_group"]


class _CaptureRecipe(Settings):
    control_cells: int = Field(gt=0, strict=True)
    cells_per_candidate: int = Field(gt=0, strict=True)
    candidates_per_batch: int = Field(gt=0, strict=True)
    gpu_memory_limit_gib: int = Field(gt=0, strict=True)
    min_free_gib: int = Field(gt=0, strict=True)


def _write_controls(
    released_h5ad: Path, expected_features: tuple[str, ...], output: Path, *, control_cells: int
) -> None:
    real = ad.read_h5ad(released_h5ad, backed="r")
    try:
        # The pinned release writes positional columns. var_dims.pkl in the
        # same release supplies their ordered gene names through the binding.
        positions = tuple(str(index) for index in range(len(expected_features)))
        if tuple(real.var_names) not in (expected_features, positions):
            raise ValueError("K562 released controls do not match the bound STATE feature order")
        controls = np.flatnonzero(real.obs["gene"].to_numpy() == _CONTROL)[:control_cells]
        if len(controls) != control_cells:
            raise ValueError(f"K562 release needs at least {control_cells} control cells")
        obs = real.obs.iloc[controls][_OBS_COLUMNS].astype(object)
        if obs.isna().any().any() or set(obs["cell_line"]) != {"k562"}:
            raise ValueError("K562 control labels and batch metadata must be complete")
        # STATE only consumes these three observation columns. Use H5AD strings
        # readable by older STATE environments, while retaining cell identities.
        obs.index = pd.Index(obs.index.to_numpy(dtype=object))
        values = real.X[controls]
        if hasattr(values, "toarray"):
            values = values.toarray()
        values = np.asarray(values, dtype=np.float32)
        if not np.isfinite(values).all():
            raise ValueError("K562 released controls contain nonfinite expression values")
        var = pd.DataFrame(index=pd.Index(expected_features, dtype=object))
        ad.AnnData(values, obs=obs, var=var).write_h5ad(output)
    finally:
        real.file.close()


def reduce_prediction(
    values: np.ndarray,
    perturbations: np.ndarray,
    candidates: tuple[str, ...],
    *,
    control_cells: int,
    cells_per_candidate: int,
) -> np.ndarray:
    """Average signed expression deltas in the requested candidate order."""
    values = np.asarray(values, dtype=np.float32)
    if values.ndim != 2 or len(values) != len(perturbations) or not np.isfinite(values).all():
        raise ValueError("STATE returned invalid expression values")
    if set(perturbations) != {*candidates, _CONTROL}:
        raise ValueError("STATE returned an unexpected perturbation population")
    control = values[perturbations == _CONTROL]
    if len(control) != control_cells:
        raise ValueError("STATE returned an unexpected number of controls")
    control_mean = control.mean(axis=0)
    deltas = []
    for candidate in candidates:
        cells = values[perturbations == candidate]
        if len(cells) != cells_per_candidate:
            raise ValueError(f"STATE returned an unexpected number of cells for {candidate}")
        deltas.append(cells.mean(axis=0) - control_mean)
    return np.stack(deltas)


def capture(
    split_dir: Path,
    model_dir: Path,
    binding_path: Path,
    gpu: str,
    out: Path,
    recipe: _CaptureRecipe,
    settings: StateExecutionSettings,
) -> None:
    splits = load_k562_splits(split_dir)
    genes = k562_genes(splits)
    binding = load_state_model_binding(binding_path)
    if binding.model_spec.id != "state-fewshot-k562":
        raise ValueError("K562 frozen ranking requires the few-shot K562 STATE model binding")
    mapping = load_state_public_mapping(binding.model_spec)
    feature_ids = mapping.gene_axis
    supported = set(mapping.perturbation_axis) - {_CONTROL}
    available = np.isin(genes, list(supported))
    supported_rows = np.flatnonzero(available)
    if not len(supported_rows):
        raise ValueError("K562 benchmark and STATE do not share any candidate genes")

    if out.exists() or out.is_symlink():
        raise FileExistsError(f"STATE feature destination already exists: {out}")
    work = out.with_name(f"{out.name}.capture")
    work.mkdir(parents=True)
    basal = work / "basal.h5ad"
    _write_controls(
        model_dir / "eval_best.ckpt" / "adata_real.h5ad",
        feature_ids,
        basal,
        control_cells=recipe.control_cells,
    )
    manifest = work / "candidates.tsv"
    with manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(("perturbation", "num_cells"))
        writer.writerows((genes[row], recipe.cells_per_candidate) for row in supported_rows)

    store = ArtifactStore(work / "artifacts")
    profile = VC_SANDBOX_PROFILE.with_overrides(image=binding.image_reference, gpus=(gpu,))
    runtime = ResidentStateRuntime(
        profile=profile,
        checkpoint_sha256=binding.checkpoint_sha256,
        model_spec_digest=binding.model_spec_digest,
        settings=settings,
    )
    features = np.zeros((len(genes), len(feature_ids)), dtype=np.float32)
    receipts = []
    with runtime:
        predictor = SandboxedVCPredictor(
            artifact_store=store,
            basal_path=basal,
            candidate_tsv=manifest,
            pert_col="gene",
            control_perturbation=_CONTROL,
            gpus=(gpu,),
            expected_checkpoint_sha256=binding.checkpoint_sha256,
            expected_model_spec_digest=binding.model_spec_digest,
            tool_contract_version=binding.runtime_binding.tool_contract_version,
            gpu_count=binding.gpu_count,
            seed=binding.seed,
            profile=runtime.profile,
            state_runtime=runtime,
        )
        context = ExecutionContext(session_id="k562-state-feature-capture")
        for offset in range(0, len(supported_rows), recipe.candidates_per_batch):
            rows = supported_rows[offset : offset + recipe.candidates_per_batch]
            candidates = tuple(genes[row] for row in rows)
            call_id = f"batch-{offset // recipe.candidates_per_batch:03d}"
            prediction = predictor(
                basal_artifact=predictor.basal_artifact,
                candidate_ids=candidates,
                request=ToolRequest(tool_id="state_predict", call_id=call_id),
                context=context,
            )
            matrix = ad.read_h5ad(store.root / prediction.predicted_cells.location)
            if tuple(matrix.var_names) != feature_ids:
                raise ValueError("STATE returned a different expression gene order")
            values = matrix.X
            if hasattr(values, "toarray"):
                values = values.toarray()
            features[rows] = reduce_prediction(
                values,
                matrix.obs["gene"].astype(str).to_numpy(),
                candidates,
                control_cells=recipe.control_cells,
                cells_per_candidate=recipe.cells_per_candidate,
            )
            receipts.append(prediction.sandbox_receipt)
            print(
                f"STATE captured {offset + len(rows)}/{len(supported_rows)} candidates", flush=True
            )

    pretrained = set(mapping.split_membership["k562"].train)
    receipt = {
        "split_digests": {key: value.digest for key, value in splits.items()},
        "image_reference": binding.image_reference,
        "resident_runtime": runtime.manifest,
        "base_model_train_overlap": {
            split: {
                partition: sum(
                    member.split == partition and member.perturbation in pretrained
                    for member in membership.members
                )
                for partition in ("train", "val", "test")
            }
            for split, membership in splits.items()
        },
        "seed": binding.seed,
        "controls": recipe.control_cells,
        "cells_per_candidate": recipe.cells_per_candidate,
        "candidates_per_batch": recipe.candidates_per_batch,
        "state_calls": receipts,
    }
    (work / "capture-receipt.json").write_text(
        json.dumps(receipt, indent=2) + "\n", encoding="utf-8"
    )
    staged = work / "state-features.npz"
    np.savez_compressed(
        staged, genes=genes, feature_ids=feature_ids, features=features, available=available
    )
    staged.rename(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-dir", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--binding", type=Path, required=True)
    parser.add_argument(
        "--gpu", required=True, help="GPU device selector for the resident STATE worker"
    )
    parser.add_argument("--gpu-memory-limit-gib", type=int)
    parser.add_argument("--min-free-gib", type=int)
    parser.add_argument("--recipe", type=Path, default=_RECIPE, help="STATE capture recipe YAML")
    parser.add_argument("--out", type=Path, required=True, help="destination feature NPZ")
    args = parser.parse_args()
    recipe = _CaptureRecipe.model_validate(yaml.safe_load(args.recipe.read_text(encoding="utf-8")))
    settings = StateExecutionSettings(
        mode="resident",
        gpu_memory_limit_gib=(
            recipe.gpu_memory_limit_gib
            if args.gpu_memory_limit_gib is None
            else args.gpu_memory_limit_gib
        ),
        min_free_gib=recipe.min_free_gib if args.min_free_gib is None else args.min_free_gib,
    )
    capture(args.split_dir, args.model_dir, args.binding, args.gpu, args.out, recipe, settings)


if __name__ == "__main__":
    main()
