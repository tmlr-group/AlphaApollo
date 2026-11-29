"""Export an existing scaler/linear head to frozen JSON; never fit a model."""

import argparse
import json
from pathlib import Path

import numpy as np
from experiment_config import require, save, sha


def convert_head(head, axes, full_genes):
    genes, phenotypes = axes["gene_ids"], axes["phenotype_ids"]
    require(
        len(set(genes)) == len(genes) and set(genes) <= set(full_genes),
        "head feature axis is invalid",
    )
    n, p = len(genes), len(phenotypes)
    for name, shape in [
        ("x_mean", (n,)),
        ("x_scale", (n,)),
        ("coefficients", (p, n)),
        ("intercept", (p,)),
    ]:
        require(head[name].shape == shape and np.isfinite(head[name]).all(), "invalid head " + name)
    require((head["x_scale"] > 0).all(), "scaler scale must be positive")
    positions = {gene: i for i, gene in enumerate(full_genes)}
    projection = [positions[gene] for gene in genes]
    mappings = {}
    for i, phenotype in enumerate(phenotypes):
        # Fold StandardScaler into the fixed linear coefficients. Unused features
        # have zero weight. This preserves the existing head's predictions.
        coefficient = head["coefficients"][i] / head["x_scale"]
        full = np.zeros(len(full_genes))
        full[projection] = coefficient
        intercept = head["intercept"][i] - head["x_mean"] @ coefficient
        mappings[phenotype] = {"coefficients": full.tolist(), "intercept": float(intercept)}
    return mappings


def main():
    from alphacore.environments.bio.state_model import load_state_model_binding
    from alphadiana.data_preprocess.bio.perturbhd.contracts import (
        PerturbHDSplitManifest,
        PerturbHDTaskBinding,
        load_contract,
    )
    from alphadiana.data_preprocess.bio.perturbhd.dataloader import (
        PerturbHDDatasetConfig,
        load_perturbhd_tasks,
    )
    from alphadiana.data_preprocess.bio.state_mapping import load_state_public_mapping

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("head", "axes", "binding", "freeze-root", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--unit", required=True)
    args = parser.parse_args()
    require(not args.out.exists(), "readout export destination exists")
    task = next(
        t
        for t in load_perturbhd_tasks(PerturbHDDatasetConfig(args.freeze_root.resolve()))
        if t.unit_id == args.unit
    )
    root = args.freeze_root / "units" / args.unit
    task_binding = load_contract(root / "task_binding.json", PerturbHDTaskBinding)
    split = load_contract(root / task_binding.split_manifest.path, PerturbHDSplitManifest)
    binding = load_state_model_binding(args.binding)
    genes = list(load_state_public_mapping(binding.model_spec).gene_axis)
    axes = json.loads(args.axes.read_text())
    require(
        set(axes["train_ids"])
        and set(axes["train_ids"]) <= {m.perturbation for m in split.members if m.split == "train"},
        "existing head's training IDs overlap VAL/TEST or are unclassified",
    )
    require(
        axes["phenotype_ids"] == list(task.freeze_unit.phenotype_ids),
        "existing head's phenotype axis differs",
    )
    with np.load(args.head, allow_pickle=False) as arrays:
        mappings = convert_head(arrays, axes, genes)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save(
        args.out,
        {
            "schema_version": 1,
            "unit_id": args.unit,
            "task_package_digest": task.package.digest,
            "split_digest": split.digest,
            "model_spec_digest": binding.model_spec.digest,
            "feature_ids": genes,
            "train_candidate_ids": axes["train_ids"],
            "mappings": mappings,
            "source_head_sha256": sha(args.head),
            "source_axes_sha256": sha(args.axes),
            "refit": False,
        },
    )
    print(
        json.dumps(
            {
                "status": "exported_existing_head",
                "path": str(args.out),
                "projection_digest_for_review": "sha256:" + sha(args.out),
                "training_performed": False,
            }
        )
    )


if __name__ == "__main__":
    main()
