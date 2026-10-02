"""Bind released expression matrices to a reviewed STATE input-space declaration.

A manifest authenticates file identity, not biological accuracy. Its evidence
record must justify the numerical space; column names alone cannot establish it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from alphaapollo.common.execution.bio.state_binding import (
    load_state_model_binding,
    load_state_public_mapping,
)

MANIFEST_NAME = "expression-manifest.json"
EXPRESSION_SPACE = "checkpoint_native_X_hvg"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _matrix_identity(
    path: Path, gene_axis: tuple[str, ...], context: str, control: str
) -> dict[str, Any]:
    import anndata as ad

    matrix = ad.read_h5ad(path, backed="r")
    try:
        if tuple(matrix.var_names) != gene_axis:
            raise ValueError(
                f"{path.name}: ordered gene IDs must match STATE; "
                "migrate legacy numeric axes with source evidence"
            )
        if "gene" not in matrix.obs or control not in set(matrix.obs["gene"].astype(str)):
            raise ValueError(f"{path.name}: missing perturbation labels or control population")
        if "cell_line" not in matrix.obs or set(
            matrix.obs["cell_line"].astype(str).str.casefold()
        ) != {context.casefold()}:
            raise ValueError(f"{path.name}: cell_line does not match STATE context")
        if not matrix.obs_names.is_unique:
            raise ValueError(f"{path.name}: duplicate cell identities")
        return {
            "sha256": file_sha256(path),
            "shape": list(matrix.shape),
            "population_cells": {
                str(gene): int(count)
                for gene, count in matrix.obs["gene"].astype(str).value_counts().items()
            },
        }
    finally:
        matrix.file.close()


def write_expression_manifest(
    model_dir: Path,
    binding: Any,
    *,
    expression_space: str,
    source_evidence: Path,
    control: str = "non-targeting",
) -> Path:
    """Record an explicit, evidence-backed operator declaration; never relabel data."""
    if expression_space != EXPRESSION_SPACE:
        raise ValueError(
            "expression space must be verified checkpoint_native_X_hvg; do not guess or renormalize"
        )
    if not source_evidence.is_file() or not source_evidence.stat().st_size:
        raise ValueError("non-empty source evidence is required")
    mapping = load_state_public_mapping(binding.model_spec)
    payload = {
        "schema_version": 1,
        "model_spec_digest": binding.model_spec_digest,
        "checkpoint_sha256": binding.checkpoint_sha256,
        "public_mapping_digest": mapping.digest,
        "expression_space": expression_space,
        "preprocessing": "none_after_verified_source",
        "control": control,
        "gene_axis_digest": binding.model_spec.gene_axis_digest,
        "cell_context": binding.model_spec.cell_context,
        "gene_axis": list(mapping.gene_axis),
        "source": mapping.source.model_dump(mode="json"),
        "source_evidence_sha256": file_sha256(source_evidence),
        "matrices": {
            name: _matrix_identity(
                model_dir / "eval_best.ckpt" / name,
                mapping.gene_axis,
                binding.model_spec.cell_context,
                control,
            )
            for name in ("adata_real.h5ad", "adata_pred.h5ad")
        },
    }
    (model_dir / "expression-source-evidence").write_bytes(source_evidence.read_bytes())
    destination = model_dir / MANIFEST_NAME
    destination.write_text(json.dumps(payload, sort_keys=True, indent=2) + "\n")
    return destination


def load_expression_manifest(model_dir: Path, binding: Any, *, control: str) -> dict[str, Any]:
    path = model_dir / MANIFEST_NAME
    if not path.is_file():
        raise ValueError(
            "STATE release lacks expression-manifest.json; verify source identity and use "
            "python -m alphaapollo.data_preprocess.bio.expression_identity before inference"
        )
    manifest = json.loads(path.read_text())
    if not isinstance(manifest, dict):
        raise ValueError("expression manifest must be a JSON object")
    mapping = load_state_public_mapping(binding.model_spec)
    expected = {
        "schema_version": 1,
        "model_spec_digest": binding.model_spec_digest,
        "checkpoint_sha256": binding.checkpoint_sha256,
        "public_mapping_digest": mapping.digest,
        "expression_space": EXPRESSION_SPACE,
        "preprocessing": "none_after_verified_source",
        "control": control,
        "gene_axis_digest": binding.model_spec.gene_axis_digest,
        "cell_context": binding.model_spec.cell_context,
        "gene_axis": list(mapping.gene_axis),
        "source": mapping.source.model_dump(mode="json"),
    }
    for key, value in expected.items():
        if manifest.get(key) != value:
            raise ValueError(f"expression manifest {key} mismatch")
    evidence = manifest.get("source_evidence_sha256", "")
    if (
        not isinstance(evidence, str)
        or len(evidence) != 64
        or any(c not in "0123456789abcdef" for c in evidence)
    ):
        raise ValueError("expression manifest requires source evidence SHA256")
    evidence_path = model_dir / "expression-source-evidence"
    if not evidence_path.is_file() or file_sha256(evidence_path) != evidence:
        raise ValueError("expression source evidence is missing or has changed")
    actual = {
        name: _matrix_identity(
            model_dir / "eval_best.ckpt" / name,
            mapping.gene_axis,
            binding.model_spec.cell_context,
            control,
        )
        for name in ("adata_real.h5ad", "adata_pred.h5ad")
    }
    if manifest.get("matrices") != actual:
        raise ValueError(
            "released expression matrix digest/shape mismatch; do not reuse the manifest"
        )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--binding", type=Path, required=True)
    parser.add_argument("--expression-space", choices=[EXPRESSION_SPACE], required=True)
    parser.add_argument("--source-evidence", type=Path, required=True)
    args = parser.parse_args()
    print(
        write_expression_manifest(
            args.model_dir,
            load_state_model_binding(args.binding),
            expression_space=args.expression_space,
            source_evidence=args.source_evidence,
        )
    )


if __name__ == "__main__":
    main()
