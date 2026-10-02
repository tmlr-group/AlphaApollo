"""Prepare the real STATE-compatible PerturbHD gene-discovery demo inputs."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from alphaapollo.common.execution.bio.state_binding import (
    STATE_CONTROL_PERTURBATION,
    StateModelBinding,
    load_state_model_binding,
    load_state_public_mapping,
)
from alphaapollo.common.execution.bio.state_inference import (
    STATE_INFERENCE_SEED,
    load_state_inference_receipt,
)
from alphaapollo.data_preprocess.bio.perturbhd.contracts import (
    CELL_LINES,
    DATASET_IDS,
)

DATASET_ID = "replogle_k562_essential_full"
PHENOTYPE = "HALLMARK_TNFA_SIGNALING_VIA_NFKB"
SPLIT_COLUMN = "split-3"
SPLIT_NAME = "val"
CONTROL = STATE_CONTROL_PERTURBATION
PERTURBHD_REVISION = "36620ca45f18fb088dd894cea5336744524dff0a"
DEFAULT_STATE_MODEL_BINDING = (
    Path(__file__).resolve().parents[2] / "configs/bio/state/models/state-fewshot-k562.yaml"
)


@dataclass(frozen=True, slots=True)
class GeneDiscoveryInputs:
    """Operator-owned paths needed to prepare one frozen demo task."""

    state_model_dir: Path
    perturbhd_parquet: Path
    run_dir: Path
    dataset_id: str = DATASET_ID
    state_model_binding: Path = DEFAULT_STATE_MODEL_BINDING
    state_cli: Path = Path("state")
    gpu: str = "0"
    cells_per_perturbation: int = 64
    phenotype: str = PHENOTYPE
    split_column: str = SPLIT_COLUMN
    candidate_scope: Literal["model_test", "all_supported"] = "model_test"


@dataclass(frozen=True, slots=True)
class PreparedGeneDiscovery:
    """Public STATE evidence plus coordinator-only validation labels."""

    candidates: tuple[str, ...]
    effects: Mapping[str, float]
    labels: Mapping[str, bool]
    checkpoint_sha256: str
    state_image_reference: str
    state_image_digest: str
    state_output_sha256: str
    train_count: int
    calibration_r2: float
    state_output: Path
    calibration_alpha: float | None = None
    dataset_id: str = DATASET_ID
    phenotype: str = PHENOTYPE
    split_column: str = SPLIT_COLUMN
    candidate_audit: Mapping[str, Any] | None = None
    calibration_validation: Mapping[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class PreparedGeneDiscoveryInputs:
    """Frozen task files ready for execution by a STATE provider."""

    candidates: tuple[str, ...]
    labels: Mapping[str, bool]
    checkpoint: Path
    checkpoint_sha256: str
    released_prediction: Path
    perturbhd_parquet: Path
    basal_path: Path
    candidate_tsv: Path
    state_output: Path
    dataset_id: str = DATASET_ID
    seed: int = STATE_INFERENCE_SEED
    phenotype: str = PHENOTYPE
    split_column: str = SPLIT_COLUMN
    candidate_audit: Mapping[str, Any] | None = None
    expression_identity: Mapping[str, Any] | None = None


def validate_gene_discovery_binding(
    binding: StateModelBinding,
    dataset_id: str,
) -> None:
    """Reject a STATE model whose cell context differs from the dataset."""

    if dataset_id not in DATASET_IDS:
        raise ValueError(f"unsupported PerturbHD dataset_id: {dataset_id!r}")
    dataset_context = CELL_LINES[dataset_id].casefold()
    model_context = binding.model_spec.cell_context.casefold()
    if model_context != dataset_context:
        raise ValueError(
            "STATE model context does not match PerturbHD dataset: "
            f"model={binding.model_spec.cell_context!r}, dataset={dataset_id!r}"
        )


def validate_gene_discovery_dataset(dataset_id: str, parquet: Path) -> None:
    """Bind a PerturbHD dataset identity to its canonical analysis file."""

    if dataset_id not in DATASET_IDS:
        raise ValueError(f"unsupported PerturbHD dataset_id: {dataset_id!r}")
    expected = f"{dataset_id}-h.all-all.pq"
    if parquet.name != expected:
        raise ValueError(
            "PerturbHD parquet does not match dataset_id: "
            f"expected {expected!r}, got {parquet.name!r}"
        )


def prepare_gene_discovery_inputs(
    paths: GeneDiscoveryInputs,
    *,
    reuse_state_output: bool = True,
) -> PreparedGeneDiscoveryInputs:
    """Normalize benchmark/model inputs without starting STATE inference."""

    import anndata as ad
    import numpy as np
    import pandas as pd

    for name in ("phenotype", "split_column"):
        value = getattr(paths, name)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be a non-empty string")
    model_dir = paths.state_model_dir.resolve()
    binding = load_state_model_binding(paths.state_model_binding)
    public_mapping = load_state_public_mapping(binding.model_spec)
    validate_gene_discovery_binding(binding, paths.dataset_id)
    validate_gene_discovery_dataset(paths.dataset_id, paths.perturbhd_parquet)
    checkpoint = model_dir / "checkpoints" / "best.ckpt"
    released_prediction = model_dir / "eval_best.ckpt" / "adata_pred.h5ad"
    released_real = model_dir / "eval_best.ckpt" / "adata_real.h5ad"
    for required in (checkpoint, released_prediction, released_real, paths.perturbhd_parquet):
        if not Path(required).is_file():
            raise FileNotFoundError(f"required demo input is missing: {required}")
    if (
        isinstance(paths.cells_per_perturbation, bool)
        or not isinstance(paths.cells_per_perturbation, int)
        or paths.cells_per_perturbation < 1
    ):
        raise ValueError("cells_per_perturbation must be positive")

    checkpoint_sha256 = _sha256(checkpoint)
    if checkpoint_sha256 != binding.checkpoint_sha256:
        raise ValueError(
            "selected STATE checkpoint does not match state_model_binding: "
            f"expected {binding.checkpoint_sha256}, got {checkpoint_sha256}"
        )
    benchmark = pd.read_parquet(paths.perturbhd_parquet)
    required_columns = {"pert", "pheno", "mean_diff", paths.split_column}
    missing_columns = sorted(required_columns - set(benchmark.columns))
    if missing_columns:
        raise ValueError(f"PerturbHD parquet is missing columns: {missing_columns}")
    task_rows = benchmark[benchmark["pheno"] == paths.phenotype].copy()
    if task_rows.empty:
        raise ValueError(f"PerturbHD parquet does not contain phenotype {paths.phenotype!r}")

    if task_rows["pert"].duplicated().any():
        raise ValueError("task perturbations must be unique")
    if not np.isfinite(task_rows["mean_diff"].to_numpy(float)).all():
        raise ValueError("task target values must be finite")
    if paths.candidate_scope not in {"model_test", "all_supported"}:
        raise ValueError("candidate_scope must be model_test or all_supported")
    supported = set(public_mapping.perturbation_axis) - {CONTROL}
    validation_genes = set(
        task_rows.loc[task_rows[paths.split_column] == SPLIT_NAME, "pert"].astype(str)
    )
    membership = public_mapping.split_membership[binding.model_spec.cell_context]
    groups = {
        "train": set(membership.train),
        "validation": set(membership.validation),
        "test": set(membership.test),
    }
    candidate_rows = []
    for gene in sorted(validation_genes):
        model_split = next((name for name, genes in groups.items() if gene in genes), "unlisted")
        included = gene in supported and (
            paths.candidate_scope == "all_supported" or model_split == "test"
        )
        candidate_rows.append(
            {
                "candidate_id": gene,
                "benchmark_split": SPLIT_NAME,
                "model_split": model_split,
                "included": included,
                "reason": "included"
                if included
                else (
                    "outside_model_axis"
                    if gene not in supported
                    else "outside_requested_model_split"
                ),
            }
        )
    candidates = tuple(row["candidate_id"] for row in candidate_rows if row["included"])
    candidate_audit = {
        "scope": paths.candidate_scope,
        "cell_context": binding.model_spec.cell_context,
        "benchmark_split_column": paths.split_column,
        "benchmark_population": len(validation_genes),
        "selected_count": len(candidates),
        "hit_definition": "top_2_percent_signed_full_benchmark_validation_including_ties",
        "budget_denominator": "selected_candidates",
        "rows": candidate_rows,
    }
    if len(candidates) < 2:
        raise ValueError("STATE and PerturbHD do not share enough validation candidates")

    full_validation = task_rows[task_rows[paths.split_column] == SPLIT_NAME]
    # Official PerturbHD labels use the top 2%; this is not a tuning parameter.
    hit_count = max(1, math.floor(0.02 * len(full_validation)))
    hit_threshold = float(full_validation["mean_diff"].nlargest(hit_count).iloc[-1])
    full_hits = set(full_validation.loc[full_validation["mean_diff"] >= hit_threshold, "pert"])
    if not full_hits.issubset(candidates):
        raise ValueError("chosen compatibility slice drops an official validation hit")
    labels = {gene: gene in full_hits for gene in candidates}

    from .expression_identity import load_expression_manifest

    expression_identity = load_expression_manifest(model_dir, binding, control=CONTROL)
    state_output = paths.run_dir / "private-preparation" / "state-predicted.h5ad"
    if reuse_state_output and state_output.is_file():
        raise ValueError(
            "existing STATE output requires explicit provenance-checked reuse "
            "in a fresh run directory"
        )
    paths.run_dir.mkdir(parents=True, exist_ok=True)
    private = paths.run_dir / "private-preparation"
    private.mkdir(parents=True, exist_ok=True)
    private.chmod(0o700)
    (private / "candidate-audit.json").write_text(json.dumps(candidate_audit, indent=2) + "\n")
    (private / "expression-manifest.json").write_text(
        json.dumps(expression_identity, indent=2) + "\n"
    )
    basal_path = private / "basal.h5ad"
    candidate_tsv = private / "candidates.tsv"
    state_output = private / "state-predicted.h5ad"
    real = ad.read_h5ad(released_real, backed="r")
    try:
        control_rows = np.flatnonzero(real.obs["gene"].astype(str).to_numpy() == CONTROL)
        if len(control_rows) < paths.cells_per_perturbation:
            raise ValueError("released data has too few basal control cells")
        basal = real[control_rows[: paths.cells_per_perturbation]].to_memory()
    finally:
        real.file.close()
    from alphaapollo.common.execution.tools.bio.state_image_identity import (
        state_expression_contract,
    )

    if not np.isfinite(basal.X.toarray() if hasattr(basal.X, "toarray") else basal.X).all():
        raise ValueError("basal expression must be finite")
    basal.uns["apollo_expression"] = state_expression_contract(
        binding.model_spec.model_dump(mode="json"), control=CONTROL
    )
    basal.write_h5ad(basal_path)
    pd.DataFrame(
        {
            "perturbation": candidates,
            "num_cells": [paths.cells_per_perturbation] * len(candidates),
        }
    ).to_csv(candidate_tsv, sep="\t", index=False)
    return PreparedGeneDiscoveryInputs(
        candidates=candidates,
        labels=labels,
        checkpoint=checkpoint,
        checkpoint_sha256=checkpoint_sha256,
        released_prediction=released_prediction,
        perturbhd_parquet=paths.perturbhd_parquet,
        basal_path=basal_path,
        candidate_tsv=candidate_tsv,
        state_output=state_output,
        dataset_id=paths.dataset_id,
        phenotype=paths.phenotype,
        split_column=paths.split_column,
        seed=binding.seed,
        candidate_audit=candidate_audit,
        expression_identity=expression_identity,
    )


def load_gene_discovery_evidence(
    prepared: PreparedGeneDiscoveryInputs,
) -> PreparedGeneDiscovery:
    """Calibrate one completed STATE output against the public training split."""

    import pandas as pd

    from alphaapollo.common.execution.bio.target_scoring import (
        TargetScoringConfig,
        fit_train_mapping,
        freeze_mapping,
        score_matrix,
    )

    if not prepared.state_output.is_file():
        raise FileNotFoundError(f"STATE output is missing: {prepared.state_output}")
    state_receipt = load_state_inference_receipt(
        prepared.state_output,
        expected_checkpoint_sha256=prepared.checkpoint_sha256,
        expected_seed=prepared.seed,
    )
    benchmark = pd.read_parquet(prepared.perturbhd_parquet)
    candidates = prepared.candidates
    calibration, train_ids, train_r2 = fit_train_mapping(
        prepared.released_prediction,
        benchmark,
        phenotype=prepared.phenotype,
        split_column=prepared.split_column,
        control=CONTROL,
        alphas=TargetScoringConfig().alphas,
    )

    mapping = freeze_mapping(
        calibration,
        feature_ids=calibration.feature_names_in_,
        phenotype=prepared.phenotype,
        train_ids=train_ids,
    )
    if prepared.expression_identity is None:
        raise ValueError("prepared inputs lack a verified expression manifest")
    from alphaapollo.common.execution.tools.bio.state_image_identity import (
        state_expression_contract,
    )

    mapping["expression_identity"] = state_expression_contract(
        dict(prepared.expression_identity), control=CONTROL
    )
    (prepared.state_output.parent / "mapper-validation.json").write_text(
        json.dumps(calibration.calibration_diagnostics_, indent=2)
    )
    effects = score_matrix(prepared.state_output, mapping, candidates, control=CONTROL)
    return PreparedGeneDiscovery(
        candidates=candidates,
        effects=effects,
        labels=prepared.labels,
        checkpoint_sha256=prepared.checkpoint_sha256,
        state_image_reference=state_receipt.image_reference,
        state_image_digest=state_receipt.image_digest,
        state_output_sha256=state_receipt.output_sha256,
        train_count=len(train_ids),
        calibration_r2=train_r2,
        calibration_validation=mapping["validation"],
        candidate_audit=prepared.candidate_audit,
        state_output=prepared.state_output,
        calibration_alpha=mapping["selected_alpha"],
        dataset_id=prepared.dataset_id,
        phenotype=prepared.phenotype,
        split_column=prepared.split_column,
    )


def _mean_by_label(adata: Any, labels: Any) -> dict[str, Any]:
    from alphaapollo.common.execution.bio.target_scoring import mean_by_label

    return mean_by_label(adata, labels)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


__all__ = [
    "CONTROL",
    "DATASET_ID",
    "DEFAULT_STATE_MODEL_BINDING",
    "GeneDiscoveryInputs",
    "PERTURBHD_REVISION",
    "PHENOTYPE",
    "PreparedGeneDiscovery",
    "PreparedGeneDiscoveryInputs",
    "load_gene_discovery_evidence",
    "prepare_gene_discovery_inputs",
    "validate_gene_discovery_binding",
    "validate_gene_discovery_dataset",
]
