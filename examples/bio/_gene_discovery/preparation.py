"""Prepare the frozen TRAIN-only readout and its retained diagnostics."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from alphaapollo.common.execution.bio.state_binding import StateModelBinding
from alphaapollo.common.execution.bio.target_scoring import TargetScoringConfig
from alphaapollo.data_preprocess.bio import (
    CONTROL,
    GeneDiscoveryInputs,
    PreparedGeneDiscoveryInputs,
)


def _json_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def prepare_target_mapping(
    paths: GeneDiscoveryInputs,
    prepared_inputs: PreparedGeneDiscoveryInputs,
    binding: StateModelBinding,
    target_scoring: TargetScoringConfig,
) -> dict[str, Any]:
    """Fit on TRAIN, check the model axis, and retain one immutable readout."""
    import pandas as pd

    from alphaapollo.common.execution.bio.state_binding import load_state_public_mapping
    from alphaapollo.common.execution.bio.target_scoring import fit_train_mapping, freeze_mapping

    calibration, train_ids, train_r2 = fit_train_mapping(
        prepared_inputs.released_prediction,
        pd.read_parquet(paths.perturbhd_parquet),
        phenotype=prepared_inputs.phenotype,
        split_column=prepared_inputs.split_column,
        control=CONTROL,
        alphas=target_scoring.alphas,
        cv_folds=target_scoring.cv_folds,
        cv_seed=target_scoring.cv_seed,
        standardize=target_scoring.standardize,
    )
    if set(train_ids) & set(prepared_inputs.candidates):
        raise ValueError("target mapping TRAIN candidates overlap the evaluation candidates")
    target_mapping = freeze_mapping(
        calibration,
        feature_ids=load_state_public_mapping(binding.model_spec).gene_axis,
        phenotype=prepared_inputs.phenotype,
        train_ids=train_ids,
    )
    from alphaapollo.common.execution.tools.bio.state_image_identity import (
        state_expression_contract,
    )

    target_mapping["expression_identity"] = state_expression_contract(
        binding.model_spec.model_dump(mode="json"), control=CONTROL
    )
    (paths.run_dir / "private-preparation" / "mapper-validation.json").write_bytes(
        _json_bytes(calibration.calibration_diagnostics_)
    )
    target_mapping["training_r2"] = train_r2
    target_mapping["checkpoint_sha256"] = binding.checkpoint_sha256
    target_mapping["digest"] = hashlib.sha256(_json_bytes(target_mapping)).hexdigest()
    (paths.run_dir / "frozen-target-mapping.json").write_bytes(_json_bytes(target_mapping))
    return target_mapping
