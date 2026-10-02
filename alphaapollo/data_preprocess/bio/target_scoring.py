"""Compatibility exports for the shared TRAIN-only target readout."""

from alphaapollo.common.execution.bio.target_scoring import (
    TargetScoringConfig as TargetScoringConfig,
)
from alphaapollo.common.execution.bio.target_scoring import fit_train_mapping as fit_train_mapping
from alphaapollo.common.execution.bio.target_scoring import freeze_mapping as freeze_mapping
from alphaapollo.common.execution.bio.target_scoring import mean_by_label as mean_by_label
from alphaapollo.common.execution.bio.target_scoring import score_matrix as score_matrix
from alphaapollo.common.execution.bio.target_scoring import validate_mapping as validate_mapping
