"""Frozen TRAIN-only linear mapping from STATE expression to one target phenotype."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from numbers import Real
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class TargetScoringConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, allow_inf_nan=False)

    method: Literal["train_ridge"] = "train_ridge"
    alphas: list[float] = Field(
        default_factory=lambda: [10.0 ** (-2 + 7 * i / 15) for i in range(16)], min_length=1
    )

    @model_validator(mode="after")
    def validate_alphas(self):
        if any(alpha <= 0 for alpha in self.alphas):
            raise ValueError("target-scoring alphas must be positive")
        return self


def mean_by_label(adata: Any, labels: Any) -> dict[str, Any]:
    import numpy as np

    return {
        label: np.asarray(adata.X[np.flatnonzero(labels == label)].mean(axis=0)).reshape(-1)
        for label in np.unique(labels)
    }


def fit_train_mapping(
    released_prediction: Path,
    benchmark: Any,
    *,
    phenotype: str,
    split_column: str,
    control: str,
    alphas: Sequence[float],
) -> tuple[Any, tuple[str, ...], float]:
    """Fit the existing StandardScaler/RidgeCV recipe using only TRAIN targets."""
    import anndata as ad
    import numpy as np
    import pandas as pd
    from sklearn.linear_model import RidgeCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    train = benchmark.loc[
        (benchmark["pheno"] == phenotype) & (benchmark[split_column] == "train")
    ].copy()
    if train["pert"].duplicated().any():
        raise ValueError("training target rows must have unique candidate IDs")
    released = ad.read_h5ad(released_prediction, backed="r")
    try:
        feature_ids = released.var_names.tolist()
        if not feature_ids or len(set(feature_ids)) != len(feature_ids):
            raise ValueError("training gene axis must be non-empty and unique")
        labels = released.obs["gene"].astype(str).to_numpy()
        # Exclude validation/test populations from feature preparation as well as fitting.
        selected = set(train["pert"].astype(str)) | {control}
        positions = np.flatnonzero(np.isin(labels, tuple(selected)))
        training_matrix = released[positions].to_memory()
        means = mean_by_label(training_matrix, labels[positions])
    finally:
        released.file.close()
    if control not in means:
        raise ValueError("training matrix has no control population")
    train = train[train["pert"].astype(str).isin(means)]
    if len(train) < 3:
        raise ValueError("target mapping requires at least three training candidates")
    ids = tuple(train["pert"].astype(str))
    x = np.stack([means[gene] - means[control] for gene in ids])
    y = train["mean_diff"].to_numpy(float)
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("training features and targets must be finite")
    features = pd.DataFrame(x, columns=feature_ids)
    model = make_pipeline(StandardScaler(), RidgeCV(alphas=list(alphas))).fit(features, y)
    return model, ids, float(model.score(features, y))


def freeze_mapping(
    model: Any, *, feature_ids: Sequence[str], phenotype: str, train_ids: Sequence[str]
) -> dict[str, Any]:
    """Export numeric coefficients instead of loading executable estimator pickles."""
    if tuple(getattr(model, "feature_names_in_", ())) != tuple(feature_ids):
        raise ValueError("mapping gene axis must match the ordered TRAIN feature IDs")
    scaler, ridge = model.steps[0][1], model.steps[1][1]
    coefficient = ridge.coef_ / scaler.scale_
    if len(coefficient) != len(feature_ids):
        raise ValueError("mapping feature axis size mismatch")
    return {
        "schema_version": 2,
        "method": "standard-scaled-ridgecv-train-only-v1",
        "phenotype": phenotype,
        "feature_ids": list(feature_ids),
        "coefficients": coefficient.tolist(),
        "intercept": float(ridge.intercept_ - scaler.mean_ @ coefficient),
        "selected_alpha": float(ridge.alpha_),
        "train_candidate_ids": list(train_ids),
    }


def validate_mapping(mapping: Mapping[str, Any]) -> None:
    """Reject unusable frozen coefficients before paying for STATE inference."""
    if mapping.get("schema_version") != 2:
        raise ValueError(
            "target mapping requires schema v2 with verified TRAIN gene identity; refit"
        )
    features = mapping.get("feature_ids")
    coefficients = mapping.get("coefficients")
    if (
        not isinstance(features, list)
        or not features
        or any(not isinstance(feature, str) or not feature.strip() for feature in features)
        or len(set(features)) != len(features)
    ):
        raise ValueError("target mapping gene axis must contain unique non-empty IDs")
    if not isinstance(coefficients, list) or len(coefficients) != len(features):
        raise ValueError("invalid frozen target coefficients")
    if any(
        isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value)
        for value in [*coefficients, mapping.get("intercept")]
    ):
        raise ValueError("frozen target coefficients and intercept must be finite numbers")
    if not isinstance(mapping.get("phenotype"), str) or not mapping["phenotype"].strip():
        raise ValueError("target mapping phenotype must be non-empty")


def score_matrix(
    path: Path, mapping: dict[str, Any], candidate_ids: Sequence[str], *, control: str
) -> dict[str, float]:
    import anndata as ad
    import numpy as np

    validate_mapping(mapping)
    matrix = ad.read_h5ad(path, backed="r")
    try:
        if matrix.var_names.tolist() != mapping["feature_ids"]:
            raise ValueError("prediction gene axis does not match the frozen target mapping")
        means = mean_by_label(matrix, matrix.obs["gene"].astype(str).to_numpy())
    finally:
        matrix.file.close()
    coefficients = np.asarray(mapping["coefficients"], dtype=float)
    if coefficients.shape != (len(mapping["feature_ids"]),) or not np.isfinite(coefficients).all():
        raise ValueError("invalid frozen target coefficients")
    scores = {
        gene: float((means[gene] - means[control]) @ coefficients + mapping["intercept"])
        for gene in candidate_ids
    }
    if not all(np.isfinite(score) for score in scores.values()):
        raise ValueError("target scores must be finite")
    return scores
