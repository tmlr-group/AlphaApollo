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

    cv_folds: int = Field(default=5, ge=3)
    cv_seed: int = Field(default=42, ge=0)
    standardize: bool = True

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
    cv_folds: int = 5,
    cv_seed: int = 42,
    standardize: bool = True,
) -> tuple[Any, tuple[str, ...], float]:
    """Select Ridge inside TRAIN; evaluate the entire recipe on outer held-out folds."""
    import anndata as ad
    import numpy as np
    import pandas as pd
    from scipy.stats import spearmanr
    from sklearn.linear_model import Ridge
    from sklearn.metrics import mean_squared_error, r2_score
    from sklearn.model_selection import GridSearchCV, KFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    config = TargetScoringConfig(
        alphas=list(alphas), cv_folds=cv_folds, cv_seed=cv_seed, standardize=standardize
    )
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
    # Ridge explores weak penalties on correlated, high-dimensional features.
    x = np.stack([means[gene] - means[control] for gene in ids]).astype(float)
    y = train["mean_diff"].to_numpy(float)
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("training features and targets must be finite")
    features = pd.DataFrame(x, columns=feature_ids)

    def fit(x_train, y_train):
        # Preprocessing is fitted separately in every inner fold, never before CV.
        search = GridSearchCV(
            make_pipeline(
                StandardScaler(with_mean=config.standardize, with_std=config.standardize), Ridge()
            ),
            {"ridge__alpha": config.alphas},
            scoring="neg_mean_squared_error",
            cv=KFold(min(config.cv_folds, len(y_train)), shuffle=True, random_state=config.cv_seed),
            n_jobs=1,
            error_score="raise",
        )
        return search.fit(x_train, y_train).best_estimator_

    oof = np.empty_like(y)
    baseline = np.empty_like(y)
    folds = np.empty(len(y), dtype=int)
    fold_alphas = []
    for fold, (training, held) in enumerate(
        KFold(min(config.cv_folds, len(y)), shuffle=True, random_state=config.cv_seed).split(
            features
        )
    ):
        fitted = fit(features.iloc[training], y[training])
        oof[held] = fitted.predict(features.iloc[held])
        baseline[held] = y[training].mean()
        folds[held] = fold
        fold_alphas.append(float(fitted[-1].alpha))
    model = fit(features, y)
    rho = float(spearmanr(y, oof).statistic) if np.std(y) and np.std(oof) else None
    model.calibration_diagnostics_ = {
        "scope": "TRAIN-only nested cross-validation; not independent TEST evidence",
        "training_cells_per_candidate": {
            "min": int(min(np.count_nonzero(labels == gene) for gene in ids)),
            "max": int(max(np.count_nonzero(labels == gene) for gene in ids)),
        },
        "training_control_cells": int(np.count_nonzero(labels == control)),
        "config": config.model_dump(mode="json"),
        "candidate_ids": list(ids),
        "fold_ids": folds.tolist(),
        "observed": y.tolist(),
        "predicted": oof.tolist(),
        "fold_alphas": fold_alphas,
        "oof_r2": float(r2_score(y, oof)),
        "oof_mse": float(mean_squared_error(y, oof)),
        "oof_spearman": rho,
        "train_mean_mse": float(mean_squared_error(y, baseline)),
        "prediction_sd_over_target_sd": float(np.std(oof) / np.std(y)) if np.std(y) else None,
        "alpha_at_grid_boundary": float(model[-1].alpha) in (min(alphas), max(alphas)),
    }
    return model, ids, float(model.score(features, y))


def freeze_mapping(
    model: Any, *, feature_ids: Sequence[str], phenotype: str, train_ids: Sequence[str]
) -> dict[str, Any]:
    """Export numeric coefficients instead of loading executable estimator pickles."""
    if tuple(getattr(model, "feature_names_in_", ())) != tuple(feature_ids):
        raise ValueError("mapping gene axis must match the ordered TRAIN feature IDs")
    scaler, ridge = model.steps[0][1], model.steps[1][1]
    coefficient = ridge.coef_ / (scaler.scale_ if scaler.with_std else 1.0)
    if len(coefficient) != len(feature_ids):
        raise ValueError("mapping feature axis size mismatch")
    return {
        "schema_version": 2,
        "method": "nested-pipeline-ridge-train-only-v2",
        "phenotype": phenotype,
        "feature_ids": list(feature_ids),
        "coefficients": coefficient.tolist(),
        "intercept": float(
            ridge.intercept_ - (scaler.mean_ @ coefficient if scaler.with_mean else 0.0)
        ),
        "selected_alpha": float(ridge.alpha),
        "validation": {
            key: value
            for key, value in model.calibration_diagnostics_.items()
            if key not in {"candidate_ids", "fold_ids", "observed", "predicted"}
        },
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
    identity = mapping.get("expression_identity")
    if identity is not None and (
        not isinstance(identity, dict)
        or not {"control", "expression_space"}.issubset(identity)
        or any(not isinstance(value, str) or not value for value in identity.values())
    ):
        raise ValueError("invalid frozen expression identity")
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
        identity = mapping.get("expression_identity")
        if identity is not None:
            if (
                identity.get("control") != control
                or dict(matrix.uns.get("apollo_expression", {})) != identity
            ):
                raise ValueError(
                    "prediction expression space/control identity does not match the frozen mapping"
                )
        labels = matrix.obs["gene"].astype(str).to_numpy()
        missing = (set(candidate_ids) | {control}) - set(labels)
        if missing:
            raise ValueError(
                f"prediction matrix is missing requested populations: {sorted(missing)}"
            )
        means = mean_by_label(matrix, labels)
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
