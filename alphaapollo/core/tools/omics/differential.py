"""Deterministic differential-expression helpers for grouped omics matrices."""
from __future__ import annotations

from math import log2
from typing import Sequence

import numpy as np
import pandas as pd
from scipy import stats

from .models import DifferentialExpressionResult, OmicsDataset

__all__ = ["compute_differential_expression"]

_DEG_COLUMNS = [
    "gene",
    "group",
    "reference",
    "group_mean",
    "reference_mean",
    "log2_fold_change",
    "statistic",
    "p_value",
    "adjusted_p_value",
    "direction",
    "group_detection_fraction",
    "reference_detection_fraction",
    "group_n",
    "reference_n",
]


def _numeric_expression(dataset: OmicsDataset) -> pd.DataFrame:
    """Return the preferred expression layer as a numeric observation-by-gene matrix."""

    matrix = dataset.normalized if dataset.normalized is not None else dataset.matrix
    numeric = matrix.apply(pd.to_numeric, errors="coerce").fillna(0.0).astype(float)
    numeric.index = numeric.index.map(str)
    numeric.columns = numeric.columns.map(str)
    return numeric


def _bh_adjust(p_values: Sequence[float]) -> list[float]:
    """Benjamini-Hochberg FDR adjustment with deterministic NaN handling."""

    values = np.asarray([1.0 if pd.isna(value) else float(value) for value in p_values], dtype=float)
    if values.size == 0:
        return []
    order = np.argsort(values, kind="mergesort")
    ranked = values[order]
    adjusted = np.empty_like(ranked)
    running_min = 1.0
    total = float(values.size)
    for idx in range(values.size - 1, -1, -1):
        candidate = ranked[idx] * total / float(idx + 1)
        running_min = min(running_min, candidate)
        adjusted[idx] = min(1.0, running_min)
    restored = np.empty_like(adjusted)
    restored[order] = adjusted
    return [float(value) for value in restored]


def _stable_welch(group_values: np.ndarray, reference_values: np.ndarray) -> tuple[float, float, str | None]:
    """Compute a Welch statistic with explicit tiny/zero-variance fallback semantics."""

    group_values = np.asarray(group_values, dtype=float)
    reference_values = np.asarray(reference_values, dtype=float)
    if group_values.size == 0 or reference_values.size == 0:
        return 0.0, 1.0, "empty_group_or_reference"

    group_mean = float(np.mean(group_values))
    reference_mean = float(np.mean(reference_values))
    difference = group_mean - reference_mean
    if np.allclose(group_values, group_values[0]) and np.allclose(reference_values, reference_values[0]):
        if np.isclose(difference, 0.0):
            return 0.0, 1.0, "zero_variance_no_difference"
        pseudo_scale = max(abs(group_mean), abs(reference_mean), 1.0)
        statistic = difference / pseudo_scale
        return float(statistic), 1.0 / (1.0 + abs(statistic) * (group_values.size + reference_values.size)), "zero_variance_fallback"

    if group_values.size < 2 or reference_values.size < 2:
        pseudo_scale = max(float(np.std(np.concatenate([group_values, reference_values]))), 1.0)
        statistic = difference / pseudo_scale
        p_value = 1.0 / (1.0 + abs(statistic) * max(group_values.size + reference_values.size, 1))
        return float(statistic), float(min(1.0, max(0.0, p_value))), "singleton_fallback"

    statistic, p_value = stats.ttest_ind(group_values, reference_values, equal_var=False, nan_policy="omit")
    if pd.isna(statistic) or pd.isna(p_value):
        if np.isclose(difference, 0.0):
            return 0.0, 1.0, "welch_nan_no_difference"
        pseudo_scale = max(float(np.std(np.concatenate([group_values, reference_values]))), 1.0)
        statistic = difference / pseudo_scale
        p_value = 1.0 / (1.0 + abs(statistic) * (group_values.size + reference_values.size))
        return float(statistic), float(min(1.0, max(0.0, p_value))), "welch_nan_fallback"
    return float(statistic), float(min(1.0, max(0.0, p_value))), None


def _comparison_labels(groups: pd.Series, reference: str | None) -> tuple[tuple[str, str | None], tuple[str, ...]]:
    labels = tuple(sorted(str(label) for label in pd.unique(groups.dropna().map(str))))
    warnings: list[str] = []
    if len(labels) < 2:
        warnings.append("fewer_than_two_groups")
    if reference is not None:
        reference_label = str(reference)
        if reference_label not in labels:
            raise ValueError(f"reference {reference_label!r} is not present in group labels: {labels}")
        return tuple((label, reference_label) for label in labels if label != reference_label), tuple(warnings)
    return tuple((label, None) for label in labels), tuple(warnings)


def compute_differential_expression(
    dataset: OmicsDataset,
    groupby: str,
    reference: str | None = None,
    method: str = "welch",
) -> DifferentialExpressionResult:
    """Compute deterministic grouped differential-expression statistics.

    Rows are observations/cells/samples and columns are genes/features. With an explicit
    reference, each non-reference group is compared to that group. Without one, each
    group is compared to all remaining observations and the reference label is ``rest``.
    """

    if method != "welch":
        raise ValueError("only method='welch' is supported by the lightweight offline DEG helper")
    matrix = _numeric_expression(dataset)
    if groupby not in dataset.obs.columns:
        raise KeyError(f"groupby column {groupby!r} not found in dataset.obs")

    groups = dataset.obs[groupby].reindex(matrix.index).map(str)
    comparisons, comparison_warnings = _comparison_labels(groups, reference)
    rows: list[dict[str, object]] = []
    warnings = list(dataset.warnings) + list(comparison_warnings)

    for group_label, reference_label in comparisons:
        group_mask = groups == group_label
        if reference_label is None:
            reference_mask = groups != group_label
            reference_name = "rest"
        else:
            reference_mask = groups == reference_label
            reference_name = reference_label
        group_frame = matrix.loc[group_mask]
        reference_frame = matrix.loc[reference_mask]
        if group_frame.empty or reference_frame.empty:
            warnings.append(f"empty_comparison:{group_label}_vs_{reference_name}")
            continue

        comparison_rows: list[dict[str, object]] = []
        for gene in matrix.columns:
            group_values = group_frame[gene].to_numpy(dtype=float)
            reference_values = reference_frame[gene].to_numpy(dtype=float)
            group_mean = float(np.mean(group_values))
            reference_mean = float(np.mean(reference_values))
            statistic, p_value, fallback = _stable_welch(group_values, reference_values)
            if fallback:
                warnings.append(f"{fallback}:{group_label}:{reference_name}:{gene}")
            log2_fc = log2((group_mean + 1e-9) / (reference_mean + 1e-9))
            direction = "up" if log2_fc > 0 else ("down" if log2_fc < 0 else "flat")
            comparison_rows.append(
                {
                    "gene": str(gene),
                    "group": group_label,
                    "reference": reference_name,
                    "group_mean": group_mean,
                    "reference_mean": reference_mean,
                    "log2_fold_change": float(log2_fc),
                    "statistic": statistic,
                    "p_value": p_value,
                    "adjusted_p_value": 1.0,
                    "direction": direction,
                    "group_detection_fraction": float(np.mean(group_values > 0)),
                    "reference_detection_fraction": float(np.mean(reference_values > 0)),
                    "group_n": int(group_values.size),
                    "reference_n": int(reference_values.size),
                }
            )
        adjusted = _bh_adjust([float(row["p_value"]) for row in comparison_rows])
        for row, adjusted_p in zip(comparison_rows, adjusted, strict=True):
            row["adjusted_p_value"] = adjusted_p
        rows.extend(comparison_rows)

    table = pd.DataFrame(rows, columns=_DEG_COLUMNS)
    if not table.empty:
        sortable = table.assign(
            _direction_rank=table["direction"].map({"up": 0, "flat": 1, "down": 2}).fillna(3),
            _abs_log2_fold_change=table["log2_fold_change"].abs(),
        )
        table = sortable.sort_values(
            by=["group", "_direction_rank", "adjusted_p_value", "p_value", "_abs_log2_fold_change", "gene"],
            ascending=[True, True, True, True, False, True],
            kind="mergesort",
        ).drop(columns=["_direction_rank", "_abs_log2_fold_change"]).reset_index(drop=True)
    return DifferentialExpressionResult(
        table=table,
        groupby=groupby,
        reference=str(reference) if reference is not None else "rest",
        parameters={"method": method, "expression_layer": "normalized" if dataset.normalized is not None else "matrix", "p_adjust": "benjamini-hochberg"},
        provenance=dataset.provenance + (f"compute_differential_expression:groupby={groupby}:reference={reference or 'rest'}:method={method}",),
        warnings=tuple(dict.fromkeys(warnings)),
    )
