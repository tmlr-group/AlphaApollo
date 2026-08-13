from __future__ import annotations

import numpy as np
import pytest

from alphaapollo.workflows.bio.score import score


def test_perfect_prediction():
    rng = np.random.default_rng(0)
    control = rng.normal(0, 1, 20)
    real = control + rng.normal(0, 1, 20)
    result = score(real, real, control, top_k=5)
    assert result["pearson_delta"] == pytest.approx(1.0)
    assert result["deg_overlap"] == 1.0


def test_anticorrelated_prediction():
    control = np.zeros(20)
    real = np.arange(20, dtype=float)
    result = score(-real, real, control, top_k=5)
    assert result["pearson_delta"] == pytest.approx(-1.0)


def test_disjoint_top_k_scores_zero_overlap():
    control = np.zeros(4)
    pred = np.array([9.0, 8.0, 0.1, 0.0])
    real = np.array([0.0, 0.1, 8.0, 9.0])
    assert score(pred, real, control, top_k=2)["deg_overlap"] == 0.0


def test_zero_variance_delta_is_zero_not_nan():
    control = np.ones(10)
    real = np.arange(10, dtype=float)
    result = score(control, real, control, top_k=3)
    assert result["pearson_delta"] == 0.0


def test_top_k_larger_than_gene_count():
    control = np.zeros(3)
    pred = np.array([1.0, 2.0, 3.0])
    real = np.array([3.0, 1.0, 2.0])
    # k collapses to the 3 genes present, so every gene is in both top sets.
    assert score(pred, real, control, top_k=50)["deg_overlap"] == 1.0
