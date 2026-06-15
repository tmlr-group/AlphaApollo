"""Offline tests for lightweight omics preprocessing contracts."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from alphaapollo.core.tools.omics import (
    OmicsDataset,
    SingleCellWorkflowConfig,
    compute_qc_metrics,
    normalize_counts,
    run_single_cell_workflow,
)


FIXTURE = Path(__file__).parent / "fixtures" / "omics" / "single_cell_counts.csv"


def _load_dataset() -> OmicsDataset:
    matrix = pd.read_csv(FIXTURE, index_col=0)
    obs = pd.DataFrame(
        {
            "lineage": ["erythroid", "erythroid", "monocyte", "monocyte"],
            "batch": ["toy", "toy", "toy", "toy"],
        },
        index=matrix.index,
    )
    var = pd.DataFrame(
        {
            "marker_family": ["erythroid", "erythroid", "myeloid", "myeloid"],
        },
        index=matrix.columns,
    )
    return OmicsDataset(matrix=matrix, obs=obs, var=var, source="single_cell_counts.csv", provenance=("fixture:omics/single_cell_counts.csv",))


def test_compute_qc_metrics_reports_cell_and_feature_counts():
    dataset = _load_dataset()

    qc = compute_qc_metrics(dataset)

    assert qc.cell_total_counts.to_dict() == {
        "ery_1": 190.0,
        "ery_2": 195.0,
        "mono_1": 155.0,
        "mono_2": 155.0,
    }
    assert qc.cell_detected_features.to_dict() == {
        "ery_1": 2,
        "ery_2": 2,
        "mono_1": 2,
        "mono_2": 2,
    }
    assert qc.feature_detected_cells.to_dict() == {
        "GATA1": 2,
        "KLF1": 2,
        "IRF8": 2,
        "SPI1": 2,
    }
    qc_dict = qc.to_dict()
    assert qc_dict["parameters"]["orientation"] == "observations_by_features"
    json.dumps(qc_dict, default=str)


def test_normalize_counts_preserves_order_and_log1p_values():
    dataset = _load_dataset()

    normalized = normalize_counts(dataset, target_sum=10_000, log1p=True)

    assert list(normalized.matrix.index) == ["ery_1", "ery_2", "mono_1", "mono_2"]
    assert list(normalized.matrix.columns) == ["GATA1", "KLF1", "IRF8", "SPI1"]
    assert list(normalized.normalized.index) == list(normalized.matrix.index)
    assert list(normalized.normalized.columns) == list(normalized.matrix.columns)
    expected_first_cell = np.log1p(np.array([100 / 190 * 10_000, 90 / 190 * 10_000, 0, 0]))
    np.testing.assert_allclose(normalized.normalized.loc["ery_1"].to_numpy(), expected_first_cell, rtol=1e-12, atol=1e-12)
    assert dataset.normalized is None


def test_single_cell_workflow_is_deterministic_and_clustered():
    dataset = _load_dataset()
    config = SingleCellWorkflowConfig(n_components=2, n_neighbors=2, cluster_distance_quantile=0.5)

    first = run_single_cell_workflow(dataset, config)
    second = run_single_cell_workflow(dataset, config)

    assert first.neighbors == {
        "ery_1": ("ery_2", "mono_2"),
        "ery_2": ("ery_1", "mono_2"),
        "mono_1": ("mono_2", "ery_1"),
        "mono_2": ("mono_1", "ery_1"),
    }
    assert first.clusters.to_dict() == {
        "ery_1": 0,
        "ery_2": 0,
        "mono_1": 1,
        "mono_2": 1,
    }
    np.testing.assert_allclose(first.embedding.to_numpy(), second.embedding.to_numpy(), rtol=0, atol=0)
    assert first.clusters.to_dict() == second.clusters.to_dict()
    np.testing.assert_allclose(
        first.embedding.round(6).to_numpy(),
        np.array(
            [
                [-8.515228, -0.000005],
                [-8.516162, 0.000025],
                [8.517540, 0.091463],
                [8.513850, -0.091483],
            ]
        ),
        rtol=0,
        atol=1e-6,
    )


def test_workflow_to_dict_is_json_friendly_for_downstream_agents():
    dataset = _load_dataset()

    result = run_single_cell_workflow(dataset)
    payload = result.to_dict()

    assert set(payload) == {"dataset", "normalized", "qc", "embedding", "neighbors", "clusters", "config", "provenance", "warnings"}
    assert payload["dataset"]["source"] == "single_cell_counts.csv"
    assert payload["normalized"]["normalized"]["columns"] == ["GATA1", "KLF1", "IRF8", "SPI1"]
    assert payload["embedding"]["columns"] == ["PC1", "PC2"]
    assert payload["clusters"] == {"ery_1": 0, "ery_2": 0, "mono_1": 1, "mono_2": 1}
    assert payload["qc"]["cell_total_counts"]["ery_1"] == 190.0
    json.dumps(payload, default=str)
