"""Offline tests for deterministic differential-expression helpers."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from alphaapollo.core.tools.omics import OmicsDataset, compute_differential_expression

FIXTURE = Path(__file__).parent / "fixtures" / "omics" / "deg_groups.csv"

EXPECTED_COLUMNS = [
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


def _load_dataset() -> OmicsDataset:
    frame = pd.read_csv(FIXTURE, index_col=0)
    obs = frame[["lineage"]].copy()
    matrix = frame.drop(columns=["lineage"])
    var = pd.DataFrame({"feature_type": ["marker", "marker", "marker", "marker", "control"]}, index=matrix.columns)
    return OmicsDataset(matrix=matrix, obs=obs, var=var, source="deg_groups.csv", provenance=("fixture:omics/deg_groups.csv",))


def test_compute_differential_expression_ranks_planted_group_markers_first():
    dataset = _load_dataset()

    result = compute_differential_expression(dataset, groupby="lineage")

    assert list(result.table.columns) == EXPECTED_COLUMNS
    erythroid = result.table[result.table["group"] == "erythroid"].reset_index(drop=True)
    myeloid = result.table[result.table["group"] == "myeloid"].reset_index(drop=True)
    assert erythroid.loc[0, "gene"] == "KLF1"
    assert erythroid.loc[1, "gene"] == "GATA1"
    assert erythroid.loc[0, "direction"] == "up"
    assert myeloid.loc[0, "gene"] == "IRF8"
    assert myeloid.loc[1, "gene"] == "SPI1"
    assert myeloid.loc[0, "direction"] == "up"
    assert result.table["adjusted_p_value"].round(12).tolist() == [0.000738146302, 0.001079559891, 0.287864134727, 0.000738146302, 0.000738146302, 0.000738146302, 0.000738146302, 0.000738146302, 0.001079559891, 0.287864134727]


def test_differential_expression_supports_explicit_reference_and_serialization():
    dataset = _load_dataset()

    result = compute_differential_expression(dataset, groupby="lineage", reference="myeloid")

    assert set(result.table["group"]) == {"erythroid"}
    assert set(result.table["reference"]) == {"myeloid"}
    assert result.table.iloc[0]["gene"] == "KLF1"
    payload = result.to_dict()
    assert payload["groupby"] == "lineage"
    assert payload["reference"] == "myeloid"
    assert payload["table"]["columns"] == EXPECTED_COLUMNS
    assert payload["parameters"]["p_adjust"] == "benjamini-hochberg"
    json.dumps(payload, default=str)
