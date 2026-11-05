"""Prepared-data contracts resolve directly in the independently installed provider."""

import importlib

import pytest


@pytest.mark.parametrize(
    "module",
    [
        "csv_records",
        "prepare_deep_search",
        "prepare_deep_research",
        "prepare_deep_research_datasets",
        "math.task",
        "math.ale_bench",
        "math.algotune",
        "math.prepare",
        "math.horizon_math.problem",
        "math.horizon_math.qualification",
    ],
)
def test_prepared_data_has_one_provider_owner(module):
    owner = importlib.import_module(f"alphadiana.data_preprocess.{module}")
    assert owner.__file__ is not None
    assert owner.__name__.startswith("alphadiana.")
