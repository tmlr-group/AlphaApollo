"""Legacy imports preserve exact canonical SDK class/function identity."""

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
def test_legacy_module_is_the_same_canonical_provider(module):
    legacy = importlib.import_module(f"alphaapollo.data_preprocess.{module}")
    owner = importlib.import_module(f"alphadiana.data_preprocess.{module}")
    assert legacy is owner
    assert owner.__name__.startswith("alphadiana.")
