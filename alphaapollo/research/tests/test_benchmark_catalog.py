"""Regression tests for the canonical AlphaApollo benchmark catalog."""
from __future__ import annotations

import json
from pathlib import Path

from alphaapollo.core.tools.kegg import KEGG_PHASE1_CASES


def test_benchmark_catalog_contains_exactly_t01_through_t20():
    from alphaapollo.core.tools.benchmarks import ALPHAAPOLLO_BENCHMARK_CASES, benchmark_case_ids

    expected_ids = tuple(f"T{index:02d}" for index in range(1, 21))

    assert benchmark_case_ids() == expected_ids
    assert tuple(case.case_id for case in ALPHAAPOLLO_BENCHMARK_CASES) == expected_ids
    assert len(ALPHAAPOLLO_BENCHMARK_CASES) == 20
    assert len(set(benchmark_case_ids())) == 20


def test_benchmark_catalog_cases_have_requirements_grading_and_support_metadata():
    from alphaapollo.core.tools.benchmarks import ALPHAAPOLLO_BENCHMARK_CASES

    valid_support_levels = {"supported", "fixture_proxy", "support_boundary"}
    valid_grading_modes = {"pass_fail", "graded", "smoke", "not_supported"}

    for case in ALPHAAPOLLO_BENCHMARK_CASES:
        assert {"BENCH-01", "BENCH-02"}.issubset(case.requirements)
        assert case.support_level in valid_support_levels
        assert case.grading in valid_grading_modes
        assert case.fixtures
        assert all(fixture.startswith("alphaapollo/research/tests/fixtures/benchmarks/") for fixture in case.fixtures)


def test_benchmark_catalog_fixtures_exist_on_disk():
    from alphaapollo.core.tools.benchmarks import ALPHAAPOLLO_BENCHMARK_CASES

    for case in ALPHAAPOLLO_BENCHMARK_CASES:
        for fixture in case.fixtures:
            assert Path(fixture).exists(), f"{case.case_id} fixture missing: {fixture}"


def test_t01_through_t08_remain_compatible_with_phase1_kegg_catalog():
    from alphaapollo.core.tools.benchmarks import ALPHAAPOLLO_BENCHMARK_CASES

    phase6_by_id = {case.case_id: case for case in ALPHAAPOLLO_BENCHMARK_CASES[:8]}

    for kegg_case in KEGG_PHASE1_CASES:
        benchmark_case = phase6_by_id[kegg_case.case_id]
        assert benchmark_case.title == kegg_case.title
        assert benchmark_case.provenance
        assert f"kegg_phase1:{kegg_case.operation}" in benchmark_case.provenance
        assert benchmark_case.inputs["kegg_operation"] == kegg_case.operation
        assert benchmark_case.inputs["kegg_args"] == list(kegg_case.args)


def test_benchmark_catalog_serializes_to_json_safe_payload():
    from alphaapollo.core.tools.benchmarks import ALPHAAPOLLO_BENCHMARK_CASES, get_benchmark_case

    payload = [case.to_dict() for case in ALPHAAPOLLO_BENCHMARK_CASES]
    encoded = json.dumps(payload, sort_keys=True)

    assert '"case_id": "T01"' in encoded
    assert '"case_id": "T20"' in encoded
    assert get_benchmark_case("T20").case_id == "T20"
