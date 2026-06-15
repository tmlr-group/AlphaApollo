from __future__ import annotations

from alphaapollo.core.tools.bio import lookup_expression_dataset


def test_lookup_expression_dataset_returns_geo_fixture_record() -> None:
    result = lookup_expression_dataset("GSE12345", fixture="geo_gse_fixture.json")

    assert result.provider == "fixture"
    assert result.status == "ok"
    record = result.records[0].to_dict()
    assert record["accession"].startswith("GSE")
    assert record["accession"] == "GSE12345"


def test_geo_fixture_preserves_dataset_metadata_fields() -> None:
    result = lookup_expression_dataset("GSE12345", fixture="geo_gse_fixture.json")

    record = result.records[0].to_dict()
    assert record["record_type"] == "series"
    assert record["organism"] == "Homo sapiens"
    assert record["platforms"] == ["GPL570"]
    assert record["samples"] == ["GSM111111", "GSM111112"]
    assert record["series"] == ["GSE12345"]
    assert record["pubmed_ids"] == ["37156876"]
    assert record["download_refs"]["series_matrix"].endswith("GSE12345_series_matrix.txt.gz")
    assert "fixture:geo_gse_fixture.json" in record["provenance"]
    assert "fixture:geo_gse_fixture.json" in result.to_dict()["provenance"]


def test_geo_lookup_warns_metadata_only_not_expression_analysis() -> None:
    result = lookup_expression_dataset("GSE fixture", fixture="geo_gse_fixture.json")

    record = result.records[0].to_dict()
    assert record["warnings"] == ["metadata_only_not_expression_analysis"]


def test_unsupported_expression_source_returns_structured_error() -> None:
    result = lookup_expression_dataset("GSE12345", source="arrayexpress", fixture="geo_gse_fixture.json")

    assert result.status == "error"
    assert result.records == ()
    assert result.warnings == ("unsupported_expression_source",)
    assert result.errors == ("unsupported expression source: arrayexpress",)
