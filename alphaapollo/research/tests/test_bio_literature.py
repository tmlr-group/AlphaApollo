from __future__ import annotations

from alphaapollo.core.tools.bio import search_literature


def test_search_literature_returns_pubmed_fixture_record() -> None:
    result = search_literature("EGFR resistance", fixture="pubmed_egfr_resistance.json")

    assert result.provider == "fixture"
    assert result.status == "ok"
    record = result.records[0].to_dict()
    assert record["source"] == "pubmed"
    assert record["pmid"] == "37156876"


def test_pubmed_fixture_preserves_ids_links_raw_ref_and_provenance() -> None:
    result = search_literature("EGFR resistance", fixture="pubmed_egfr_resistance.json")

    record = result.records[0].to_dict()
    assert record["pmid"] == "37156876"
    assert record["pmcid"] == "PMC10173735"
    assert record["doi"] == "10.1186/s13045-023-01441-5"
    assert record["mesh_terms"] == ["Carcinoma, Non-Small-Cell Lung", "Drug Resistance, Neoplasm"]
    assert record["links"]["pubmed"].endswith("/37156876/")
    assert record["links"]["pmc"].endswith("/PMC10173735/")
    assert record["raw_ref"] == "pubmed_egfr_resistance.json#records[0]"
    assert "fixture:pubmed_egfr_resistance.json" in record["provenance"]
    assert "fixture:pubmed_egfr_resistance.json" in result.to_dict()["provenance"]


def test_empty_literature_fixture_returns_empty_result_warning() -> None:
    result = search_literature("no matches", fixture="empty_result.json")

    assert result.status == "empty"
    assert result.records == ()
    assert result.warnings == ("empty_result",)


def test_pmc_fixture_normalizes_id_converter_records() -> None:
    result = search_literature("EGFR resistance", source="pmc", fixture="pmc_idconv_egfr.json")

    record = result.records[0].to_dict()
    assert result.status == "ok"
    assert record["source"] == "pmc"
    assert record["pmid"] == "37156876"
    assert record["pmcid"] == "PMC10173735"
    assert record["doi"] == "10.1186/s13045-023-01441-5"


def test_live_literature_provider_is_disabled_without_network() -> None:
    result = search_literature("EGFR resistance", provider="live")

    assert result.status == "skipped"
    assert result.records == ()
    assert result.provider == "live"
    assert result.warnings == ("live_provider_disabled",)
    assert result.errors == ()
