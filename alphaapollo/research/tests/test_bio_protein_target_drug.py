from __future__ import annotations

from alphaapollo.core.tools.bio import (
    lookup_drug_evidence,
    lookup_protein,
    lookup_target_disease_evidence,
)


def test_lookup_protein_returns_uniprot_fixture_record() -> None:
    result = lookup_protein("TP53", fixture="uniprot_tp53.json")

    assert result.provider == "fixture"
    assert result.status == "ok"
    record = result.records[0].to_dict()
    assert record["source"] == "uniprot"
    assert record["accession"] == "P04637"


def test_uniprot_fixture_preserves_protein_annotation_fields() -> None:
    result = lookup_protein("TP53", fixture="uniprot_tp53.json")

    record = result.records[0].to_dict()
    assert record["reviewed"] is True
    assert record["protein_name"] == "Cellular tumor antigen p53"
    assert record["gene_names"] == ["TP53", "P53"]
    assert record["organism"] == "Homo sapiens"
    assert "tumor suppressor" in record["function"]
    assert record["xrefs"]["Ensembl"] == ["ENSG00000141510"]
    assert record["xrefs"]["KEGG"] == ["hsa:7157"]
    assert record["citations"] == ["UniProtKB:P04637"]
    assert "fixture:uniprot_tp53.json" in record["provenance"]
    assert "normalize_uniprot_fixture:v1" in result.to_dict()["provenance"]


def test_uniprot_ambiguous_fixture_warns_on_result() -> None:
    payload = {
        "records": [
            {"accession": "P04637", "gene_names": ["TP53"]},
            {"accession": "Q96A56", "gene_names": ["TP53INP1"]},
        ]
    }

    from alphaapollo.core.tools.bio.uniprot import normalize_uniprot_fixture

    result = normalize_uniprot_fixture(payload, query="TP53", fixture_ref="inline.json")

    assert "ambiguous_identifier" in result.warnings


def test_lookup_target_disease_evidence_returns_open_targets_fixture_record() -> None:
    result = lookup_target_disease_evidence(
        "EGFR",
        "lung cancer",
        fixture="opentargets_egfr_lung_cancer.json",
    )

    assert result.provider == "fixture"
    assert result.status == "ok"
    record = result.records[0].to_dict()
    assert record["source"] == "open_targets"
    assert record["target_symbol"] == "EGFR"


def test_open_targets_fixture_preserves_association_fields() -> None:
    result = lookup_target_disease_evidence(
        "EGFR",
        "lung cancer",
        fixture="opentargets_egfr_lung_cancer.json",
    )

    record = result.records[0].to_dict()
    assert record["target_id"] == "ENSG00000146648"
    assert record["disease_id"] == "EFO_0001071"
    assert record["disease_name"] == "lung carcinoma"
    assert record["association_score"] == 0.86
    assert record["data_type_scores"]["known_drug"] == 0.92
    assert record["data_sources"] == ["chembl", "europepmc", "eva"]
    assert record["evidence_refs"] == ["OpenTargets:EGFR:EFO_0001071"]
    assert "fixture:opentargets_egfr_lung_cancer.json" in record["provenance"]


def test_open_targets_missing_disease_input_warns_but_uses_fixture() -> None:
    result = lookup_target_disease_evidence(
        "EGFR",
        fixture="opentargets_egfr_lung_cancer.json",
    )

    assert result.status == "ok"
    assert "disease_id_required" in result.warnings
    assert result.records[0].to_dict()["target_symbol"] == "EGFR"


def test_lookup_drug_evidence_returns_chembl_fixture_record() -> None:
    result = lookup_drug_evidence("gefitinib", fixture="chembl_gefitinib.json")

    assert result.provider == "fixture"
    assert result.status == "ok"
    record = result.records[0].to_dict()
    assert record["source"] == "chembl"
    assert record["chembl_id"] == "CHEMBL939"


def test_chembl_fixture_preserves_drug_mechanism_and_activity_fields() -> None:
    result = lookup_drug_evidence("gefitinib", fixture="chembl_gefitinib.json")

    record = result.records[0].to_dict()
    assert record["pref_name"] == "GEFITINIB"
    assert record["synonyms"] == ["ZD1839", "Iressa"]
    assert record["max_phase"] == 4
    assert record["targets"] == ["EGFR"]
    assert record["mechanisms"] == ["EGFR tyrosine kinase inhibitor"]
    assert record["indications"] == ["non-small cell lung carcinoma"]
    assert record["activities"][0]["assay_type"] == "B"
    assert record["activities"][0]["standard_type"] == "IC50"
    assert record["activities"][0]["standard_relation"] == "="
    assert record["activities"][0]["standard_value"] == 33.0
    assert record["activities"][0]["standard_units"] == "nM"
    assert record["activities"][0]["pchembl_value"] == 7.47
    assert "fixture:chembl_gefitinib.json" in record["provenance"]


def test_chembl_activity_records_warn_that_activity_is_not_efficacy() -> None:
    result = lookup_drug_evidence("gefitinib", fixture="chembl_gefitinib.json")

    record = result.records[0].to_dict()
    assert record["activities"]
    assert record["warnings"] == ["activity_not_efficacy"]
