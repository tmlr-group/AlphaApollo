"""Regression tests for provider-neutral biology evidence contracts."""
from __future__ import annotations

import json

from alphaapollo.core.tools.bio import (
    BiologyEvidenceResult,
    DrugEvidenceRecord,
    LiteratureEvidenceRecord,
    ProteinEvidenceRecord,
)


def test_literature_record_serializes_source_ids_and_audit_fields() -> None:
    record = LiteratureEvidenceRecord(
        source="pubmed",
        pmid="123",
        title="EGFR resistance",
        provenance=("fixture:pubmed_egfr_resistance.json",),
        warnings=("offline_fixture",),
    )

    payload = record.to_dict()

    assert payload["source"] == "pubmed"
    assert payload["pmid"] == "123"
    assert payload["title"] == "EGFR resistance"
    assert payload["provenance"] == ["fixture:pubmed_egfr_resistance.json"]
    assert payload["warnings"] == ["offline_fixture"]


def test_biology_result_serializes_nested_protein_record() -> None:
    result = BiologyEvidenceResult(
        query="TP53",
        provider="fixture",
        records=(
            ProteinEvidenceRecord(
                source="uniprot",
                accession="P04637",
                protein_name="Cellular tumor antigen p53",
            ),
        ),
    )

    assert result.to_dict()["records"][0]["accession"] == "P04637"


def test_tuple_fields_and_nested_mappings_are_json_safe() -> None:
    result = BiologyEvidenceResult(
        query="gefitinib",
        records=(
            DrugEvidenceRecord(
                source="chembl",
                chembl_id="CHEMBL939",
                synonyms=("ZD1839", "Iressa"),
                activities=(
                    {
                        "target": "EGFR",
                        "values": ({"metric": "pchembl", "value": 7.2},),
                    },
                ),
                provenance=("fixture:chembl_gefitinib.json",),
            ),
        ),
        provenance=("phase5",),
        warnings=("fixture_only",),
    )

    payload = result.to_dict()

    assert payload["records"][0]["synonyms"] == ["ZD1839", "Iressa"]
    assert payload["records"][0]["activities"][0]["values"][0]["metric"] == "pchembl"
    assert payload["provenance"] == ["phase5"]
    assert payload["warnings"] == ["fixture_only"]
    json.dumps(payload)
