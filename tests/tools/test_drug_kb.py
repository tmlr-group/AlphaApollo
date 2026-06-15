"""Tests for TOOL-02: Drug KB tool.

Imports from alphaapollo.core.tools.medical.medical_tools — does not exist yet.
All tests fail with ImportError until 02-PLAN-03 implements drug_kb functionality.

NOTE: Imports are lazy (inside test functions and fixtures) because importing
alphaapollo.core at module level triggers ensure_verl_alias() which requires
'ray' (not installed in the test environment). Lazy imports keep pytest
collection working while still failing with ImportError when the medical
module is missing.
"""
import pytest
import json


@pytest.fixture
def drug_kb_group(sample_drugbank_dict, sample_alias_json, tmp_path):
    """MedicalToolGroup with only drug_kb enabled, using in-memory sample data."""
    from alphaapollo.core.tools.medical.medical_tools import MedicalToolGroup
    drug_path = tmp_path / "sample_drugbank.json"
    drug_path.write_text(json.dumps(sample_drugbank_dict))
    return MedicalToolGroup(
        tool_config={
            "enable_med_search": False,
            "enable_guideline_search": False,
            "enable_drug_kb": True,
            "drug_kb_path": str(drug_path),
            "alias_table_path": sample_alias_json,
        }
    )


def test_drug_kb_warfarin_fields(drug_kb_group):
    """drug_kb('warfarin') returns text containing interactions, indications, contraindications."""
    result = drug_kb_group.execute_tool("drug_kb", {"query": "warfarin"})
    text = result["text_result"].lower()
    assert "interactions" in text, f"Missing 'interactions' in: {result['text_result']}"
    assert "indications" in text, f"Missing 'indications' in: {result['text_result']}"
    assert "contraindications" in text, f"Missing 'contraindications' in: {result['text_result']}"


def test_drug_kb_warfarin_score(drug_kb_group):
    """drug_kb('warfarin') returns score=1 for a known drug."""
    result = drug_kb_group.execute_tool("drug_kb", {"query": "warfarin"})
    assert result["score"] == 1


def test_drug_kb_unknown_brand_name(drug_kb_group):
    """drug_kb('Coumadin') returns score=0 — alias lookup removed (DATA-06 deferred to v2).

    drug_kb does exact + title-case matching only. Brand names not in the DB
    return 'not found'. Alias resolution to warfarin was intentionally removed
    by quick task 260320-lyy (MedicalAliasTable removed from runtime framework).
    """
    result = drug_kb_group.execute_tool("drug_kb", {"query": "Coumadin"})
    assert result["score"] == 0
    assert "not found" in result["text_result"].lower() or "coumadin" in result["text_result"].lower()


def test_drug_kb_unknown_drug(drug_kb_group):
    """drug_kb('unknown_xyz_drug') returns informational 'not found' message, score=0."""
    result = drug_kb_group.execute_tool("drug_kb", {"query": "unknown_xyz_drug_12345"})
    assert result["score"] == 0
    assert "not found" in result["text_result"].lower() or "unknown" in result["text_result"].lower()


def test_drug_kb_empty_query(drug_kb_group):
    """drug_kb('') returns graceful failure, score=0."""
    result = drug_kb_group.execute_tool("drug_kb", {"query": ""})
    assert result["score"] == 0
    assert isinstance(result["text_result"], str)
    assert len(result["text_result"]) > 0
