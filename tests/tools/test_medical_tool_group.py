"""Tests for TOOL-04 (MedicalToolGroup dispatch) and TOOL-05 (ablation enable flags).

Imports MedicalToolGroup — does not exist yet. All tests fail with ImportError
until 02-PLAN-05 implements the wrapper.

NOTE: Imports are lazy (inside test functions and fixtures) because importing
alphaapollo.core at module level triggers ensure_verl_alias() which requires
'ray' (not installed in the test environment). Lazy imports keep pytest
collection working while still failing with ImportError when the medical
module is missing.
"""
import pytest


@pytest.fixture
def full_tool_group(sample_drugbank_dict, sample_alias_json, built_index_path, tmp_path):
    """MedicalToolGroup with all three tools enabled, using in-memory sample data."""
    import json
    from alphaapollo.core.tools.medical.medical_tools import MedicalToolGroup
    drug_path = tmp_path / "sample_drugbank.json"
    drug_path.write_text(json.dumps(sample_drugbank_dict))
    return MedicalToolGroup(
        tool_config={
            "enable_med_search": True,
            "enable_drug_kb": True,
            "enable_guideline_search": True,
            "med_search_index_path": built_index_path,
            "guideline_search_index_path": built_index_path,
            "drug_kb_path": str(drug_path),
            "alias_table_path": sample_alias_json,
        }
    )


# ---------------------------------------------------------------------------
# TOOL-04: MedicalToolGroup dispatch via independent tags
# ---------------------------------------------------------------------------

def test_tool_names_registered(full_tool_group):
    """get_tool_names() returns all three tool names."""
    names = full_tool_group.get_tool_names()
    assert "med_search" in names
    assert "drug_kb" in names
    assert "guideline_search" in names


def test_tool_group_dispatch_med_search(full_tool_group):
    """execute_tool('med_search', {'query': '...'}) returns dict with text_result and score."""
    result = full_tool_group.execute_tool("med_search", {"query": "myocardial infarction"})
    assert "text_result" in result
    assert "score" in result
    assert isinstance(result["text_result"], str)


def test_tool_group_dispatch_drug_kb(full_tool_group):
    """execute_tool('drug_kb', {'query': 'warfarin'}) returns dict with text_result and score."""
    result = full_tool_group.execute_tool("drug_kb", {"query": "warfarin"})
    assert "text_result" in result
    assert "score" in result


def test_tool_group_dispatch_guideline_search(full_tool_group):
    """execute_tool('guideline_search', {'query': 'hypertension'}) returns non-empty result."""
    result = full_tool_group.execute_tool("guideline_search", {"query": "hypertension"})
    assert "text_result" in result
    assert "score" in result
    assert isinstance(result["text_result"], str)


def test_tool_group_name(full_tool_group):
    """MedicalToolGroup.get_name() returns 'MedicalToolGroup'."""
    assert full_tool_group.get_name() == "MedicalToolGroup"


# ---------------------------------------------------------------------------
# TOOL-05: Per-tool ablation (enable/disable single tool)
# ---------------------------------------------------------------------------

def test_disable_med_search_only(sample_drugbank_dict, sample_alias_json, built_index_path, tmp_path):
    """Disabling enable_med_search=False makes med_search return disabled message; drug_kb still works."""
    import json
    from alphaapollo.core.tools.medical.medical_tools import MedicalToolGroup
    drug_path = tmp_path / "sample_drugbank.json"
    drug_path.write_text(json.dumps(sample_drugbank_dict))
    group = MedicalToolGroup(
        tool_config={
            "enable_med_search": False,
            "enable_drug_kb": True,
            "enable_guideline_search": True,
            "guideline_search_index_path": built_index_path,
            "drug_kb_path": str(drug_path),
            "alias_table_path": sample_alias_json,
        }
    )
    disabled_result = group.execute_tool("med_search", {"query": "test"})
    assert disabled_result["score"] == 0
    assert "not enabled" in disabled_result["text_result"].lower() or "disabled" in disabled_result["text_result"].lower()

    # drug_kb must still work
    drug_result = group.execute_tool("drug_kb", {"query": "warfarin"})
    assert drug_result["score"] == 1


def test_disable_drug_kb_only(sample_drugbank_dict, sample_alias_json, built_index_path, tmp_path):
    """Disabling enable_drug_kb=False makes drug_kb return disabled message; med_search still works."""
    import json
    from alphaapollo.core.tools.medical.medical_tools import MedicalToolGroup
    drug_path = tmp_path / "sample_drugbank.json"
    drug_path.write_text(json.dumps(sample_drugbank_dict))
    group = MedicalToolGroup(
        tool_config={
            "enable_med_search": True,
            "enable_drug_kb": False,
            "enable_guideline_search": False,
            "med_search_index_path": built_index_path,
            "drug_kb_path": str(drug_path),
            "alias_table_path": sample_alias_json,
        }
    )
    disabled_result = group.execute_tool("drug_kb", {"query": "warfarin"})
    assert disabled_result["score"] == 0

    med_result = group.execute_tool("med_search", {"query": "myocardial infarction"})
    assert med_result["score"] == 1


def test_disable_guideline_search_only(sample_drugbank_dict, sample_alias_json, built_index_path, tmp_path):
    """Disabling enable_guideline_search=False makes guideline_search return disabled message."""
    import json
    from alphaapollo.core.tools.medical.medical_tools import MedicalToolGroup
    drug_path = tmp_path / "sample_drugbank.json"
    drug_path.write_text(json.dumps(sample_drugbank_dict))
    group = MedicalToolGroup(
        tool_config={
            "enable_med_search": False,
            "enable_drug_kb": False,
            "enable_guideline_search": False,
            "drug_kb_path": str(drug_path),
            "alias_table_path": sample_alias_json,
        }
    )
    result = group.execute_tool("guideline_search", {"query": "hypertension"})
    assert result["score"] == 0


# ---------------------------------------------------------------------------
# Phase 12-04: _full index path support + drug_kb retriever mode
# ---------------------------------------------------------------------------

def test_med_search_uses_full_path_when_set(built_index_path, tmp_path):
    """med_search_index_path_full overrides med_search_index_path when set."""
    import json
    from alphaapollo.core.tools.medical.medical_tools import MedicalToolGroup

    # Use built_index_path as the "full" path (same index, but tests path selection)
    group = MedicalToolGroup(
        tool_config={
            "enable_med_search": True,
            "enable_drug_kb": False,
            "enable_guideline_search": False,
            # _full key should take precedence over default path
            "med_search_index_path": "/nonexistent/path/that/should/not/be/used",
            "med_search_index_path_full": built_index_path,
        }
    )
    # If _full path was used, the retriever should be loaded and work
    result = group.execute_tool("med_search", {"query": "myocardial infarction"})
    assert result["score"] == 1
    assert "text_result" in result
    assert isinstance(result["text_result"], str)


def test_drug_kb_with_retriever_mode(built_index_path, tmp_path):
    """drug_kb uses MedicalRetriever (not flat JSON) when drug_kb_index_path_full is set."""
    from alphaapollo.core.tools.medical.medical_tools import MedicalToolGroup

    # Use the built_index_path (PubMed-style docs) as a stand-in drug index.
    # The key test: drug_kb must use MedicalRetriever.query() and return score=1.
    group = MedicalToolGroup(
        tool_config={
            "enable_med_search": False,
            "enable_drug_kb": True,
            "enable_guideline_search": False,
            "drug_kb_index_path_full": built_index_path,
        }
    )
    # _drug_retriever must be set (not None) when full path is provided
    assert group._drug_retriever is not None
    # _drug_db must be None (retriever mode, not flat JSON)
    assert group._drug_db is None

    # Query should return results via retriever
    result = group.execute_tool("drug_kb", {"query": "warfarin anticoagulation"})
    assert "text_result" in result
    assert result["score"] == 1
