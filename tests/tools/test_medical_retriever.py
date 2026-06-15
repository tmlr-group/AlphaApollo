"""Tests for TOOL-01 (med_search) and TOOL-03 (guideline_search).

These tests import from alphaapollo.core.tools.medical.retriever — a module
that does NOT exist yet. All tests will fail with ImportError until
02-PLAN-02 (med_search) and 02-PLAN-04 (guideline_search) implement it.
That is intentional — this is the TDD contract.

NOTE: Imports are lazy (inside test functions) because importing alphaapollo.core
at module level triggers ensure_verl_alias() which requires 'ray' (not installed
in the test environment). Lazy imports keep pytest collection working while still
failing with ImportError when the medical module is missing.
"""
import pytest


# ---------------------------------------------------------------------------
# TOOL-01: MedLit Retriever (med_search)
# ---------------------------------------------------------------------------

def test_med_search_returns_results(built_index_path):
    """med_search query returns a non-empty list of result dicts."""
    from alphaapollo.core.tools.medical.retriever import MedicalRetriever
    retriever = MedicalRetriever(built_index_path)
    results = retriever.query("myocardial infarction treatment", top_k=5)
    assert isinstance(results, list)
    assert len(results) >= 1


def test_med_search_result_has_title_and_abstract(built_index_path):
    """Each result dict contains 'title' and 'abstract' keys."""
    from alphaapollo.core.tools.medical.retriever import MedicalRetriever
    retriever = MedicalRetriever(built_index_path)
    results = retriever.query("myocardial infarction treatment", top_k=5)
    for r in results:
        assert "title" in r, f"Missing 'title' in result: {r}"
        assert "abstract" in r, f"Missing 'abstract' in result: {r}"


def test_med_search_respects_top_k(built_index_path):
    """query() returns at most top_k results."""
    from alphaapollo.core.tools.medical.retriever import MedicalRetriever
    retriever = MedicalRetriever(built_index_path)
    results = retriever.query("treatment", top_k=2)
    assert len(results) <= 2


def test_med_search_empty_query_raises_or_returns_empty(built_index_path):
    """query('') returns empty list or raises ValueError — must not crash ungracefully."""
    from alphaapollo.core.tools.medical.retriever import MedicalRetriever
    retriever = MedicalRetriever(built_index_path)
    try:
        results = retriever.query("", top_k=5)
        assert isinstance(results, list)
    except ValueError:
        pass  # explicit ValueError for empty query is also acceptable


# ---------------------------------------------------------------------------
# TOOL-03: Guideline Retriever (guideline_search)
# Uses same MedicalRetriever class with different corpus.
# ---------------------------------------------------------------------------

def test_guideline_search_returns_results(built_index_path):
    """guideline_search query returns a non-empty list of result dicts."""
    from alphaapollo.core.tools.medical.retriever import MedicalRetriever
    retriever = MedicalRetriever(built_index_path)
    results = retriever.query("hypertension diagnosis", top_k=5)
    assert isinstance(results, list)
    assert len(results) >= 1


def test_guideline_search_result_has_expected_fields(built_index_path):
    """Each result dict contains at least one text field (title or disease or text)."""
    from alphaapollo.core.tools.medical.retriever import MedicalRetriever
    retriever = MedicalRetriever(built_index_path)
    results = retriever.query("hypertension diagnosis", top_k=5)
    for r in results:
        has_text = any(k in r for k in ("title", "disease", "text", "criteria", "treatment"))
        assert has_text, f"Result missing text fields: {r}"


def test_med_search_ivfpq_loads_and_queries(built_ivfpq_index_path):
    """MedicalRetriever loads IndexIVFPQ index and returns results."""
    from alphaapollo.core.tools.medical.retriever import MedicalRetriever
    retriever = MedicalRetriever(built_ivfpq_index_path)
    results = retriever.query("myocardial infarction treatment", top_k=3)
    assert isinstance(results, list)
    assert len(results) >= 1
