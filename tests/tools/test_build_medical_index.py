"""Tests for TOOL-06: build_medical_index.py CLI script.

Tests the index-building logic directly (not via subprocess) to avoid
environment/PATH issues. The build function is imported from the script module.

Index format (v2.0): bm25s + NeuML/pubmedbert-base-embeddings
  - bm25s/              — bm25s serialized index (mmap-compatible)
  - docs.pkl            — List[Dict] document store (replaces bm25_corpus.pkl)
  - faiss.index         — FAISS IndexFlatIP
  - embeddings_meta.pkl — {"model_name": str}
"""
import pytest
import json
from pathlib import Path


def test_build_creates_index_files(tmp_path, sample_pubmed_records):
    """build_index creates bm25s/, docs.pkl, faiss.index, embeddings_meta.pkl in output_dir/med_search/."""
    from alphaapollo.tools.medical.build_medical_index import build_index

    data_path = tmp_path / "sample_pubmed.jsonl"
    with open(data_path, "w") as f:
        for r in sample_pubmed_records:
            f.write(json.dumps(r) + "\n")

    build_index(tool="med_search", data_path=str(data_path), output_dir=str(tmp_path))

    out = tmp_path / "med_search"
    assert (out / "bm25s").is_dir(), "bm25s/ subdir not created"
    assert (out / "docs.pkl").exists(), "docs.pkl not created"
    assert (out / "faiss.index").exists(), "faiss.index not created"
    assert (out / "embeddings_meta.pkl").exists(), "embeddings_meta.pkl not created"
    # Old format must NOT exist
    assert not (out / "bm25_corpus.pkl").exists(), "bm25_corpus.pkl should not be created (old format)"


def test_built_index_queryable(tmp_path, sample_pubmed_records):
    """Index built by build_index is immediately queryable by MedicalRetriever."""
    from alphaapollo.tools.medical.build_medical_index import build_index
    from alphaapollo.core.tools.medical.retriever import MedicalRetriever

    data_path = tmp_path / "sample_pubmed.jsonl"
    with open(data_path, "w") as f:
        for r in sample_pubmed_records:
            f.write(json.dumps(r) + "\n")

    build_index(tool="med_search", data_path=str(data_path), output_dir=str(tmp_path))

    retriever = MedicalRetriever(str(tmp_path / "med_search"))
    results = retriever.query("myocardial infarction", top_k=3)
    assert isinstance(results, list)
    assert len(results) >= 1


def test_build_guideline_search_index(tmp_path, sample_statpearls_records):
    """build_index works for guideline_search tool with StatPearls records."""
    from alphaapollo.tools.medical.build_medical_index import build_index

    data_path = tmp_path / "sample_statpearls.jsonl"
    with open(data_path, "w") as f:
        for r in sample_statpearls_records:
            f.write(json.dumps(r) + "\n")

    build_index(tool="guideline_search", data_path=str(data_path), output_dir=str(tmp_path))

    out = tmp_path / "guideline_search"
    assert (out / "bm25s").is_dir(), "bm25s/ subdir not created"
    assert (out / "docs.pkl").exists(), "docs.pkl not created"
    assert (out / "faiss.index").exists(), "faiss.index not created"
    # Old format must NOT exist
    assert not (out / "bm25_corpus.pkl").exists(), "bm25_corpus.pkl should not be created (old format)"
