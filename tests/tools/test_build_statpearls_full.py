"""Tests for build_statpearls_full.py — StatPearls HuggingFace full index build.

All tests use mocked load_dataset calls to avoid network access.
The build_guideline_index tests call real bm25s + faiss code with tiny
in-memory datasets to verify artifact creation.

Test strategy:
  - map_statpearls_records: unit tests for field mapping and empty-text skip
  - build_guideline_index: call directly with tiny docs, verify 4 artifacts
  - build_statpearls_full: end-to-end with mocked download_statpearls
  - CLI --help: subprocess check (fast, no I/O)
"""
from __future__ import annotations

import pickle
import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_hf_records(n: int = 10) -> list[dict]:
    """Return n mock HuggingFace StatPearls records with title and text."""
    return [
        {
            "title": f"Disease Condition {i}",
            "text": f"This is clinical content about condition {i}. " * 20,
        }
        for i in range(n)
    ]


def _make_guideline_docs(n: int = 5) -> list[dict]:
    """Return n minimal mapped guideline doc dicts."""
    return [
        {
            "disease": f"Condition {i}",
            "text": f"Full clinical text about condition {i}. " * 20,
        }
        for i in range(n)
    ]


# ---------------------------------------------------------------------------
# Test 1: map_statpearls_records maps title -> disease
# ---------------------------------------------------------------------------


def test_map_statpearls_records_maps_fields():
    """map_statpearls_records must map 'title' to 'disease' key."""
    from alphaapollo.tools.medical.build_statpearls_full import map_statpearls_records

    raw = [
        {"title": "Hypertension", "text": "Blood pressure content here."},
        {"title": "Diabetes Mellitus", "text": "Glucose metabolism content."},
        {"title": "Atrial Fibrillation", "text": "Cardiac rhythm disorder content."},
    ]

    result = map_statpearls_records(raw)

    assert len(result) == 3, f"Expected 3 mapped records, got {len(result)}"
    for doc in result:
        assert "disease" in doc, f"Missing 'disease' key in {doc}"

    titles = [d["disease"] for d in result]
    assert "Hypertension" in titles
    assert "Diabetes Mellitus" in titles
    assert "Atrial Fibrillation" in titles


# ---------------------------------------------------------------------------
# Test 2: map_statpearls_records skips empty text records
# ---------------------------------------------------------------------------


def test_map_skips_empty_text():
    """map_statpearls_records must exclude records where 'text' is empty or missing."""
    from alphaapollo.tools.medical.build_statpearls_full import map_statpearls_records

    raw = [
        {"title": "Valid Article", "text": "Some clinical content here."},
        {"title": "Empty Text Article", "text": ""},           # empty string
        {"title": "Whitespace Article", "text": "   "},        # whitespace only
        {"title": "Missing Text Article"},                      # no text key at all
        {"title": "Another Valid", "text": "More valid content."},
    ]

    result = map_statpearls_records(raw)

    assert len(result) == 2, f"Expected 2 valid records, got {len(result)}"
    diseases = [d["disease"] for d in result]
    assert "Valid Article" in diseases
    assert "Another Valid" in diseases
    assert "Empty Text Article" not in diseases
    assert "Whitespace Article" not in diseases
    assert "Missing Text Article" not in diseases


# ---------------------------------------------------------------------------
# Test 3: build_guideline_index creates all 4 artifacts
# ---------------------------------------------------------------------------


def test_build_guideline_index_creates_artifacts(tmp_path):
    """build_guideline_index must create bm25s/, docs.pkl, faiss.index, embeddings_meta.pkl."""
    import bm25s  # noqa: F401  -- ensure bm25s is installed
    import faiss  # noqa: F401  -- ensure faiss is installed

    from alphaapollo.tools.medical.build_statpearls_full import build_guideline_index

    docs = _make_guideline_docs(5)

    fake_embeddings = np.random.default_rng(42).standard_normal((5, 768)).astype("float32")
    norms = np.linalg.norm(fake_embeddings, axis=1, keepdims=True)
    fake_embeddings = (fake_embeddings / norms).astype("float32")

    with patch("sentence_transformers.SentenceTransformer") as mock_st:
        mock_model = mock_st.return_value
        mock_model.encode.return_value = fake_embeddings

        build_guideline_index(docs, tmp_path, batch_size=4)

    # All 4 artifacts must exist
    assert (tmp_path / "bm25s").is_dir(), "bm25s/ subdir missing"
    assert (tmp_path / "docs.pkl").exists(), "docs.pkl missing"
    assert (tmp_path / "faiss.index").exists(), "faiss.index missing"
    assert (tmp_path / "embeddings_meta.pkl").exists(), "embeddings_meta.pkl missing"

    # docs.pkl must contain 5 dicts with 'disease' key
    loaded_docs = pickle.load(open(tmp_path / "docs.pkl", "rb"))
    assert len(loaded_docs) == 5, f"Expected 5 docs, got {len(loaded_docs)}"
    for doc in loaded_docs:
        assert "disease" in doc, f"Missing key 'disease' in doc {doc}"

    # embeddings_meta.pkl must contain the model name
    meta = pickle.load(open(tmp_path / "embeddings_meta.pkl", "rb"))
    assert "model_name" in meta
    assert meta["model_name"] == "NeuML/pubmedbert-base-embeddings"


# ---------------------------------------------------------------------------
# Test 4: build_statpearls_full end-to-end — guideline_search_full/ created
# ---------------------------------------------------------------------------


def test_build_statpearls_full_end_to_end(tmp_path):
    """build_statpearls_full must create guideline_search_full/ with all 4 artifacts."""
    import bm25s  # noqa: F401
    import faiss  # noqa: F401

    from alphaapollo.tools.medical.build_statpearls_full import build_statpearls_full

    n_docs = 10
    raw_records = _make_hf_records(n_docs)

    fake_embeddings = np.random.default_rng(42).standard_normal((n_docs, 768)).astype("float32")
    norms = np.linalg.norm(fake_embeddings, axis=1, keepdims=True)
    fake_embeddings = (fake_embeddings / norms).astype("float32")

    with (
        patch(
            "alphaapollo.tools.medical.build_statpearls_full.download_statpearls",
            return_value=raw_records,
        ),
        patch("sentence_transformers.SentenceTransformer") as mock_st,
    ):
        mock_model = mock_st.return_value
        mock_model.encode.return_value = fake_embeddings

        build_statpearls_full(output_dir=str(tmp_path), batch_size=4)

    out = tmp_path / "guideline_search_full"
    assert out.is_dir(), "guideline_search_full/ directory not created"
    assert (out / "bm25s").is_dir(), "bm25s/ subdir missing"
    assert (out / "docs.pkl").exists(), "docs.pkl missing"
    assert (out / "faiss.index").exists(), "faiss.index missing"
    assert (out / "embeddings_meta.pkl").exists(), "embeddings_meta.pkl missing"

    # Verify docs.pkl content
    loaded_docs = pickle.load(open(out / "docs.pkl", "rb"))
    assert len(loaded_docs) == n_docs, f"Expected {n_docs} docs, got {len(loaded_docs)}"


# ---------------------------------------------------------------------------
# Test 5: CLI --help exits 0
# ---------------------------------------------------------------------------


def test_cli_help():
    """Running build_statpearls_full with --help must exit 0 and mention --output_dir."""
    result = subprocess.run(
        [sys.executable, "-m", "alphaapollo.tools.medical.build_statpearls_full", "--help"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, (
        f"--help exited {result.returncode}:\n{result.stderr}"
    )
    assert "--output_dir" in result.stdout, (
        f"--output_dir not in help output:\n{result.stdout}"
    )
