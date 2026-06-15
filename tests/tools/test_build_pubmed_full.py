"""Tests for build_pubmed_full.py — PubMed full index build pipeline.

All tests use mocked FTP downloads and in-process data to avoid network
access, GPU, or multi-hour encoding. Encoding tests that require a live
SentenceTransformer call are gated with pytest.importorskip.

Test strategy:
  - parse_pubmed_xmls: mock pubmed_parser to return controlled fixture data
  - build_bm25s_index: call directly with tiny docs, verify bm25s/ subdir
  - build_faiss_ivfpq: call with random 768-dim vectors, verify ntotal
  - build_pubmed_full: mock download + parse steps, verify 4 artifacts
  - CLI: subprocess --help check (fast, no I/O)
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


def _make_docs(n: int = 5) -> list[dict]:
    """Return n minimal doc dicts with non-empty abstracts."""
    return [
        {
            "pmid": str(10000000 + i),
            "title": f"Title {i}",
            "abstract": f"Abstract text for document {i}. Medical content here.",
        }
        for i in range(n)
    ]


def _random_embeddings(n: int = 20, dim: int = 768) -> np.ndarray:
    """Return L2-normalised float32 random embeddings of shape (n, dim)."""
    rng = np.random.default_rng(42)
    emb = rng.standard_normal((n, dim)).astype(np.float32)
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return (emb / norms).astype(np.float32)


# ---------------------------------------------------------------------------
# Test 1: parse_pubmed_xmls skips empty abstracts
# ---------------------------------------------------------------------------


def test_parse_skips_empty_abstracts(tmp_path):
    """parse_pubmed_xmls must exclude records whose abstract is empty or whitespace."""
    from alphaapollo.tools.medical.build_pubmed_full import parse_pubmed_xmls

    # Create a dummy xml.gz path (content doesn't matter — we mock the parser)
    dummy_xml = tmp_path / "pubmed_dummy.xml.gz"
    dummy_xml.write_bytes(b"dummy")

    mock_articles = [
        {"pmid": "1", "title": "T1", "abstract": "Real abstract text."},
        {"pmid": "2", "title": "T2", "abstract": ""},          # empty string
        {"pmid": "3", "title": "T3", "abstract": "   "},       # whitespace only
        {"pmid": "4", "title": "T4", "abstract": None},        # None (coerced to "")
        {"pmid": "5", "title": "T5", "abstract": "Another valid abstract."},
    ]

    # pubmed_parser is imported lazily inside parse_pubmed_xmls(), so we
    # inject it via sys.modules before the call.
    mock_pp = MagicMock()
    mock_pp.parse_medline_xml.return_value = mock_articles
    with patch.dict(sys.modules, {"pubmed_parser": mock_pp}):
        docs = parse_pubmed_xmls([str(dummy_xml)])

    # Only records with non-empty abstracts should survive
    pmids = {d["pmid"] for d in docs}
    assert "1" in pmids, "Valid abstract pmid=1 must be kept"
    assert "5" in pmids, "Valid abstract pmid=5 must be kept"
    assert "2" not in pmids, "Empty abstract pmid=2 must be skipped"
    assert "3" not in pmids, "Whitespace abstract pmid=3 must be skipped"
    assert "4" not in pmids, "None abstract pmid=4 must be skipped"
    assert len(docs) == 2, f"Expected 2 kept docs, got {len(docs)}"


# ---------------------------------------------------------------------------
# Test 2: build_bm25s_index creates bm25s/ subdir and is loadable
# ---------------------------------------------------------------------------


def test_build_bm25s_creates_subdir(tmp_path):
    """build_bm25s_index must create tmp_path/bm25s/ and the index must be loadable."""
    import bm25s  # bm25s required for this test

    from alphaapollo.tools.medical.build_pubmed_full import build_bm25s_index

    docs = _make_docs(5)
    build_bm25s_index(docs, tmp_path)

    bm25s_dir = tmp_path / "bm25s"
    assert bm25s_dir.is_dir(), f"bm25s/ subdir not created in {tmp_path}"

    # Must be loadable with mmap=True (the runtime usage pattern)
    retriever = bm25s.BM25.load(str(bm25s_dir), mmap=True)
    assert retriever is not None, "bm25s.BM25.load returned None"


# ---------------------------------------------------------------------------
# Test 3: build_faiss_ivfpq creates a loadable IndexIVFPQ
# ---------------------------------------------------------------------------


def test_build_faiss_ivfpq_creates_index(tmp_path):
    """build_faiss_ivfpq must write faiss.index with correct ntotal."""
    import faiss

    from alphaapollo.tools.medical.build_pubmed_full import build_faiss_ivfpq

    # IndexIVFPQ with nbits=8 (PQ_NBITS) requires at least 2^8=256 training
    # points per sub-quantizer. Use 300 vectors so training succeeds.
    n = 300
    embeddings = _random_embeddings(n=n, dim=768)

    # nlist=2 so training centroid count is well below n
    build_faiss_ivfpq(embeddings, tmp_path, nlist=2, pq_m=64)

    index_path = tmp_path / "faiss.index"
    assert index_path.exists(), "faiss.index was not created"

    loaded = faiss.read_index(str(index_path))
    assert loaded.ntotal == n, f"Expected ntotal={n}, got {loaded.ntotal}"


# ---------------------------------------------------------------------------
# Test 4: build_pubmed_full end-to-end — all 4 artifacts created
# ---------------------------------------------------------------------------


def test_build_pubmed_full_end_to_end(tmp_path):
    """build_pubmed_full must create all 4 artifacts under tmp_path/med_search_full/."""
    import bm25s
    import faiss

    from alphaapollo.tools.medical.build_pubmed_full import build_pubmed_full

    # IndexIVFPQ with nbits=8 requires >= 256 training vectors; use 300 docs.
    n_docs = 300
    docs = _make_docs(n_docs)

    # Mock download (returns empty list — no FTP call) and parse (returns our docs)
    with (
        patch(
            "alphaapollo.tools.medical.build_pubmed_full.download_pubmed_xmls",
            return_value=[],
        ) as _mock_dl,
        patch(
            "alphaapollo.tools.medical.build_pubmed_full.parse_pubmed_xmls",
            return_value=docs,
        ) as _mock_parse,
        patch(
            "alphaapollo.tools.medical.build_pubmed_full.encode_embeddings",
            return_value=_random_embeddings(n=n_docs, dim=768),
        ) as _mock_enc,
    ):
        build_pubmed_full(
            output_dir=str(tmp_path),
            ftp_cache_dir=str(tmp_path / "ftp_cache"),
            batch_size=4,
            nlist=2,   # small nlist so IndexIVFPQ can train on n_docs
            pq_m=64,
        )

    out = tmp_path / "med_search_full"

    # All 4 artifacts must exist
    assert (out / "bm25s").is_dir(), "bm25s/ subdir missing"
    assert (out / "docs.pkl").exists(), "docs.pkl missing"
    assert (out / "faiss.index").exists(), "faiss.index missing"
    assert (out / "embeddings_meta.pkl").exists(), "embeddings_meta.pkl missing"

    # docs.pkl must deserialize to our n_docs docs
    loaded_docs = pickle.load(open(out / "docs.pkl", "rb"))
    assert len(loaded_docs) == n_docs, f"Expected {n_docs} docs, got {len(loaded_docs)}"

    # embeddings_meta.pkl must contain the model name
    meta = pickle.load(open(out / "embeddings_meta.pkl", "rb"))
    assert meta.get("model_name") == "NeuML/pubmedbert-base-embeddings"

    # faiss.index must be loadable
    loaded_index = faiss.read_index(str(out / "faiss.index"))
    assert loaded_index.ntotal == n_docs


# ---------------------------------------------------------------------------
# Test 5: CLI --help exits 0 and mentions --output_dir
# ---------------------------------------------------------------------------


def test_cli_help():
    """Running build_pubmed_full with --help must exit 0 and print --output_dir."""
    result = subprocess.run(
        [sys.executable, "-m", "alphaapollo.tools.medical.build_pubmed_full", "--help"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, (
        f"--help exited {result.returncode}:\n{result.stderr}"
    )
    assert "--output_dir" in result.stdout, (
        f"--output_dir not in help output:\n{result.stdout}"
    )
