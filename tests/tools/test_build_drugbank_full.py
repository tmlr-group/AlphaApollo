"""Tests for build_drugbank_full.py — DrugBank/OpenFDA full index build pipeline.

All tests use mocked network downloads to avoid actual HTTP calls.
The build_drug_index tests call the real bm25s + faiss code with tiny
in-memory datasets to verify artifact creation.

Test strategy:
  - parse_openfda_records: unit tests for field mapping, skip logic, deduplication
  - build_drug_index: call directly with tiny docs, verify all 4 artifacts exist
  - CLI --help: subprocess check (fast, no I/O)
"""
from __future__ import annotations

import pickle
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_openfda_record(
    generic_name: str = "Aspirin",
    brand_name: str = "",
    indications: str = "Pain relief",
    interactions: str = "Warfarin",
    contraindications: str = "Bleeding",
    dosage: str = "325 mg daily",
) -> dict:
    """Build a minimal OpenFDA-style raw record dict."""
    rec: dict = {
        "openfda": {},
        "indications_and_usage": [indications] if indications else [],
        "drug_interactions": [interactions] if interactions else [],
        "contraindications": [contraindications] if contraindications else [],
        "dosage_and_administration": [dosage] if dosage else [],
    }
    if generic_name:
        rec["openfda"]["generic_name"] = [generic_name]
    if brand_name:
        rec["openfda"]["brand_name"] = [brand_name]
    return rec


def _make_drug_docs(n: int = 5) -> list[dict]:
    """Return n minimal parsed drug doc dicts."""
    return [
        {
            "drug_name": f"Drug {i}",
            "indications": f"Indication for drug {i}",
            "interactions": f"Interaction for drug {i}",
            "contraindications": f"Contraindication for drug {i}",
            "dosage": f"Dosage for drug {i}",
        }
        for i in range(n)
    ]


# ---------------------------------------------------------------------------
# Test 1: parse_openfda_records maps fields correctly
# ---------------------------------------------------------------------------


def test_parse_openfda_records_maps_fields():
    """parse_openfda_records must produce dicts with all 5 required keys."""
    from alphaapollo.tools.medical.build_drugbank_full import parse_openfda_records

    raw = [
        _make_openfda_record(
            generic_name="Metformin",
            indications="Type 2 diabetes",
            interactions="Alcohol",
            contraindications="Kidney failure",
            dosage="500 mg twice daily",
        ),
        _make_openfda_record(
            generic_name="Lisinopril",
            indications="Hypertension",
            interactions="NSAIDs",
            contraindications="Pregnancy",
            dosage="5-40 mg daily",
        ),
        _make_openfda_record(
            generic_name="Warfarin",
            indications="Atrial fibrillation",
            interactions="Aspirin",
            contraindications="Active bleeding",
            dosage="2-5 mg daily",
        ),
    ]

    result = parse_openfda_records(raw)

    assert len(result) == 3, f"Expected 3 parsed records, got {len(result)}"
    for doc in result:
        assert "drug_name" in doc, f"Missing 'drug_name' key in {doc}"
        assert "indications" in doc, f"Missing 'indications' key in {doc}"
        assert "interactions" in doc, f"Missing 'interactions' key in {doc}"
        assert "contraindications" in doc, f"Missing 'contraindications' key in {doc}"
        assert "dosage" in doc, f"Missing 'dosage' key in {doc}"

    # Check .title() casing
    names = [d["drug_name"] for d in result]
    assert "Metformin" in names, f"Expected 'Metformin' in {names}"
    assert "Lisinopril" in names
    assert "Warfarin" in names


# ---------------------------------------------------------------------------
# Test 2: parse_openfda_records skips records with no drug name
# ---------------------------------------------------------------------------


def test_parse_skips_records_without_drug_name():
    """parse_openfda_records must exclude records with empty generic and brand name."""
    from alphaapollo.tools.medical.build_drugbank_full import parse_openfda_records

    raw = [
        # Record with no openfda.generic_name or brand_name
        {
            "openfda": {},
            "indications_and_usage": ["Some indication"],
            "drug_interactions": [],
            "contraindications": [],
            "dosage_and_administration": ["10 mg daily"],
        },
        # Record with empty lists for both name fields
        {
            "openfda": {"generic_name": [], "brand_name": []},
            "indications_and_usage": ["Another indication"],
            "drug_interactions": [],
            "contraindications": [],
            "dosage_and_administration": [],
        },
        # Valid record
        _make_openfda_record(generic_name="Aspirin"),
    ]

    result = parse_openfda_records(raw)

    assert len(result) == 1, f"Expected 1 valid record, got {len(result)}"
    assert result[0]["drug_name"] == "Aspirin", f"Expected 'Aspirin', got {result[0]['drug_name']}"


# ---------------------------------------------------------------------------
# Test 3: parse_openfda_records deduplicates by drug_name
# ---------------------------------------------------------------------------


def test_parse_deduplicates_by_drug_name():
    """parse_openfda_records must keep only the first occurrence per drug_name."""
    from alphaapollo.tools.medical.build_drugbank_full import parse_openfda_records

    raw = [
        _make_openfda_record(generic_name="Aspirin", indications="Pain"),
        _make_openfda_record(generic_name="ASPIRIN", indications="Fever"),  # same after .title()
        _make_openfda_record(generic_name="Ibuprofen", indications="Inflammation"),
    ]

    result = parse_openfda_records(raw)

    # "ASPIRIN".title() == "Aspirin" so both map to same drug_name — only first kept
    names = [d["drug_name"] for d in result]
    assert len(result) == 2, f"Expected 2 deduplicated records, got {len(result)}: {names}"
    assert names.count("Aspirin") == 1, f"Expected exactly 1 'Aspirin', got {names}"
    assert "Ibuprofen" in names


# ---------------------------------------------------------------------------
# Test 4: build_drug_index creates all 4 artifacts
# ---------------------------------------------------------------------------


def test_build_drug_index_creates_artifacts(tmp_path):
    """build_drug_index must create bm25s/, docs.pkl, faiss.index, embeddings_meta.pkl."""
    import bm25s  # noqa: F401  -- ensure bm25s is installed
    import faiss  # noqa: F401  -- ensure faiss is installed

    from alphaapollo.tools.medical.build_drugbank_full import build_drug_index

    docs = _make_drug_docs(5)

    # Mock the SentenceTransformer encode to avoid downloading the model
    import numpy as np

    fake_embeddings = np.random.default_rng(42).standard_normal((5, 768)).astype("float32")
    norms = np.linalg.norm(fake_embeddings, axis=1, keepdims=True)
    fake_embeddings = (fake_embeddings / norms).astype("float32")

    with patch(
        "sentence_transformers.SentenceTransformer"
    ) as mock_st:
        mock_model = mock_st.return_value
        mock_model.encode.return_value = fake_embeddings

        build_drug_index(docs, tmp_path, batch_size=4)

    # All 4 artifacts must exist
    assert (tmp_path / "bm25s").is_dir(), "bm25s/ subdir missing"
    assert (tmp_path / "docs.pkl").exists(), "docs.pkl missing"
    assert (tmp_path / "faiss.index").exists(), "faiss.index missing"
    assert (tmp_path / "embeddings_meta.pkl").exists(), "embeddings_meta.pkl missing"

    # docs.pkl must contain 5 dicts with all 5 keys
    loaded_docs = pickle.load(open(tmp_path / "docs.pkl", "rb"))
    assert len(loaded_docs) == 5, f"Expected 5 docs, got {len(loaded_docs)}"
    for doc in loaded_docs:
        for key in ("drug_name", "indications", "interactions", "contraindications", "dosage"):
            assert key in doc, f"Missing key '{key}' in doc {doc}"

    # embeddings_meta.pkl must contain the model name
    meta = pickle.load(open(tmp_path / "embeddings_meta.pkl", "rb"))
    assert "model_name" in meta
    assert meta["model_name"] == "NeuML/pubmedbert-base-embeddings"


# ---------------------------------------------------------------------------
# Test 5: CLI --help exits 0
# ---------------------------------------------------------------------------


def test_cli_help():
    """Running build_drugbank_full with --help must exit 0 and mention --output_dir."""
    result = subprocess.run(
        [sys.executable, "-m", "alphaapollo.tools.medical.build_drugbank_full", "--help"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, (
        f"--help exited {result.returncode}:\n{result.stderr}"
    )
    assert "--output_dir" in result.stdout, (
        f"--output_dir not in help output:\n{result.stdout}"
    )
