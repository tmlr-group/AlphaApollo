"""Tests for DATA-06: Medical alias table."""
import pytest
import json
import os
import tempfile

from alphaapollo.data.medical_alias import MedicalAliasTable


@pytest.fixture
def alias_table(tmp_path):
    """Create a temporary alias_table.json and load it."""
    data = {
        "Acetaminophen": ["Paracetamol", "Tylenol", "APAP", "acetaminophen"],
        "IgA Nephropathy": ["Berger's Disease", "IgA nephropathy", "IgA 肾病", "Berger disease"],
        "Myocardial Infarction": ["Heart Attack", "MI", "AMI", "acute myocardial infarction"],
    }
    path = tmp_path / "alias_table.json"
    path.write_text(json.dumps(data))
    return MedicalAliasTable(str(path))


def test_resolve_alias_to_canonical(alias_table):
    """resolve('Paracetamol') must return 'Acetaminophen'."""
    result = alias_table.resolve("Paracetamol")
    assert result == "Acetaminophen", f"Expected 'Acetaminophen', got {result!r}"


def test_resolve_case_insensitive(alias_table):
    """resolve is case-insensitive: resolve('paracetamol') == 'Acetaminophen'."""
    result = alias_table.resolve("paracetamol")
    assert result == "Acetaminophen"


def test_resolve_canonical_itself(alias_table):
    """resolve('Acetaminophen') returns 'Acetaminophen' (canonical resolves to itself)."""
    result = alias_table.resolve("Acetaminophen")
    assert result == "Acetaminophen"


def test_resolve_unknown_returns_none(alias_table):
    """resolve('unknownterm') returns None for unknown terms."""
    result = alias_table.resolve("unknownterm_xyz")
    assert result is None


def test_is_equivalent_true(alias_table):
    """is_equivalent('Tylenol', 'Paracetamol') must return True."""
    assert alias_table.is_equivalent("Tylenol", "Paracetamol") is True


def test_is_equivalent_false(alias_table):
    """is_equivalent('Acetaminophen', 'IgA Nephropathy') must return False."""
    assert alias_table.is_equivalent("Acetaminophen", "IgA Nephropathy") is False


def test_is_equivalent_synonym_smoke(alias_table):
    """Smoke test: acetaminophen <-> paracetamol is a known synonym pair."""
    assert alias_table.is_equivalent("acetaminophen", "paracetamol") is True
