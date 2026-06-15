"""Tests for DATA-02: MedXpertQA-Text data adapter."""
import pytest
from alphaapollo.data_preprocess.prepare_medical_medxpertqa import (
    process_example,
    ABILITY,
)


def test_process_example_schema(minimal_medxpertqa_row, expected_schema_columns):
    """process_example returns all required schema columns."""
    result = process_example(minimal_medxpertqa_row, idx=0, split="test", data_source="TsinghuaC3I/MedXpertQA")
    assert result is not None
    for col in expected_schema_columns:
        assert col in result, f"Missing column: {col}"


def test_process_example_ability(minimal_medxpertqa_row):
    """ability field must be 'medical'."""
    result = process_example(minimal_medxpertqa_row, idx=0, split="test", data_source="TsinghuaC3I/MedXpertQA")
    assert result["ability"] == "medical"


def test_process_example_format_mcq(minimal_medxpertqa_row):
    """env_kwargs must contain format='mcq'."""
    result = process_example(minimal_medxpertqa_row, idx=0, split="test", data_source="TsinghuaC3I/MedXpertQA")
    assert result["env_kwargs"]["format"] == "mcq"


def test_process_example_ground_truth_is_letter(minimal_medxpertqa_row):
    """ground_truth must be a single uppercase letter even when options are in list format."""
    result = process_example(minimal_medxpertqa_row, idx=0, split="test", data_source="TsinghuaC3I/MedXpertQA")
    gt = result["reward_model"]["ground_truth"]
    assert gt in ("A", "B", "C", "D"), f"Expected letter, got: {gt!r}"


def test_ability_constant():
    assert ABILITY == "medical"
