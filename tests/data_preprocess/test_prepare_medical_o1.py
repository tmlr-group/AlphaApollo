"""Tests for DATA-04: medical-o1-verifiable-problem data adapter."""
import pytest
from alphaapollo.data_preprocess.prepare_medical_o1 import (
    process_example,
    ABILITY,
)


def test_process_example_schema(minimal_oe_row, expected_schema_columns):
    """process_example returns all required schema columns."""
    result = process_example(minimal_oe_row, idx=0, split="train", data_source="FreedomIntelligence/medical-o1-verifiable-problem")
    assert result is not None
    for col in expected_schema_columns:
        assert col in result, f"Missing column: {col}"


def test_process_example_ability(minimal_oe_row):
    """ability field must be 'medical'."""
    result = process_example(minimal_oe_row, idx=0, split="train", data_source="FreedomIntelligence/medical-o1-verifiable-problem")
    assert result["ability"] == "medical"


def test_process_example_format_open_ended(minimal_oe_row):
    """env_kwargs must contain format='open_ended'."""
    result = process_example(minimal_oe_row, idx=0, split="train", data_source="FreedomIntelligence/medical-o1-verifiable-problem")
    assert result["env_kwargs"]["format"] == "open_ended"


def test_process_example_ground_truth_nonempty(minimal_oe_row):
    """ground_truth must be a non-empty string (medical entity, not a letter)."""
    result = process_example(minimal_oe_row, idx=0, split="train", data_source="FreedomIntelligence/medical-o1-verifiable-problem")
    gt = result["reward_model"]["ground_truth"]
    assert isinstance(gt, str) and len(gt) > 1, f"Expected non-empty string, got: {gt!r}"


def test_ability_constant():
    assert ABILITY == "medical"
