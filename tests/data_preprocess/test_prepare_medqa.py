"""Tests for DATA-01: MedQA (USMLE) data adapter."""
import pytest
import pandas as pd

# This import will fail until Plan 02 creates the module.
# That is intentional — this is the TDD contract.
from alphaapollo.data_preprocess.prepare_medical_medqa import (
    process_example,
    MCQ_SYSTEM_PROMPT,
    ABILITY,
)


def test_process_example_schema(minimal_mcq_row, expected_schema_columns):
    """process_example returns a dict with all required schema columns."""
    result = process_example(minimal_mcq_row, idx=0, split="train", data_source="GBaker/MedQA-USMLE-4-options")
    assert result is not None
    for col in expected_schema_columns:
        assert col in result, f"Missing column: {col}"


def test_process_example_ability(minimal_mcq_row):
    """ability field must be 'medical'."""
    result = process_example(minimal_mcq_row, idx=0, split="train", data_source="GBaker/MedQA-USMLE-4-options")
    assert result["ability"] == "medical"


def test_process_example_format_mcq(minimal_mcq_row):
    """env_kwargs must contain format='mcq'."""
    result = process_example(minimal_mcq_row, idx=0, split="train", data_source="GBaker/MedQA-USMLE-4-options")
    assert result["env_kwargs"]["format"] == "mcq"


def test_process_example_ground_truth_is_letter(minimal_mcq_row):
    """ground_truth must be a single uppercase letter."""
    result = process_example(minimal_mcq_row, idx=0, split="train", data_source="GBaker/MedQA-USMLE-4-options")
    gt = result["reward_model"]["ground_truth"]
    assert gt in ("A", "B", "C", "D"), f"Expected letter, got: {gt!r}"


def test_process_example_options_in_prompt(minimal_mcq_row):
    """User message must contain the formatted MCQ options."""
    result = process_example(minimal_mcq_row, idx=0, split="train", data_source="GBaker/MedQA-USMLE-4-options")
    user_content = result["prompt"][1]["content"]
    assert "A." in user_content or "A. " in user_content


def test_process_example_reward_model_style(minimal_mcq_row):
    """reward_model.style must be 'rule'."""
    result = process_example(minimal_mcq_row, idx=0, split="train", data_source="GBaker/MedQA-USMLE-4-options")
    assert result["reward_model"]["style"] == "rule"


def test_ability_constant():
    """ABILITY constant must be 'medical'."""
    assert ABILITY == "medical"
