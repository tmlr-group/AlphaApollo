"""Tests for DATA-08: MMLU-Pro (Health + Biology) data adapter."""
import pytest

prepare_mmlu_pro = pytest.importorskip(
    "alphaapollo.data_preprocess.prepare_medical_mmlu_pro",
    reason="prepare_medical_mmlu_pro not yet implemented (Plan 03)",
)
process_example = prepare_mmlu_pro.process_example
ABILITY = prepare_mmlu_pro.ABILITY


def test_process_example_schema(minimal_mmlu_pro_row, expected_schema_columns):
    """process_example returns all required 7-column schema."""
    result = process_example(minimal_mmlu_pro_row, idx=0, split="test", data_source="TIGER-Lab/MMLU-Pro")
    assert result is not None
    for col in expected_schema_columns:
        assert col in result, f"Missing column: {col}"


def test_process_example_ability(minimal_mmlu_pro_row):
    """ability field must be 'medical'."""
    result = process_example(minimal_mmlu_pro_row, idx=0, split="test", data_source="TIGER-Lab/MMLU-Pro")
    assert result["ability"] == "medical"


def test_process_example_format_mcq(minimal_mmlu_pro_row):
    """env_kwargs must contain format='mcq'."""
    result = process_example(minimal_mmlu_pro_row, idx=0, split="test", data_source="TIGER-Lab/MMLU-Pro")
    assert result["env_kwargs"]["format"] == "mcq"


def test_process_example_ground_truth_is_letter(minimal_mmlu_pro_row):
    """ground_truth must be a single uppercase letter A-J (MMLU-Pro is 10-choice)."""
    result = process_example(minimal_mmlu_pro_row, idx=0, split="test", data_source="TIGER-Lab/MMLU-Pro")
    gt = result["reward_model"]["ground_truth"]
    assert gt in tuple("ABCDEFGHIJ"), f"Expected letter A-J, got: {gt!r}"


def test_process_example_options_in_prompt(minimal_mmlu_pro_row):
    """User message must contain formatted 10-choice options (A. through J.)."""
    result = process_example(minimal_mmlu_pro_row, idx=0, split="test", data_source="TIGER-Lab/MMLU-Pro")
    user_content = result["prompt"][1]["content"]
    assert "A." in user_content
    assert "J." in user_content  # 10th option must be present


def test_process_example_category_in_metadata(minimal_mmlu_pro_row):
    """metadata must preserve the category field (health or biology) for downstream filtering."""
    result = process_example(minimal_mmlu_pro_row, idx=0, split="test", data_source="TIGER-Lab/MMLU-Pro")
    assert result["metadata"] is not None
    assert "category" in result["metadata"]
    assert result["metadata"]["category"].lower() in ("health", "biology")


def test_ability_constant():
    assert ABILITY == "medical"
