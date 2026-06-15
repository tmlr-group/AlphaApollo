"""Tests for DATA-09: PubMedQA (pqa_labeled) data adapter."""
import pytest

prepare_pubmedqa = pytest.importorskip(
    "alphaapollo.data_preprocess.prepare_medical_pubmedqa",
    reason="prepare_medical_pubmedqa not yet implemented (Plan 04)",
)
process_example = prepare_pubmedqa.process_example
ABILITY = prepare_pubmedqa.ABILITY


def test_process_example_schema(minimal_pubmedqa_row, expected_schema_columns):
    """process_example returns all required 7-column schema."""
    result = process_example(minimal_pubmedqa_row, idx=0, split="train", data_source="qiaojin/PubMedQA")
    assert result is not None
    for col in expected_schema_columns:
        assert col in result, f"Missing column: {col}"


def test_process_example_ability(minimal_pubmedqa_row):
    """ability field must be 'medical'."""
    result = process_example(minimal_pubmedqa_row, idx=0, split="train", data_source="qiaojin/PubMedQA")
    assert result["ability"] == "medical"


def test_process_example_format_open_ended(minimal_pubmedqa_row):
    """env_kwargs must contain format='open_ended' — PubMedQA is yes/no/maybe."""
    result = process_example(minimal_pubmedqa_row, idx=0, split="train", data_source="qiaojin/PubMedQA")
    assert result["env_kwargs"]["format"] == "open_ended"


def test_process_example_ground_truth_is_yes_no_maybe(minimal_pubmedqa_row):
    """ground_truth must be 'yes', 'no', or 'maybe' (lowercase)."""
    result = process_example(minimal_pubmedqa_row, idx=0, split="train", data_source="qiaojin/PubMedQA")
    gt = result["reward_model"]["ground_truth"]
    assert gt in ("yes", "no", "maybe"), f"Expected yes/no/maybe, got: {gt!r}"


def test_process_example_prompt_contains_abstract(minimal_pubmedqa_row):
    """User message must contain abstract text from context.contexts."""
    result = process_example(minimal_pubmedqa_row, idx=0, split="train", data_source="qiaojin/PubMedQA")
    user_content = result["prompt"][1]["content"]
    # Should contain some of the abstract content
    assert "metformin" in user_content.lower() or "diabetes" in user_content.lower()


def test_process_example_prompt_contains_question(minimal_pubmedqa_row):
    """User message must contain the original question."""
    result = process_example(minimal_pubmedqa_row, idx=0, split="train", data_source="qiaojin/PubMedQA")
    user_content = result["prompt"][1]["content"]
    assert "metformin" in user_content.lower() or "cardiovascular" in user_content.lower()


def test_ability_constant():
    assert ABILITY == "medical"
