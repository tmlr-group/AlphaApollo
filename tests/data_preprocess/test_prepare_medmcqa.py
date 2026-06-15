"""Tests for DATA-10: MedMCQA data adapter."""
import pytest

prepare_medmcqa = pytest.importorskip(
    "alphaapollo.data_preprocess.prepare_medical_medmcqa",
    reason="prepare_medical_medmcqa not yet implemented (Plan 05)",
)
process_example = prepare_medmcqa.process_example
ABILITY = prepare_medmcqa.ABILITY


def test_process_example_schema(minimal_medmcqa_row, expected_schema_columns):
    """process_example returns all required 7-column schema."""
    result = process_example(minimal_medmcqa_row, idx=0, split="train", data_source="openlifescienceai/medmcqa")
    assert result is not None
    for col in expected_schema_columns:
        assert col in result, f"Missing column: {col}"


def test_process_example_ability(minimal_medmcqa_row):
    """ability field must be 'medical'."""
    result = process_example(minimal_medmcqa_row, idx=0, split="train", data_source="openlifescienceai/medmcqa")
    assert result["ability"] == "medical"


def test_process_example_format_mcq(minimal_medmcqa_row):
    """env_kwargs must contain format='mcq'."""
    result = process_example(minimal_medmcqa_row, idx=0, split="train", data_source="openlifescienceai/medmcqa")
    assert result["env_kwargs"]["format"] == "mcq"


def test_process_example_ground_truth_from_cop(minimal_medmcqa_row):
    """ground_truth must be converted from cop int (0->A, 1->B, 2->C, 3->D)."""
    result = process_example(minimal_medmcqa_row, idx=0, split="train", data_source="openlifescienceai/medmcqa")
    gt = result["reward_model"]["ground_truth"]
    # fixture has cop=0, so ground_truth should be "A"
    assert gt == "A", f"Expected 'A' (cop=0), got: {gt!r}"


def test_process_example_options_in_prompt(minimal_medmcqa_row):
    """User message must contain the 4 option texts."""
    result = process_example(minimal_medmcqa_row, idx=0, split="train", data_source="openlifescienceai/medmcqa")
    user_content = result["prompt"][1]["content"]
    assert "Myocardial infarction" in user_content  # opa
    assert "A." in user_content
    assert "D." in user_content


def test_process_example_cop_3_gives_D():
    """cop=3 must map to ground_truth 'D'."""
    row = {
        "id": "test_d",
        "question": "Which drug is first-line for atrial fibrillation rate control?",
        "opa": "Amiodarone",
        "opb": "Flecainide",
        "opc": "Adenosine",
        "opd": "Metoprolol",
        "cop": 3,
        "choice_type": "single",
        "exp": "",
        "subject_name": "Medicine",
        "topic_name": "Cardiology",
    }
    result = process_example(row, idx=0, split="train", data_source="openlifescienceai/medmcqa")
    assert result["reward_model"]["ground_truth"] == "D"


def test_ability_constant():
    assert ABILITY == "medical"
