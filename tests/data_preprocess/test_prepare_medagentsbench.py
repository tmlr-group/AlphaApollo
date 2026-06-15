"""Tests for DATA-10: MedAgentsBench EHR adapter (GitHub raw download rewrite).

The old adapter expected HuggingFace MCQ fields (Question/options/Answer).
The rewritten adapter downloads from GitHub and handles EHR fields (instruction/context/sol).
"""
import pytest
from alphaapollo.data_preprocess.prepare_medical_medagentsbench import (
    process_example,
    ABILITY,
)


def test_process_example_schema(minimal_medagentsbench_row, expected_schema_columns):
    """process_example returns all required 7-column schema."""
    result = process_example(minimal_medagentsbench_row, idx=0, split="test", data_source="stanfordmlgroup/MedAgentBench")
    assert result is not None
    for col in expected_schema_columns:
        assert col in result, f"Missing column: {col}"


def test_process_example_ability(minimal_medagentsbench_row):
    """ability field must be 'medical'."""
    result = process_example(minimal_medagentsbench_row, idx=0, split="test", data_source="stanfordmlgroup/MedAgentBench")
    assert result["ability"] == "medical"


def test_process_example_format_open_ended(minimal_medagentsbench_row):
    """env_kwargs must contain format='open_ended' — EHR tasks are not MCQ."""
    result = process_example(minimal_medagentsbench_row, idx=0, split="test", data_source="stanfordmlgroup/MedAgentBench")
    assert result["env_kwargs"]["format"] == "open_ended"


def test_process_example_ground_truth_from_sol(minimal_medagentsbench_row):
    """ground_truth must come from sol[0], not a single letter."""
    result = process_example(minimal_medagentsbench_row, idx=0, split="test", data_source="stanfordmlgroup/MedAgentBench")
    gt = result["reward_model"]["ground_truth"]
    # sol[0] is a sentence, not a single letter
    assert isinstance(gt, str) and len(gt) > 1, f"Expected sentence, got: {gt!r}"
    assert gt not in ("A", "B", "C", "D"), "ground_truth should not be a single letter for EHR tasks"


def test_process_example_prompt_contains_instruction(minimal_medagentsbench_row):
    """User message must contain the instruction text."""
    result = process_example(minimal_medagentsbench_row, idx=0, split="test", data_source="stanfordmlgroup/MedAgentBench")
    user_content = result["prompt"][1]["content"]
    assert "Review the patient" in user_content or "medication" in user_content


def test_process_example_prompt_includes_context_when_present(minimal_medagentsbench_row):
    """When context field is non-empty, it should appear in the prompt."""
    result = process_example(minimal_medagentsbench_row, idx=0, split="test", data_source="stanfordmlgroup/MedAgentBench")
    user_content = result["prompt"][1]["content"]
    # The fixture has context about MRN-001 warfarin patient
    assert "warfarin" in user_content or "MRN-001" in user_content or "Patient" in user_content


def test_process_example_extra_info_has_eval_mrn(minimal_medagentsbench_row):
    """extra_info must preserve eval_MRN for agent evaluation."""
    result = process_example(minimal_medagentsbench_row, idx=0, split="test", data_source="stanfordmlgroup/MedAgentBench")
    assert "eval_MRN" in result["extra_info"]
    assert result["extra_info"]["eval_MRN"] == "MRN-001"


def test_process_example_no_context_row():
    """When context is empty/null, prompt still works with instruction only."""
    row = {
        "id": "test_002",
        "instruction": "What is the standard dose of aspirin for stroke prevention?",
        "context": "",
        "sol": ["81mg daily"],
        "eval_MRN": "",
    }
    result = process_example(row, idx=1, split="test", data_source="stanfordmlgroup/MedAgentBench")
    assert result is not None
    assert result["reward_model"]["ground_truth"] == "81mg daily"


def test_ability_constant():
    assert ABILITY == "medical"
