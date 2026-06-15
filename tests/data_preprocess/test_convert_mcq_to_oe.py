"""Tests for DATA-05: MCQ -> Open-Ended conversion script."""
import pytest
import pandas as pd
from unittest.mock import patch, MagicMock

from alphaapollo.data_preprocess.convert_mcq_to_open_ended import (
    convert_row,
    STRIP_OPTIONS_PROMPT,
)


def _make_mcq_df():
    """Create a minimal MCQ parquet DataFrame for testing."""
    return pd.DataFrame([{
        "data_source": "GBaker/MedQA-USMLE-4-options",
        "prompt": [
            {"role": "system", "content": "You are a medical expert. Choose the best answer. <answer>A</answer>"},
            {"role": "user", "content": "What causes pneumonia?\n\nA. Strep\nB. Kleb\nC. Staph\nD. Haemo"},
        ],
        "ability": "medical",
        "reward_model": {"style": "rule", "ground_truth": "A"},
        "extra_info": {"split": "train", "index": 0, "question": "What causes pneumonia?\n\nA. Strep\nB. Kleb\nC. Staph\nD. Haemo", "ground_truth": "A", "gt_traj": "", "data_source": "GBaker/MedQA-USMLE-4-options"},
        "metadata": {"metamap_phrases": ["pneumonia"]},
        "env_kwargs": {"question": "What causes pneumonia?\n\nA. Strep\nB. Kleb\nC. Staph\nD. Haemo", "ground_truth": "A", "gt_traj": "", "data_source": "GBaker/MedQA-USMLE-4-options", "format": "mcq"},
    }])


def test_convert_row_removes_options():
    """convert_row output user message must not contain 'A.' 'B.' 'C.' 'D.' option lines."""
    mock_llm_response = "QUESTION: What causes pneumonia?\nANSWER: Streptococcus pneumoniae"
    row = _make_mcq_df().iloc[0]
    result = convert_row(row, llm_call=lambda prompt: mock_llm_response)
    user_content = result["prompt"][1]["content"]
    # No option lines like "A. Strep" should remain
    assert "A. Strep" not in user_content
    assert "B. Kleb" not in user_content


def test_convert_row_format_becomes_open_ended():
    """convert_row must set env_kwargs['format'] = 'open_ended'."""
    mock_llm_response = "QUESTION: What causes pneumonia?\nANSWER: Streptococcus pneumoniae"
    row = _make_mcq_df().iloc[0]
    result = convert_row(row, llm_call=lambda prompt: mock_llm_response)
    assert result["env_kwargs"]["format"] == "open_ended"


def test_convert_row_ground_truth_updated():
    """convert_row ground_truth must be the full answer text, not the letter."""
    mock_llm_response = "QUESTION: What causes pneumonia?\nANSWER: Streptococcus pneumoniae"
    row = _make_mcq_df().iloc[0]
    result = convert_row(row, llm_call=lambda prompt: mock_llm_response)
    gt = result["reward_model"]["ground_truth"]
    assert gt not in ("A", "B", "C", "D"), f"ground_truth still a letter: {gt!r}"


def test_strip_options_prompt_contains_placeholders():
    """STRIP_OPTIONS_PROMPT must contain {mcq_question}, {answer_letter}, {answer_text}."""
    assert "{mcq_question}" in STRIP_OPTIONS_PROMPT
    assert "{answer_letter}" in STRIP_OPTIONS_PROMPT
    assert "{answer_text}" in STRIP_OPTIONS_PROMPT
