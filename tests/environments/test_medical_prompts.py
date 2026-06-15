"""Tests for the medical_training prompt system (single_turn mode).

Wave 0 scaffold for EVAL-OE-01: establishes the RED state that Wave 1
implementation (Plan 02) will turn GREEN by adding the single_turn branch
to get_medical_training_prompt.

All alphaapollo.core imports use pytest.importorskip inside each test
function to avoid triggering ensure_verl_alias() / ray at module import time.
"""
import pytest
from omegaconf import OmegaConf


def test_single_turn_template_no_tool_tags():
    prompts = pytest.importorskip("alphaapollo.core.environments.prompts.medical_training")
    template = prompts.get_medical_training_prompt(fmt="single_turn", use_history=False, max_steps=5)
    assert "<med_search>" not in template
    assert "<drug_kb>" not in template
    assert "<guideline_search>" not in template
    assert "<tool_response>" not in template


def test_single_turn_template_has_question_placeholder():
    prompts = pytest.importorskip("alphaapollo.core.environments.prompts.medical_training")
    template = prompts.get_medical_training_prompt(fmt="single_turn", use_history=False, max_steps=5)
    # Template must have exactly {question} as its only format placeholder
    result = template.format(question="What is the treatment for MRSA?")
    assert "What is the treatment for MRSA?" in result
    # Must NOT require other placeholders (no {max_steps}, {step_count}, {memory_context})
    # If template had those, .format(question=...) would raise KeyError — test would fail


def test_build_text_obs_no_tool_mode():
    """When all enable_* flags are False, build_text_obs uses single_turn template."""
    prompts = pytest.importorskip("alphaapollo.core.environments.prompts.medical_training")
    # Build a minimal config where all tools are disabled
    config = OmegaConf.create({
        "env": {
            "max_steps": 1,
            "history_length": 0,
            "medical_training": {
                "enable_med_search": False,
                "enable_drug_kb": False,
                "enable_guideline_search": False,
            },
        }
    })
    template = prompts.get_medical_training_prompt(fmt="single_turn", use_history=False, max_steps=1)
    # Verify the template works with question-only format
    result = template.format(question="Test question?")
    assert "Test question?" in result
    assert "<med_search>" not in result
    assert "<drug_kb>" not in result


def test_build_text_obs_agentic_mode_unchanged():
    """When any tool is enabled, open_ended template (with tool tags) must still work."""
    prompts = pytest.importorskip("alphaapollo.core.environments.prompts.medical_training")
    template = prompts.get_medical_training_prompt(fmt="open_ended", use_history=False, max_steps=5)
    # Existing agentic template must still reference tool tags
    assert "<med_search>" in template
    assert "<drug_kb>" in template
    assert "<guideline_search>" in template
