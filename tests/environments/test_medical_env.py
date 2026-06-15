"""Tests for MedicalTrainingEnv — ENV-01 (tool dispatch, episode lifecycle) and ENV-02 (token masking via role)."""
import pytest
from unittest.mock import patch, MagicMock


def _make_env(mock_env_config, mock_medical_tool_group):
    """Helper: create MedicalTrainingEnv with mock tool group injected."""
    MedicalTrainingEnv = pytest.importorskip(
        "alphaapollo.core.environments.medical_training.env",
        reason="medical_training env not yet implemented"
    ).MedicalTrainingEnv

    with patch(
        "alphaapollo.core.tools.medical.medical_tools.MedicalToolGroup",
        return_value=mock_medical_tool_group,
    ):
        env = MedicalTrainingEnv(mock_env_config.medical_training)
    # Replace tool group so execute_tool uses mock
    env.tool_group = mock_medical_tool_group
    env.init_tool_groups([mock_medical_tool_group])
    return env


def _mock_verifier():
    """Return a mock MedicalAnswerVerifier that returns 0.0."""
    mv = MagicMock()
    mv.score.return_value = 0.0
    return mv


def test_tool_dispatch_med_search(mock_env_config, sample_mcq_extras, mock_medical_tool_group):
    """ENV-01: <med_search> tag is parsed and tool is called; observation returned in chat_history."""
    env = _make_env(mock_env_config, mock_medical_tool_group)
    env.reset(sample_mcq_extras)
    out = env.step(
        "<med_search>myocardial infarction</med_search>",
        "<med_search>myocardial infarction</med_search>",
    )
    assert out["done"] is False
    assert mock_medical_tool_group.execute_tool.called
    call_args = mock_medical_tool_group.execute_tool.call_args
    assert call_args[0][0] == "med_search"


def test_tool_dispatch_drug_kb(mock_env_config, sample_mcq_extras, mock_medical_tool_group):
    """ENV-01: <drug_kb> tag is parsed and tool is called."""
    env = _make_env(mock_env_config, mock_medical_tool_group)
    env.reset(sample_mcq_extras)
    out = env.step("<drug_kb>warfarin</drug_kb>", "<drug_kb>warfarin</drug_kb>")
    assert out["done"] is False
    assert mock_medical_tool_group.execute_tool.called
    call_args = mock_medical_tool_group.execute_tool.call_args
    assert call_args[0][0] == "drug_kb"


def test_tool_dispatch_guideline_search(mock_env_config, sample_oe_extras, mock_medical_tool_group):
    """ENV-01: <guideline_search> tag is parsed and tool is called."""
    env = _make_env(mock_env_config, mock_medical_tool_group)
    env.reset(sample_oe_extras)
    out = env.step(
        "<guideline_search>hypertension</guideline_search>",
        "<guideline_search>hypertension</guideline_search>",
    )
    assert out["done"] is False
    assert mock_medical_tool_group.execute_tool.called
    call_args = mock_medical_tool_group.execute_tool.call_args
    assert call_args[0][0] == "guideline_search"


def test_max_steps_terminates_episode(mock_env_config, sample_mcq_extras, mock_medical_tool_group):
    """ENV-01: Episode terminates after max_steps=5 turns even if model keeps calling tools."""
    env = _make_env(mock_env_config, mock_medical_tool_group)
    env.reset(sample_mcq_extras)  # max_steps=5
    out = None
    mock_verifier = _mock_verifier()
    with patch(
        "alphaapollo.core.environments.medical_training.verifier.MedicalAnswerVerifier",
        return_value=mock_verifier,
    ):
        for i in range(5):
            out = env.step(
                "<med_search>query</med_search>",
                "<med_search>query</med_search>",
            )
    assert out["done"] is True


def test_tool_obs_role(mock_env_config, sample_oe_extras, mock_medical_tool_group):
    """ENV-02: Tool observation injected into chat_history with role='user' (not 'assistant')."""
    env = _make_env(mock_env_config, mock_medical_tool_group)
    env.reset(sample_oe_extras)
    env.step("<drug_kb>warfarin</drug_kb>", "<drug_kb>warfarin</drug_kb>")
    user_obs = [msg for msg in env.chat_history if msg["role"] == "user"]
    assert len(user_obs) >= 1, "Tool observation must be added as role='user' message"


def test_no_tool_call_terminates(mock_env_config, sample_mcq_extras, mock_medical_tool_group):
    """ENV-01: Action with no tool tags and no <answer> tag terminates episode with done=True."""
    env = _make_env(mock_env_config, mock_medical_tool_group)
    env.reset(sample_mcq_extras)
    mock_verifier = _mock_verifier()
    with patch(
        "alphaapollo.core.environments.medical_training.verifier.MedicalAnswerVerifier",
        return_value=mock_verifier,
    ):
        out = env.step("I think the answer is A.", "I think the answer is A.")
    assert out["done"] is True
