"""Tests for MedicalAnswerVerifier — ENV-03 (rewards), ENV-04 (LLM-judge), ENV-05 (format dispatch)."""
import pytest


def test_mcq_correct_returns_1():
    """ENV-03, ENV-05: Correct MCQ answer letter returns 1.0."""
    from alphaapollo.core.environments.medical_training.verifier import MedicalAnswerVerifier

    verifier = MedicalAnswerVerifier(fmt="mcq")
    assert verifier.score("<answer>A</answer>", "A") == 1.0
    # Case-insensitive: lowercase answer should also match
    assert verifier.score("<answer>a</answer>", "A") == 1.0


def test_mcq_wrong_returns_0():
    """ENV-03, ENV-05: Wrong MCQ answer letter returns 0.0."""
    from alphaapollo.core.environments.medical_training.verifier import MedicalAnswerVerifier

    verifier = MedicalAnswerVerifier(fmt="mcq")
    assert verifier.score("<answer>B</answer>", "A") == 0.0


def test_malformed_missing_answer_tag_returns_neg01():
    """ENV-03: Response with no <answer> tag returns -0.1."""
    from alphaapollo.core.environments.medical_training.verifier import MedicalAnswerVerifier

    verifier = MedicalAnswerVerifier(fmt="mcq")
    assert verifier.score("No answer tag here", "A") == -0.1
    assert verifier.score("The answer is B", "B") == -0.1


def test_oe_exact_match_returns_1():
    """ENV-03, ENV-05: OE exact string match (case-insensitive) returns 1.0."""
    from alphaapollo.core.environments.medical_training.verifier import MedicalAnswerVerifier

    verifier = MedicalAnswerVerifier(fmt="open_ended")
    # Exact match same case
    assert verifier.score("<answer>ACE inhibitor</answer>", "ACE inhibitor") == 1.0
    # Case-insensitive exact match
    assert verifier.score("<answer>ace inhibitor</answer>", "ACE inhibitor") == 1.0


def test_oe_wrong_returns_0():
    """ENV-03: OE wrong answer with judge explicitly disabled returns 0.0."""
    from alphaapollo.core.environments.medical_training.verifier import MedicalAnswerVerifier

    verifier = MedicalAnswerVerifier(
        fmt="open_ended", enable_llm_judge=False
    )
    # "Warfarin" is not equivalent to "ACE inhibitor"
    assert verifier.score("<answer>Warfarin</answer>", "ACE inhibitor") == 0.0


def test_llm_judge_fires_for_oe_synonym():
    """ENV-04: LLM-judge fires for OE answer not matching exactly; mocked HTTP returns 'yes' -> 1.0."""
    from unittest.mock import patch, MagicMock
    from alphaapollo.core.environments.medical_training.verifier import MedicalAnswerVerifier
    from omegaconf import OmegaConf

    vllm_cfg = OmegaConf.create({"host": "localhost", "port": 8000, "model": "test-model"})
    verifier = MedicalAnswerVerifier(
        fmt="open_ended",
        enable_llm_judge=True,
        vllm_cfg=vllm_cfg,
    )
    mock_resp = MagicMock()
    mock_resp.json.return_value = {"choices": [{"text": "yes"}]}
    with patch("requests.post", return_value=mock_resp) as mock_post:
        # "Cardiac Infarction" does not exactly match "Myocardial Infarction",
        # so the LLM-judge will be invoked
        result = verifier.score("<answer>Cardiac Infarction</answer>", "Myocardial Infarction")
    assert result == 1.0
    mock_post.assert_called_once()


def test_llm_judge_skipped_without_vllm_cfg():
    """ENV-04: With vllm_cfg=None (default when no server configured), judge never fires even when enable_llm_judge=True."""
    from unittest.mock import patch
    from alphaapollo.core.environments.medical_training.verifier import MedicalAnswerVerifier

    verifier = MedicalAnswerVerifier(
        fmt="open_ended",
        enable_llm_judge=True,  # enabled, but no vllm_cfg -> judge silently skipped
    )
    with patch("requests.post") as mock_post2:
        result2 = verifier.score("<answer>Cardiac Event</answer>", "Myocardial Infarction")
    assert result2 == 0.0
    mock_post2.assert_not_called()


def test_format_dispatch_mcq_never_calls_judge():
    """ENV-05: MCQ format never invokes LLM-judge even when enable_llm_judge=True."""
    from unittest.mock import patch
    from alphaapollo.core.environments.medical_training.verifier import MedicalAnswerVerifier
    from omegaconf import OmegaConf

    vllm_cfg = OmegaConf.create({"host": "localhost", "port": 8000, "model": "test-model"})
    verifier = MedicalAnswerVerifier(
        fmt="mcq",
        enable_llm_judge=True,
        vllm_cfg=vllm_cfg,
    )
    with patch("requests.post") as mock_post:
        result = verifier.score("<answer>B</answer>", "A")
    assert result == 0.0
    mock_post.assert_not_called()
