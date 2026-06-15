"""Shared pytest fixtures for medical RL environment tests.

CRITICAL: Do NOT import alphaapollo.core at module level — ensure_verl_alias()
triggers ray import which is not installed in test environments.
All alphaapollo.core imports must be inside fixture functions or test functions.
"""
import pytest
from unittest.mock import MagicMock
from omegaconf import OmegaConf


@pytest.fixture
def sample_mcq_extras():
    """Extras dict for an MCQ-format episode reset."""
    return {
        "question": "A 65-year-old presents with chest pain and ST elevation. Which is the best treatment?\nA. Aspirin + PCI\nB. Warfarin alone\nC. Metformin\nD. Beta blocker only",
        "ground_truth": "A",
        "format": "mcq",
        "max_steps": 5,
        "data_source": "medqa",
    }


@pytest.fixture
def sample_oe_extras():
    """Extras dict for an Open-Ended-format episode reset."""
    return {
        "question": "What is the first-line treatment for hypertension in a diabetic patient?",
        "ground_truth": "ACE inhibitor",
        "format": "open_ended",
        "max_steps": 5,
        "data_source": "medical_o1",
    }


@pytest.fixture
def mock_env_config():
    """Minimal OmegaConf DictConfig for MedicalTrainingEnv constructor."""
    cfg = OmegaConf.create({
        "max_steps": 5,
        "log_requests": False,
        "medical_training": {
            "enable_med_search": False,
            "enable_drug_kb": False,
            "enable_guideline_search": False,
            "med_search_index_path": "/tmp/med_search",
            "guideline_search_index_path": "/tmp/guideline",
            "drug_kb_path": "/tmp/drugbank.json",
            "enable_llm_judge": False,
        },
    })
    return cfg


@pytest.fixture
def mock_medical_tool_group():
    """Mock MedicalToolGroup that returns canned tool responses without loading indexes."""
    mock = MagicMock()
    mock.name = "MedicalToolGroup"
    mock.get_tool_to_group_mapping.return_value = {
        "med_search": mock,
        "drug_kb": mock,
        "guideline_search": mock,
    }
    mock.execute_tool.return_value = {
        "text_result": "Mock tool result for testing.",
        "score": 1,
    }
    return mock
