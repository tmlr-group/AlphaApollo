"""Shared pytest fixtures for evaluation metrics tests.

CRITICAL: Do NOT import alphaapollo at module level — alphaapollo.core triggers
ensure_verl_alias() which requires ray. All alphaapollo imports must be inside
fixture or test functions.
"""
import json
import pytest
import pandas as pd
import numpy as np


@pytest.fixture
def minimal_rewards_parquet(tmp_path):
    """Minimal parquet with id/rewards/history columns — 3 questions, 4 samples each.

    Reward structure: rewards[q][s] is a list of per-step floats (mimics
    main_generation.py multi-turn format). reward > 0 threshold = correct.

    q001: 3/4 correct (in-scope at pass@4)
    q002: 0/4 correct (out-of-scope at pass@4)
    q003: 2/4 correct (in-scope at pass@4)
    """
    rewards = [
        [[1.0], [0.0], [1.0], [1.0]],   # q001: 3/4 correct
        [[0.0], [0.0], [0.0], [0.0]],   # q002: 0/4 correct
        [[0.0], [1.0], [0.0], [1.0]],   # q003: 2/4 correct
    ]
    history = [
        [
            ["<med_search>myocardial infarction</med_search>result1"],
            ["no tool call here"],
            ["<drug_kb>warfarin</drug_kb>result2"],
            ["<med_search>another query</med_search>result3"],
        ],
        [
            ["no tool call"],
            ["no tool call"],
            ["no tool call"],
            ["no tool call"],
        ],
        [
            ["<guideline_search>hypertension</guideline_search>result4"],
            ["no tool call"],
            ["no tool call"],
            ["<med_search>query</med_search>result5"],
        ],
    ]
    df = pd.DataFrame({
        "id": ["q001", "q002", "q003"],
        "rewards": rewards,
        "history": history,
    })
    path = tmp_path / "test_output.parquet"
    df.to_parquet(path)
    return str(path)


@pytest.fixture
def minimal_oe_passk_json(tmp_path):
    """Minimal OE pass@k JSON matching the locked output format from 04-CONTEXT.md.

    Used by test_label_inscope.py and test_compare_models.py.
    3 questions, 4 samples: q001 in-scope, q002 out-scope, q003 in-scope.
    """
    data = {
        "pass_at_k": {"1": 0.33, "8": 0.67, "16": 0.67, "32": 0.67, "64": 0.67},
        "n_questions": 3,
        "n_samples": 4,
        "details": [
            {"id": "q001", "pass_at_64": True, "n_correct": 3, "correctness": [1, 0, 1, 1]},
            {"id": "q002", "pass_at_64": False, "n_correct": 0, "correctness": [0, 0, 0, 0]},
            {"id": "q003", "pass_at_64": True, "n_correct": 2, "correctness": [0, 1, 0, 1]},
        ],
    }
    path = tmp_path / "oe_passk.json"
    path.write_text(json.dumps(data))
    return str(path)


@pytest.fixture
def minimal_history_parquet(tmp_path):
    """Parquet with id/history columns only — for tool_usage_stats tests.

    Covers nested list[list[str]] history structure and known tool call counts:
    - q001 total: med_search=2, drug_kb=1, guideline_search=0
    - q002 total: all zeros
    - q003 total: med_search=1, drug_kb=0, guideline_search=1
    """
    history = [
        [
            ["<med_search>q1</med_search>r", "<drug_kb>d1</drug_kb>r"],
            ["<med_search>q2</med_search>r"],
        ],
        [
            ["no calls"],
            ["no calls"],
        ],
        [
            ["<guideline_search>g1</guideline_search>r"],
            ["<med_search>q3</med_search>r"],
        ],
    ]
    df = pd.DataFrame({
        "id": ["q001", "q002", "q003"],
        "history": history,
    })
    path = tmp_path / "history_output.parquet"
    df.to_parquet(path)
    return str(path)


@pytest.fixture
def minimal_mmlu_pro_parquet(tmp_path):
    """Minimal MMLU-Pro parquet with id/rewards/ground_truth columns — 3 questions, 4 samples each.

    Reward structure: rewards[q][s] is a list of per-step floats (mimics
    main_generation.py multi-turn format). reward > 0 threshold = correct.
    ground_truth uses single letter A-D MCQ format (MMLU-Pro subset).

    q001: 3/4 correct (in-scope at pass@4), ground_truth="A"
    q002: 0/4 correct (out-of-scope at pass@4), ground_truth="B"
    q003: 2/4 correct (in-scope at pass@4), ground_truth="C"
    """
    rewards = [
        [[1.0], [0.0], [1.0], [1.0]],   # q001: 3/4 correct
        [[0.0], [0.0], [0.0], [0.0]],   # q002: 0/4 correct
        [[0.0], [1.0], [0.0], [1.0]],   # q003: 2/4 correct
    ]
    df = pd.DataFrame({
        "id": ["q001", "q002", "q003"],
        "rewards": rewards,
        "ground_truth": ["A", "B", "C"],
    })
    path = tmp_path / "mmlu_pro_output.parquet"
    df.to_parquet(path)
    return str(path)


@pytest.fixture
def minimal_pubmedqa_parquet(tmp_path):
    """Minimal PubMedQA parquet with id/rewards/ground_truth columns — 3 questions, 4 samples each.

    Reward structure: rewards[q][s] is a list of per-step floats (mimics
    main_generation.py multi-turn format). reward > 0 threshold = correct.
    ground_truth uses yes/no/maybe open-ended format (PubMedQA format).

    q001: 3/4 correct (in-scope at pass@4), ground_truth="yes"
    q002: 0/4 correct (out-of-scope at pass@4), ground_truth="no"
    q003: 2/4 correct (in-scope at pass@4), ground_truth="maybe"
    """
    rewards = [
        [[1.0], [0.0], [1.0], [1.0]],   # q001: 3/4 correct
        [[0.0], [0.0], [0.0], [0.0]],   # q002: 0/4 correct
        [[0.0], [1.0], [0.0], [1.0]],   # q003: 2/4 correct
    ]
    df = pd.DataFrame({
        "id": ["q001", "q002", "q003"],
        "rewards": rewards,
        "ground_truth": ["yes", "no", "maybe"],
    })
    path = tmp_path / "pubmedqa_output.parquet"
    df.to_parquet(path)
    return str(path)


@pytest.fixture
def minimal_medmcqa_parquet(tmp_path):
    """Minimal MedMCQA parquet with id/rewards/ground_truth columns — 3 questions, 4 samples each.

    Reward structure: rewards[q][s] is a list of per-step floats (mimics
    main_generation.py multi-turn format). reward > 0 threshold = correct.
    ground_truth uses single letter A-D MCQ format (MedMCQA format).

    q001: 3/4 correct (in-scope at pass@4), ground_truth="A"
    q002: 0/4 correct (out-of-scope at pass@4), ground_truth="B"
    q003: 2/4 correct (in-scope at pass@4), ground_truth="D"
    """
    rewards = [
        [[1.0], [0.0], [1.0], [1.0]],   # q001: 3/4 correct
        [[0.0], [0.0], [0.0], [0.0]],   # q002: 0/4 correct
        [[0.0], [1.0], [0.0], [1.0]],   # q003: 2/4 correct
    ]
    df = pd.DataFrame({
        "id": ["q001", "q002", "q003"],
        "rewards": rewards,
        "ground_truth": ["A", "B", "D"],
    })
    path = tmp_path / "medmcqa_output.parquet"
    df.to_parquet(path)
    return str(path)


# ---------------------------------------------------------------------------
# Phase 13 fixtures — Multi-Model Experiment Harness
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_models_yaml(tmp_path):
    """Write a models.yaml with global defaults and per-model overrides.

    Model A: uses all global defaults (n_samples=4)
    Model B: overrides n_samples=2
    Returns path string to the written YAML file.
    """
    content = """\
global:
  n_samples: 4
  temperature: 0.6
  ks: [1, 4]
  dataset_path: "data/test.parquet"
  oe_base_config: "examples/configs/test_medical_oe_passk.yaml"
  agentic_base_config: "examples/configs/test_medical.yaml"

models:
  - label: "Model A"
    path: "checkpoints/model_a/"
  - label: "Model B"
    path: "checkpoints/model_b/"
    overrides:
      n_samples: 2
"""
    path = tmp_path / "models.yaml"
    path.write_text(content)
    return str(path)


@pytest.fixture
def sample_oe_json(tmp_path):
    """Write a JSON file matching the extended OE schema with manifest."""
    data = {
        "pass_at_k": {"1": 0.33, "4": 0.67},
        "n_questions": 3,
        "n_samples": 4,
        "details": [],
        "manifest": {
            "temperature": 0.6,
            "n_samples": 4,
            "seed": 0,
            "dataset_path": "data/test.parquet",
            "dataset_version_hash": "abc123",
            "prompt_template": "examples/configs/test_medical_oe_passk.yaml",
            "ks": [1, 4],
            "eval_type": "oe",
            "model_path": "checkpoints/model_a/",
            "timestamp": "2026-03-24T00:00:00Z",
        },
    }
    path = tmp_path / "Model_A_oe.json"
    path.write_text(json.dumps(data))
    return str(path)


@pytest.fixture
def sample_agentic_json(tmp_path):
    """Write a JSON file matching the agentic eval schema with manifest."""
    data = {
        "agentic_accuracy": 0.67,
        "n_questions": 3,
        "n_samples": 4,
        "manifest": {
            "temperature": 0.6,
            "n_samples": 4,
            "seed": 0,
            "dataset_path": "data/test.parquet",
            "dataset_version_hash": "abc123",
            "prompt_template": "examples/configs/test_medical.yaml",
            "ks": [],
            "eval_type": "agentic",
            "model_path": "checkpoints/model_a/",
            "timestamp": "2026-03-24T00:00:00Z",
        },
    }
    path = tmp_path / "Model_A_agentic.json"
    path.write_text(json.dumps(data))
    return str(path)


@pytest.fixture
def mismatched_manifest_jsons(tmp_path):
    """Write 2 JSON files where manifest temperature differs (0.6 vs 0.8).

    Returns a list of 2 path strings.
    """
    base_manifest = {
        "n_samples": 4,
        "seed": 0,
        "dataset_path": "data/test.parquet",
        "dataset_version_hash": "abc123",
        "prompt_template": "examples/configs/test_medical_oe_passk.yaml",
        "ks": [1, 4],
        "eval_type": "oe",
        "model_path": "checkpoints/model_a/",
        "timestamp": "2026-03-24T00:00:00Z",
    }
    data_a = {
        "pass_at_k": {"1": 0.33, "4": 0.67},
        "n_questions": 3,
        "n_samples": 4,
        "details": [],
        "manifest": {**base_manifest, "temperature": 0.6, "model_path": "checkpoints/model_a/"},
    }
    data_b = {
        "pass_at_k": {"1": 0.50, "4": 0.80},
        "n_questions": 3,
        "n_samples": 4,
        "details": [],
        "manifest": {**base_manifest, "temperature": 0.8, "model_path": "checkpoints/model_b/"},
    }
    path_a = tmp_path / "Model_A_oe.json"
    path_b = tmp_path / "Model_B_oe.json"
    path_a.write_text(json.dumps(data_a))
    path_b.write_text(json.dumps(data_b))
    return [str(path_a), str(path_b)]
