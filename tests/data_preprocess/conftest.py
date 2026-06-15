"""Shared pytest fixtures for data_preprocess tests.

All fixtures use in-memory data — no HuggingFace downloads, no GPU required.
"""
import pytest


@pytest.fixture
def minimal_mcq_row():
    """Minimal raw HuggingFace-style MCQ row matching MedQA field structure."""
    return {
        "question": "Which of the following is the most common cause of community-acquired pneumonia?",
        "options": {"A": "Streptococcus pneumoniae", "B": "Klebsiella pneumoniae", "C": "Staphylococcus aureus", "D": "Haemophilus influenzae"},
        "answer": "A",
        "metamap_phrases": ["community-acquired pneumonia", "Streptococcus pneumoniae"],
    }


@pytest.fixture
def minimal_medxpertqa_row():
    """Minimal raw row matching MedXpertQA field structure."""
    return {
        "question": "A 45-year-old presents with chest pain. What is the diagnosis?",
        "options": ["A. Angina", "B. MI", "C. GERD", "D. Costochondritis"],
        "answer": "B",
        "explanation": "Elevated troponin confirms MI.",
    }


@pytest.fixture
def minimal_medagentsbench_row():
    """Minimal raw row matching MedAgentsBench EHR field structure (GitHub data).

    Fields from stanfordmlgroup/MedAgentBench test_data_v2.json:
    {id, instruction, context, sol, eval_MRN}
    """
    return {
        "id": "test_001",
        "instruction": "Review the patient's medication list and identify any drug interactions.",
        "context": "Patient MRN-001: 68-year-old male on warfarin 5mg daily and aspirin 81mg daily.",
        "sol": ["The combination of warfarin and aspirin increases bleeding risk significantly."],
        "eval_MRN": "MRN-001",
    }


@pytest.fixture
def minimal_oe_row():
    """Minimal raw HuggingFace-style open-ended row matching medical-o1 field structure."""
    return {
        "question": "What is the most common cause of nephrotic syndrome in adults?",
        "response": "<think>Membranous nephropathy is the leading cause in adults...</think>",
        "final_answer": "Membranous nephropathy",
    }


@pytest.fixture
def minimal_mmlu_pro_row():
    """Minimal raw row matching MMLU-Pro HuggingFace field structure.

    TIGER-Lab/MMLU-Pro: 10-choice MCQ with answer letter A-J.
    """
    return {
        "question_id": 1001,
        "question": "Which of the following is the primary mechanism of action of beta-blockers in heart failure?",
        "options": [
            "Increase heart rate",
            "Block sympathetic stimulation to reduce myocardial oxygen demand",
            "Increase preload",
            "Activate renin-angiotensin system",
            "Increase afterload",
            "Block calcium channels",
            "Activate parasympathetic nervous system",
            "Increase contractility",
            "Vasodilation via nitric oxide",
            "Block aldosterone receptors",
        ],
        "answer": "B",
        "answer_index": 1,
        "cot_content": "",
        "category": "Health",
        "src": "mmlu",
    }


@pytest.fixture
def minimal_pubmedqa_row():
    """Minimal raw row matching PubMedQA pqa_labeled HuggingFace field structure."""
    return {
        "pubid": 12345678,
        "question": "Does metformin reduce cardiovascular mortality in type 2 diabetes?",
        "context": {
            "contexts": [
                "Metformin is the first-line agent for type 2 diabetes. "
                "Several trials have examined its effect on cardiovascular outcomes."
            ],
            "labels": ["BACKGROUND"],
            "meshes": ["Metformin", "Diabetes Mellitus, Type 2", "Cardiovascular Diseases"],
        },
        "long_answer": "Metformin reduces cardiovascular mortality compared to other antidiabetic agents.",
        "final_decision": "yes",
    }


@pytest.fixture
def minimal_medmcqa_row():
    """Minimal raw row matching MedMCQA HuggingFace field structure.

    cop is 0-indexed: 0=A, 1=B, 2=C, 3=D
    """
    return {
        "id": "medmcqa_001",
        "question": "A patient presents with chest pain radiating to the left arm. Most likely diagnosis?",
        "opa": "Myocardial infarction",
        "opb": "Pulmonary embolism",
        "opc": "Aortic dissection",
        "opd": "Costochondritis",
        "cop": 0,  # 0 = A = "Myocardial infarction"
        "choice_type": "single",
        "exp": "Classic presentation of MI with radiation to left arm.",
        "subject_name": "Medicine",
        "topic_name": "Cardiology",
    }


@pytest.fixture
def expected_schema_columns():
    """The exact column names every output parquet must have."""
    return ["data_source", "prompt", "ability", "reward_model", "extra_info", "metadata", "env_kwargs"]
