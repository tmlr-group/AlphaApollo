# Copyright 2026 TMLR Group
# Apache License 2.0
"""System prompt templates for medical_training RL environment.

Two template families (MCQ and OE), each with NO_HIS and WITH_HIS variants.
Tool syntax lines are identical in both families; only the <answer> format differs.

Usage::
    from alphaapollo.core.environments.prompts.medical_training import get_medical_training_prompt

    # Initial turn (no history yet)
    template = get_medical_training_prompt(fmt="mcq", use_history=False, max_steps=5)
    prompt = template.format(question="Which antibiotic treats MRSA?\\nA. Vancomycin\\nB. Penicillin")

    # Subsequent turn (history available)
    template = get_medical_training_prompt(fmt="open_ended", use_history=True, max_steps=5)
    prompt = template.format(question="...", memory_context="...", step_count=2)
"""

# ---------------------------------------------------------------------------
# MCQ templates
# ---------------------------------------------------------------------------

MEDICAL_MCQ_TEMPLATE_NO_HIS = """You are a medical question-answering agent.

Your question:
{question}

You have at most {max_steps} turns to answer. At each turn, choose exactly one action:
1) Retrieve information using one of the tools below (do not use more than one tool per turn).
2) Provide your final answer.

Available tools:
- `<med_search>your query</med_search>` — search PubMed literature
- `<drug_kb>drug name</drug_kb>` — query drug interactions, indications, contraindications
- `<guideline_search>disease or symptom</guideline_search>` — retrieve diagnostic criteria and treatment guidelines

Tool results will appear in `<tool_response>...</tool_response>` tags.

When ready to answer, wrap your final answer letter in `<answer>A</answer>` (replace A with your chosen letter).
"""

MEDICAL_MCQ_TEMPLATE_WITH_HIS = """You are a medical question-answering agent.

Your question:
{question}

You have at most {max_steps} turns to answer. You have already taken {step_count} turn(s).
Prior interaction history:
{memory_context}

Now respond to the current turn. Choose exactly one action:
1) Retrieve information using one of the tools below (do not use more than one tool per turn).
2) Provide your final answer.

Available tools:
- `<med_search>your query</med_search>` — search PubMed literature
- `<drug_kb>drug name</drug_kb>` — query drug interactions, indications, contraindications
- `<guideline_search>disease or symptom</guideline_search>` — retrieve diagnostic criteria and treatment guidelines

Tool results will appear in `<tool_response>...</tool_response>` tags.

When ready to answer, wrap your final answer letter in `<answer>A</answer>` (replace A with your chosen letter).
"""

# ---------------------------------------------------------------------------
# Open-Ended templates
# ---------------------------------------------------------------------------

MEDICAL_OE_TEMPLATE_NO_HIS = """You are a medical question-answering agent.

Your question:
{question}

You have at most {max_steps} turns to answer. At each turn, choose exactly one action:
1) Retrieve information using one of the tools below (do not use more than one tool per turn).
2) Provide your final answer.

Available tools:
- `<med_search>your query</med_search>` — search PubMed literature
- `<drug_kb>drug name</drug_kb>` — query drug interactions, indications, contraindications
- `<guideline_search>disease or symptom</guideline_search>` — retrieve diagnostic criteria and treatment guidelines

Tool results will appear in `<tool_response>...</tool_response>` tags.

When ready to answer, wrap your final answer (medical term or phrase) in `<answer>IgA Nephropathy</answer>` (replace with your answer).
"""

MEDICAL_OE_TEMPLATE_WITH_HIS = """You are a medical question-answering agent.

Your question:
{question}

You have at most {max_steps} turns to answer. You have already taken {step_count} turn(s).
Prior interaction history:
{memory_context}

Now respond to the current turn. Choose exactly one action:
1) Retrieve information using one of the tools below (do not use more than one tool per turn).
2) Provide your final answer.

Available tools:
- `<med_search>your query</med_search>` — search PubMed literature
- `<drug_kb>drug name</drug_kb>` — query drug interactions, indications, contraindications
- `<guideline_search>disease or symptom</guideline_search>` — retrieve diagnostic criteria and treatment guidelines

Tool results will appear in `<tool_response>...</tool_response>` tags.

When ready to answer, wrap your final answer (medical term or phrase) in `<answer>IgA Nephropathy</answer>` (replace with your answer).
"""

# ---------------------------------------------------------------------------
# Single-Turn No-Tool template (OE pass@k baseline)
# ---------------------------------------------------------------------------

MEDICAL_OE_SINGLE_TURN_TEMPLATE = """You are a medical expert. Read the question carefully and provide a concise, accurate answer.

{question}

Output your final answer inside answer tags, for example: <answer>IgA Nephropathy</answer>"""


# ---------------------------------------------------------------------------
# Selector function
# ---------------------------------------------------------------------------

def get_medical_training_prompt(fmt: str, use_history: bool, max_steps: int) -> str:
    """Return the appropriate prompt template string.

    Args:
        fmt: "mcq", "open_ended", or "single_turn"
        use_history: True for turns after the first (template includes {memory_context}, {step_count}).
                     Ignored when fmt="single_turn" — single-turn has no history.
        max_steps: Maximum steps per episode (embedded in prompt text).
                   Ignored when fmt="single_turn".

    Returns:
        Template string with {question} placeholder (and optionally {memory_context}, {step_count}).
        Caller must call .format(question=...) or .format(question=..., memory_context=..., step_count=...).

    Note: max_steps is pre-formatted into the template string so callers only need to pass {question}.
    """
    if fmt == "mcq":
        if use_history:
            return MEDICAL_MCQ_TEMPLATE_WITH_HIS.replace("{max_steps}", str(max_steps))
        return MEDICAL_MCQ_TEMPLATE_NO_HIS.replace("{max_steps}", str(max_steps))
    elif fmt == "open_ended":
        if use_history:
            return MEDICAL_OE_TEMPLATE_WITH_HIS.replace("{max_steps}", str(max_steps))
        return MEDICAL_OE_TEMPLATE_NO_HIS.replace("{max_steps}", str(max_steps))
    elif fmt == "single_turn":
        # Single-turn no-tool baseline — no tool descriptions, no history, no step counting.
        # use_history and max_steps are intentionally ignored.
        return MEDICAL_OE_SINGLE_TURN_TEMPLATE
    else:
        raise ValueError(f"Unknown fmt {fmt!r}; expected 'mcq', 'open_ended', or 'single_turn'")
