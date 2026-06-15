# Copyright 2026 TMLR Group
# Apache License 2.0
"""Prompt templates for RLTF two-stage (y1 -> critique -> y2) training.

Three template families:
  - JUDGE: ask vLLM judge to output Verdict + Critique
  - STAGE1: initial solve attempt (y1)
  - STAGE2: refined solve attempt (y2) conditioned on critique

Both math and medical domains are supported.
"""

# ---------------------------------------------------------------------------
# Judge prompts  (domain-specific, used by RLTFJudge)
# ---------------------------------------------------------------------------

RLTF_JUDGE_MATH = """You are an expert mathematics judge. Evaluate the student's solution and provide detailed feedback.

Problem:
{question}

Correct answer: {ground_truth}

Student's solution:
{answer}

Respond EXACTLY in this format (no extra text before or after):
Verdict: CORRECT
Critique: <one paragraph explaining what was done correctly and reinforcing the key insight>

OR

Verdict: INCORRECT
Critique: <one paragraph identifying the specific error, explaining the correct reasoning, and outlining a clear path to the right answer>"""


RLTF_JUDGE_MEDICAL_MCQ = """You are a medical expert judge. Evaluate the student's answer to a multiple-choice medical question.

Question:
{question}

Correct answer: {ground_truth}

Student's answer:
{answer}

Respond EXACTLY in this format (no extra text before or after):
Verdict: CORRECT
Critique: <one paragraph explaining why this choice is correct, reinforcing the clinical reasoning>

OR

Verdict: INCORRECT
Critique: <one paragraph identifying what is wrong, explaining the correct clinical reasoning, and pointing to the right answer option>"""


RLTF_JUDGE_MEDICAL_OE = """You are a medical expert judge. Evaluate the student's answer to an open-ended medical question.

Question:
{question}

Correct answer: {ground_truth}

Student's answer:
{answer}

Respond EXACTLY in this format (no extra text before or after):
Verdict: CORRECT
Critique: <one paragraph affirming the key clinical concepts and any important nuances>

OR

Verdict: INCORRECT
Critique: <one paragraph identifying the error, explaining the correct medical concept, and guiding towards the right answer>"""


# ---------------------------------------------------------------------------
# Stage 1 prompts  (initial attempt, y1)
# Reuse existing informal_math and medical prompts by delegating to their
# get_* helpers — these templates are only needed for the refinement stage.
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Stage 2 prompts  (refinement, y2)  — model sees y1 + critique
# ---------------------------------------------------------------------------

RLTF_STAGE2_MATH_NO_TOOL = """You are a math problem solver. You previously attempted this problem and received expert feedback.

Problem:
{question}

Your previous attempt:
{y1}

Expert feedback:
{critique}

Carefully read the feedback and produce a corrected, complete solution. Show your reasoning inside <think> </think> tags, then give your final answer inside <answer> </answer> using LaTeX, e.g. \\boxed{{...}}."""


RLTF_STAGE2_MATH_PYTHON = """You are a math problem solver. You previously attempted this problem and received expert feedback.

Problem:
{question}

Your previous attempt:
{y1}

Expert feedback:
{critique}

Carefully read the feedback and produce a corrected, complete solution.
Show your reasoning inside <think> </think> tags, then choose exactly one action:
1) <python_code>...</python_code> — run Python to verify or compute, then inspect the <tool_response>
2) <answer>...</answer> — your final answer in LaTeX, e.g. \\boxed{{...}}"""


RLTF_STAGE2_MEDICAL_MCQ = """You are a medical question-answering agent. You previously attempted this question and received expert feedback.

Question:
{question}

Your previous attempt:
{y1}

Expert feedback:
{critique}

Read the feedback carefully, then provide your corrected final answer.
Wrap your answer letter in <answer>A</answer> (replace A with your chosen letter)."""


RLTF_STAGE2_MEDICAL_OE = """You are a medical question-answering agent. You previously attempted this question and received expert feedback.

Question:
{question}

Your previous attempt:
{y1}

Expert feedback:
{critique}

Read the feedback carefully, then provide your corrected final answer.
Wrap your answer in <answer>IgA Nephropathy</answer> (replace with your answer)."""


# ---------------------------------------------------------------------------
# Stage 2 prompts WITH TOOLS — model can query knowledge bases before answering
# ---------------------------------------------------------------------------

RLTF_STAGE2_MEDICAL_MCQ_WITH_TOOLS = """You are a medical question-answering agent. You previously attempted this question and received expert feedback.

Question:
{question}

Your previous attempt:
{y1}

Expert feedback:
{critique}

Read the feedback carefully. You may use medical tools to look up relevant information before answering.

Available tools:
- `<med_search>your query</med_search>` — search PubMed literature
- `<drug_kb>drug name</drug_kb>` — query drug interactions, indications, contraindications
- `<guideline_search>disease or symptom</guideline_search>` — retrieve diagnostic criteria and treatment guidelines

Tool results will appear in `<tool_response>...</tool_response>` tags.

Choose exactly one action per turn:
1) Use a tool to look up information
2) Provide your corrected final answer: wrap your answer letter in `<answer>A</answer>` (replace A with your chosen letter)."""


RLTF_STAGE2_MEDICAL_OE_WITH_TOOLS = """You are a medical question-answering agent. You previously attempted this question and received expert feedback.

Question:
{question}

Your previous attempt:
{y1}

Expert feedback:
{critique}

Read the feedback carefully. You may use medical tools to look up relevant information before answering.

Available tools:
- `<med_search>your query</med_search>` — search PubMed literature
- `<drug_kb>drug name</drug_kb>` — query drug interactions, indications, contraindications
- `<guideline_search>disease or symptom</guideline_search>` — retrieve diagnostic criteria and treatment guidelines

Tool results will appear in `<tool_response>...</tool_response>` tags.

Choose exactly one action per turn:
1) Use a tool to look up information
2) Provide your corrected final answer: wrap your answer in `<answer>IgA Nephropathy</answer>` (replace with your answer)."""


# ---------------------------------------------------------------------------
# Within-stage continuation prompts — used when a tool call was just executed
# The full prompt includes history of prior tool interactions within the stage.
# ---------------------------------------------------------------------------

RLTF_STAGE1_MCQ_CONTINUATION = """You are a medical question-answering agent.

Question:
{question}

You have taken {step_count} tool action(s) so far. Prior interactions in this reasoning attempt:
{history}

Continue. Choose exactly one action:
1) Use a tool: `<med_search>query</med_search>`, `<drug_kb>drug name</drug_kb>`, or `<guideline_search>disease/symptom</guideline_search>`
2) Provide your final answer: `<answer>A</answer>` (replace A with your chosen letter)"""


RLTF_STAGE1_OE_CONTINUATION = """You are a medical question-answering agent.

Question:
{question}

You have taken {step_count} tool action(s) so far. Prior interactions in this reasoning attempt:
{history}

Continue. Choose exactly one action:
1) Use a tool: `<med_search>query</med_search>`, `<drug_kb>drug name</drug_kb>`, or `<guideline_search>disease/symptom</guideline_search>`
2) Provide your final answer: `<answer>IgA Nephropathy</answer>` (replace with your answer)"""


RLTF_STAGE2_MCQ_CONTINUATION = """You are a medical question-answering agent revising your previous answer.

Question:
{question}

Your previous attempt:
{y1}

Expert feedback:
{critique}

You have taken {step_count} tool action(s) so far in this revision. Prior interactions:
{history}

Continue. Choose exactly one action:
1) Use a tool: `<med_search>query</med_search>`, `<drug_kb>drug name</drug_kb>`, or `<guideline_search>disease/symptom</guideline_search>`
2) Provide your corrected final answer: `<answer>A</answer>` (replace A with your chosen letter)"""


RLTF_STAGE2_OE_CONTINUATION = """You are a medical question-answering agent revising your previous answer.

Question:
{question}

Your previous attempt:
{y1}

Expert feedback:
{critique}

You have taken {step_count} tool action(s) so far in this revision. Prior interactions:
{history}

Continue. Choose exactly one action:
1) Use a tool: `<med_search>query</med_search>`, `<drug_kb>drug name</drug_kb>`, or `<guideline_search>disease/symptom</guideline_search>`
2) Provide your corrected final answer: `<answer>IgA Nephropathy</answer>` (replace with your answer)"""


# ---------------------------------------------------------------------------
# Selector helpers
# ---------------------------------------------------------------------------

def get_rltf_judge_prompt(domain: str, fmt: str = "open_ended") -> str:
    """Return the judge prompt template for a given domain.

    Args:
        domain: "math" or "medical"
        fmt: for medical — "mcq" or "open_ended"; ignored for math

    Returns:
        Template string with {question}, {ground_truth}, {answer} placeholders.
    """
    if domain == "math":
        return RLTF_JUDGE_MATH
    elif domain == "medical":
        if fmt == "mcq":
            return RLTF_JUDGE_MEDICAL_MCQ
        return RLTF_JUDGE_MEDICAL_OE
    raise ValueError(f"Unknown domain {domain!r}; expected 'math' or 'medical'")


def get_rltf_stage2_prompt(domain: str, fmt: str = "open_ended", enable_python: bool = False, enable_tools: bool = False) -> str:
    """Return the stage-2 (refinement) prompt template.

    Args:
        domain: "math" or "medical"
        fmt: for medical — "mcq" or "open_ended"; ignored for math
        enable_python: for math — whether to include python_code tool
        enable_tools: for medical — whether to include medical tool descriptions

    Returns:
        Template string with {question}, {y1}, {critique} placeholders.
    """
    if domain == "math":
        if enable_python:
            return RLTF_STAGE2_MATH_PYTHON
        return RLTF_STAGE2_MATH_NO_TOOL
    elif domain == "medical":
        if enable_tools:
            if fmt == "mcq":
                return RLTF_STAGE2_MEDICAL_MCQ_WITH_TOOLS
            return RLTF_STAGE2_MEDICAL_OE_WITH_TOOLS
        if fmt == "mcq":
            return RLTF_STAGE2_MEDICAL_MCQ
        return RLTF_STAGE2_MEDICAL_OE
    raise ValueError(f"Unknown domain {domain!r}; expected 'math' or 'medical'")


def get_rltf_stage1_continuation_prompt(fmt: str = "mcq") -> str:
    """Return the stage-1 continuation prompt (used after a tool call within y1).

    Template has placeholders: {question}, {step_count}, {history}
    """
    if fmt == "mcq":
        return RLTF_STAGE1_MCQ_CONTINUATION
    return RLTF_STAGE1_OE_CONTINUATION


def get_rltf_stage2_continuation_prompt(fmt: str = "mcq") -> str:
    """Return the stage-2 continuation prompt (used after a tool call within y2).

    Template has placeholders: {question}, {y1}, {critique}, {step_count}, {history}
    """
    if fmt == "mcq":
        return RLTF_STAGE2_MCQ_CONTINUATION
    return RLTF_STAGE2_OE_CONTINUATION


def format_tool_history(history: list) -> str:
    """Format a list of {action, tool_response} dicts into a readable history string."""
    lines = []
    for i, entry in enumerate(history, 1):
        action = entry.get("action", "")
        tool_response = entry.get("tool_response", "")
        lines.append(f"[Action {i}: {action!r}, Observation {i}: {tool_response!r}]")
    return "\n".join(lines)
