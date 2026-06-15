# Copyright 2026 TMLR Group
# Apache License 2.0
"""Prompt templates for Tool Feedback Modeling (Tool-FM).

f_FM(x, a_t) is the prompt given to the policy when training it to predict
what a tool would return given a question context and a tool-calling action.
This is the tool-reasoning analogue of the judge-critique prompt in RLTF-FM.
"""

TOOL_FM_MEDICAL_PROMPT = """\
You are a medical knowledge retrieval system.

Question:
{question}

Tool call issued:
{tool_call}

Predict the medical information that would be retrieved for this query:"""

TOOL_FM_MATH_PROMPT = """\
You are a mathematical computation assistant.

Question:
{question}

Tool call issued:
{tool_call}

Predict the output that the tool would return for this computation:"""

TOOL_FM_GENERAL_PROMPT = """\
You are an intelligent tool execution assistant.

Question:
{question}

Tool call issued:
{tool_call}

Predict the response that the tool would return:"""


def get_tool_fm_prompt(domain: str = "medical") -> str:
    """Return the FM prompt template for the given domain.

    The template has placeholders {question} and {tool_call}.

    Supported domains:
        ``medical``      — medical knowledge retrieval
        ``math`` / ``informal_math`` — mathematical computation tools
        ``general``      — domain-agnostic fallback
    """
    if domain == "medical":
        return TOOL_FM_MEDICAL_PROMPT
    if domain in ("math", "informal_math"):
        return TOOL_FM_MATH_PROMPT
    if domain == "general":
        return TOOL_FM_GENERAL_PROMPT
    raise ValueError(f"Unknown domain {domain!r} for tool FM prompt")
