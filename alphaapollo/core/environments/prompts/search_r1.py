# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""System prompt templates for search_r1 RL environment.

Mirrors the Search-R1 protocol: <think> reasoning -> <search>query</search> tool
call -> <information>retrieved_docs</information> observation -> ... ->
<answer>final</answer>.

Two variants: NO_HIS (initial turn) and WITH_HIS (subsequent turns with memory
context). Only open-ended format is supported -- NQ / HotpotQA answers are
short spans, not multiple-choice letters.

Usage::
    from alphaapollo.core.environments.prompts.search_r1 import get_search_r1_prompt

    template = get_search_r1_prompt(use_history=False, max_steps=5)
    prompt = template.format(question="Who wrote Hamlet?")
"""

SEARCH_R1_TEMPLATE_NO_HIS = """You are a question-answering agent with access to a Wikipedia search tool.

Your question:
{question}

You have at most {max_steps} turns. At each turn, choose exactly one action:
1) Retrieve information with the search tool (one query per turn).
2) Provide your final answer.

Tool usage:
- `<search>your natural-language query</search>` -- retrieve top Wikipedia passages.
- Retrieved passages appear inside `<information>...</information>` tags.

Wrap internal reasoning in `<think>...</think>` before the tool call or the final answer.

When ready to answer, wrap a concise final answer (entity name, short phrase, or number) in
`<answer>your answer</answer>`. Do not add explanations inside the answer tag.
"""

SEARCH_R1_TEMPLATE_WITH_HIS = """You are a question-answering agent with access to a Wikipedia search tool.

Your question:
{question}

You have at most {max_steps} turns. You have already taken {step_count} turn(s).
Prior interaction history:
{memory_context}

Now respond to the current turn. Choose exactly one action:
1) Retrieve information with the search tool (one query per turn).
2) Provide your final answer.

Tool usage:
- `<search>your natural-language query</search>` -- retrieve top Wikipedia passages.
- Retrieved passages appear inside `<information>...</information>` tags.

Wrap internal reasoning in `<think>...</think>` before the tool call or the final answer.

When ready to answer, wrap a concise final answer (entity name, short phrase, or number) in
`<answer>your answer</answer>`. Do not add explanations inside the answer tag.
"""


def get_search_r1_prompt(use_history: bool, max_steps: int) -> str:
    """Return the Search-R1 prompt template string.

    Args:
        use_history: True after the first turn (adds memory context + step_count).
        max_steps:   Maximum turns per episode (baked into the template text).

    Returns:
        A template string with at least a ``{question}`` placeholder, plus
        ``{memory_context}`` and ``{step_count}`` when ``use_history=True``.
    """
    if use_history:
        return SEARCH_R1_TEMPLATE_WITH_HIS.replace("{max_steps}", str(max_steps))
    return SEARCH_R1_TEMPLATE_NO_HIS.replace("{max_steps}", str(max_steps))
