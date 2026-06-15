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

from typing import List, Tuple
import re

TOOL_CALLING_TOKENS = [
    "med_search",
    "drug_kb",
    "guideline_search",
]


def _postprocess_action(action: str) -> str:
    """Trim everything after the first </answer> or </TOOL_CALLING_TOKEN> tag.
    Answer has highest priority.
    """
    answer_pos = action.find("</answer>")
    if answer_pos != -1:
        return action[:answer_pos] + "</answer>"
    earliest_pos = len(action)
    earliest_tag = None
    for token in TOOL_CALLING_TOKENS:
        closing_tag = f"</{token}>"
        pos = action.find(closing_tag)
        if pos != -1 and pos < earliest_pos:
            earliest_pos = pos
            earliest_tag = closing_tag
    if earliest_tag:
        return action[:earliest_pos] + earliest_tag
    return action


def medical_training_projection(actions: List[str]) -> Tuple[List[str], List[int]]:
    """Project LLM actions to (results, valids) for medical tool tokens.

    Extraction logic (order matters):
        1. Grab the first complete <answer>...</answer> block.
        2. If absent, grab the first complete <TOOL_CALLING_TOKEN>...</TOOL_CALLING_TOKEN> block.
        3. If still absent, store an empty string and set valid=0.

    Validity logic (independent of extraction): valids[i] flips to 0 when
    the original action satisfies any of:
        1. Contains both <TOOL_CALLING_TOKEN> and <answer> tags.
        2. Contains more than one <TOOL_CALLING_TOKEN> tag or more than one <answer> tag.
    """
    results: List[str] = []
    valids: List[int] = [1] * len(actions)

    re_tool_calling_blocks = {}
    re_tool_calling_tags = {}
    for token in TOOL_CALLING_TOKENS:
        re_tool_calling_blocks[token] = re.compile(
            f"<{token}>(.*?)</{token}>", re.IGNORECASE | re.DOTALL
        )
        re_tool_calling_tags[token] = re.compile(f"<{token}>", re.IGNORECASE)

    re_answer_block = re.compile(r"<answer>(.*?)</answer>", re.IGNORECASE | re.DOTALL)
    re_answer_tag = re.compile(r"<answer>", re.IGNORECASE)

    for i, action in enumerate(actions):
        original_action = action
        trimmed_action = _postprocess_action(action)

        m = re_answer_block.search(trimmed_action)
        if m:
            results.append(f"<answer>{m.group(1).strip()}</answer>")
        else:
            found = False
            for token in TOOL_CALLING_TOKENS:
                m = re_tool_calling_blocks[token].search(trimmed_action)
                if m:
                    results.append(f"<{token}>{m.group(1).strip()}</{token}>")
                    found = True
                    break
            if not found:
                results.append("")
                valids[i] = 0

        n_tool_calling = sum(
            len(re_tool_calling_tags[t].findall(original_action))
            for t in TOOL_CALLING_TOKENS
        )
        n_answer = len(re_answer_tag.findall(original_action))

        if n_tool_calling and n_answer:
            valids[i] = 0
            continue
        if n_tool_calling > 1 or n_answer > 1:
            valids[i] = 0

    return results, valids
