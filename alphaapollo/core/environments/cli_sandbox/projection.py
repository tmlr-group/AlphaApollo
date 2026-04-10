"""Action projection for CLI sandbox RL training.

Extracts <bash_command>...</bash_command> or <answer>...</answer> from LLM output.
"""
from typing import List, Tuple
import re


def _postprocess_action(action: str) -> str:
    """Trim everything after the first closing </answer> or </bash_command> tag."""
    answer_pos = action.find("</answer>")
    if answer_pos != -1:
        return action[:answer_pos] + "</answer>"
    bash_pos = action.find("</bash_command>")
    if bash_pos != -1:
        return action[:bash_pos] + "</bash_command>"
    return action


def cli_sandbox_projection(actions: List[str]) -> Tuple[List[str], List[int]]:
    """Project LLM actions into (results, valids).

    Extraction priority:
    1. <answer>...</answer> block (terminal action)
    2. <bash_command>...</bash_command> block
    3. Empty string (invalid)

    Validity: 0 if both <bash_command> and <answer> present,
    or if multiple of either tag found, or if no tag found.
    """
    results: List[str] = []
    valids: List[int] = [1] * len(actions)

    re_bash_block = re.compile(r"<bash_command>(.*?)</bash_command>", re.IGNORECASE | re.DOTALL)
    re_bash_tag = re.compile(r"<bash_command>", re.IGNORECASE)
    re_answer_block = re.compile(r"<answer>(.*?)</answer>", re.IGNORECASE | re.DOTALL)
    re_answer_tag = re.compile(r"<answer>", re.IGNORECASE)

    for i, action in enumerate(actions):
        original_action = action
        trimmed = _postprocess_action(action)

        # Extraction: answer has priority
        m = re_answer_block.search(trimmed)
        if m:
            results.append(f"<answer>{m.group(1).strip()}</answer>")
        else:
            m = re_bash_block.search(trimmed)
            if m:
                results.append(f"<bash_command>{m.group(1).strip()}</bash_command>")
            else:
                results.append("")
                valids[i] = 0

        # Validity checks
        n_bash = len(re_bash_tag.findall(original_action))
        n_answer = len(re_answer_tag.findall(original_action))

        if n_bash and n_answer:
            valids[i] = 0
        elif n_bash > 1 or n_answer > 1:
            valids[i] = 0

    return results, valids
