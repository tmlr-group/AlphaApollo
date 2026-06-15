import re
from typing import List, Tuple


TOOL_CALLING_TOKENS = [
    "python_code",
    "perturbation_plan",
    "perturbation_prediction_check",
    "perturbation_data_summary",
    "perturbation_baseline",
    "perturbation_validate",
    "perturbation_model",
    # OpenAI-style fallback wrapper. Qwen3-Instruct often emits this when the
    # prompt asks the model to "generate"/"create" something. env._parse_action
    # peeks at the inner JSON's tool_name field to route to a real tool.
    "tool_call",
]


def _postprocess_action(action: str) -> str:
    report_pos = action.find("</report>")
    if report_pos != -1:
        return action[:report_pos] + "</report>"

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


def perturbation_prediction_evolving_projection(actions: List[str]) -> Tuple[List[str], List[int]]:
    results: List[str] = []
    valids: List[int] = [1] * len(actions)

    re_tool_blocks = {}
    re_tool_tags = {}
    for token in TOOL_CALLING_TOKENS:
        re_tool_blocks[token] = re.compile(
            f"<{token}>(.*?)</{token}>",
            re.IGNORECASE | re.DOTALL,
        )
        re_tool_tags[token] = re.compile(f"<{token}>", re.IGNORECASE)

    re_answer_block = re.compile(r"<answer>(.*?)</answer>", re.IGNORECASE | re.DOTALL)
    re_answer_tag = re.compile(r"<answer>", re.IGNORECASE)
    re_report_block = re.compile(r"<report>(.*?)</report>", re.IGNORECASE | re.DOTALL)
    re_report_tag = re.compile(r"<report>", re.IGNORECASE)

    for i, action in enumerate(actions):
        original_action = action or ""
        trimmed_action = _postprocess_action(original_action)

        m_report = re_report_block.search(trimmed_action)
        if m_report:
            results.append(f"<report>{m_report.group(1).strip()}</report>")
        else:
            m_answer = re_answer_block.search(trimmed_action)
            if m_answer:
                results.append(f"<answer>{m_answer.group(1).strip()}</answer>")
            else:
                found = False
                for token in TOOL_CALLING_TOKENS:
                    m_tool = re_tool_blocks[token].search(trimmed_action)
                    if m_tool:
                        results.append(f"<{token}>{m_tool.group(1).strip()}</{token}>")
                        found = True
                        break
                # Fallback: markdown ```python ... ``` → treat as python_code
                if not found:
                    m_md = re.search(r"```python\s*\n(.*?)```", trimmed_action, re.DOTALL)
                    if m_md:
                        results.append(f"<python_code>{m_md.group(1).strip()}</python_code>")
                        found = True
                if not found:
                    results.append("")
                    valids[i] = 0

        n_tool_calling = sum(len(re_tool_tags[token].findall(original_action)) for token in TOOL_CALLING_TOKENS)
        n_answer = len(re_answer_tag.findall(original_action))
        n_report = len(re_report_tag.findall(original_action))

        if n_tool_calling and (n_answer or n_report):
            valids[i] = 0
            continue
        if n_tool_calling > 1 or n_answer > 1 or n_report > 1:
            valids[i] = 0

    return results, valids


def _test_projection():
    actions = [
        "abc<python_code>print(1)</python_code>tail",
        "abc<perturbation_prediction_check>{\"prediction_file\":\"x.h5ad\"}</perturbation_prediction_check>tail",
        "abc<perturbation_baseline>{\"method\":\"additive_mean\"}</perturbation_baseline>tail",
        "abc<answer>{\"prediction_file\":\"x.h5ad\"}</answer>tail",
        "<perturbation_prediction_check>{}</perturbation_prediction_check><answer>{}</answer>",
    ]
    results, valids = perturbation_prediction_evolving_projection(actions)
    print(f"results: {results}")
    print(f"valids: {valids}")


if __name__ == "__main__":
    _test_projection()
