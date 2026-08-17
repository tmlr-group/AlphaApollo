# Copyright 2025 Nanyang Technological University (NTU), Singapore
# and the verl-agent team.
# Licensed under the Apache License, Version 2.0.

"""Action projection for the Search-R1-style environment."""

from __future__ import annotations

import re
from collections.abc import Sequence

# Deliberately not ``grader.text.answer_block``: that returns the *last*
# complete block, which is what a grader must read. Projection takes the
# *first* block and counts bare tags, because a response carrying two blocks is
# a format violation here rather than a later answer superseding an earlier one.
# Sharing one scan would change which responses are marked invalid.
_SEARCH_BLOCK = re.compile(r"<search>(.*?)</search>", re.IGNORECASE | re.DOTALL)
_ANSWER_BLOCK = re.compile(r"<answer>(.*?)</answer>", re.IGNORECASE | re.DOTALL)
_SEARCH_TAG = re.compile(r"<search>", re.IGNORECASE)
_ANSWER_TAG = re.compile(r"<answer>", re.IGNORECASE)


def search_projection(
    actions: Sequence[str],
    *,
    return_validity_details: bool = False,
) -> tuple[list[str], list[int]] | tuple[list[str], list[int], list[int], list[int]]:
    """Extract one search or answer block and flag ambiguous responses."""

    projected: list[str] = []
    valids: list[int] = []
    response_format_valids: list[int] = []
    env_action_valids: list[int] = []
    for response in actions:
        response = response or ""
        search_matches = _SEARCH_BLOCK.findall(response)
        answer_matches = _ANSWER_BLOCK.findall(response)
        search_tags = len(_SEARCH_TAG.findall(response))
        answer_tags = len(_ANSWER_TAG.findall(response))
        response_format_valid = not (
            (search_tags and answer_tags) or search_tags > 1 or answer_tags > 1
        )
        if search_matches:
            candidate = search_matches[0].strip()
            projected.append(f"<search>{candidate}</search>")
        elif answer_matches:
            candidate = answer_matches[0].strip()
            projected.append(f"<answer>{candidate}</answer>")
        else:
            candidate = ""
            projected.append("")
            response_format_valid = False
        env_action_valid = bool(candidate)
        response_format_valids.append(int(response_format_valid))
        env_action_valids.append(int(env_action_valid))
        valids.append(int(response_format_valid and env_action_valid))
    if return_validity_details:
        return projected, valids, response_format_valids, env_action_valids
    return projected, valids
