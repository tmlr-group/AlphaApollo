# Copyright 2025 Nanyang Technological University (NTU), Singapore
# and the verl-agent team.
# Licensed under the Apache License, Version 2.0.

"""Action projection for Sokoban."""

from __future__ import annotations

import re
from collections.abc import Sequence

_ACTION = re.compile(r"<action>(.*?)</action>", re.IGNORECASE | re.DOTALL)
_THINK = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)
_MOVES = {"up": 1, "down": 2, "left": 3, "right": 4, "still": 0}
_MOVE_NAMES = {value: name.capitalize() for name, value in _MOVES.items()}


def sokoban_action_text(action: int) -> str:
    """Render one executed gym-sokoban action for model-facing history."""

    if isinstance(action, bool) or not isinstance(action, int):
        raise TypeError("Sokoban action must be an integer")
    try:
        return _MOVE_NAMES[action]
    except KeyError as exc:
        raise ValueError(f"Unsupported Sokoban action: {action!r}") from exc


def sokoban_projection(
    responses: Sequence[str],
    *,
    require_think: bool = True,
    return_validity_details: bool = False,
) -> tuple[list[int], list[int]] | tuple[list[int], list[int], list[int], list[int]]:
    """Map one action block to gym-sokoban's integer actions.

    Set ``return_validity_details`` to distinguish response-format validity
    from whether the extracted move is understood by the environment.
    """

    actions: list[int] = []
    valids: list[int] = []
    response_format_valids: list[int] = []
    env_action_valids: list[int] = []
    for response in responses:
        matches = _ACTION.findall(response or "")
        candidate = matches[0].strip().casefold() if len(matches) == 1 else ""
        action = _MOVES.get(candidate, 0)
        response_format_valid = len(matches) == 1 and bool(candidate)
        if require_think and not _THINK.search(response or ""):
            response_format_valid = False
        env_action_valid = candidate in _MOVES and candidate != "still"
        actions.append(action)
        response_format_valids.append(int(response_format_valid))
        env_action_valids.append(int(env_action_valid))
        valids.append(int(response_format_valid and env_action_valid))
    if return_validity_details:
        return actions, valids, response_format_valids, env_action_valids
    return actions, valids
