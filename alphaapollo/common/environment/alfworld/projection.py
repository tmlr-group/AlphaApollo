"""Action projection for ALFWorld text environments."""

from __future__ import annotations

import re
from collections.abc import Sequence

_ACTION_BLOCK = re.compile(r"<action>(.*?)</action>", re.IGNORECASE | re.DOTALL)
_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)


def _canonical_action(action: str, action_pool: Sequence[str] | None) -> str | None:
    if action_pool is None:
        return action
    by_casefold = {candidate.casefold(): candidate for candidate in action_pool}
    return by_casefold.get(action.casefold())


def alfworld_projection(
    actions: Sequence[str],
    action_pools: Sequence[Sequence[str]] | None = None,
    *,
    require_think: bool = True,
    return_validity_details: bool = False,
) -> tuple[list[str], list[int]] | tuple[list[str], list[int], list[int], list[int]]:
    """Extract one legal ``<action>`` block from each model response.

    Unlike the original verl-agent helper, this function is pure and actually
    validates the extracted command against ALFWorld's admissible-action list.
    Set ``return_validity_details`` to also return response-format and
    environment-action validity after the backward-compatible combined flag.
    """

    if action_pools is not None and len(action_pools) != len(actions):
        raise ValueError("action_pools must have the same length as actions")

    projected: list[str] = []
    valids: list[int] = []
    response_format_valids: list[int] = []
    env_action_valids: list[int] = []
    for index, response in enumerate(actions):
        matches = _ACTION_BLOCK.findall(response or "")
        candidate = matches[0].strip() if len(matches) == 1 else ""
        pool = action_pools[index] if action_pools is not None else None
        canonical = _canonical_action(candidate, pool) if candidate else None
        is_response_format_valid = len(matches) == 1 and bool(candidate)
        if require_think and not _THINK_BLOCK.search(response or ""):
            is_response_format_valid = False
        is_env_action_valid = canonical is not None and bool(canonical)
        projected.append(canonical if canonical is not None else candidate)
        response_format_valids.append(int(is_response_format_valid))
        env_action_valids.append(int(is_env_action_valid))
        valids.append(int(is_response_format_valid and is_env_action_valid))

    if return_validity_details:
        return projected, valids, response_format_valids, env_action_valids
    return projected, valids
