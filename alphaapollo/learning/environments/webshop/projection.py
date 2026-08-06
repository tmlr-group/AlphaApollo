"""Action projection and legal-action validation for WebShop."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

_ACTION_BLOCK = re.compile(r"<action>(.*?)</action>", re.IGNORECASE | re.DOTALL)
_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)
_SEARCH_ACTION = re.compile(r"search\[(.+)]", re.IGNORECASE | re.DOTALL)
_CLICK_ACTION = re.compile(r"click\[(.*)]", re.IGNORECASE | re.DOTALL)


def available_action_strings(available: Mapping[str, Any] | None) -> list[str]:
    if not available:
        return []
    actions: list[str] = []
    if available.get("has_search_bar"):
        actions.append("search[<query>]")
    actions.extend(f"click[{text}]" for text in available.get("clickables", []))
    return actions


def _validate_and_canonicalize(
    candidate: str,
    available: Mapping[str, Any] | None,
) -> tuple[str, bool]:
    if available is None:
        return candidate, bool(
            _SEARCH_ACTION.fullmatch(candidate) or _CLICK_ACTION.fullmatch(candidate)
        )

    search_match = _SEARCH_ACTION.fullmatch(candidate)
    if search_match:
        query = search_match.group(1)
        return f"search[{query}]", bool(available.get("has_search_bar") and query.strip())

    click_match = _CLICK_ACTION.fullmatch(candidate)
    if not click_match:
        return candidate, False
    requested = click_match.group(1)
    clickables = list(available.get("clickables", []))
    canonical = {str(item).casefold(): str(item) for item in clickables}.get(requested.casefold())
    return (f"click[{canonical}]" if canonical is not None else candidate), canonical is not None


def webshop_projection(
    actions: Sequence[str],
    available_actions: Sequence[Mapping[str, Any]] | None = None,
    *,
    require_think: bool = True,
    return_validity_details: bool = False,
) -> tuple[list[str], list[int]] | tuple[list[str], list[int], list[int], list[int]]:
    """Extract exactly one WebShop action without lowercasing search text.

    Set ``return_validity_details`` to also return response-format and
    environment-action validity after the backward-compatible combined flag.
    """

    if available_actions is not None and len(available_actions) != len(actions):
        raise ValueError("available_actions must have the same length as actions")

    projected: list[str] = []
    valids: list[int] = []
    response_format_valids: list[int] = []
    env_action_valids: list[int] = []
    for index, response in enumerate(actions):
        matches = _ACTION_BLOCK.findall(response or "")
        candidate = matches[0].strip() if len(matches) == 1 else ""
        available = available_actions[index] if available_actions is not None else None
        canonical, legal = (
            _validate_and_canonicalize(candidate, available) if candidate else ("", False)
        )
        is_response_format_valid = len(matches) == 1 and bool(candidate)
        if require_think and not _THINK_BLOCK.search(response or ""):
            is_response_format_valid = False
        projected.append(canonical)
        response_format_valids.append(int(is_response_format_valid))
        env_action_valids.append(int(legal))
        valids.append(int(is_response_format_valid and legal))
    if return_validity_details:
        return projected, valids, response_format_valids, env_action_valids
    return projected, valids
