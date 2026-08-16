# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Model-output projection for the robotics environment.

Maps one model turn — a ``<think>...</think>`` block plus exactly one
``<action>command(arg="value", ...)</action>`` call — onto a
``RobotAction`` against a backend's declared signatures. Format validity
(well-formed call) is distinguished from environment validity (the command
exists with exactly its declared arguments); task-level applicability is
reported by the backend as ``action_is_effective``.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence

from alphaapollo.common.execution.robotics.schemas import RobotAction

__all__ = ["robotics_projection"]

_ACTION = re.compile(r"<action>(.*?)</action>", re.IGNORECASE | re.DOTALL)
_THINK = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)
_CALL = re.compile(r"^\s*([a-z_][a-z0-9_]*)\s*(?:\((.*)\))?\s*$", re.DOTALL)
_ARG = re.compile(r"([a-zA-Z_][a-zA-Z0-9_]*)\s*=\s*(?:\"([^\"]*)\"|'([^']*)'|([A-Za-z0-9_.+-]+))")


def _parse_call(candidate: str) -> RobotAction | None:
    match = _CALL.match(candidate)
    if match is None:
        return None
    name, raw_args = match.group(1), (match.group(2) or "").strip()
    args: dict[str, str] = {}
    if raw_args:
        remainder = raw_args
        while remainder:
            arg_match = _ARG.match(remainder)
            if arg_match is None:
                return None
            key = arg_match.group(1)
            value = next(group for group in arg_match.groups()[1:] if group is not None)
            if key in args:
                return None
            args[key] = value
            remainder = remainder[arg_match.end() :].lstrip()
            if remainder.startswith(","):
                remainder = remainder[1:].lstrip()
            elif remainder:
                return None
    return RobotAction(command=name, args=args)


def _action_is_admissible(
    action: RobotAction | None,
    signatures: Mapping[str, tuple[str, ...]],
) -> bool:
    if action is None:
        return False
    expected = signatures.get(action.command)
    if expected is None:
        return False
    return tuple(sorted(action.args)) == tuple(sorted(expected))


def robotics_projection(
    responses: Sequence[str],
    *,
    signatures: Mapping[str, tuple[str, ...]],
    require_think: bool = True,
    return_validity_details: bool = False,
) -> (
    tuple[list[RobotAction | None], list[int]]
    | tuple[list[RobotAction | None], list[int], list[int], list[int]]
):
    """Map one action block per response onto backend ``RobotAction``s."""

    actions: list[RobotAction | None] = []
    valids: list[int] = []
    response_format_valids: list[int] = []
    env_action_valids: list[int] = []
    for response in responses:
        matches = _ACTION.findall(response or "")
        candidate = matches[0].strip() if len(matches) == 1 else ""
        response_format_valid = len(matches) == 1 and bool(candidate)
        if require_think and not _THINK.search(response or ""):
            response_format_valid = False
        action = _parse_call(candidate) if candidate else None
        if candidate and action is None:
            response_format_valid = False
        env_action_valid = _action_is_admissible(action, signatures)
        actions.append(action)
        response_format_valids.append(int(response_format_valid))
        env_action_valids.append(int(env_action_valid))
        valids.append(int(response_format_valid and env_action_valid))
    if return_validity_details:
        return actions, valids, response_format_valids, env_action_valids
    return actions, valids
