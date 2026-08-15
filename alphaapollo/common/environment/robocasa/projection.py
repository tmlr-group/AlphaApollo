# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Action projection for RoboCasa skill primitives."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

_ACTION = re.compile(r"<action>(.*?)</action>", re.IGNORECASE | re.DOTALL)
_THINK = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)
_CALL = re.compile(r"^\s*([a-z_][a-z0-9_]*)\s*(?:\((.*)\))?\s*$", re.DOTALL)
_ARG = re.compile(r"([a-zA-Z_][a-zA-Z0-9_]*)\s*=\s*(?:\"([^\"]*)\"|'([^']*)'|([A-Za-z0-9_.+-]+))")

# The first-cut skill vocabulary covers the pick-and-place family of RoboCasa
# atomic tasks (see UPSTREAM.md); the composite-task subtask primitives are a
# follow-up once the primitive runtime lands.
SKILL_SIGNATURES: dict[str, tuple[str, ...]] = {
    "pick_place": ("object", "location"),
    "grasp": ("object",),
    "place": ("location",),
}


@dataclass(frozen=True)
class SkillCommand:
    """One projected skill call: ``pick_place(object="bowl", location="counter")``."""

    name: str
    args: dict[str, str] = field(default_factory=dict)


def _parse_call(candidate: str) -> SkillCommand | None:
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
    return SkillCommand(name=name, args=args)


def _skill_is_admissible(
    command: SkillCommand | None,
    signatures: Mapping[str, tuple[str, ...]],
) -> bool:
    if command is None:
        return False
    expected = signatures.get(command.name)
    if expected is None:
        return False
    return tuple(sorted(command.args)) == tuple(sorted(expected))


def robocasa_projection(
    responses: Sequence[str],
    *,
    skill_signatures: Mapping[str, tuple[str, ...]] | None = None,
    require_think: bool = True,
    return_validity_details: bool = False,
) -> (
    tuple[list[SkillCommand | None], list[int]]
    | tuple[list[SkillCommand | None], list[int], list[int], list[int]]
):
    """Map one action block to a RoboCasa skill call.

    Set ``return_validity_details`` to distinguish response-format validity
    (exactly one ``<action>`` block with a syntactically parseable call) from
    environment validity (the skill is in the vocabulary with exactly its
    declared arguments). Task-level applicability is decided by the worker,
    which reports ``action_is_effective``.
    """

    signatures = dict(SKILL_SIGNATURES if skill_signatures is None else skill_signatures)
    commands: list[SkillCommand | None] = []
    valids: list[int] = []
    response_format_valids: list[int] = []
    env_action_valids: list[int] = []
    for response in responses:
        matches = _ACTION.findall(response or "")
        candidate = matches[0].strip() if len(matches) == 1 else ""
        response_format_valid = len(matches) == 1 and bool(candidate)
        if require_think and not _THINK.search(response or ""):
            response_format_valid = False
        command = _parse_call(candidate) if candidate else None
        if candidate and command is None:
            response_format_valid = False
        env_action_valid = _skill_is_admissible(command, signatures)
        commands.append(command if command is not None else None)
        response_format_valids.append(int(response_format_valid))
        env_action_valids.append(int(env_action_valid))
        valids.append(int(response_format_valid and env_action_valid))
    if return_validity_details:
        return commands, valids, response_format_valids, env_action_valids
    return commands, valids
