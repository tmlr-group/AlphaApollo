"""System prompts, skill rendering, task framing, and method identity for the default toolset."""

# ruff: noqa: E501 - model-facing text keeps the reviewed design wording and breaks.
from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial
from typing import Any

from alphaapollo.domains.robotics.tools._default_toolset.constants import (
    ARM_BASE_X_M,
    DEFAULT_TOOLSET_ID,
    GENERAL_TOOL_IDS,
    GRIPPER_MAX_OPENING_M,
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    PROGRAMS_TOOLSET_IDS,
    TOOLSET_BASE_ID,
    TOOLSET_GENERAL_ID,
    VLA_TOOLSET_IDS,
    _fmt,
    check_toolset,
)
from alphaapollo.domains.robotics.tools._default_toolset.specs import SPECS_BY_TOOLSET
from alphaapollo.prompts import load_prompt_bundle

# ---------------------------------------------------------------------------
# System prompts (identical for every task; built from the grant, never from a config)
# ---------------------------------------------------------------------------

_PROMPT_TEXT = load_prompt_bundle("domains.robotics.default_toolset")

TASK_PREFIX = _PROMPT_TEXT["task_prefix"]

_OPENING = _PROMPT_TEXT["opening"]

_ROBOT_AND_SCENE = _PROMPT_TEXT["robot_and_scene"].format(
    left_arm_base_x_m=ARM_BASE_X_M["left"],
    right_arm_base_x_m=ARM_BASE_X_M["right"],
    gripper_opening=_fmt(GRIPPER_MAX_OPENING_M),
    image_width=IMAGE_WIDTH,
    image_height=IMAGE_HEIGHT,
)

_EVIDENCE = _PROMPT_TEXT["evidence"]
_EVIDENCE_RULES = _PROMPT_TEXT["evidence_rules"]
# With a workspace the record stays in workspace scripts/notes; without one it stays in replies.
_RECORD = _PROMPT_TEXT["record"]

_LOCATE = _PROMPT_TEXT["locate"]
_LOCATE_RULES = _PROMPT_TEXT["locate_rules"]

_BASE_WORKSPACE = _PROMPT_TEXT["base_workspace"]

_SKILLS_INTRO = _PROMPT_TEXT["skills_intro"]

_SKILLS_INLINE_INTRO = _PROMPT_TEXT["skills_inline_intro"]

_BASE_PICK = _PROMPT_TEXT["base_pick"]

# Programs toolsets on the base toolset (PROGRAMS_TOOLSET_IDS; P1 is the default).
_PROGRAMS_WORKSPACE = _PROMPT_TEXT["programs_workspace"]

_PROGRAMS_PICK = _PROMPT_TEXT["programs_pick"]

# General baselines' "Workspace and programs" (TOOLSET_GENERAL_ID).
_GENERAL_WORKSPACE = _PROMPT_TEXT["general_workspace"]

_VLA_LINES_GATED = _PROMPT_TEXT["vla_lines_gated"]

_RECOVER = _PROMPT_TEXT["recover"]

_FINISH = _PROMPT_TEXT["finish"]

# Where the episode workspace mounts the read-only skills (relative to /workspace).
SKILLS_DIRECTORY = "skills"
_SKILL_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*")


@dataclass(frozen=True)
class InlineSkill:
    """One skill rendered inline inside the ``## Skills`` system-prompt section."""

    name: str
    description: str
    content: str


SkillSpec = tuple[str, str] | InlineSkill


def normalize_skills(
    skills: Sequence[SkillSpec] | None,
) -> tuple[SkillSpec, ...]:
    """Validated pull ``(name, description)`` pairs or ``InlineSkill`` cards, in order."""

    entries: list[SkillSpec] = []
    inline_flags: set[bool] = set()
    for entry in skills or ():
        if isinstance(entry, InlineSkill):
            inline_flags.add(True)
            name, description, content = entry.name, entry.description, entry.content
            if not isinstance(name, str) or not _SKILL_NAME.fullmatch(name):
                raise ValueError(f"skill name {name!r} must be letters, digits, '_' or '-'")
            if (
                not isinstance(description, str)
                or not description.strip()
                or description != description.strip()
                or "\n" in description
                or "\r" in description
            ):
                raise ValueError(f"skill {name!r} needs a one-line description without padding")
            if (
                not isinstance(content, str)
                or not content.strip()
                or content != content.strip()
                or "\r" in content
                or content.startswith("## ")
                or "\n## " in content
            ):
                raise ValueError(
                    f"inline skill {name!r} needs non-empty content without H2 headings or padding"
                )
            entries.append(entry)
            continue
        inline_flags.add(False)
        if isinstance(entry, (str, bytes)) or len(entry) != 2:
            raise ValueError("each skill must be a (name, description) pair")
        name, description = entry
        if not isinstance(name, str) or not _SKILL_NAME.fullmatch(name):
            raise ValueError(f"skill name {name!r} must be letters, digits, '_' or '-'")
        if (
            not isinstance(description, str)
            or not description.strip()
            or description != description.strip()
            or "\n" in description
            or "\r" in description
        ):
            raise ValueError(f"skill {name!r} needs a one-line description without padding")
        entries.append((name, description))
    if len(inline_flags) > 1:
        raise ValueError("cannot mix pull and inline skills in one prompt")
    names = [entry.name if isinstance(entry, InlineSkill) else entry[0] for entry in entries]
    if len(set(names)) != len(names):
        raise ValueError("skill names must be unique")
    return tuple(entries)


def skills_text(skills: Sequence[SkillSpec]) -> str:
    """Prompt body for pull skills (one index line each) or inline skill cards."""

    normalized = normalize_skills(skills)
    if not normalized:
        return ""
    if isinstance(normalized[0], InlineSkill):
        return "\n\n".join(
            f"### {entry.name}\n{entry.content}"
            for entry in normalized
            if isinstance(entry, InlineSkill)
        )
    return "\n".join(
        f"- {name} ({SKILLS_DIRECTORY}/{name}/SKILL.md): {description}"
        for name, description in normalized  # type: ignore[misc]
    )


def build_base_system_prompt(
    skills: Sequence[SkillSpec] | None = None,
    *,
    general_tools: bool = True,
) -> str:
    """The base control system prompt (``TOOLSET_BASE_ID``)."""

    return _build_prompt(_BASE_WORKSPACE, skills, general_tools, pick=_BASE_PICK)


def build_programs_system_prompt(
    skills: Sequence[SkillSpec] | None = None,
    *,
    general_tools: bool = True,
    vla_lines: str = "",
) -> str:
    """The P1 programs system prompt (and its composed VLA / single-view variants).

    Without the general tools there are no programs, so the prompt uses the base
    pick steps. ``vla_lines`` (the gated vla_act lines of a VLA toolset) follow them.
    """

    if general_tools is False:
        return _build_prompt(_BASE_WORKSPACE, skills, False, vla_lines=vla_lines, pick=_BASE_PICK)
    return _build_prompt(
        _PROGRAMS_WORKSPACE,
        skills,
        general_tools,
        vla_lines=vla_lines,
        pick=_PROGRAMS_PICK,
    )


def build_system_prompt_general(
    skills: Sequence[SkillSpec] | None = None,
    *,
    general_tools: bool = True,
) -> str:
    """The prompt of the general baselines (``TOOLSET_GENERAL_ID``).

    P1's prompt for this grant without the method's workflow: no "Pick, carry, place"
    section, and with the general tools _GENERAL_WORKSPACE instead of P1's "Workspace and
    programs". Every other section is P1's, word for word. The baselines have no skills.
    """

    if skills:
        raise ValueError(f"toolset {TOOLSET_GENERAL_ID!r} has no skills")
    return _build_prompt(_GENERAL_WORKSPACE, None, general_tools, pick=None)


def _build_prompt(
    workspace: str,
    skills: Sequence[SkillSpec] | None,
    general_tools: bool,
    *,
    vla_lines: str = "",
    pick: str | None = _BASE_PICK,
) -> str:
    if type(general_tools) is not bool:
        raise TypeError("general_tools must be a boolean")
    if not isinstance(vla_lines, str):
        raise TypeError("vla_lines must be a string")
    if vla_lines != vla_lines.strip():
        raise ValueError("vla lines must not be padded")
    normalized = normalize_skills(skills)
    listed = skills_text(normalized)
    if listed and not general_tools:
        raise ValueError("skills are read and run with the general tools; grant them too")
    sections = [
        _OPENING[general_tools],
        _ROBOT_AND_SCENE,
        "\n".join(
            [_EVIDENCE[general_tools], _EVIDENCE_RULES] + ([] if general_tools else [_RECORD])
        ),
        f"{_LOCATE[general_tools]}\n{_LOCATE_RULES}",
    ]
    if general_tools:
        sections.append(workspace)
    if listed:
        if isinstance(normalized[0], InlineSkill):
            sections.append(f"{_SKILLS_INLINE_INTRO}\n\n{listed}")
        else:
            sections.append(f"{_SKILLS_INTRO}\n{listed}")
    if pick is not None:
        sections.append(f"{pick}\n{vla_lines}" if vla_lines else pick)
    sections += [_RECOVER, _FINISH]
    return "\n\n".join(sections)


def _prompt_builder(toolset: str) -> Callable[..., str]:
    """The prompt builder of one toolset (the grant is applied by the caller)."""

    check_toolset(toolset)
    if toolset == TOOLSET_GENERAL_ID:
        return build_system_prompt_general
    if toolset in PROGRAMS_TOOLSET_IDS:
        vla_lines = _VLA_LINES_GATED if toolset in VLA_TOOLSET_IDS else ""
        return partial(build_programs_system_prompt, vla_lines=vla_lines)
    assert toolset == TOOLSET_BASE_ID
    return build_base_system_prompt


def system_prompt(
    toolset: str,
    *,
    general_tools: bool = True,
    skills: Sequence[SkillSpec] | None = None,
) -> str:
    """The system prompt of one toolset under one grant."""

    return _prompt_builder(toolset)(skills, general_tools=general_tools)


_SKILLS_SECTION = re.compile(re.escape(_SKILLS_INTRO) + r"(?:\n- [^\n]+)+\n\n")
_INLINE_SKILLS_SECTION = re.compile(
    re.escape(_SKILLS_INLINE_INTRO)
    + r"\n\n### [^\n]+(?:(?!\n## )[\s\S])*\n\n(?=## Pick, carry, place)"
)


def is_system_prompt(toolset: str, text: str) -> bool:
    """Whether ``text`` is a prompt this module builds for ``toolset``.

    A session takes the prompt from the caller that knows the grant, never from a
    configuration; this check is how it refuses any other text.
    """

    build = _prompt_builder(toolset)
    if text == build(general_tools=False):
        return True
    base = build()
    if toolset == TOOLSET_GENERAL_ID:
        return text == base
    # Any pull or inline skill list is accepted: the skills live outside this module.
    if _SKILLS_SECTION.sub("", text, count=1) == base:
        return True
    return _INLINE_SKILLS_SECTION.sub("", text, count=1) == base


def task_message(official_description: str) -> str:
    """The one user message: the official Detail Description, unmodified."""

    if not isinstance(official_description, str) or not official_description.strip():
        raise ValueError("the official task description must be a non-empty string")
    return TASK_PREFIX + official_description


def toolset_identity(
    toolset: str = DEFAULT_TOOLSET_ID,
    *,
    general_tools: bool = True,
    skills: Sequence[SkillSpec] | None = None,
) -> dict[str, Any]:
    """Method identity: the exact descriptions, prompt and grant a run used."""

    check_toolset(toolset)
    texts = {tool_id: spec.description for tool_id, spec in SPECS_BY_TOOLSET[toolset].items()}
    prompt = system_prompt(toolset, general_tools=general_tools, skills=skills)
    granted = list(GENERAL_TOOL_IDS) if general_tools else []
    normalized = normalize_skills(skills)
    listed = [
        {
            "mode": "inline",
            "name": entry.name,
            "description": entry.description,
            "content": entry.content,
        }
        if isinstance(entry, InlineSkill)
        else list(entry)
        for entry in normalized
    ]
    skill_names = [
        entry.name if isinstance(entry, InlineSkill) else entry[0] for entry in normalized
    ]
    content = {
        "tools": texts,
        "system_prompt": prompt,
        "general_tools": granted,
        "skills": listed,
    }
    blob = json.dumps(content, sort_keys=True)
    return {
        "toolset": toolset,
        "sha256": hashlib.sha256(blob.encode()).hexdigest(),
        "general_tools": granted,
        "skills": skill_names,
    }
