"""System prompts, skill rendering, task framing, and method identity for the default toolset."""

# ruff: noqa: E501 - model-facing text keeps the reviewed design wording and breaks.
from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence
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
    TOOLSET_GENERAL_V1_2_4_ID,
    TOOLSET_V1_2_4_ID,
    V1_2_1_VERSION_BY_TOOLSET,
    V1_2_4_PROGRAMS_TOOLSET_IDS,
    VLA_TOOLSET_IDS,
    _fmt,
)
from alphaapollo.domains.robotics.tools._default_toolset.specs import SPECS_BY_TOOLSET
from alphaapollo.prompts import load_prompt_bundle

# ---------------------------------------------------------------------------
# System prompts (identical for every task; built from the grant, never from a config)
# ---------------------------------------------------------------------------

_PROMPT_TEXT = load_prompt_bundle("domains.robotics.default_toolset")

TASK_PREFIX = _PROMPT_TEXT["task_prefix"]

_V1_OPENING = _PROMPT_TEXT["v1_opening"]

_V1_ROBOT_AND_SCENE = _PROMPT_TEXT["v1_robot_and_scene"].format(
    left_arm_base_x_m=ARM_BASE_X_M["left"],
    right_arm_base_x_m=ARM_BASE_X_M["right"],
    gripper_opening=_fmt(GRIPPER_MAX_OPENING_M),
    image_width=IMAGE_WIDTH,
    image_height=IMAGE_HEIGHT,
)

_V1_EVIDENCE = _PROMPT_TEXT["v1_evidence"]
_V1_EVIDENCE_RULES = _PROMPT_TEXT["v1_evidence_rules"]
# With a workspace the record stays in workspace scripts/notes; without one it stays in replies.
_V1_RECORD = _PROMPT_TEXT["v1_record"]

_V1_LOCATE = _PROMPT_TEXT["v1_locate"]
_V1_LOCATE_RULES = _PROMPT_TEXT["v1_locate_rules"]

_V1_1_WORKSPACE = _PROMPT_TEXT["v1_1_workspace"]

_V1_SKILLS = _PROMPT_TEXT["v1_skills"]

_V1_SKILLS_INLINE = _PROMPT_TEXT["v1_skills_inline"]

_V1_2_1_PICK = _PROMPT_TEXT["v1_2_1_pick"]

# Programs toolsets on v1.2.4 (V1_2_4_PROGRAMS_TOOLSET_IDS; P1 is the default).
_V1_2_4_PROGRAMS_WORKSPACE = _PROMPT_TEXT["v1_2_4_programs_workspace"]

_V1_2_4_PROGRAMS_PICK = _PROMPT_TEXT["v1_2_4_programs_pick"]

# General baselines' "Workspace and programs" (TOOLSET_GENERAL_V1_2_4_ID).
_GENERAL_WORKSPACE = _PROMPT_TEXT["general_workspace"]

_VLA_LINES_GATED = _PROMPT_TEXT["vla_lines_gated"]

_V1_RECOVER = _PROMPT_TEXT["v1_recover"]

_V1_FINISH = _PROMPT_TEXT["v1_finish"]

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


def build_system_prompt_v1_2_1(
    skills: Sequence[SkillSpec] | None = None,
    *,
    general_tools: bool = True,
) -> str:
    """The base v1.2.4 control system prompt (the builder kept its v1.2.1 name)."""

    return _build_prompt(_V1_1_WORKSPACE, skills, general_tools, pick=_V1_2_1_PICK)


def build_system_prompt_v1_2_4_programs(
    skills: Sequence[SkillSpec] | None = None,
    *,
    general_tools: bool = True,
    vla: bool | str = False,
) -> str:
    """The P1 programs system prompt (and its composed VLA / single-view variants).

    Without the general tools there are no programs, so the prompt uses v1.2.4's
    pick steps (plus the vla_act lines when ``vla`` is set).
    """

    if general_tools is False:
        return _build_prompt(_V1_1_WORKSPACE, skills, False, vla=vla, pick=_V1_2_1_PICK)
    return _build_prompt(
        _V1_2_4_PROGRAMS_WORKSPACE,
        skills,
        general_tools,
        vla=vla,
        pick=_V1_2_4_PROGRAMS_PICK,
    )


def build_system_prompt_general(
    skills: Sequence[SkillSpec] | None = None,
    *,
    general_tools: bool = True,
) -> str:
    """The prompt of the general baselines (``TOOLSET_GENERAL_V1_2_4_ID``).

    P1's prompt for this grant without the method's workflow: no "Pick, carry, place"
    section, and with the general tools _GENERAL_WORKSPACE instead of P1's "Workspace and
    programs". Every other section is P1's, word for word. The baselines have no skills.
    """

    if skills:
        raise ValueError(f"toolset {TOOLSET_GENERAL_V1_2_4_ID!r} has no skills")
    return _build_prompt(_GENERAL_WORKSPACE, None, general_tools, pick=None)


def _vla_lines(toolset: str) -> str | bool:
    return _VLA_LINES_GATED if toolset in VLA_TOOLSET_IDS else False


def _build_prompt(
    workspace: str,
    skills: Sequence[SkillSpec] | None,
    general_tools: bool,
    *,
    vla: bool | str = False,
    pick: str | None = _V1_2_1_PICK,
) -> str:
    if type(general_tools) is not bool:
        raise TypeError("general_tools must be a boolean")
    if isinstance(vla, str):
        if not vla.strip() or vla != vla.strip():
            raise ValueError("vla lines must be non-empty without padding")
        vla_text = vla
    elif type(vla) is bool:
        vla_text = _VLA_LINES_GATED if vla else ""
    else:
        raise TypeError("vla must be a boolean or a non-empty string")
    normalized = normalize_skills(skills)
    listed = skills_text(normalized)
    if listed and not general_tools:
        raise ValueError("skills are read and run with the general tools; grant them too")
    sections = [
        _V1_OPENING[general_tools],
        _V1_ROBOT_AND_SCENE,
        "\n".join(
            [_V1_EVIDENCE[general_tools], _V1_EVIDENCE_RULES]
            + ([] if general_tools else [_V1_RECORD])
        ),
        f"{_V1_LOCATE[general_tools]}\n{_V1_LOCATE_RULES}",
    ]
    if general_tools:
        sections.append(workspace)
    if listed:
        if isinstance(normalized[0], InlineSkill):
            sections.append(f"{_V1_SKILLS_INLINE}\n\n{listed}")
        else:
            sections.append(f"{_V1_SKILLS}\n{listed}")
    if pick is not None:
        sections.append(f"{pick}\n{vla_text}" if vla_text else pick)
    sections += [_V1_RECOVER, _V1_FINISH]
    return "\n\n".join(sections)


def system_prompt(
    toolset: str,
    *,
    general_tools: bool = True,
    skills: Sequence[SkillSpec] | None = None,
) -> str:
    """The system prompt of one toolset under one grant."""

    if toolset == TOOLSET_GENERAL_V1_2_4_ID:
        return build_system_prompt_general(skills, general_tools=general_tools)
    if toolset in V1_2_4_PROGRAMS_TOOLSET_IDS:
        return build_system_prompt_v1_2_4_programs(
            skills,
            general_tools=general_tools,
            vla=_vla_lines(toolset),
        )
    if toolset == TOOLSET_V1_2_4_ID:
        return build_system_prompt_v1_2_1(skills, general_tools=general_tools)
    raise KeyError(toolset)


_SKILLS_SECTION = re.compile(re.escape(_V1_SKILLS) + r"(?:\n- [^\n]+)+\n\n")
_INLINE_SKILLS_SECTION = re.compile(
    re.escape(_V1_SKILLS_INLINE)
    + r"\n\n### [^\n]+(?:(?!\n## )[\s\S])*\n\n(?=## Pick, carry, place)"
)


def is_system_prompt(toolset: str, text: str) -> bool:
    """Whether ``text`` is a prompt this module builds for ``toolset``.

    A session takes the prompt from the caller that knows the grant, never from a
    configuration; this check is how it refuses any other text.
    """

    if toolset == TOOLSET_GENERAL_V1_2_4_ID:
        build = build_system_prompt_general
    elif toolset in V1_2_4_PROGRAMS_TOOLSET_IDS:
        build = partial(build_system_prompt_v1_2_4_programs, vla=_vla_lines(toolset))
    elif toolset == TOOLSET_V1_2_4_ID:
        build = build_system_prompt_v1_2_1
    else:
        raise KeyError(toolset)
    if text == build(general_tools=False):
        return True
    base = build()
    if toolset == TOOLSET_GENERAL_V1_2_4_ID:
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
    """Method identity: the exact descriptions, prompt, grant and version a run used."""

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
    version = V1_2_1_VERSION_BY_TOOLSET[toolset]
    content = {
        "tools": texts,
        "system_prompt": prompt,
        "general_tools": granted,
        "skills": listed,
        "version": version,
    }
    blob = json.dumps(content, sort_keys=True)
    return {
        "toolset": toolset,
        "version": version,
        "sha256": hashlib.sha256(blob.encode()).hexdigest(),
        "general_tools": granted,
        "skills": skill_names,
    }
