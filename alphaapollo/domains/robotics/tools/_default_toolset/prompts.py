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

# ---------------------------------------------------------------------------
# System prompts (identical for every task; built from the grant, never from a config)
# ---------------------------------------------------------------------------

TASK_PREFIX = "Task (official description):\n"

_V1_OPENING = {
    True: """You control one RoboDojo episode with a dual-arm ARX X5 robot at a table. You act
through the robot tools, and you have a workspace in which you can write and run
programs that call the same robot operations. Complete the task given by the user.
Be concise in your responses.""",
    False: """You control one RoboDojo episode with a dual-arm ARX X5 robot at a table. Act only
through the tools. Complete the task given by the user. Be concise in your responses.""",
}

_V1_ROBOT_AND_SCENE = f"""## Robot and scene
- World frame, metres: +x is the robot's right, +y is forward away from the robot,
  +z is up.
- Each arm is controlled at its grasp site, the midpoint between the two finger
  pads. A pose is [x, y, z, roll, pitch, yaw] of that site; the move tool defines
  the angle convention. The site's local +x points toward the fingertips and the
  fingers close along its local y.
- The initial orientation points the fingers forward. It is not a top-down grasp:
  pitch = 1.5708 points the fingers straight down.
- The left arm base is at x = {ARM_BASE_X_M["left"]:+.2f} and the right arm base at x = {ARM_BASE_X_M["right"]:+.2f}. Prefer
  the arm on the same side as the target.
- The gripper opens to {_fmt(GRIPPER_MAX_OPENING_M)} m.
- Cameras: head is fixed and looks down at the table from the robot's side.
  left_wrist and right_wrist move with their arms. Images are {IMAGE_WIDTH}x{IMAGE_HEIGHT}.
- Images from earlier turns may remain in your context. Each one shows the scene
  at the moment it was taken; after any action only the newest images are current."""

_V1_EVIDENCE = {
    True: """## Work from evidence
- A tool call or a program that ran is not a physical effect. Read stop_reason and
  the measured numbers, and look at the newest images, before the next action that
  depends on it.""",
    False: """## Work from evidence
- A tool call that ran is not a physical effect. Read stop_reason and the measured
  numbers, and look at the newest images, before the next action that depends on it.""",
}
_V1_EVIDENCE_RULES = """- Reaching a pose is not contact. Contact is not a secure grasp. Confirm a grasp by
  a short lift: the object must leave its support and follow the gripper.
- Do not estimate metric coordinates from an image by eye. Measure with locate.
- A measured point stays usable while the object and its support have not moved.
  After a slip, a push or a release, measure again.
- When the same check fails twice, question what you assumed (which object, which
  point, which arm) before you measure the same thing again."""
# With a workspace the record stays in workspace scripts/notes; without one it stays in replies.
_V1_RECORD = """- Keep a short record as you go: each object, where it must end up, whether that is
  confirmed, and the last measured positions."""

_V1_LOCATE = {
    True: """## Locate
- Locate the points that the next steps need, for example every object that one
  program will handle. Do not map objects you will not touch soon.""",
    False: """## Locate
- Locate the points that the next steps need. Do not map objects you will not touch
  soon.""",
}
_V1_LOCATE_RULES = """- A wrist camera sees only what is near its gripper. If the feature is not visible
  or too small in a wrist image, move a free arm for a clearer view and observe
  again."""

_V1_1_WORKSPACE = """## Workspace and programs
- The working directory is /workspace. You can write only under notes/ and
  scripts/. There is no network.
- Use read to examine files instead of cat or sed.
- Use write only for new files or complete rewrites.
- Use edit for targeted changes. Batch changes to one file in a single call.
- Use bash for file operations like ls, grep and find, and to run a program:
  python scripts/<name>.py. Files cannot be executed directly.
- In a program, `from robot import observe, locate, move, grasp, release, wait`
  gives functions with the same arguments and the same results as the tools of
  the same names. Every call uses control steps and time exactly as the tool does.
  Run `python -c "import robot; help(robot)"` once to see the interface and its
  geometry helpers.
- A program sees numbers, not images. When it ends you receive what it printed
  and the newest camera images.
- Write a program only for three or more robot operations whose targets all come
  from locate results you already have, for example the same pick and place for
  several measured objects. For one or two operations, call the tools directly; a
  program costs a turn like a tool call. Never put coordinates estimated from an
  image, or a search over guessed positions, into a program. Results are the same
  dicts as the tool results, for example r["stop_reason"] and
  r["arms"]["left"]["contact"]. A program is stopped after the first grasp without
  contact or the first move that ends unreachable or stalled more than 1.5 cm from
  its target; then look at the images and measure again before you continue.
- Call the tools directly when you must look at the images before you can decide
  the next step."""

_V1_SKILLS = """## Skills
Skills are task-independent procedures with scripts that you can run or adapt.
Read a skill's SKILL.md before you use it for the first time."""

_V1_SKILLS_INLINE = """## Skills
Follow each skill below in your bash heredoc programs whenever its trigger applies
(already on PYTHONPATH). Keep P1's batched bash style: when the place target is known,
append carry, place, release, and retreat right after the lift check in the same
heredoc (or run carry + place + release + retreat as one bash heredoc instead of single
move/release turns)."""

_V1_2_1_PICK = """## Pick, carry, place
1. Open the gripper. Move above the object, about 0.10 m higher than the grasp
   height. Turn to the grasp orientation while still above the object, not during
   the descent.
2. Descend to the grasp height. Check that both fingers have room.
3. grasp. If contact is false and the images show the object between the fingers,
   lift 0.03 m and check whether it follows before you decide. If it does not
   follow, or nothing is between the fingers, release, locate again and correct
   the pose.
4. Lift 0.03 to 0.05 m and confirm that the object follows.
5. Carry at a height that clears everything on the table, including the other arm.
   The whole gripper and forearm need clearance, not only the grasp site.
6. Move above the destination, descend, release, then lift clear. Confirm that the
   object stayed in place.
Build the grasp pose from a located point yourself: the height to hold the object
at, and a yaw that closes the fingers across its narrow side. Pushing, pressing and
folding do not follow these steps. Choose the motion the task asks for."""

# Programs toolsets on v1.2.4 (V1_2_4_PROGRAMS_TOOLSET_IDS; P1 is the default since 11-26).
_V1_2_4_PROGRAMS_WORKSPACE = """## Workspace and programs
- The working directory is /workspace. You can write only under notes/ and
  scripts/. There is no network.
- Use read to examine files instead of cat or sed. Use write only for new files or
  complete rewrites. Use edit for targeted changes.
- Use bash for file operations like ls, grep and find, and to run programs. Run a
  short program in the same call, without a file:
    python - <<'EOF'
    from robot import move, grasp
    ...
    EOF
  Save a program under scripts/ only when you will run it again.
- In a program, `from robot import observe, locate, move, grasp, release, wait`
  gives functions with the same keyword arguments as the tools of the same names.
  Each returns the tool's result as a dict, for example r["stop_reason"],
  r["arms"]["left"]["pose"], r["arms"]["left"]["opening_m"] and, after grasp,
  r["arms"]["left"]["contact"]. The module also has above(point, height),
  distance(a, b) and top_down_pose(point, yaw). numpy and scipy are installed.
  Every call uses control steps and time exactly as the tool does.
- A program sees numbers, not images. When it returns you get what it printed and
  the newest camera images, so the end of a program is a point where you look.
- One of your turns takes far longer than one robot operation. When the next three
  or more operations are fixed by points you have already measured, run them as
  one program instead of calling them one by one, also for a single object. End
  the program where you need to look: for a pick and place, one program for open,
  approach, descend, grasp and the short lift; after you have seen the object
  follow, one program for carry, descend, release and lift clear.
- In a program, check each result the next operation depends on and stop with a
  printed reason as soon as one is not what you planned. Never put coordinates
  estimated from an image into a program. A program is stopped after the first
  grasp without contact or the first move that ends unreachable or stalled more
  than 1.5 cm from its target; then look at the images and measure again.
- Call the tools directly when the next step depends on what you will see."""

_V1_2_4_PROGRAMS_PICK = """## Pick, carry, place
1. Open the gripper. Move above the object, about 0.10 m higher than the grasp
   height. Turn to the grasp orientation while still above the object, not during
   the descent.
2. Descend to the grasp height. Check that both fingers have room.
3. grasp. If contact is false and the images show the object between the fingers,
   lift 0.03 m and check whether it follows before you decide. If it does not
   follow, or nothing is between the fingers, release, locate again and correct
   the pose.
4. Lift 0.03 to 0.05 m and confirm that the object follows.
5. Carry at a height that clears everything on the table, including the other arm.
   The whole gripper and forearm need clearance, not only the grasp site.
6. Move above the destination, descend, release, then lift clear. Confirm that the
   object stayed in place.
Steps 1 to 4 fit one program and steps 5 and 6 another (see Workspace and programs).
Build the grasp pose from a located point yourself: the height to hold the object
at, and a yaw that closes the fingers across its narrow side. Pushing, pressing and
folding do not follow these steps. Choose the motion the task asks for."""

# General baselines' "Workspace and programs" (TOOLSET_GENERAL_V1_2_4_ID).
_GENERAL_WORKSPACE = """## Workspace and programs
- The working directory is /workspace. You can write only under notes/ and
  scripts/. There is no network.
- Use read to examine files instead of cat or sed. Use write only for new files or
  complete rewrites. Use edit for targeted changes.
- Use bash for file operations like ls, grep and find, and to run programs. Run a
  short program in the same call, without a file:
    python - <<'EOF'
    from robot import move, grasp
    ...
    EOF
  Save a program under scripts/ only when you will run it again.
- In a program, `from robot import observe, locate, move, grasp, release, wait`
  gives functions with the same keyword arguments as the tools of the same names.
  Each returns the tool's result as a dict, for example r["stop_reason"],
  r["arms"]["left"]["pose"], r["arms"]["left"]["opening_m"] and, after grasp,
  r["arms"]["left"]["contact"]. The module also has above(point, height),
  distance(a, b) and top_down_pose(point, yaw). numpy and scipy are installed.
  Every call uses control steps and time exactly as the tool does.
- A program sees numbers, not images. When it returns you get what it printed and
  the newest camera images.
- A program is stopped after the first grasp without contact or the first move that
  ends unreachable or stalled more than 1.5 cm from its target."""

_VLA_LINES_GATED = """For continuous non-pick-and-place tasks (such as pushing, pressing or folding soft,
deformable material), delegate the task to vla_act from the initial state in
consecutive calls (max_actions: 100) and inspect the images after each call; do not
mix manual move/grasp on deformable material unless finishing or clearing. For rigid
pick-and-place tasks, do not call vla_act — stay on locate, move, grasp and release."""

_V1_RECOVER = """## Recover
- After "stalled" or "unreachable", do not push to a lower target and do not repeat
  the call. Move back to clear space, observe, and change the approach, the
  orientation or the arm.
- Never repeat an action that just failed without changing something."""

_V1_FINISH = """## Finish
- When the task is done and no further contact is needed, open the grippers and
  return each arm you used to its home_pose along a clear route. Check that both
  arms are clear of the result.
- Call finish only after every requirement is confirmed by current observations.
- Keep working until then, or until the steps or the time run out. Difficulty,
  partial completion and repeated failures are not reasons to stop: change the
  grasp, the route or the arm, or work on another object first. Do not spend steps
  on actions that change nothing."""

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
    """The v1.2.4 control system prompt."""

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
