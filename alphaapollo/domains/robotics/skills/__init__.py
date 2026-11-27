"""Task-independent skills for the RoboDojo default toolset.

A skill is a directory next to this file::

    <name>/
        SKILL.md        frontmatter (name, description), then how to use the scripts
        scripts/*.py    programs built on the in-container ``robot`` module

With ``driver.options.workspace.skills: {enabled: true}`` the directories are
mounted read-only at ``/workspace/skills/`` in the episode container and the
system prompt lists each skill's name and description. The model reads
``skills/<name>/SKILL.md`` when it needs the skill, then runs a script or copies
it to ``scripts/`` and adapts it. A skill is the same for every task.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence
from pathlib import Path

SKILLS_ROOT = Path(__file__).parent
# Workspace-relative directory the skills are mounted at (/workspace/skills).
MOUNT = "skills"
SKILLS_MODES = ("pull", "inline")
# Opt-in skills mounted/listed only when explicitly named (so default skills: {enabled: true}
# keeps mounting and identifying only the default shipped skills).
OPT_IN_SKILLS: frozenset[str] = frozenset({"c5_stage_skills", "centered_grasp", "precision_place"})
_NAME = re.compile(r"[a-z0-9]+(?:[_-][a-z0-9]+)*")
_MAX_NAME, _MAX_DESCRIPTION = 64, 1024
_TOP_HEADING = re.compile(r"^(#{1,2})\s+(.*)$")


def _split_manual(text: str, where: str) -> tuple[dict[str, str], str]:
    lines = text.split("\n")
    if lines[0] != "---" or "---" not in lines[1:]:
        raise ValueError(f"{where} must start with a frontmatter block between --- lines")
    end = lines.index("---", 1)
    fields: dict[str, str] = {}
    for line in lines[1:end]:
        key, separator, value = line.partition(":")
        if not separator or not key.strip() or key.strip() in fields:
            raise ValueError(f"{where} frontmatter needs one 'key: value' per line")
        fields[key.strip()] = value.strip()
    body = "\n".join(lines[end + 1 :]).strip()
    return fields, body


def _demote_top_headings(body: str) -> str:
    """Demote # / ## headings outside fenced code blocks so inline bodies never emit H2."""

    out: list[str] = []
    fence_char = ""
    fence_len = 0
    for line in body.split("\n"):
        stripped = line.lstrip()
        if not fence_char:
            if stripped.startswith("```") or stripped.startswith("~~~"):
                ch = stripped[0]
                run = len(stripped) - len(stripped.lstrip(ch))
                fence_char, fence_len = ch, run
                out.append(line)
                continue
            match = _TOP_HEADING.match(line)
            if match:
                out.append(f"#### {match.group(2)}")
                continue
        elif stripped.startswith(fence_char * fence_len) and not stripped.strip(fence_char).strip():
            fence_char, fence_len = "", 0
        out.append(line)
    return "\n".join(out)


def _manuals(root: Path, names: Sequence[str] | None) -> list[Path]:
    """Selected SKILL.md paths.

    ``names`` None selects every skill under ``root`` except ``OPT_IN_SKILLS``, sorted by
    name; an explicit sequence selects exactly those skills in the order given.
    """

    manuals = sorted(Path(root).glob("*/SKILL.md"))
    if names is None:
        return [manual for manual in manuals if manual.parent.name not in OPT_IN_SKILLS]
    if (
        not isinstance(names, Sequence)
        or isinstance(names, (str, bytes))
        or not names
        or any(not isinstance(name, str) for name in names)
        or len(set(names)) != len(names)
    ):
        raise ValueError("names must be a non-empty list of distinct skill names")
    by_name = {manual.parent.name: manual for manual in manuals}
    missing = [name for name in names if name not in by_name]
    if missing:
        raise ValueError(f"no skills {missing} under {root}")
    return [by_name[name] for name in names]


def _validated_manual(manual: Path) -> tuple[str, str, str]:
    where = f"{manual.parent.name}/SKILL.md"
    fields, body = _split_manual(manual.read_text(encoding="utf-8"), where)
    name, description = fields.get("name", ""), fields.get("description", "")
    if name != manual.parent.name or len(name) > _MAX_NAME or not _NAME.fullmatch(name):
        raise ValueError(
            f"{where}: name must equal the directory name and use lowercase letters, "
            "digits, '_' and '-'"
        )
    if not 0 < len(description) <= _MAX_DESCRIPTION:
        raise ValueError(f"{where}: description must be one line of 1..1024 characters")
    return name, description, body


def skill_files(root: Path = SKILLS_ROOT, names: Sequence[str] | None = None) -> dict[str, str]:
    """Every file the episode container gets, as {workspace path: text}.

    Only ``SKILL.md`` and ``scripts/*.py`` of each selected skill directory are shipped.
    """

    files: dict[str, str] = {}
    for manual in _manuals(root, names):
        skill = manual.parent
        for path in (manual, *sorted(skill.glob("scripts/*.py"))):
            relative = path.relative_to(root).as_posix()
            files[f"{MOUNT}/{relative}"] = path.read_text(encoding="utf-8")
    return files


def discover_skills(
    root: Path = SKILLS_ROOT, names: Sequence[str] | None = None
) -> list[tuple[str, str]]:
    """(name, description) of every selected skill for Pull-mode prompt listing.

    The name is the directory name, so ``skills/<name>/SKILL.md`` is the file to
    read. A skill with malformed frontmatter raises ValueError.
    """

    return [
        (name, description)
        for name, description, _ in (_validated_manual(m) for m in _manuals(root, names))
    ]


def inline_skills(
    root: Path = SKILLS_ROOT, names: Sequence[str] | None = None
) -> list[tuple[str, str, str]]:
    """(name, description, body) of every selected skill for Inline-mode prompt rendering."""

    entries: list[tuple[str, str, str]] = []
    for manual in _manuals(root, names):
        name, description, body = _validated_manual(manual)
        if not body:
            raise ValueError(f"{manual.parent.name}/SKILL.md: inline skill body must be non-empty")
        rendered = _demote_top_headings(body)
        if rendered.startswith("## ") or "\n## " in rendered:
            raise ValueError(
                f"{manual.parent.name}/SKILL.md: inline skill body must not contain raw '## ' lines"
            )
        entries.append((name, description, rendered))
    return entries


def skills_identity(
    root: Path = SKILLS_ROOT,
    *,
    names: Sequence[str] | None = None,
    mode: str = "pull",
) -> dict[str, object]:
    """Method identity of the mounted skills: mode, names, and a digest of every file + mode."""

    if mode not in SKILLS_MODES:
        raise ValueError(f"skills mode must be one of {list(SKILLS_MODES)}, got {mode!r}")
    files = skill_files(root, names=names)
    if mode == "inline":
        selected = [name for name, _, _ in inline_skills(root, names=names)]
    else:
        selected = [name for name, _ in discover_skills(root, names=names)]
    payload = {"mode": mode, "names": selected, "files": files}
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return {"mode": mode, "names": selected, "sha256": digest}
