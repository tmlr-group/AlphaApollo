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
from pathlib import Path

SKILLS_ROOT = Path(__file__).parent
# Workspace-relative directory the skills are mounted at (/workspace/skills).
MOUNT = "skills"
_NAME = re.compile(r"[a-z0-9]+(?:[_-][a-z0-9]+)*")
_MAX_NAME, _MAX_DESCRIPTION = 64, 1024


def _frontmatter(text: str, where: str) -> dict[str, str]:
    lines = text.split("\n")
    if lines[0] != "---" or "---" not in lines[1:]:
        raise ValueError(f"{where} must start with a frontmatter block between --- lines")
    fields: dict[str, str] = {}
    for line in lines[1 : lines.index("---", 1)]:
        key, separator, value = line.partition(":")
        if not separator or not key.strip() or key.strip() in fields:
            raise ValueError(f"{where} frontmatter needs one 'key: value' per line")
        fields[key.strip()] = value.strip()
    return fields


def skill_files(root: Path = SKILLS_ROOT) -> dict[str, str]:
    """Every file the episode container gets, as {workspace path: text}.

    Only ``SKILL.md`` and ``scripts/*.py`` of each skill directory are shipped.
    """

    files: dict[str, str] = {}
    for manual in sorted(Path(root).glob("*/SKILL.md")):
        skill = manual.parent
        for path in (manual, *sorted(skill.glob("scripts/*.py"))):
            relative = path.relative_to(root).as_posix()
            files[f"{MOUNT}/{relative}"] = path.read_text(encoding="utf-8")
    return files


def discover_skills(root: Path = SKILLS_ROOT) -> list[tuple[str, str]]:
    """(name, description) of every skill, sorted by name, for the system prompt.

    The name is the directory name, so ``skills/<name>/SKILL.md`` is the file to
    read. A skill with malformed frontmatter raises ValueError.
    """

    skills = []
    for manual in sorted(Path(root).glob("*/SKILL.md")):
        where = f"{manual.parent.name}/SKILL.md"
        fields = _frontmatter(manual.read_text(encoding="utf-8"), where)
        name, description = fields.get("name", ""), fields.get("description", "")
        if name != manual.parent.name or len(name) > _MAX_NAME or not _NAME.fullmatch(name):
            raise ValueError(
                f"{where}: name must equal the directory name and use lowercase letters, "
                "digits, '_' and '-'"
            )
        if not 0 < len(description) <= _MAX_DESCRIPTION:
            raise ValueError(f"{where}: description must be one line of 1..1024 characters")
        skills.append((name, description))
    return skills


def skills_identity(root: Path = SKILLS_ROOT) -> dict[str, object]:
    """Method identity of the mounted skills: their names and a digest of every file."""

    files = skill_files(root)
    digest = hashlib.sha256(
        json.dumps(files, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return {"names": [name for name, _ in discover_skills(root)], "sha256": digest}
