# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Core context generation logic for cross-agent documentation context.

ContextGenerator reads a CONTEXT.md file with a YAML frontmatter block that
declares source globs and target adapters, then dispatches to the appropriate
adapter to generate agent-specific entry files (CLAUDE.md, AGENTS.md, etc.).
"""
from __future__ import annotations

import logging
import warnings
from pathlib import Path
from typing import Optional

import yaml

logger = logging.getLogger(__name__)

_DEFAULT_CONTEXT_PATH = ".agent-context/CONTEXT.md"


def _parse_frontmatter(text: str) -> tuple[dict, str]:
    """Parse YAML frontmatter from a Markdown file.

    Expects the file to start with '---', followed by YAML content, followed
    by another '---' delimiter. Everything after the second '---' is the body.

    Args:
        text: Full file content as a string.

    Returns:
        A tuple of (frontmatter_dict, body_text). Returns ({}, text) if no
        valid frontmatter block is found.
    """
    lines = text.splitlines(keepends=True)
    if not lines or lines[0].strip() != "---":
        return {}, text

    end_idx = None
    for i, line in enumerate(lines[1:], start=1):
        if line.strip() == "---":
            end_idx = i
            break

    if end_idx is None:
        return {}, text

    yaml_block = "".join(lines[1:end_idx])
    body = "".join(lines[end_idx + 1 :])
    try:
        data = yaml.safe_load(yaml_block) or {}
    except yaml.YAMLError as exc:
        logger.warning("Failed to parse YAML frontmatter: %s", exc)
        data = {}
    return data, body


def _expand_globs(patterns: list[str], root: Path) -> list[Path]:
    """Expand a list of glob patterns relative to root.

    Args:
        patterns: List of glob patterns (e.g. ['.planning/*.md', 'README.md']).
        root: Project root directory. Patterns are resolved relative to this.

    Returns:
        Deduplicated list of matching Path objects, in pattern order.
    """
    seen: set[Path] = set()
    result: list[Path] = []
    for pattern in patterns:
        matches = sorted(root.glob(pattern))
        if not matches:
            warnings.warn(f"Source pattern '{pattern}' matched no files — skipping.", stacklevel=3)
        for path in matches:
            if path not in seen:
                seen.add(path)
                result.append(path)
    return result


class ContextGenerator:
    """Generates agent-specific entry files from a single CONTEXT.md source.

    Reads the YAML frontmatter of the CONTEXT.md file to discover source globs
    and target adapters, then calls each adapter to write its output file.

    Args:
        context_path: Path to the source CONTEXT.md file. Defaults to
            '.agent-context/CONTEXT.md' relative to project_root.
        project_root: Root directory of the project. Defaults to cwd.
    """

    def __init__(
        self,
        context_path: Optional[str] = None,
        project_root: Optional[str] = None,
    ) -> None:
        self._root = Path(project_root) if project_root else Path.cwd()
        self._context_path = self._root / (context_path or _DEFAULT_CONTEXT_PATH)

    def generate(self, target: Optional[str] = None) -> None:
        """Generate agent entry files from the source CONTEXT.md.

        Reads CONTEXT.md, parses its frontmatter, expands source globs, and
        dispatches to adapters specified in the 'targets' frontmatter key.

        Args:
            target: If given, generate only this adapter (e.g. 'claude', 'codex').
                    If None, generate all adapters listed in the frontmatter.

        Raises:
            FileNotFoundError: If the CONTEXT.md source file does not exist.
        """
        if not self._context_path.exists():
            raise FileNotFoundError(f"CONTEXT.md not found at {self._context_path}. " f"Create it first at .agent-context/CONTEXT.md")

        text = self._context_path.read_text(encoding="utf-8")
        frontmatter, body = _parse_frontmatter(text)

        sources: list[str] = frontmatter.get("sources", [])
        targets: list[str] = frontmatter.get("targets", [])

        if not targets:
            logger.warning("No 'targets' declared in CONTEXT.md frontmatter — nothing to generate.")
            return

        source_paths = _expand_globs(sources, self._root)
        source_content = self._collect_sources(source_paths)

        active_targets = [t for t in targets if target is None or t == target]
        if target and not active_targets:
            logger.warning("Target '%s' not found in CONTEXT.md frontmatter targets: %s", target, targets)
            return

        for t in active_targets:
            self._dispatch(t, body, source_content)

    def _collect_sources(self, paths: list[Path]) -> str:
        """Read and concatenate source files into a single string.

        Args:
            paths: List of source file paths to read.

        Returns:
            Concatenated content with file headers for context.
        """
        parts: list[str] = []
        for path in paths:
            try:
                content = path.read_text(encoding="utf-8")
                rel = path.relative_to(self._root)
                parts.append(f"<!-- Source: {rel} -->\n{content}")
            except Exception as exc:  # noqa: BLE001
                logger.warning("Could not read source file %s: %s", path, exc)
        return "\n\n".join(parts)

    def _dispatch(self, target: str, context_body: str, source_content: str) -> None:
        """Dispatch generation to the appropriate adapter.

        Args:
            target: Adapter name ('claude', 'codex', etc.).
            context_body: Body of CONTEXT.md (after frontmatter).
            source_content: Concatenated content of all source files.
        """
        if target == "claude":
            from alphaapollo.core.tools.context.adapters.claude import ClaudeAdapter

            adapter = ClaudeAdapter(root=self._root)
            adapter.generate(context_body, source_content)
            logger.info("Generated CLAUDE.md")
        elif target == "codex":
            from alphaapollo.core.tools.context.adapters.codex import CodexAdapter

            adapter = CodexAdapter(root=self._root)
            adapter.generate(context_body, source_content)
            logger.info("Generated AGENTS.md")
        else:
            logger.warning("Unknown target adapter '%s' — skipping.", target)
