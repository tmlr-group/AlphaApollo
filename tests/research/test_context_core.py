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
"""Tests for alphaapollo.core.tools.context.core — ContextGenerator, _parse_frontmatter, _expand_globs."""
from __future__ import annotations

import warnings
from pathlib import Path

import pytest

from alphaapollo.core.tools.context.core import ContextGenerator, _expand_globs, _parse_frontmatter


def test_package_importable():
    """PKG-INIT: alphaapollo.core.tools.context is importable."""
    import alphaapollo.core.tools.context  # noqa: F401

    assert True


def test_parse_frontmatter():
    """YAML-PARSE: _parse_frontmatter correctly splits YAML block from body."""
    text = "---\nsources:\n  - README.md\ntargets:\n  - claude\n---\n\n## Body\n\nContent here.\n"
    frontmatter, body = _parse_frontmatter(text)
    assert frontmatter == {"sources": ["README.md"], "targets": ["claude"]}
    assert "## Body" in body
    assert "Content here." in body


def test_parse_frontmatter_no_frontmatter():
    """_parse_frontmatter returns empty dict and full text if no frontmatter."""
    text = "# Just a heading\n\nSome content.\n"
    frontmatter, body = _parse_frontmatter(text)
    assert frontmatter == {}
    assert body == text


def test_parse_frontmatter_empty_yaml():
    """_parse_frontmatter handles empty YAML block gracefully."""
    text = "---\n---\n\n## Body\n"
    frontmatter, body = _parse_frontmatter(text)
    assert isinstance(frontmatter, dict)
    assert "## Body" in body


def test_glob_sources(tmp_path: Path):
    """GLOB-EXPAND: _expand_globs matches files against patterns."""
    (tmp_path / "a.md").write_text("file a")
    (tmp_path / "b.md").write_text("file b")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "c.md").write_text("file c")

    paths = _expand_globs(["*.md"], root=tmp_path)
    assert len(paths) == 2
    assert all(p.suffix == ".md" for p in paths)

    paths_recursive = _expand_globs(["**/*.md"], root=tmp_path)
    assert len(paths_recursive) == 3


def test_glob_sources_warns_on_no_match(tmp_path: Path):
    """_expand_globs emits a warning (not error) when a pattern matches 0 files."""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        paths = _expand_globs(["nonexistent_pattern_*.xyz"], root=tmp_path)
    assert paths == []
    assert len(w) == 1
    assert "matched no files" in str(w[0].message)


def test_glob_sources_deduplication(tmp_path: Path):
    """_expand_globs deduplicates files that match multiple patterns."""
    (tmp_path / "README.md").write_text("readme")
    paths = _expand_globs(["README.md", "*.md"], root=tmp_path)
    # README.md should appear only once
    assert len(paths) == 1


def test_context_generator_raises_on_missing_file(tmp_path: Path):
    """ContextGenerator.generate() raises FileNotFoundError if CONTEXT.md missing."""
    gen = ContextGenerator(project_root=str(tmp_path))
    with pytest.raises(FileNotFoundError, match="CONTEXT.md"):
        gen.generate()


def test_context_generator_generate_all(tmp_path: Path):
    """ContextGenerator generates both CLAUDE.md and AGENTS.md when targets=[claude, codex]."""
    context_dir = tmp_path / ".agent-context"
    context_dir.mkdir()
    context_file = context_dir / "CONTEXT.md"
    context_file.write_text(
        "---\nsources: []\ntargets:\n  - claude\n  - codex\n---\n\n## 项目总览\n\nTest project.\n"
    )

    gen = ContextGenerator(project_root=str(tmp_path))
    gen.generate()

    assert (tmp_path / "CLAUDE.md").exists()
    assert (tmp_path / "AGENTS.md").exists()


def test_context_generator_generate_target(tmp_path: Path):
    """ContextGenerator generates only CLAUDE.md when target='claude'."""
    context_dir = tmp_path / ".agent-context"
    context_dir.mkdir()
    (context_dir / "CONTEXT.md").write_text(
        "---\nsources: []\ntargets:\n  - claude\n  - codex\n---\n\n## Test\n"
    )

    gen = ContextGenerator(project_root=str(tmp_path))
    gen.generate(target="claude")

    assert (tmp_path / "CLAUDE.md").exists()
    assert not (tmp_path / "AGENTS.md").exists()


def test_context_generator_full_rebuild(tmp_path: Path):
    """ContextGenerator overwrites existing output files (full rebuild, no incremental)."""
    context_dir = tmp_path / ".agent-context"
    context_dir.mkdir()
    (context_dir / "CONTEXT.md").write_text("---\nsources: []\ntargets:\n  - claude\n---\n\n## Test\n")

    claude_md = tmp_path / "CLAUDE.md"
    claude_md.write_text("OLD CONTENT — should be overwritten")

    gen = ContextGenerator(project_root=str(tmp_path))
    gen.generate()

    new_content = claude_md.read_text()
    assert "OLD CONTENT" not in new_content
    assert "@.agent-context/CONTEXT.md" in new_content
