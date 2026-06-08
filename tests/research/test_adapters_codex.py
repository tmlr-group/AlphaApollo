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
"""Tests for CodexAdapter — verifies AGENTS.md generation with inline context."""
from __future__ import annotations

from pathlib import Path

from alphaapollo.core.tools.context.adapters.codex import CodexAdapter


def test_agents_md_created(tmp_path: Path):
    """CODEX-ADAPTER: CodexAdapter.generate() creates AGENTS.md."""
    adapter = CodexAdapter(root=tmp_path)
    adapter.generate(context_body="## 项目总览\n\nTest project.\n", source_content="")
    assert (tmp_path / "AGENTS.md").exists()


def test_agents_md_has_sections(tmp_path: Path):
    """CODEX-ADAPTER: Generated AGENTS.md contains thematic section headings from context_body."""
    body = "## 项目总览\n\nTest.\n\n## 架构说明\n\nArch.\n"
    adapter = CodexAdapter(root=tmp_path)
    adapter.generate(context_body=body, source_content="")
    content = (tmp_path / "AGENTS.md").read_text()
    assert "## 项目总览" in content
    assert "## 架构说明" in content


def test_agents_md_inline_content(tmp_path: Path):
    """CODEX-ADAPTER: AGENTS.md inlines context_body content (not just references)."""
    body = "## 关键模块\n\nCLISandboxEnv handles Docker execution.\n"
    adapter = CodexAdapter(root=tmp_path)
    adapter.generate(context_body=body, source_content="")
    content = (tmp_path / "AGENTS.md").read_text()
    assert "CLISandboxEnv handles Docker execution" in content


def test_agents_md_header(tmp_path: Path):
    """CODEX-ADAPTER: Generated AGENTS.md contains auto-generated comment."""
    adapter = CodexAdapter(root=tmp_path)
    adapter.generate(context_body="## Test\n", source_content="")
    content = (tmp_path / "AGENTS.md").read_text()
    assert "自动生成" in content


def test_agents_md_overwrite(tmp_path: Path):
    """CodexAdapter overwrites existing AGENTS.md (full rebuild)."""
    agents_md = tmp_path / "AGENTS.md"
    agents_md.write_text("STALE CONTENT")
    adapter = CodexAdapter(root=tmp_path)
    adapter.generate(context_body="## New\n", source_content="")
    assert "STALE CONTENT" not in agents_md.read_text()
