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
"""Tests for ClaudeAdapter — verifies CLAUDE.md generation with @import reference."""
from __future__ import annotations

from pathlib import Path

from alphaapollo.core.tools.context.adapters.claude import ClaudeAdapter


def test_claude_md_created(tmp_path: Path):
    """CLAUDE-ADAPTER: ClaudeAdapter.generate() creates CLAUDE.md."""
    adapter = ClaudeAdapter(root=tmp_path)
    adapter.generate(context_body="## Test\n", source_content="")
    assert (tmp_path / "CLAUDE.md").exists()


def test_claude_md_contains_import(tmp_path: Path):
    """CLAUDE-ADAPTER: Generated CLAUDE.md contains @.agent-context/CONTEXT.md import."""
    adapter = ClaudeAdapter(root=tmp_path)
    adapter.generate(context_body="## Test\n", source_content="")
    content = (tmp_path / "CLAUDE.md").read_text()
    assert "@.agent-context/CONTEXT.md" in content


def test_claude_md_header(tmp_path: Path):
    """CLAUDE-ADAPTER: Generated CLAUDE.md contains auto-generated comment."""
    adapter = ClaudeAdapter(root=tmp_path)
    adapter.generate(context_body="## Test\n", source_content="")
    content = (tmp_path / "CLAUDE.md").read_text()
    assert "自动生成" in content


def test_claude_md_overwrite(tmp_path: Path):
    """ClaudeAdapter overwrites existing CLAUDE.md (full rebuild)."""
    claude_md = tmp_path / "CLAUDE.md"
    claude_md.write_text("STALE CONTENT")
    adapter = ClaudeAdapter(root=tmp_path)
    adapter.generate(context_body="## New\n", source_content="")
    assert "STALE CONTENT" not in claude_md.read_text()
