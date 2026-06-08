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
"""Tests for alphaapollo-context CLI — verifies generate command and --target flag."""
from __future__ import annotations

from pathlib import Path

import pytest

from alphaapollo.core.tools.context.cli import main


def _make_context_dir(tmp_path: Path, targets: list[str] | None = None) -> Path:
    """Helper: create a minimal .agent-context/CONTEXT.md in tmp_path."""
    if targets is None:
        targets = ["claude", "codex"]
    context_dir = tmp_path / ".agent-context"
    context_dir.mkdir()
    targets_yaml = "\n".join(f"  - {t}" for t in targets)
    (context_dir / "CONTEXT.md").write_text(
        f"---\nsources: []\ntargets:\n{targets_yaml}\n---\n\n## 项目总览\n\nTest.\n"
    )
    return context_dir


def test_generate_all(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """CLI-GENERATE: `generate` command creates both CLAUDE.md and AGENTS.md."""
    monkeypatch.chdir(tmp_path)
    _make_context_dir(tmp_path)
    exit_code = main(["generate"])
    assert exit_code == 0
    assert (tmp_path / "CLAUDE.md").exists()
    assert (tmp_path / "AGENTS.md").exists()


def test_generate_target_claude(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """CLI-TARGET: `generate --target claude` creates only CLAUDE.md."""
    monkeypatch.chdir(tmp_path)
    _make_context_dir(tmp_path)
    exit_code = main(["generate", "--target", "claude"])
    assert exit_code == 0
    assert (tmp_path / "CLAUDE.md").exists()
    assert not (tmp_path / "AGENTS.md").exists()


def test_generate_target_codex(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """CLI-TARGET: `generate --target codex` creates only AGENTS.md."""
    monkeypatch.chdir(tmp_path)
    _make_context_dir(tmp_path)
    exit_code = main(["generate", "--target", "codex"])
    assert exit_code == 0
    assert not (tmp_path / "CLAUDE.md").exists()
    assert (tmp_path / "AGENTS.md").exists()


def test_generate_missing_context(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """CLI returns exit code 1 when CONTEXT.md is missing."""
    monkeypatch.chdir(tmp_path)
    # No .agent-context/CONTEXT.md created
    exit_code = main(["generate"])
    assert exit_code == 1


def test_help_exits_zero():
    """--help flag exits with code 0."""
    with pytest.raises(SystemExit) as exc_info:
        main(["--help"])
    assert exc_info.value.code == 0
