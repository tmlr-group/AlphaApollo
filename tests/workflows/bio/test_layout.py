"""Current-only package ownership tests for Apollo-Bio."""

from __future__ import annotations

import pytest

from alphaapollo.workflows.bio.ui.run_view import build_view, find_runs


def test_run_discovery_ignores_unrelated_json_files(tmp_path) -> None:
    unrelated = tmp_path / "unrelated"
    unrelated.mkdir()
    (unrelated / "result.json").write_text("{}")

    assert find_runs(tmp_path) == []


def test_run_view_refuses_a_directory_without_a_manifest(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="no supported Apollo-Bio manifest"):
        build_view(tmp_path)
