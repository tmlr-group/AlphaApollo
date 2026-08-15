"""Evaluation and generation capture address one canonical run-directory layout."""

from __future__ import annotations

from pathlib import Path

from alphaapollo.workflows.evaluation.run.layout import RunDirLayout


def test_layout_paths_are_stable(tmp_path: Path) -> None:
    layout = RunDirLayout(tmp_path / "run-0000")
    assert layout.trajectory == tmp_path / "run-0000" / "traj.jsonl"
    assert layout.artifacts == tmp_path / "run-0000" / "artifacts"
    assert layout.generation == tmp_path / "run-0000" / "generation"
    assert layout.summary == tmp_path / "run-0000" / "summary.json"
    assert layout.replay == tmp_path / "run-0000" / "REPLAY.md"


def test_ensure_creates_root_and_artifacts_but_not_generation(tmp_path: Path) -> None:
    layout = RunDirLayout(tmp_path / "r").ensure()
    assert layout.root.is_dir()
    assert layout.artifacts.is_dir()
    # generation is created only by the capture side, on demand
    assert not layout.generation.exists()
    assert layout.ensure_generation().is_dir()
