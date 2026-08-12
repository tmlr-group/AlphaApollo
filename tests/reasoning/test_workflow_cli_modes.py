"""The public CLIs execute every workflow mode from YAML."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("mode", ("preset", "custom", "auto"))
def test_batch_cli_runs_every_workflow_mode(mode: str, tmp_path: Path) -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "alphaapollo.reasoning.eval.main",
            "--config",
            f"examples/reasoning/workflow_{mode}.yaml",
            "--workdir",
            str(tmp_path / mode),
            "--no-resume",
            "--quiet",
        ],
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": "."},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert (tmp_path / mode / "report.json").is_file()


@pytest.mark.parametrize("mode", ("preset", "custom", "auto"))
def test_terminal_cli_runs_every_workflow_mode(mode: str, tmp_path: Path) -> None:
    result = subprocess.run(
        [
            sys.executable,
            "scripts/terminal_workflow.py",
            "--config",
            f"examples/reasoning/workflow_{mode}.yaml",
            "--out",
            str(tmp_path / mode),
            "--no-colour",
            "--clip",
            "80",
        ],
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": "."},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert "final" in result.stdout
    assert (tmp_path / mode / "traj.jsonl").is_file()
