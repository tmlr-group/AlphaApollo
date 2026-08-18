"""Frozen STATE process execution tests."""

from __future__ import annotations

import subprocess
from pathlib import Path

from alphaapollo.common.execution.bio.state import run_state_inference


def test_state_execution_owns_process_and_requires_output(monkeypatch, tmp_path: Path) -> None:
    checkpoint = tmp_path / "best.ckpt"
    basal = tmp_path / "basal.h5ad"
    candidates = tmp_path / "candidates.tsv"
    output = tmp_path / "predicted.h5ad"
    for path in (checkpoint, basal, candidates):
        path.write_bytes(b"fixture")
    captured: dict[str, object] = {}

    def run(command, **kwargs):
        captured.update(command=command, kwargs=kwargs)
        output.write_bytes(b"state-output")
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(subprocess, "run", run)

    result = run_state_inference(
        state_cli=Path("state"),
        model_dir=tmp_path / "model",
        checkpoint=checkpoint,
        basal_path=basal,
        candidate_tsv=candidates,
        output=output,
        gpu="3",
        control_perturbation="non-targeting",
    )

    assert result == output
    assert captured["kwargs"]["env"]["CUDA_VISIBLE_DEVICES"] == "3"
    assert captured["command"][-3:] == ["--seed", "42", "--quiet"]
