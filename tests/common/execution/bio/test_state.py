"""Frozen STATE sandbox execution tests."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from alphaapollo.common.execution.bio import state as state_module
from alphaapollo.common.execution.bio.state import run_state_inference, run_state_sandbox_inference
from alphaapollo.common.execution.sandbox.manager import SandboxManager
from alphaapollo.common.execution.tools.schemas import ToolCallRecord


class _FakePodmanBackend:
    def __init__(self, *, checkpoint_sha256: str) -> None:
        self.inputs: dict[str, Path] = {}
        self.commands: list[list[str]] = []
        self.released = False
        self.checkpoint_sha256 = checkpoint_sha256

    def copy_in(self, host_src: str, container_path: str) -> None:
        self.inputs[container_path] = Path(host_src)

    def exec_argv(self, argv: list[str]) -> ToolCallRecord:
        self.commands.append(argv)
        if argv[0] == "sha256sum":
            if argv[1] == state_module._CONTAINER_CHECKPOINT:
                digest = self.checkpoint_sha256
            else:
                digest = hashlib.sha256(self.inputs[argv[1]].read_bytes()).hexdigest()
            return ToolCallRecord(tool_id="podman", stdout=f"{digest}  {argv[1]}\n")
        return ToolCallRecord(tool_id="podman")

    def copy_out(self, container_path: str, host_dest: str) -> None:
        assert container_path == "/workspace/outputs/state-predicted.h5ad"
        Path(host_dest).write_bytes(b"state-output")

    def release(self) -> None:
        self.released = True


def test_state_execution_uses_verified_sandbox_and_requires_output(
    monkeypatch, tmp_path: Path
) -> None:
    model_dir = tmp_path / "model"
    checkpoint = model_dir / "checkpoints" / "best.ckpt"
    checkpoint.parent.mkdir(parents=True)
    basal = tmp_path / "basal.h5ad"
    candidates = tmp_path / "candidates.tsv"
    output = tmp_path / "predicted.h5ad"
    for path in (checkpoint, basal, candidates):
        path.write_bytes(b"fixture")
    monkeypatch.setattr(
        state_module,
        "STATE_CHECKPOINT_SHA256",
        hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
    )

    backend = _FakePodmanBackend(checkpoint_sha256=state_module.STATE_CHECKPOINT_SHA256)
    captured: dict[str, object] = {}

    def acquire(self, kind: str, **kwargs):
        captured.update(kind=kind, profile=kwargs["profile"])
        return backend

    monkeypatch.setattr(SandboxManager, "acquire", acquire)

    result = run_state_inference(
        state_cli=Path("state"),
        model_dir=model_dir,
        checkpoint=checkpoint,
        basal_path=basal,
        candidate_tsv=candidates,
        output=output,
        gpu="3",
        control_perturbation="non-targeting",
    )

    assert result == output
    assert output.read_bytes() == b"state-output"
    assert captured["kind"] == "podman"
    profile = captured["profile"]
    assert profile.gpus == ("3",)
    assert profile.network is False
    assert backend.released is True
    state_command = next(command for command in backend.commands if command[0] == "state")
    assert state_command[-3:] == ["--seed", "42", "--quiet"]
    assert "--celltype-col" in state_command
    assert "--batch-col" in state_command


def test_state_execution_rejects_wrong_container_checkpoint(monkeypatch, tmp_path: Path) -> None:
    basal = tmp_path / "basal.h5ad"
    candidates = tmp_path / "candidates.tsv"
    output = tmp_path / "predicted.h5ad"
    basal.write_bytes(b"basal")
    candidates.write_bytes(b"candidates")
    backend = _FakePodmanBackend(checkpoint_sha256="0" * 64)

    def acquire(self, kind: str, **kwargs):
        return backend

    monkeypatch.setattr(SandboxManager, "acquire", acquire)

    with pytest.raises(RuntimeError, match="sandbox checkpoint digest mismatch"):
        run_state_sandbox_inference(
            basal_path=basal,
            candidate_tsv=candidates,
            output=output,
            gpus=("3",),
            control_perturbation="non-targeting",
        )

    assert backend.released is True
    assert not output.exists()
    assert not any(command[0] == "state" for command in backend.commands)
    assert not backend.inputs
