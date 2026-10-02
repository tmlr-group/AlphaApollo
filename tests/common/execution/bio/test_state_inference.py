"""Frozen STATE sandbox execution tests."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from alphaapollo.common.execution.bio import state_inference as state_module
from alphaapollo.common.execution.bio.state_binding import load_state_model_binding
from alphaapollo.common.execution.bio.state_inference import (
    load_state_inference_receipt,
    run_state_inference,
    run_state_sandbox_inference,
    state_inference_output_is_reusable,
)
from alphaapollo.common.execution.sandbox.base import VC_SANDBOX_PROFILE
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

    @property
    def image_digest(self) -> str:
        return f"sha256:{'a' * 64}"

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
    receipt = load_state_inference_receipt(output)
    assert receipt.image_digest == f"sha256:{'a' * 64}"
    assert receipt.output_sha256 == hashlib.sha256(b"state-output").hexdigest()
    assert captured["kind"] == "podman"
    profile = captured["profile"]
    assert profile.gpus == ("3",)
    assert profile.network is False
    assert backend.released is True
    state_command = next(command for command in backend.commands if command[0] == "state")
    assert state_command[-3:] == ["--seed", "42", "--quiet"]
    assert "--celltype-col" in state_command
    assert "--batch-col" in state_command


def test_state_execution_uses_binding_image_checkpoint_and_seed(
    monkeypatch, tmp_path: Path
) -> None:
    model_dir = tmp_path / "model"
    checkpoint = model_dir / "checkpoints" / "best.ckpt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"bound-checkpoint")
    basal = tmp_path / "basal.h5ad"
    candidates = tmp_path / "candidates.tsv"
    basal.write_bytes(b"basal")
    candidates.write_bytes(b"candidates")
    output = tmp_path / "output.h5ad"
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    binding = load_state_model_binding(
        Path(__file__).resolve().parents[4]
        / "alphaapollo/configs/bio/state/models/state-fewshot-k562.yaml"
    )
    spec = binding.model_spec.model_copy(update={"checkpoint_sha256": digest, "seed": 7})
    image = f"example/state@sha256:{'9' * 64}"
    binding = binding.model_copy(
        update={
            "model_spec": spec,
            "runtime_binding": binding.runtime_binding.model_copy(
                update={"image_reference": image}
            ),
        }
    )
    backend = _FakePodmanBackend(checkpoint_sha256=digest)
    captured = {}

    def acquire(self, kind: str, **kwargs):
        captured["profile"] = kwargs["profile"]
        return backend

    monkeypatch.setattr(SandboxManager, "acquire", acquire)

    run_state_inference(
        state_cli=Path("state"),
        model_dir=model_dir,
        checkpoint=checkpoint,
        basal_path=basal,
        candidate_tsv=candidates,
        output=output,
        gpu="6",
        control_perturbation="non-targeting",
        binding=binding,
    )

    assert captured["profile"].image == image
    assert captured["profile"].gpus == ("6",)
    receipt = load_state_inference_receipt(
        output, expected_seed=7, expected_checkpoint_sha256=digest
    )
    assert receipt.image_reference == image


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


def test_legacy_output_without_receipt_is_not_reused(tmp_path: Path) -> None:
    basal = tmp_path / "basal.h5ad"
    candidates = tmp_path / "candidates.tsv"
    output = tmp_path / "predicted.h5ad"
    basal.write_bytes(b"basal")
    candidates.write_bytes(b"candidates")
    output.write_bytes(b"unverified legacy output")

    assert not state_inference_output_is_reusable(
        output=output,
        basal_path=basal,
        candidate_tsv=candidates,
        control_perturbation="non-targeting",
    )


def test_published_output_is_reused_only_while_inputs_match(monkeypatch, tmp_path: Path) -> None:
    basal = tmp_path / "basal.h5ad"
    candidates = tmp_path / "candidates.tsv"
    output = tmp_path / "predicted.h5ad"
    basal.write_bytes(b"basal")
    candidates.write_bytes(b"candidates")
    backend = _FakePodmanBackend(checkpoint_sha256=state_module.STATE_CHECKPOINT_SHA256)
    monkeypatch.setattr(SandboxManager, "acquire", lambda self, kind, **kwargs: backend)

    run_state_sandbox_inference(
        basal_path=basal,
        candidate_tsv=candidates,
        output=output,
        gpus=("3",),
        control_perturbation="non-targeting",
    )

    assert state_inference_output_is_reusable(
        output=output,
        basal_path=basal,
        candidate_tsv=candidates,
        control_perturbation="non-targeting",
    )
    candidates.write_bytes(b"changed candidates")
    assert not state_inference_output_is_reusable(
        output=output,
        basal_path=basal,
        candidate_tsv=candidates,
        control_perturbation="non-targeting",
    )


def test_run_state_sandbox_inference_uses_selected_binding_identity(
    monkeypatch, tmp_path: Path
) -> None:
    checkpoint_sha256 = "1" * 64
    seed = 7
    basal = tmp_path / "basal.h5ad"
    candidates = tmp_path / "candidates.tsv"
    output = tmp_path / "predicted.h5ad"
    basal.write_bytes(b"basal")
    candidates.write_bytes(b"candidates")
    backend = _FakePodmanBackend(checkpoint_sha256=checkpoint_sha256)
    monkeypatch.setattr(SandboxManager, "acquire", lambda self, kind, **kwargs: backend)

    run_state_sandbox_inference(
        basal_path=basal,
        candidate_tsv=candidates,
        output=output,
        gpus=("3",),
        control_perturbation="non-targeting",
        checkpoint_sha256=checkpoint_sha256,
        seed=seed,
    )

    state_command = next(command for command in backend.commands if command[0] == "state")
    assert state_command[-3:] == ["--seed", str(seed), "--quiet"]
    receipt = load_state_inference_receipt(
        output,
        expected_seed=seed,
        expected_checkpoint_sha256=checkpoint_sha256,
    )
    assert receipt.checkpoint_sha256 == checkpoint_sha256
    assert receipt.seed == seed
    assert state_inference_output_is_reusable(
        output=output,
        basal_path=basal,
        candidate_tsv=candidates,
        control_perturbation="non-targeting",
        checkpoint_sha256=checkpoint_sha256,
        seed=seed,
    )


def test_load_receipt_rejects_different_selected_checkpoint(monkeypatch, tmp_path: Path) -> None:
    checkpoint_sha256 = "2" * 64
    basal = tmp_path / "basal.h5ad"
    candidates = tmp_path / "candidates.tsv"
    output = tmp_path / "predicted.h5ad"
    basal.write_bytes(b"basal")
    candidates.write_bytes(b"candidates")
    backend = _FakePodmanBackend(checkpoint_sha256=checkpoint_sha256)
    monkeypatch.setattr(SandboxManager, "acquire", lambda self, kind, **kwargs: backend)

    run_state_sandbox_inference(
        basal_path=basal,
        candidate_tsv=candidates,
        output=output,
        gpus=("3",),
        control_perturbation="non-targeting",
        checkpoint_sha256=checkpoint_sha256,
        seed=11,
    )

    with pytest.raises(ValueError, match="checkpoint does not match the selected binding"):
        load_state_inference_receipt(output, expected_seed=11)


def test_binding_receipt_identity_agrees_with_selected_runtime(monkeypatch, tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[4]
    binding = load_state_model_binding(
        repo_root / "alphaapollo/configs/bio/state/models/state-fewshot-k562.yaml"
    )
    profile = VC_SANDBOX_PROFILE.with_overrides(image=binding.image_reference)

    basal = tmp_path / "basal.h5ad"
    candidates = tmp_path / "candidates.tsv"
    output = tmp_path / "predicted.h5ad"
    basal.write_bytes(b"basal")
    candidates.write_bytes(b"candidates")
    backend = _FakePodmanBackend(checkpoint_sha256=binding.checkpoint_sha256)
    monkeypatch.setattr(SandboxManager, "acquire", lambda self, kind, **kwargs: backend)

    run_state_sandbox_inference(
        basal_path=basal,
        candidate_tsv=candidates,
        output=output,
        gpus=("3",),
        control_perturbation="non-targeting",
        profile=profile,
        checkpoint_sha256=binding.checkpoint_sha256,
        seed=binding.seed,
    )

    receipt = load_state_inference_receipt(
        output,
        expected_seed=binding.seed,
        expected_checkpoint_sha256=binding.checkpoint_sha256,
    )
    assert receipt.checkpoint_sha256 == binding.checkpoint_sha256
    assert receipt.seed == binding.seed
    assert receipt.image_reference == binding.image_reference
