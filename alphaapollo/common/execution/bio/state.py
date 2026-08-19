"""Run frozen STATE inference through the canonical rootless-Podman sandbox."""

from __future__ import annotations

import hashlib
import tempfile
from pathlib import Path
from typing import cast

from alphaapollo.common.execution.sandbox.base import VC_SANDBOX_PROFILE, SandboxProfile
from alphaapollo.common.execution.sandbox.manager import SandboxManager
from alphaapollo.common.execution.sandbox.podman import PodmanBackend

STATE_INFERENCE_SEED = 42
STATE_CHECKPOINT_SHA256 = "c2958735362cbef308ba1de407ba02c1e771c729a96e106cbde75ed3ddde4f41"

_CONTAINER_MODEL_DIR = "/models/fewshot/k562"
_CONTAINER_CHECKPOINT = f"{_CONTAINER_MODEL_DIR}/checkpoints/best.ckpt"
_CONTAINER_INPUTS = "/workspace/inputs"
_CONTAINER_OUTPUT = "/workspace/outputs/state-predicted.h5ad"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _require_regular_file(path: Path, *, name: str) -> None:
    if not path.is_file() or path.is_symlink():
        raise FileNotFoundError(f"STATE {name} is missing or a symlink: {path}")


def _container_sha256(backend: PodmanBackend, path: str, *, name: str) -> str:
    receipt = backend.exec_argv(["sha256sum", path])
    digest = receipt.stdout.split(maxsplit=1)[0] if receipt.exit_code == 0 else ""
    if len(digest) != 64:
        detail = receipt.stderr[-500:] or "sha256sum returned no digest"
        raise RuntimeError(f"STATE sandbox could not verify {name}: {detail}")
    return digest


def _copy_verified(
    backend: PodmanBackend,
    host_path: Path,
    container_path: str,
) -> None:
    """Stage one immutable input and verify the bytes inside the container."""

    expected = _sha256(host_path)
    backend.copy_in(str(host_path), container_path)
    if _sha256(host_path) != expected:
        raise RuntimeError(f"STATE input changed while staging: {host_path.name}")
    actual = _container_sha256(backend, container_path, name=host_path.name)
    if actual != expected:
        raise RuntimeError(f"STATE sandbox input digest mismatch: {host_path.name}")


def _verify_container_checkpoint(backend: PodmanBackend) -> None:
    actual = _container_sha256(backend, _CONTAINER_CHECKPOINT, name="checkpoint")
    if actual != STATE_CHECKPOINT_SHA256:
        raise RuntimeError(
            "STATE sandbox checkpoint digest mismatch: "
            f"expected {STATE_CHECKPOINT_SHA256}, got {actual}"
        )


def run_state_sandbox_inference(
    *,
    basal_path: Path,
    candidate_tsv: Path,
    output: Path,
    gpus: tuple[str, ...],
    control_perturbation: str,
    pert_col: str = "gene",
    celltype_col: str = "cell_line",
    batch_col: str = "gem_group",
    timeout_s: float = 1800.0,
    profile: SandboxProfile = VC_SANDBOX_PROFILE,
) -> Path:
    """Stage inputs, run STATE in one isolated container, and publish atomically."""

    basal_path = Path(basal_path)
    candidate_tsv = Path(candidate_tsv)
    output = Path(output)
    _require_regular_file(basal_path, name="basal_path")
    _require_regular_file(candidate_tsv, name="candidate_tsv")
    if (
        not isinstance(gpus, tuple)
        or not gpus
        or any(not isinstance(gpu, str) or not gpu.strip() for gpu in gpus)
    ):
        raise ValueError("gpus must be a non-empty tuple of device selectors")
    for name, value in (
        ("control_perturbation", control_perturbation),
        ("pert_col", pert_col),
        ("celltype_col", celltype_col),
        ("batch_col", batch_col),
    ):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be a non-empty string")
    if timeout_s <= 0:
        raise ValueError("timeout_s must be positive")
    if output.is_symlink():
        raise ValueError(f"STATE output must not be a symlink: {output}")

    output.parent.mkdir(parents=True, exist_ok=True)
    sandbox_profile = profile.with_overrides(
        timeout_seconds=timeout_s,
        gpus=gpus,
    )
    with tempfile.TemporaryDirectory(prefix="apollo-state-output-", dir=output.parent) as tmp:
        staged_output = Path(tmp) / output.name
        backend = cast(
            PodmanBackend,
            SandboxManager().acquire(kind="podman", profile=sandbox_profile),
        )
        try:
            _verify_container_checkpoint(backend)
            _copy_verified(backend, basal_path, f"{_CONTAINER_INPUTS}/basal.h5ad")
            _copy_verified(backend, candidate_tsv, f"{_CONTAINER_INPUTS}/candidates.tsv")
            record = backend.exec_argv(
                [
                    "state",
                    "tx",
                    "infer",
                    "--model-dir",
                    _CONTAINER_MODEL_DIR,
                    "--checkpoint",
                    _CONTAINER_CHECKPOINT,
                    "--adata",
                    f"{_CONTAINER_INPUTS}/basal.h5ad",
                    "--pert-col",
                    pert_col,
                    "--celltype-col",
                    celltype_col,
                    "--batch-col",
                    batch_col,
                    "--control-pert",
                    control_perturbation,
                    "--tsv",
                    f"{_CONTAINER_INPUTS}/candidates.tsv",
                    "--output",
                    _CONTAINER_OUTPUT,
                    "--seed",
                    str(STATE_INFERENCE_SEED),
                    "--quiet",
                ]
            )
            if record.exit_code != 0:
                detail = record.stderr[-500:] or "STATE returned no error output"
                raise RuntimeError(
                    f"STATE sandbox inference failed (exit {record.exit_code}): {detail}"
                )
            backend.copy_out(_CONTAINER_OUTPUT, str(staged_output))
        finally:
            backend.release()
        if not staged_output.is_file():
            raise RuntimeError("STATE sandbox produced no predicted h5ad")
        staged_output.replace(output)
    return output


def run_state_inference(
    *,
    state_cli: Path,
    model_dir: Path,
    checkpoint: Path,
    basal_path: Path,
    candidate_tsv: Path,
    output: Path,
    gpu: str,
    control_perturbation: str,
    timeout_s: float = 1800.0,
) -> Path:
    """Compatibility entry point that validates host provenance and uses the sandbox.

    ``state_cli`` and the model paths identify the operator-selected STATE assets;
    execution uses their pinned counterparts inside ``alphaapollo-state:v1``.
    """

    checkpoint = Path(checkpoint)
    _require_regular_file(checkpoint, name="checkpoint")
    checkpoint_sha256 = _sha256(checkpoint)
    if checkpoint_sha256 != STATE_CHECKPOINT_SHA256:
        raise ValueError(
            f"checkpoint digest {checkpoint_sha256} does not match the STATE sandbox image"
        )
    if Path(state_cli).name != "state":
        raise ValueError("state_cli must identify the 'state' entrypoint baked into the image")
    expected_checkpoint = Path(model_dir).resolve() / "checkpoints" / "best.ckpt"
    if checkpoint.resolve() != expected_checkpoint:
        raise ValueError(
            "checkpoint must be the selected model_dir/checkpoints/best.ckpt "
            "used to build the image"
        )
    return run_state_sandbox_inference(
        basal_path=basal_path,
        candidate_tsv=candidate_tsv,
        output=output,
        gpus=(gpu,),
        control_perturbation=control_perturbation,
        timeout_s=timeout_s,
    )


__all__ = [
    "STATE_CHECKPOINT_SHA256",
    "STATE_INFERENCE_SEED",
    "run_state_inference",
    "run_state_sandbox_inference",
]
