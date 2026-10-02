"""Run frozen STATE inference through the canonical rootless-Podman sandbox."""

from __future__ import annotations

import hashlib
import json
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import cast

from alphaapollo.common.execution.bio.state_binding import (
    STATE_MODEL_DIRECTORY,
    StateModelBinding,
    validate_sha256_digest,
)
from alphaapollo.common.execution.sandbox.base import VC_SANDBOX_PROFILE, SandboxProfile
from alphaapollo.common.execution.sandbox.manager import SandboxManager
from alphaapollo.common.execution.sandbox.podman import PodmanBackend

STATE_INFERENCE_SEED = 42
STATE_CHECKPOINT_SHA256 = "c2958735362cbef308ba1de407ba02c1e771c729a96e106cbde75ed3ddde4f41"

_CONTAINER_MODEL_DIR = STATE_MODEL_DIRECTORY
_CONTAINER_CHECKPOINT = f"{_CONTAINER_MODEL_DIR}/checkpoints/best.ckpt"
_CONTAINER_INPUTS = "/workspace/inputs"
_CONTAINER_OUTPUT = "/workspace/outputs/state-predicted.h5ad"
_RECEIPT_SCHEMA_VERSION = 1


@dataclass(frozen=True, slots=True)
class StateInferenceReceipt:
    """Verifiable identity of one published STATE response matrix."""

    schema_version: int
    image_reference: str
    image_digest: str
    checkpoint_sha256: str
    basal_sha256: str
    candidate_tsv_sha256: str
    output_sha256: str
    control_perturbation: str
    pert_col: str
    celltype_col: str
    batch_col: str
    seed: int


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _require_regular_file(path: Path, *, name: str) -> None:
    if not path.is_file() or path.is_symlink():
        raise FileNotFoundError(f"STATE {name} is missing or a symlink: {path}")


def _require_non_negative_seed(seed: int) -> None:
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("STATE inference seed must be a non-negative integer")


def state_inference_receipt_path(output: Path) -> Path:
    output = Path(output)
    return output.with_name(f"{output.name}.receipt.json")


def load_state_inference_receipt(
    output: Path,
    *,
    expected_seed: int | None = None,
    expected_checkpoint_sha256: str | None = None,
) -> StateInferenceReceipt:
    """Load a receipt and verify that it still names the published output bytes."""

    output = Path(output)
    _require_regular_file(output, name="output")
    expected_seed = STATE_INFERENCE_SEED if expected_seed is None else expected_seed
    expected_checkpoint_sha256 = (
        STATE_CHECKPOINT_SHA256
        if expected_checkpoint_sha256 is None
        else expected_checkpoint_sha256
    )
    _require_non_negative_seed(expected_seed)
    validate_sha256_digest(expected_checkpoint_sha256, field_name="expected_checkpoint_sha256")
    receipt_path = state_inference_receipt_path(output)
    _require_regular_file(receipt_path, name="receipt")
    payload = json.loads(receipt_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("STATE inference receipt must be a JSON object")
    try:
        receipt = StateInferenceReceipt(**payload)
    except TypeError as exc:
        raise ValueError("STATE inference receipt has an invalid schema") from exc
    text_fields = (
        receipt.image_reference,
        receipt.image_digest,
        receipt.checkpoint_sha256,
        receipt.basal_sha256,
        receipt.candidate_tsv_sha256,
        receipt.output_sha256,
        receipt.control_perturbation,
        receipt.pert_col,
        receipt.celltype_col,
        receipt.batch_col,
    )
    if any(not isinstance(value, str) or not value for value in text_fields):
        raise ValueError("STATE inference receipt has a non-string or empty field")
    if not receipt.image_digest.startswith("sha256:"):
        raise ValueError("STATE inference receipt image_digest must use sha256")
    for name, digest in (
        ("image_digest", receipt.image_digest.removeprefix("sha256:")),
        ("checkpoint_sha256", receipt.checkpoint_sha256),
        ("basal_sha256", receipt.basal_sha256),
        ("candidate_tsv_sha256", receipt.candidate_tsv_sha256),
        ("output_sha256", receipt.output_sha256),
    ):
        if len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest):
            raise ValueError(f"STATE inference receipt has an invalid {name}")
    if (
        isinstance(receipt.schema_version, bool)
        or not isinstance(receipt.schema_version, int)
        or receipt.schema_version != _RECEIPT_SCHEMA_VERSION
    ):
        raise ValueError("STATE inference receipt version is unsupported")
    _require_non_negative_seed(receipt.seed)
    if receipt.seed != expected_seed:
        raise ValueError("STATE inference receipt seed does not match the selected binding")
    if receipt.checkpoint_sha256 != expected_checkpoint_sha256:
        raise ValueError("STATE inference receipt checkpoint does not match the selected binding")
    if _sha256(output) != receipt.output_sha256:
        raise ValueError("STATE output digest does not match its inference receipt")
    return receipt


def state_inference_output_is_reusable(
    *,
    output: Path,
    basal_path: Path,
    candidate_tsv: Path,
    control_perturbation: str,
    pert_col: str = "gene",
    celltype_col: str = "cell_line",
    batch_col: str = "gem_group",
    profile: SandboxProfile = VC_SANDBOX_PROFILE,
    binding: StateModelBinding | None = None,
    checkpoint_sha256: str | None = None,
    seed: int | None = None,
) -> bool:
    """Return whether an existing output has complete matching sandbox provenance."""

    profile, checkpoint_sha256, seed = _resolve_inference_binding(
        profile=profile,
        binding=binding,
        checkpoint_sha256=checkpoint_sha256,
        seed=seed,
    )
    try:
        receipt = load_state_inference_receipt(
            output,
            expected_seed=seed,
            expected_checkpoint_sha256=checkpoint_sha256,
        )
        _require_regular_file(Path(basal_path), name="basal_path")
        _require_regular_file(Path(candidate_tsv), name="candidate_tsv")
    except (FileNotFoundError, OSError, ValueError, json.JSONDecodeError):
        return False
    return receipt == StateInferenceReceipt(
        schema_version=_RECEIPT_SCHEMA_VERSION,
        image_reference=str(profile.image),
        image_digest=receipt.image_digest,
        checkpoint_sha256=checkpoint_sha256,
        basal_sha256=_sha256(Path(basal_path)),
        candidate_tsv_sha256=_sha256(Path(candidate_tsv)),
        output_sha256=receipt.output_sha256,
        control_perturbation=control_perturbation,
        pert_col=pert_col,
        celltype_col=celltype_col,
        batch_col=batch_col,
        seed=seed,
    )


def _resolve_inference_binding(
    *,
    profile: SandboxProfile,
    binding: StateModelBinding | None,
    checkpoint_sha256: str | None,
    seed: int | None,
) -> tuple[SandboxProfile, str, int]:
    if binding is not None:
        if checkpoint_sha256 is not None or seed is not None:
            raise ValueError("binding cannot be combined with checkpoint_sha256 or seed")
        if binding.gpu_count != 1:
            raise ValueError("STATE inference requires a binding with gpu_count=1")
        profile = profile.with_overrides(image=binding.image_reference)
        checkpoint_sha256 = binding.checkpoint_sha256
        seed = binding.seed
    else:
        checkpoint_sha256 = (
            STATE_CHECKPOINT_SHA256 if checkpoint_sha256 is None else checkpoint_sha256
        )
        seed = STATE_INFERENCE_SEED if seed is None else seed
    validate_sha256_digest(checkpoint_sha256, field_name="checkpoint_sha256")
    _require_non_negative_seed(seed)
    return profile, checkpoint_sha256, seed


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
) -> str:
    """Stage one immutable input and verify the bytes inside the container."""

    expected = _sha256(host_path)
    backend.copy_in(str(host_path), container_path)
    if _sha256(host_path) != expected:
        raise RuntimeError(f"STATE input changed while staging: {host_path.name}")
    actual = _container_sha256(backend, container_path, name=host_path.name)
    if actual != expected:
        raise RuntimeError(f"STATE sandbox input digest mismatch: {host_path.name}")
    return expected


def _verify_container_checkpoint(
    backend: PodmanBackend,
    expected_checkpoint_sha256: str,
) -> None:
    actual = _container_sha256(backend, _CONTAINER_CHECKPOINT, name="checkpoint")
    if actual != expected_checkpoint_sha256:
        raise RuntimeError(
            "STATE sandbox checkpoint digest mismatch: "
            f"expected {expected_checkpoint_sha256}, got {actual}"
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
    checkpoint_sha256: str | None = None,
    seed: int | None = None,
) -> Path:
    """Stage inputs, run STATE in one isolated container, and publish atomically."""

    checkpoint_sha256 = STATE_CHECKPOINT_SHA256 if checkpoint_sha256 is None else checkpoint_sha256
    seed = STATE_INFERENCE_SEED if seed is None else seed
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
    validate_sha256_digest(checkpoint_sha256, field_name="checkpoint_sha256")
    _require_non_negative_seed(seed)

    output.parent.mkdir(parents=True, exist_ok=True)
    sandbox_profile = profile.with_overrides(
        timeout_seconds=timeout_s,
        gpus=gpus,
    )
    with tempfile.TemporaryDirectory(prefix="apollo-state-output-", dir=output.parent) as tmp:
        staged_output = Path(tmp) / output.name
        staged_receipt = Path(tmp) / state_inference_receipt_path(output).name
        backend = cast(
            PodmanBackend,
            SandboxManager().acquire(kind="podman", profile=sandbox_profile),
        )
        try:
            image_digest = backend.image_digest
            _verify_container_checkpoint(backend, checkpoint_sha256)
            basal_sha256 = _copy_verified(
                backend,
                basal_path,
                f"{_CONTAINER_INPUTS}/basal.h5ad",
            )
            candidate_tsv_sha256 = _copy_verified(
                backend,
                candidate_tsv,
                f"{_CONTAINER_INPUTS}/candidates.tsv",
            )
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
                    str(seed),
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
        receipt = StateInferenceReceipt(
            schema_version=_RECEIPT_SCHEMA_VERSION,
            image_reference=str(sandbox_profile.image),
            image_digest=image_digest,
            checkpoint_sha256=checkpoint_sha256,
            basal_sha256=basal_sha256,
            candidate_tsv_sha256=candidate_tsv_sha256,
            output_sha256=_sha256(staged_output),
            control_perturbation=control_perturbation,
            pert_col=pert_col,
            celltype_col=celltype_col,
            batch_col=batch_col,
            seed=seed,
        )
        staged_receipt.write_text(
            json.dumps(asdict(receipt), sort_keys=True, separators=(",", ":")),
            encoding="utf-8",
        )
        staged_output.replace(output)
        staged_receipt.replace(state_inference_receipt_path(output))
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
    binding: StateModelBinding | None = None,
    checkpoint_sha256: str | None = None,
    seed: int | None = None,
) -> Path:
    """Compatibility entry point that validates host provenance and uses the sandbox.

    ``state_cli`` and the model paths identify the operator-selected STATE assets;
    execution uses their pinned counterparts inside the canonical
    ``alphaapollo-bio-vc:v1`` runtime.
    """

    checkpoint = Path(checkpoint)
    _require_regular_file(checkpoint, name="checkpoint")
    profile, checkpoint_sha256, seed = _resolve_inference_binding(
        profile=VC_SANDBOX_PROFILE,
        binding=binding,
        checkpoint_sha256=checkpoint_sha256,
        seed=seed,
    )
    actual_checkpoint_sha256 = _sha256(checkpoint)
    if actual_checkpoint_sha256 != checkpoint_sha256:
        raise ValueError(
            f"checkpoint digest {actual_checkpoint_sha256} does not match the STATE sandbox image"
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
        profile=profile,
        checkpoint_sha256=checkpoint_sha256,
        seed=seed,
    )


__all__ = [
    "STATE_CHECKPOINT_SHA256",
    "STATE_INFERENCE_SEED",
    "StateInferenceReceipt",
    "load_state_inference_receipt",
    "run_state_inference",
    "run_state_sandbox_inference",
    "state_inference_output_is_reusable",
    "state_inference_receipt_path",
]
