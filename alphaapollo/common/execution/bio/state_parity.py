"""Trusted STATE native/Apollo parity replay (#395).

This module implements the frozen-batch replay contract without adding a second
dataloader, control sampler, predictor stack, or sandbox profile.  The native
``state tx predict --write-batch-manifest`` path records the official dataloader
pairing; the Apollo ``state tx infer --batch-manifest`` path consumes it in the
exact recorded order.
"""

from __future__ import annotations

import hashlib
import tempfile
from pathlib import Path
from typing import Any, Literal, cast

import yaml
from pydantic import BaseModel, ConfigDict, field_validator

from alphaapollo.common.execution.bio.state_model import (
    StateModelBinding,
    validate_digest_pinned_image_reference,
)
from alphaapollo.common.execution.sandbox.base import VC_SANDBOX_PROFILE
from alphaapollo.common.execution.sandbox.manager import SandboxManager
from alphaapollo.common.execution.sandbox.podman import PodmanBackend

_CONTAINER_MODEL_DIR = "/models/state-model"
_CONTAINER_CHECKPOINT = f"{_CONTAINER_MODEL_DIR}/checkpoints/best.ckpt"
_CONTAINER_PARITY = "/workspace/parity"
_CONTAINER_RUN_DIR = f"{_CONTAINER_PARITY}/native-run"
_CONTAINER_TOML = f"{_CONTAINER_PARITY}/frozen.toml"
_CONTAINER_SOURCE = f"{_CONTAINER_PARITY}/source.h5ad"
_CONTAINER_MANIFEST = f"{_CONTAINER_PARITY}/native-manifest.json"
_CONTAINER_NATIVE_OUTPUT = f"{_CONTAINER_RUN_DIR}/eval_best.ckpt/adata_pred.h5ad"
_CONTAINER_APOLLO_OUTPUT = f"{_CONTAINER_PARITY}/apollo-pred.h5ad"

_STRICT = ConfigDict(extra="forbid", frozen=True, strict=True, allow_inf_nan=False)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _require_regular_file(path: Path, *, name: str) -> None:
    path = Path(path)
    if not path.is_file() or path.is_symlink():
        raise FileNotFoundError(f"{name} is missing or a symlink: {path}")


def _require_sha256_hex(value: str, *, field_name: str) -> str:
    if len(value) != 64 or any(ch not in "0123456789abcdef" for ch in value):
        raise ValueError(f"{field_name} must be 64 lowercase hexadecimal characters")
    return value


class FrozenStateBatchEntry(BaseModel):
    model_config = _STRICT

    perturbation: str
    target_obs_names: tuple[str, ...]
    control_obs_names: tuple[str, ...]

    @field_validator("perturbation")
    @classmethod
    def _non_empty_perturbation(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("perturbation must be non-empty")
        return value

    @field_validator("target_obs_names", "control_obs_names")
    @classmethod
    def _non_empty_names(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if not value or any(not name.strip() for name in value):
            raise ValueError("target/control obs names must be non-empty")
        return value


class FrozenStateBatchManifest(BaseModel):
    """The exact ordered target/control pairing consumed by the official dataloader."""

    model_config = _STRICT

    schema_version: Literal[1]
    source_h5ad_sha256: str
    perturbation_axis_digest: str
    gene_axis_digest: str
    batches: tuple[FrozenStateBatchEntry, ...]

    @field_validator("source_h5ad_sha256", "perturbation_axis_digest", "gene_axis_digest")
    @classmethod
    def _sha256_fields(cls, value: str, info: Any) -> str:
        return _require_sha256_hex(value, field_name=info.field_name)

    @field_validator("batches")
    @classmethod
    def _validate_batches(
        cls, value: tuple[FrozenStateBatchEntry, ...]
    ) -> tuple[FrozenStateBatchEntry, ...]:
        if not value:
            raise ValueError("batches must be non-empty")
        targets: set[str] = set()
        for entry in value:
            if len(entry.target_obs_names) != len(entry.control_obs_names):
                raise ValueError("target/control obs names must have equal cardinality")
            for target in entry.target_obs_names:
                if target in targets:
                    raise ValueError(f"duplicate target obs name: {target}")
                targets.add(target)
        return value


def load_frozen_state_batch_manifest(path: str | Path) -> FrozenStateBatchManifest:
    path = Path(path)
    _require_regular_file(path, name="batch manifest")
    return FrozenStateBatchManifest.model_validate_json(path.read_text(encoding="utf-8"))


class StateParityReport(BaseModel):
    """One retained native/Apollo parity disposition (#395)."""

    model_config = _STRICT

    schema_version: Literal[1]
    model_id: str
    model_spec_digest: str
    checkpoint_sha256: str
    image_reference: str
    image_digest: str
    source_h5ad_sha256: str
    perturbation_axis_digest: str
    gene_axis_digest: str
    batch_manifest_sha256: str
    native_output_sha256: str
    apollo_output_sha256: str
    apollo_replay_sha256s: tuple[str, ...]
    identity_one_to_one: bool
    shared_identity_rows: int
    native_rows: int
    apollo_rows: int
    byte_identical: bool
    allclose_rtol_1e_4_atol_1e_5: bool
    max_abs_error: float | None = None
    mae: float | None = None
    rmse: float | None = None
    exact_element_fraction: float | None = None
    disposition: Literal["Pass", "Fail", "Inconclusive"]
    reason: str


def compare_state_outputs(native_path: str | Path, apollo_path: str | Path) -> dict[str, Any]:
    """Row-align two STATE AnnData outputs by target identity and compare values."""

    import anndata as ad
    import numpy as np

    native_path = Path(native_path)
    apollo_path = Path(apollo_path)
    _require_regular_file(native_path, name="native output")
    _require_regular_file(apollo_path, name="apollo output")
    native = ad.read_h5ad(native_path, backed="r")
    apollo = ad.read_h5ad(apollo_path, backed="r")
    try:
        nkeys = [str(x) for x in native.obs["pert_cell_barcode"].astype(str)]
        akeys = [str(x) for x in apollo.obs["pert_cell_barcode"].astype(str)]
        n_unique = len(nkeys) == len(set(nkeys))
        a_unique = len(akeys) == len(set(akeys))
        shared = set(nkeys) & set(akeys)
        one_to_one = n_unique and a_unique and len(shared) == len(nkeys) == len(akeys)
        result: dict[str, Any] = {
            "identity_one_to_one": one_to_one,
            "shared_identity_rows": len(shared),
            "native_rows": len(nkeys),
            "apollo_rows": len(akeys),
        }
        if not one_to_one:
            result.update(
                byte_identical=False,
                allclose_rtol_1e_4_atol_1e_5=False,
                disposition="Inconclusive",
                reason="row identity is not one-to-one",
            )
            return result

        npos = {key: idx for idx, key in enumerate(nkeys)}
        apos = {key: idx for idx, key in enumerate(akeys)}
        n_idx = [npos[key] for key in nkeys]
        a_idx = [apos[key] for key in nkeys]
        n_x = np.asarray(native.X)[n_idx]
        a_x = np.asarray(apollo.X)[a_idx]
        delta = n_x.astype(np.float64) - a_x.astype(np.float64)
        max_abs = float(np.abs(delta).max())
        mae = float(np.abs(delta).mean())
        rmse = float(np.sqrt(np.square(delta).mean()))
        exact_fraction = float(np.mean(delta == 0.0))
        byte_identical = bool(np.array_equal(n_x, a_x))
        allclose = bool(np.allclose(n_x, a_x, rtol=1e-4, atol=1e-5, equal_nan=False))
        if byte_identical or allclose:
            disposition = "Pass"
            reason = "byte-identical" if byte_identical else "within documented tolerance"
        else:
            disposition = "Fail"
            reason = "identity matched but elementwise comparison failed"
        result.update(
            byte_identical=byte_identical,
            allclose_rtol_1e_4_atol_1e_5=allclose,
            max_abs_error=max_abs,
            mae=mae,
            rmse=rmse,
            exact_element_fraction=exact_fraction,
            disposition=disposition,
            reason=reason,
        )
        return result
    finally:
        native.file.close()
        apollo.file.close()


def _acquire_backend(
    binding: StateModelBinding,
    gpus: tuple[str, ...],
    timeout_s: float,
) -> PodmanBackend:
    profile = VC_SANDBOX_PROFILE.with_overrides(
        image=binding.image_reference,
        gpus=gpus,
        timeout_seconds=timeout_s,
    )
    return cast(PodmanBackend, SandboxManager().acquire(kind="podman", profile=profile))


def _verify_container_checkpoint(backend: PodmanBackend, expected: str) -> None:
    record = backend.exec_argv(["sha256sum", _CONTAINER_CHECKPOINT])
    actual = record.stdout.split(maxsplit=1)[0] if record.exit_code == 0 else ""
    if actual != expected:
        detail = record.stderr[-500:] or "sha256sum returned no digest"
        raise RuntimeError(
            f"STATE sandbox checkpoint digest mismatch: expected {expected}, got {actual or detail}"
        )


def _prepare_native_run_dir(backend: PodmanBackend) -> None:
    """Point the serialized official DataModule at the frozen in-container TOML."""

    backend.exec_argv(
        [
            "cp",
            "-a",
            f"{_CONTAINER_MODEL_DIR}/data_module.torch",
            f"{_CONTAINER_RUN_DIR}/data_module.torch",
        ]
    )
    backend.exec_argv(
        ["ln", "-sf", _CONTAINER_CHECKPOINT, f"{_CONTAINER_RUN_DIR}/checkpoints/best.ckpt"]
    )
    data_module_path = f"{_CONTAINER_RUN_DIR}/data_module.torch"
    rewrite = (
        "import torch; "
        f"p={data_module_path!r}; "
        f"toml={_CONTAINER_TOML!r}; "
        "d=torch.load(p, map_location='cpu', weights_only=False); "
        "d['toml_config_path']=toml; "
        "torch.save(d, p)"
    )
    record = backend.exec_argv(
        [
            "/root/.local/share/uv/tools/arc-state/bin/python",
            "-c",
            rewrite,
        ]
    )
    if record.exit_code != 0:
        raise RuntimeError(
            f"failed to rewrite native data module toml path: {record.stderr[-500:]}"
        )


def _stage_text(text: str, *, suffix: str) -> Path:
    """Write trusted text to a host temp file for ``copy_in`` staging."""

    handle = tempfile.NamedTemporaryFile(mode="w", suffix=suffix, delete=False, encoding="utf-8")
    try:
        handle.write(text)
    finally:
        handle.close()
    return Path(handle.name)


def _adapted_frozen_toml(frozen_toml: Path, source_h5ad: Path) -> str:
    """Rewrite the frozen TOML dataset path to the in-container staged source."""

    text = frozen_toml.read_text(encoding="utf-8")
    host_path = str(source_h5ad.resolve())
    if host_path in text:
        return text.replace(host_path, _CONTAINER_SOURCE)
    import re

    rewritten = re.sub(
        r'(?m)^(\s*replogle\s*=\s*)"[^"]*"',
        rf'\1"{_CONTAINER_SOURCE}"',
        text,
        count=1,
    )
    if _CONTAINER_SOURCE not in rewritten:
        raise ValueError("frozen_toml does not reference the staged source path")
    return rewritten


def _adapted_run_config(config_yaml: Path) -> str:
    _require_regular_file(config_yaml, name="config_yaml")
    payload = yaml.safe_load(config_yaml.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("config_yaml must be a YAML mapping")
    payload["name"] = "native-run"
    payload["output_dir"] = "/workspace/parity"
    return yaml.safe_dump(payload, sort_keys=False)


def run_state_native_predict(
    *,
    binding: StateModelBinding,
    source_h5ad: Path,
    frozen_toml: Path,
    config_yaml: Path,
    gpus: tuple[str, ...],
    output_dir: Path,
    timeout_s: float = 1800.0,
) -> tuple[Path, Path]:
    """Run the official dataloader in the pinned image and return (manifest, adata_pred)."""

    validate_digest_pinned_image_reference(binding.image_reference)
    for name, path in (
        ("source_h5ad", source_h5ad),
        ("frozen_toml", frozen_toml),
        ("config_yaml", config_yaml),
    ):
        _require_regular_file(path, name=name)
    if not gpus:
        raise ValueError("gpus must be a non-empty tuple")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest_host = output_dir / "native-manifest.json"
    native_output_host = output_dir / "native-adata-pred.h5ad"
    config_text = _adapted_run_config(config_yaml)
    toml_text = _adapted_frozen_toml(frozen_toml, source_h5ad)

    backend = _acquire_backend(binding, gpus, timeout_s)
    try:
        _verify_container_checkpoint(backend, binding.checkpoint_sha256)
        backend.exec_argv(["mkdir", "-p", f"{_CONTAINER_RUN_DIR}/checkpoints", _CONTAINER_PARITY])
        staged_config = _stage_text(config_text, suffix=".yaml")
        staged_toml = _stage_text(toml_text, suffix=".toml")
        try:
            backend.copy_in(str(staged_config), f"{_CONTAINER_RUN_DIR}/config.yaml")
            backend.copy_in(str(staged_toml), _CONTAINER_TOML)
            backend.copy_in(str(source_h5ad), _CONTAINER_SOURCE)
        finally:
            staged_config.unlink(missing_ok=True)
            staged_toml.unlink(missing_ok=True)
        _prepare_native_run_dir(backend)
        record = backend.exec_argv(
            [
                "state",
                "tx",
                "predict",
                "--output-dir",
                _CONTAINER_RUN_DIR,
                "--toml",
                _CONTAINER_TOML,
                "--checkpoint",
                "best.ckpt",
                "--profile",
                "anndata",
                "--predict-only",
                "--write-batch-manifest",
                _CONTAINER_MANIFEST,
            ]
        )
        if record.exit_code != 0:
            detail = record.stderr[-800:] or "STATE native predict returned no error output"
            raise RuntimeError(f"STATE native predict failed (exit {record.exit_code}): {detail}")
        backend.copy_out(_CONTAINER_MANIFEST, str(manifest_host))
        backend.copy_out(_CONTAINER_NATIVE_OUTPUT, str(native_output_host))
    finally:
        backend.release()

    _require_regular_file(manifest_host, name="native manifest")
    _require_regular_file(native_output_host, name="native adata_pred")
    return manifest_host, native_output_host


def run_state_replay_infer(
    *,
    binding: StateModelBinding,
    source_h5ad: Path,
    batch_manifest: Path,
    gpus: tuple[str, ...],
    output_dir: Path,
    run_index: int,
    timeout_s: float = 1800.0,
) -> Path:
    """Run Apollo state tx infer consuming a frozen batch manifest (no resampling)."""

    validate_digest_pinned_image_reference(binding.image_reference)
    _require_regular_file(source_h5ad, name="source_h5ad")
    _require_regular_file(batch_manifest, name="batch_manifest")
    if not gpus:
        raise ValueError("gpus must be a non-empty tuple")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_host = output_dir / f"apollo-adata-pred-{run_index}.h5ad"

    backend = _acquire_backend(binding, gpus, timeout_s)
    try:
        _verify_container_checkpoint(backend, binding.checkpoint_sha256)
        backend.exec_argv(["mkdir", "-p", _CONTAINER_PARITY])
        backend.copy_in(str(source_h5ad), _CONTAINER_SOURCE)
        backend.copy_in(str(batch_manifest), _CONTAINER_MANIFEST)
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
                _CONTAINER_SOURCE,
                "--pert-col",
                "gene",
                "--celltype-col",
                "cell_line",
                "--batch-col",
                "gem_group",
                "--control-pert",
                "non-targeting",
                "--batch-manifest",
                _CONTAINER_MANIFEST,
                "--output",
                _CONTAINER_APOLLO_OUTPUT,
                "--quiet",
            ]
        )
        if record.exit_code != 0:
            detail = record.stderr[-800:] or "STATE replay infer returned no error output"
            raise RuntimeError(f"STATE replay infer failed (exit {record.exit_code}): {detail}")
        backend.copy_out(_CONTAINER_APOLLO_OUTPUT, str(output_host))
    finally:
        backend.release()

    _require_regular_file(output_host, name="apollo adata_pred")
    return output_host


__all__ = [
    "FrozenStateBatchEntry",
    "FrozenStateBatchManifest",
    "StateParityReport",
    "compare_state_outputs",
    "load_frozen_state_batch_manifest",
    "run_state_native_predict",
    "run_state_replay_infer",
]
