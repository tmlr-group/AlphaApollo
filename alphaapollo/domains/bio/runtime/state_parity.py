"""Receipt-backed STATE native/Apollo parity replay (#395)."""

from __future__ import annotations

import hashlib
import json
import math
import shutil
from pathlib import Path
from typing import Any, Literal

from alphacore.environments.bio.state_model import StateModelBinding
from alphadiana.data_preprocess.bio.state_mapping import load_state_public_mapping
from pydantic import BaseModel, ConfigDict, Field, model_validator

from alphaapollo.domains.bio.tools.evidence import BioSandboxReceipt
from alphaapollo.domains.bio.tools.sandbox import (
    BioSandboxToolBinding,
    BioToolSandbox,
    StagedInput,
)
from alphaapollo.tool_execution import ArtifactStore, ExecutionContext, ToolRequest
from alphaapollo.tool_execution.sandbox.base import VC_SANDBOX_PROFILE

_STRICT = ConfigDict(extra="forbid", frozen=True, strict=True, allow_inf_nan=False)
_H5AD = "application/x-anndata+h5ad"
_JSON = "application/json"
_MAX_H5AD_BYTES = 64 * 1024**3
_MAX_TEXT_BYTES = 16 * 1024**2


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _regular(path: Path, name: str) -> Path:
    path = Path(path)
    if not path.is_file() or path.is_symlink():
        raise FileNotFoundError(f"{name} is missing or a symlink: {path}")
    return path


class FrozenStateBatchEntry(BaseModel):
    model_config = _STRICT

    batch_index: int = Field(ge=0)
    perturbation: str = Field(min_length=1)
    target_obs_names: tuple[str, ...]
    control_obs_names: tuple[str, ...]
    batch_indices: tuple[int, ...]
    cell_set_len: int = Field(gt=0)
    input_type: Literal["X", "X_hvg"]

    @model_validator(mode="after")
    def _valid(self) -> FrozenStateBatchEntry:
        if not self.target_obs_names or len(self.target_obs_names) != len(self.control_obs_names):
            raise ValueError("target/control obs names must be non-empty and equal length")
        if len(self.batch_indices) != len(self.target_obs_names):
            raise ValueError("batch indices must match the observed batch size")
        if any(index < 0 for index in self.batch_indices):
            raise ValueError("batch indices must be non-negative")
        if any(not name for name in (*self.target_obs_names, *self.control_obs_names)):
            raise ValueError("target/control obs names must be non-empty")
        if len(self.target_obs_names) > self.cell_set_len:
            raise ValueError("batch size cannot exceed cell_set_len")
        return self


class FrozenStateBatchManifest(BaseModel):
    """Exact batches observed at the official native dataloader boundary."""

    model_config = _STRICT

    schema_version: Literal[2]
    source_h5ad_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    perturbation_axis_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    gene_axis_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    input_type: Literal["X", "X_hvg"]
    batches: tuple[FrozenStateBatchEntry, ...]

    @model_validator(mode="after")
    def _valid(self) -> FrozenStateBatchManifest:
        if not self.batches:
            raise ValueError("batches must be non-empty")
        if tuple(row.batch_index for row in self.batches) != tuple(range(len(self.batches))):
            raise ValueError("batch indices must be contiguous and ordered")
        if any(row.input_type != self.input_type for row in self.batches):
            raise ValueError("every batch must preserve the manifest input_type")
        targets = [name for row in self.batches for name in row.target_obs_names]
        if len(targets) != len(set(targets)):
            raise ValueError("target obs names must be unique across batches")
        axis: list[str] = []
        for row in self.batches:
            if row.perturbation not in axis:
                axis.append(row.perturbation)
        encoded = json.dumps(axis, separators=(",", ":"), ensure_ascii=False).encode()
        if hashlib.sha256(encoded).hexdigest() != self.perturbation_axis_digest:
            raise ValueError("perturbation_axis_digest does not match observed batches")
        return self


def load_frozen_state_batch_manifest(path: str | Path) -> FrozenStateBatchManifest:
    path = _regular(Path(path), "batch manifest")
    return FrozenStateBatchManifest.model_validate_json(path.read_text(encoding="utf-8"))


class StateParityCommand(BaseModel):
    model_config = _STRICT
    argv: tuple[str, ...]
    duration_ms: int = Field(ge=0)
    exit_code: int


class StateParityOperationData(BaseModel):
    model_config = _STRICT
    model_spec_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    input_type: Literal["X", "X_hvg"]
    replay_count: Literal[3]
    input_sha256s: dict[str, str]
    output_sha256s: dict[str, str]
    commands: tuple[StateParityCommand, ...]
    runtime: dict[str, Any]


class StateParityRunComparison(BaseModel):
    model_config = _STRICT
    run_index: int = Field(ge=1, le=3)
    output_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    identity_one_to_one: bool
    gene_axis_identical: bool
    shape_identical: bool
    dtype_identical: bool
    native_rows: int = Field(ge=0)
    apollo_rows: int = Field(ge=0)
    shared_identity_rows: int = Field(ge=0)
    exact: bool
    within_tolerance: bool | None = None
    max_abs_error: float | None = None
    mae: float | None = None
    rmse: float | None = None
    exact_element_fraction: float | None = None
    disposition: Literal["Pass", "Fail", "Inconclusive"]
    reason: str


class StateParityReport(BaseModel):
    model_config = _STRICT
    schema_version: Literal[3]
    model_id: str
    model_spec_digest: str
    checkpoint_sha256: str
    configuration_digest: str
    image_reference: str
    image_digest: str
    source_h5ad_sha256: str
    frozen_toml_sha256: str
    run_config_sha256: str
    model_perturbation_axis_digest: str
    case_perturbation_axis_digest: str
    gene_axis_digest: str
    input_type: Literal["X", "X_hvg"]
    batch_manifest_sha256: str
    native_output_sha256: str
    comparison_mode: Literal["exact", "tolerance"]
    rtol: float | None = None
    atol: float | None = None
    runs: tuple[StateParityRunComparison, StateParityRunComparison, StateParityRunComparison]
    commands: tuple[StateParityCommand, ...]
    runtime: dict[str, Any]
    sandbox_receipt: BioSandboxReceipt
    evidence_artifact_id: str
    disposition: Literal["Pass", "Fail", "Inconclusive"]
    reason: str


def compare_state_outputs(
    native_path: str | Path,
    apollo_path: str | Path,
    *,
    rtol: float | None = None,
    atol: float | None = None,
) -> dict[str, Any]:
    """Validate identities, align rows, and only then compare values."""

    import anndata as ad
    import numpy as np

    if (rtol is None) != (atol is None):
        raise ValueError("rtol and atol must both be omitted or provided")
    if rtol is not None and (
        not math.isfinite(rtol) or not math.isfinite(atol) or rtol < 0 or atol < 0
    ):
        raise ValueError("rtol and atol must be finite non-negative values")
    native = ad.read_h5ad(_regular(Path(native_path), "native output"), backed="r")
    apollo = ad.read_h5ad(_regular(Path(apollo_path), "apollo output"), backed="r")
    try:
        base = {
            "native_rows": native.n_obs,
            "apollo_rows": apollo.n_obs,
            "gene_axis_identical": tuple(map(str, native.var_names))
            == tuple(map(str, apollo.var_names)),
            "shape_identical": native.shape == apollo.shape,
            "dtype_identical": native.X.dtype == apollo.X.dtype,
        }
        if "pert_cell_barcode" not in native.obs or "pert_cell_barcode" not in apollo.obs:
            return {
                **base,
                "identity_one_to_one": False,
                "shared_identity_rows": 0,
                "exact": False,
                "within_tolerance": None,
                "disposition": "Inconclusive",
                "reason": "pert_cell_barcode identity is missing",
            }
        nkeys = [str(value) for value in native.obs["pert_cell_barcode"]]
        akeys = [str(value) for value in apollo.obs["pert_cell_barcode"]]
        shared = set(nkeys) & set(akeys)
        one_to_one = (
            bool(nkeys)
            and len(nkeys) == len(set(nkeys))
            and len(akeys) == len(set(akeys))
            and len(shared) == len(nkeys) == len(akeys)
        )
        identity = {**base, "identity_one_to_one": one_to_one, "shared_identity_rows": len(shared)}
        failures = [
            name
            for name, valid in (
                ("row identity", one_to_one),
                ("ordered gene names", base["gene_axis_identical"]),
                ("matrix shape", base["shape_identical"]),
                ("matrix dtype", base["dtype_identical"]),
            )
            if not valid
        ]
        if failures:
            return {
                **identity,
                "exact": False,
                "within_tolerance": None,
                "disposition": "Inconclusive",
                "reason": "identity mismatch: " + ", ".join(failures),
            }
        apos = {key: index for index, key in enumerate(akeys)}
        n_x = np.asarray(native.X)
        a_x = np.asarray(apollo.X)[[apos[key] for key in nkeys]]
        delta = n_x.astype(np.float64) - a_x.astype(np.float64)
        exact = bool(np.array_equal(n_x, a_x))
        within = (
            bool(np.allclose(n_x, a_x, rtol=rtol, atol=atol, equal_nan=False))
            if rtol is not None
            else None
        )
        passed = exact or within is True
        return {
            **identity,
            "exact": exact,
            "within_tolerance": within,
            "max_abs_error": float(np.abs(delta).max()),
            "mae": float(np.abs(delta).mean()),
            "rmse": float(np.sqrt(np.square(delta).mean())),
            "exact_element_fraction": float(np.mean(delta == 0.0)),
            "disposition": "Pass" if passed else "Fail",
            "reason": "exact"
            if exact
            else "within explicit tolerance"
            if passed
            else "value mismatch",
        }
    finally:
        native.file.close()
        apollo.file.close()


def create_state_parity_sandbox(
    binding: StateModelBinding,
    *,
    artifact_store: ArtifactStore,
    gpus: tuple[str, ...],
    manager: Any | None = None,
) -> BioToolSandbox:
    if len(gpus) != binding.gpu_count:
        raise ValueError("gpus must match the model binding gpu_count")
    inputs = {
        "source": StagedInput("source", "inputs/source.h5ad", _H5AD, _MAX_H5AD_BYTES),
        "frozen_toml": StagedInput(
            "frozen_toml", "inputs/frozen.toml", "application/toml", _MAX_TEXT_BYTES
        ),
        "config": StagedInput("config", "inputs/config.yaml", "application/yaml", _MAX_TEXT_BYTES),
    }
    outputs = {
        "manifest": StagedInput("manifest", "outputs/native-manifest.json", _JSON, _MAX_TEXT_BYTES),
        "native": StagedInput("native", "outputs/native-adata-pred.h5ad", _H5AD, _MAX_H5AD_BYTES),
        **{
            f"replay_{index}": StagedInput(
                f"replay_{index}",
                f"outputs/apollo-adata-pred-{index}.h5ad",
                _H5AD,
                _MAX_H5AD_BYTES,
            )
            for index in range(1, 4)
        },
        "runtime_evidence": StagedInput(
            "runtime_evidence", "outputs/runtime-evidence.json", _JSON, _MAX_TEXT_BYTES
        ),
    }
    sandbox_binding = BioSandboxToolBinding(
        tool_id="state_parity",
        image=binding.image_reference,
        entrypoint=(
            "/opt/arc-state/bin/python",
            "/opt/alphaapollo-bio/container_entrypoint.py",
            "{request}",
            "{result}",
        ),
        inputs=inputs,
        outputs=outputs,
        profile=VC_SANDBOX_PROFILE,
        result_model=StateParityOperationData,
        gpus=gpus,
        captured=True,
    )
    return BioToolSandbox(sandbox_binding, artifact_store=artifact_store, manager=manager)


def _copy_artifact(store: ArtifactStore, ref: Any, destination: Path) -> None:
    source = store.root / ref.location
    if _sha256(source) != ref.hash:
        raise RuntimeError("retained sandbox artifact failed digest verification")
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)


def run_state_parity(
    *,
    binding: StateModelBinding,
    source_h5ad: Path,
    frozen_toml: Path,
    config_yaml: Path,
    gpus: tuple[str, ...],
    output_dir: Path,
    artifact_store: ArtifactStore,
    context: ExecutionContext,
    expected_perturbations: tuple[str, ...],
    rtol: float | None = None,
    atol: float | None = None,
) -> StateParityReport:
    source_h5ad = _regular(source_h5ad, "source_h5ad")
    frozen_toml = _regular(frozen_toml, "frozen_toml")
    config_yaml = _regular(config_yaml, "config_yaml")
    mapping = load_state_public_mapping(binding.model_spec)
    if (
        not expected_perturbations
        or any(not isinstance(item, str) or not item for item in expected_perturbations)
        or len(expected_perturbations) != len(set(expected_perturbations))
    ):
        raise ValueError("expected_perturbations must contain ordered unique names")
    unknown = tuple(
        item for item in expected_perturbations if item not in mapping.perturbation_axis
    )
    if unknown:
        raise ValueError(f"parity case contains perturbations outside the model mapping: {unknown}")
    case_axis_digest = hashlib.sha256(
        json.dumps(expected_perturbations, separators=(",", ":"), ensure_ascii=False).encode(
            "utf-8"
        )
    ).hexdigest()
    files = {
        "source": (source_h5ad, _H5AD),
        "frozen_toml": (frozen_toml, "application/toml"),
        "config": (config_yaml, "application/yaml"),
    }
    refs = {
        name: artifact_store.ref(
            artifact_store.put_file(path, type_=media_type, created_by="apollo-bio-state-parity")
        )
        for name, (path, media_type) in files.items()
    }
    arguments = {
        "model_id": binding.model_id,
        "model_spec_digest": binding.model_spec_digest,
        "checkpoint_sha256": binding.checkpoint_sha256,
        "configuration_digest": binding.model_spec.configuration_digest,
        "model_perturbation_axis_digest": binding.model_spec.perturbation_axis_digest,
        "case_perturbation_axis_digest": case_axis_digest,
        "gene_axis_digest": binding.model_spec.gene_axis_digest,
        "tool_contract_version": binding.runtime_binding.tool_contract_version,
        "input_type": mapping.input_type,
        "pert_col": "gene",
        "control_perturbation": "non-targeting",
        "celltype_col": "cell_line",
        "batch_col": "gem_group",
        "replay_count": 3,
    }
    response = create_state_parity_sandbox(
        binding, artifact_store=artifact_store, gpus=gpus
    ).execute(
        request=ToolRequest(call_id="state-parity", tool_id="state_parity", arguments=arguments),
        context=context,
        input_artifacts=refs,
    )
    if response.exit_code != 0:
        raise RuntimeError(f"STATE parity sandbox failed: {response.stderr}")
    body = json.loads(response.stdout)
    data = StateParityOperationData.model_validate_json(json.dumps(body["result"]))
    receipt = BioSandboxReceipt.model_validate(body["sandbox_receipt"])
    if data.model_spec_digest != binding.model_spec_digest:
        raise RuntimeError("sandbox result model identity does not match the binding")
    expected_inputs = {name: ref.hash for name, ref in refs.items()}
    if data.input_sha256s != expected_inputs:
        raise RuntimeError("sandbox result input identities do not match the staged artifacts")
    if len(data.commands) != 4 or any(command.exit_code != 0 for command in data.commands):
        raise RuntimeError("sandbox result does not attest one native and three successful replays")
    if receipt.image_digest != binding.image_reference.rsplit("@", 1)[1]:
        raise RuntimeError("sandbox receipt image identity does not match the binding")

    filenames = {
        "manifest": "native-manifest.json",
        "native": "native-adata-pred.h5ad",
        "replay_1": "apollo-adata-pred-1.h5ad",
        "replay_2": "apollo-adata-pred-2.h5ad",
        "replay_3": "apollo-adata-pred-3.h5ad",
        "runtime_evidence": "runtime-evidence.json",
    }
    named_refs = {
        name: next(ref for ref in response.artifacts if ref.hash == data.output_sha256s[filename])
        for name, filename in filenames.items()
    }
    paths = {name: output_dir / filename for name, filename in filenames.items()}
    for name, ref in named_refs.items():
        _copy_artifact(artifact_store, ref, paths[name])
    manifest = load_frozen_state_batch_manifest(paths["manifest"])
    if manifest.source_h5ad_sha256 != refs["source"].hash:
        raise RuntimeError("manifest source identity does not match the sandbox request")
    if manifest.gene_axis_digest != binding.model_spec.gene_axis_digest:
        raise RuntimeError("manifest gene identity does not match the model binding")
    if manifest.input_type != mapping.input_type:
        raise RuntimeError("manifest input type does not match the public mapping")
    if manifest.perturbation_axis_digest != case_axis_digest:
        raise RuntimeError("manifest perturbation identity does not match the parity case")

    comparisons = []
    for index in range(1, 4):
        values = compare_state_outputs(
            paths["native"], paths[f"replay_{index}"], rtol=rtol, atol=atol
        )
        comparisons.append(
            StateParityRunComparison(
                run_index=index,
                output_sha256=named_refs[f"replay_{index}"].hash,
                **values,
            )
        )
    dispositions = {row.disposition for row in comparisons}
    if "Inconclusive" in dispositions:
        disposition, reason = "Inconclusive", "at least one replay has an identity mismatch"
    elif dispositions == {"Pass"}:
        disposition, reason = "Pass", "all three replays match the native output"
    else:
        disposition, reason = "Fail", "at least one replay differs from the native output"

    evidence_id = str(body["evidence_artifact_id"])
    evidence_ref = next(ref for ref in response.artifacts if ref.id == evidence_id)
    _copy_artifact(artifact_store, evidence_ref, output_dir / "sandbox-evidence.json")
    (output_dir / "sandbox-receipt.json").write_text(
        receipt.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    report = StateParityReport(
        schema_version=3,
        model_id=binding.model_id,
        model_spec_digest=binding.model_spec_digest,
        checkpoint_sha256=binding.checkpoint_sha256,
        configuration_digest=binding.model_spec.configuration_digest,
        image_reference=binding.image_reference,
        image_digest=receipt.image_digest,
        source_h5ad_sha256=refs["source"].hash,
        frozen_toml_sha256=refs["frozen_toml"].hash,
        run_config_sha256=refs["config"].hash,
        model_perturbation_axis_digest=binding.model_spec.perturbation_axis_digest,
        case_perturbation_axis_digest=manifest.perturbation_axis_digest,
        gene_axis_digest=manifest.gene_axis_digest,
        input_type=manifest.input_type,
        batch_manifest_sha256=named_refs["manifest"].hash,
        native_output_sha256=named_refs["native"].hash,
        comparison_mode="exact" if rtol is None else "tolerance",
        rtol=rtol,
        atol=atol,
        runs=tuple(comparisons),
        commands=data.commands,
        runtime=data.runtime,
        sandbox_receipt=receipt,
        evidence_artifact_id=evidence_id,
        disposition=disposition,
        reason=reason,
    )
    (output_dir / "state-parity-report.json").write_text(
        report.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    return report


__all__ = [
    "FrozenStateBatchEntry",
    "FrozenStateBatchManifest",
    "StateParityReport",
    "StateParityRunComparison",
    "compare_state_outputs",
    "create_state_parity_sandbox",
    "load_frozen_state_batch_manifest",
    "run_state_parity",
]
