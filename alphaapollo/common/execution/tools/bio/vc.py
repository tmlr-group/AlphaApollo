"""Sandboxed STATE predictor for Apollo-Bio."""

from __future__ import annotations

import csv
import hashlib
import io
import json
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from alphaapollo.common.artifacts.schemas import ArtifactRef
from alphaapollo.common.execution import ArtifactStore, ExecutionContext, ToolRequest
from alphaapollo.common.execution.bio.state_model import (
    validate_digest_pinned_image_reference,
    validate_sha256_digest,
)
from alphaapollo.common.execution.sandbox.base import VC_SANDBOX_PROFILE, SandboxProfile
from alphaapollo.common.execution.tools.bio.evidence import BioSandboxReceipt
from alphaapollo.common.execution.tools.bio.sandbox import (
    BioSandboxToolBinding,
    BioToolSandbox,
    StagedInput,
)
from alphaapollo.common.execution.tools.bio.scientific import (
    PREDICTED_CELLS_ARTIFACT_TYPE,
    StatePrediction,
)

_BASAL_MEDIA_TYPE = "application/x-anndata+h5ad"
_CANDIDATES_MEDIA_TYPE = "text/tab-separated-values"
_MAX_H5AD_BYTES = 16 * 1024 * 1024 * 1024
_MAX_TSV_BYTES = 1024 * 1024
_ENTRYPOINT = "/opt/alphaapollo-bio/container_entrypoint.py"


class StateOperationResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True, allow_inf_nan=False)

    effects: dict[str, float]
    effect_semantics: str
    calibration: str
    model_spec_digest: str
    tool_contract_version: str


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class SandboxedVCPredictor:
    """Run STATE through the canonical sandbox and preserve its verified receipt."""

    def __init__(
        self,
        *,
        artifact_store: ArtifactStore,
        basal_path: Path,
        candidate_tsv: Path,
        pert_col: str,
        control_perturbation: str,
        gpus: tuple[str, ...],
        expected_checkpoint_sha256: str,
        expected_model_spec_digest: str,
        tool_contract_version: str,
        gpu_count: int,
        seed: int,
        profile: SandboxProfile = VC_SANDBOX_PROFILE,
        celltype_col: str = "cell_line",
        batch_col: str = "gem_group",
        state_runtime=None,
    ) -> None:
        if not basal_path.is_file() or basal_path.is_symlink():
            raise FileNotFoundError(f"basal h5ad is missing or a symlink: {basal_path}")
        if not candidate_tsv.is_file() or candidate_tsv.is_symlink():
            raise FileNotFoundError(f"candidate tsv is missing or a symlink: {candidate_tsv}")
        for name, value in (
            ("pert_col", pert_col),
            ("control_perturbation", control_perturbation),
            ("celltype_col", celltype_col),
            ("batch_col", batch_col),
        ):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be non-empty")
        if (
            not isinstance(gpus, tuple)
            or not gpus
            or any(not isinstance(gpu, str) or not gpu.strip() for gpu in gpus)
        ):
            raise ValueError("gpus must be a non-empty tuple of device selectors")
        validate_sha256_digest(
            expected_checkpoint_sha256,
            field_name="expected_checkpoint_sha256",
        )
        validate_sha256_digest(
            expected_model_spec_digest,
            field_name="expected_model_spec_digest",
        )
        if tool_contract_version != "1":
            raise ValueError("unsupported STATE tool contract version")
        if isinstance(gpu_count, bool) or not isinstance(gpu_count, int) or gpu_count <= 0:
            raise ValueError("gpu_count must be a positive integer")
        if len(gpus) != gpu_count:
            raise ValueError("gpus must name exactly the binding gpu_count devices")
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError("seed must be a non-negative integer")
        if profile.kind != "podman":
            raise ValueError("VC sandbox profile must target Podman")
        image = profile.image
        validate_digest_pinned_image_reference(image or "")

        if state_runtime is not None and (
            state_runtime.checkpoint_sha256 != expected_checkpoint_sha256
            or state_runtime.model_spec_digest != expected_model_spec_digest
        ):
            raise ValueError("resident STATE model identity differs from the predictor binding")

        self._store = artifact_store
        self._basal_path = basal_path
        self._candidate_tsv = candidate_tsv
        self._basal_sha256 = _sha256(basal_path)
        self._candidate_sha256 = _sha256(candidate_tsv)
        self._pert_col = pert_col
        self._control = control_perturbation
        self._celltype_col = celltype_col
        self._batch_col = batch_col
        self._checkpoint_sha256 = expected_checkpoint_sha256
        self._model_spec_digest = expected_model_spec_digest
        self._tool_contract_version = tool_contract_version
        self._image_reference = image
        self._gpu_count = gpu_count
        self._seed = seed
        self._gpus = gpus

        with candidate_tsv.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            fieldnames = tuple(reader.fieldnames or ())
            rows = tuple(dict(row) for row in reader)
        if "perturbation" not in fieldnames or not rows:
            raise ValueError("candidate TSV must contain perturbation rows")
        candidate_rows = {row["perturbation"]: row for row in rows}
        if len(candidate_rows) != len(rows) or any(
            not candidate_id.strip() for candidate_id in candidate_rows
        ):
            raise ValueError("candidate TSV perturbations must be unique non-empty strings")
        self._candidate_fieldnames = fieldnames
        self._candidate_rows = candidate_rows

        self._basal_ref = self._store.ref(
            self._store.put_file(basal_path, type_=_BASAL_MEDIA_TYPE, created_by="apollo-bio-state")
        )
        binding = BioSandboxToolBinding(
            tool_id="state_predict",
            image=image,
            entrypoint=("/opt/arc-state/bin/python", _ENTRYPOINT, "{request}", "{result}"),
            inputs={
                "basal": StagedInput(
                    "basal", "inputs/basal.h5ad", _BASAL_MEDIA_TYPE, _MAX_H5AD_BYTES
                ),
                "candidates": StagedInput(
                    "candidates", "inputs/candidates.tsv", _CANDIDATES_MEDIA_TYPE, _MAX_TSV_BYTES
                ),
            },
            outputs={
                "predicted": StagedInput(
                    "predicted",
                    "outputs/state-predicted.h5ad",
                    PREDICTED_CELLS_ARTIFACT_TYPE,
                    _MAX_H5AD_BYTES,
                )
            },
            profile=profile,
            result_model=StateOperationResult,
            gpus=gpus,
            captured=True,
        )
        self._sandbox = BioToolSandbox(
            binding, artifact_store=artifact_store, state_runtime=state_runtime
        )

    @property
    def basal_artifact(self) -> ArtifactRef:
        """The frozen basal input the composition root must bind to state_predict."""

        return self._basal_ref

    @property
    def checkpoint_sha256(self) -> str:
        """The digest-pinned checkpoint identity selected before Agent execution."""

        return self._checkpoint_sha256

    @property
    def image_reference(self) -> str:
        """The digest-pinned image reference selected before Agent execution."""

        return self._image_reference

    @property
    def gpu_count(self) -> int:
        """The GPU grant declared by the selected runtime binding."""

        return self._gpu_count

    @property
    def seed(self) -> int:
        """The frozen seed declared by the selected model spec."""

        return self._seed

    def _verify_inputs(self) -> None:
        if _sha256(self._basal_path) != self._basal_sha256:
            raise RuntimeError("basal h5ad digest changed since construction")
        if _sha256(self._candidate_tsv) != self._candidate_sha256:
            raise RuntimeError("candidate tsv digest changed since construction")

    def _candidate_manifest(self, candidate_ids: tuple[str, ...]) -> ArtifactRef:
        if any(candidate_id not in self._candidate_rows for candidate_id in candidate_ids):
            raise RuntimeError("requested candidate is absent from the frozen VC manifest")
        output = io.StringIO(newline="")
        writer = csv.DictWriter(
            output,
            fieldnames=self._candidate_fieldnames,
            delimiter="\t",
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(self._candidate_rows[candidate_id] for candidate_id in candidate_ids)
        return self._store.ref(
            self._store.put(
                output.getvalue().encode(),
                type_=_CANDIDATES_MEDIA_TYPE,
                created_by="apollo-bio-state",
            )
        )

    def __call__(
        self,
        *,
        basal_artifact: ArtifactRef,
        candidate_ids: tuple[str, ...],
        request: ToolRequest,
        context: ExecutionContext,
    ) -> StatePrediction:
        if (
            basal_artifact.id != self._basal_ref.id
            or basal_artifact.hash != self._basal_ref.hash
            or basal_artifact.type != self._basal_ref.type
        ):
            raise RuntimeError("composition-bound basal artifact does not match the VC binding")
        self._verify_inputs()
        candidate_ref = self._candidate_manifest(candidate_ids)
        internal_request = ToolRequest(
            call_id=request.call_id,
            tool_id="state_predict",
            source=request.source,
            arguments={
                "pert_col": self._pert_col,
                "control_perturbation": self._control,
                "celltype_col": self._celltype_col,
                "batch_col": self._batch_col,
                "candidate_ids": list(candidate_ids),
                "seed": self._seed,
                "expected_checkpoint_sha256": self._checkpoint_sha256,
                "expected_model_spec_digest": self._model_spec_digest,
                "tool_contract_version": self._tool_contract_version,
            },
        )
        response = self._sandbox.execute(
            request=internal_request,
            context=context,
            input_artifacts={"basal": self._basal_ref, "candidates": candidate_ref},
        )
        if response.exit_code != 0:
            raise RuntimeError("STATE sandbox inference failed")
        body = json.loads(response.stdout)
        result = StateOperationResult.model_validate(body.get("result"))
        if result.model_spec_digest != self._model_spec_digest:
            raise RuntimeError("STATE sandbox returned a different model spec identity")
        if result.tool_contract_version != self._tool_contract_version:
            raise RuntimeError("STATE sandbox returned a different tool contract version")
        if set(result.effects) != set(candidate_ids):
            raise RuntimeError("STATE sandbox result does not cover the requested candidates")
        receipt = BioSandboxReceipt.model_validate(body.get("sandbox_receipt"))
        predicted_ref = next(
            ref for ref in response.artifacts if ref.type == PREDICTED_CELLS_ARTIFACT_TYPE
        )
        evidence_id = body.get("evidence_artifact_id")
        evidence_ref = next((ref for ref in response.artifacts if ref.id == evidence_id), None)
        if evidence_ref is None:
            raise RuntimeError("STATE sandbox response omitted its evidence artifact")
        data = result.model_dump(mode="json")
        data["checkpoint_sha256"] = self._checkpoint_sha256
        data["image_reference"] = self._image_reference
        data["provenance"] = {
            "image_digest": receipt.image_digest,
            "gpus": list(self._gpus),
            "elapsed_ms": receipt.duration_ms,
            "predicted_cells_sha256": predicted_ref.hash,
        }
        return StatePrediction(
            data=data,
            predicted_cells=predicted_ref,
            sandbox_receipt=receipt.model_dump(mode="json"),
            sandbox_evidence_artifact=evidence_ref,
        )


__all__ = ["SandboxedVCPredictor", "StateOperationResult"]
