"""Sandboxed STATE predictor for Apollo-Bio.

Runs ``state tx infer`` inside the pinned ``alphaapollo-state`` image through the
canonical ``BioToolSandbox`` — the same per-call runner every scientific tool
uses. The STATE-only ``run_state_sandbox_inference`` is no longer called directly;
STATE is expressed as a ``BioSandboxToolBinding`` so it shares one lifecycle,
staging, and receipt contract with the analysis tools.
"""

from __future__ import annotations

import hashlib
import io
import json
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from alphaapollo.common.execution import ArtifactStore, ExecutionContext, ToolRequest
from alphaapollo.common.execution.bio.state import STATE_CHECKPOINT_SHA256
from alphaapollo.common.execution.sandbox.base import VC_SANDBOX_PROFILE, SandboxProfile
from alphaapollo.common.execution.tools.bio.sandbox import (
    BioSandboxToolBinding,
    BioToolSandbox,
    StagedInput,
)
from alphaapollo.common.execution.tools.bio.scientific import (
    PREDICTED_CELLS_ARTIFACT_TYPE,
    StatePrediction,
)

_STATE_CONTAINER_MODEL_DIR = "/models/fewshot/k562"
_STATE_CONTAINER_CHECKPOINT = f"{_STATE_CONTAINER_MODEL_DIR}/checkpoints/best.ckpt"
_BASAL_MEDIA_TYPE = "application/x-anndata+h5ad"
_CANDIDATES_MEDIA_TYPE = "text/tab-separated-values"
_MAX_H5AD_BYTES = 16 * 1024 * 1024 * 1024  # 16 GiB — an h5ad is never larger
_MAX_TSV_BYTES = 1024 * 1024


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _mean_effect_from_bytes(
    content: bytes, pert_col: str, control: str, candidate_ids: tuple[str, ...]
) -> Mapping[str, float]:
    """Label-free mean absolute change from control, per candidate (uncalibrated)."""

    import anndata as ad
    import numpy as np

    adata = ad.read_h5ad(io.BytesIO(content))
    labels = adata.obs[pert_col].astype(str).to_numpy()
    means = {
        label: np.asarray(adata.X[np.flatnonzero(labels == label)]).mean(axis=0)
        for label in np.unique(labels)
    }
    if control not in means:
        raise ValueError(f"STATE output has no control label {control!r}")
    control_mean = means[control]
    effects: dict[str, float] = {}
    for gene in candidate_ids:
        if gene not in means:
            raise ValueError(f"STATE output has no candidate {gene!r}")
        effects[gene] = float(np.abs(means[gene] - control_mean).mean())
    return effects


class SandboxedVCPredictor:
    """Run STATE in the sandbox image via ``BioToolSandbox`` and return an h5ad artifact."""

    def __init__(
        self,
        *,
        artifact_store: ArtifactStore,
        basal_path: Path,
        candidate_tsv: Path,
        pert_col: str,
        control_perturbation: str,
        gpus: tuple[str, ...],
        state_revision: str,
        profile: SandboxProfile = VC_SANDBOX_PROFILE,
        celltype_col: str = "cell_line",
        batch_col: str = "gem_group",
    ) -> None:
        if not basal_path.is_file() or basal_path.is_symlink():
            raise FileNotFoundError(f"basal h5ad is missing or a symlink: {basal_path}")
        if not candidate_tsv.is_file() or candidate_tsv.is_symlink():
            raise FileNotFoundError(f"candidate tsv is missing or a symlink: {candidate_tsv}")
        if not pert_col.strip():
            raise ValueError("pert_col must be non-empty")
        if not control_perturbation.strip():
            raise ValueError("control_perturbation must be non-empty")
        if not celltype_col.strip() or not batch_col.strip():
            raise ValueError("celltype_col and batch_col must be non-empty")
        if (
            not isinstance(gpus, tuple)
            or not gpus
            or any(not isinstance(g, str) or not g.strip() for g in gpus)
        ):
            raise ValueError("gpus must be a non-empty tuple of device selectors")
        if state_revision != STATE_CHECKPOINT_SHA256:
            raise ValueError("state_revision does not match the STATE sandbox checkpoint")

        self._store = artifact_store
        self._basal_path = basal_path
        self._candidate_tsv = candidate_tsv
        self._basal_sha256 = _sha256(basal_path)
        self._candidate_sha256 = _sha256(candidate_tsv)
        self._pert_col = pert_col
        self._control = control_perturbation
        self._celltype_col = celltype_col
        self._batch_col = batch_col
        self._gpus = gpus
        self._state_revision = state_revision

        # Materialise the two prepared inputs as content-addressed artifacts once.
        self._basal_ref = self._store.ref(
            self._store.put_file(basal_path, type_=_BASAL_MEDIA_TYPE, created_by="apollo-bio-state")
        )
        self._candidate_ref = self._store.ref(
            self._store.put_file(
                candidate_tsv, type_=_CANDIDATES_MEDIA_TYPE, created_by="apollo-bio-state"
            )
        )

        binding = BioSandboxToolBinding(
            tool_id="state_predict",
            image=profile.image or "alphaapollo-state:v1",
            entrypoint=(
                "state",
                "tx",
                "infer",
                "--model-dir",
                _STATE_CONTAINER_MODEL_DIR,
                "--checkpoint",
                _STATE_CONTAINER_CHECKPOINT,
                "--adata",
                "{input.basal}",
                "--pert-col",
                "{arg.pert_col}",
                "--celltype-col",
                "{arg.celltype_col}",
                "--batch-col",
                "{arg.batch_col}",
                "--control-pert",
                "{arg.control_perturbation}",
                "--tsv",
                "{input.candidates}",
                "--output",
                "{output.predicted}",
                "--seed",
                "42",
                "--quiet",
            ),
            inputs={
                "basal": StagedInput(
                    "basal", "/workspace/inputs/basal.h5ad", _BASAL_MEDIA_TYPE, _MAX_H5AD_BYTES
                ),
                "candidates": StagedInput(
                    "candidates",
                    "/workspace/inputs/candidates.tsv",
                    _CANDIDATES_MEDIA_TYPE,
                    _MAX_TSV_BYTES,
                ),
            },
            outputs={
                "predicted": StagedInput(
                    "predicted",
                    "/workspace/outputs/state-predicted.h5ad",
                    _BASAL_MEDIA_TYPE,
                    _MAX_H5AD_BYTES,
                ),
            },
            profile=profile,
            gpus=gpus,
        )
        self._sandbox = BioToolSandbox(binding, artifact_store=artifact_store)

    def _verify_inputs(self) -> None:
        if _sha256(self._basal_path) != self._basal_sha256:
            raise RuntimeError("basal h5ad digest changed since construction")
        if _sha256(self._candidate_tsv) != self._candidate_sha256:
            raise RuntimeError("candidate tsv digest changed since construction")

    def __call__(
        self,
        *,
        basal_artifact: Any,
        basal_payload: Any,
        candidate_ids: tuple[str, ...],
    ) -> StatePrediction:
        del basal_artifact, basal_payload  # the sandbox reads the prepared h5ad, not these
        self._verify_inputs()

        request = ToolRequest(
            call_id=f"state-{uuid.uuid4().hex[:12]}",
            tool_id="state_predict",
            arguments={
                "pert_col": self._pert_col,
                "control_perturbation": self._control,
                "celltype_col": self._celltype_col,
                "batch_col": self._batch_col,
            },
        )
        context = ExecutionContext(session_id="state-sandbox", branch_id="main")
        response = self._sandbox.execute(
            request=request,
            context=context,
            input_artifacts={"basal": self._basal_ref, "candidates": self._candidate_ref},
        )
        if response.exit_code != 0:
            raise RuntimeError(f"STATE sandbox inference failed: {response.stderr[-500:]}")

        predicted_ref = next(
            ref for ref in response.artifacts if ref.type == PREDICTED_CELLS_ARTIFACT_TYPE
        )
        content = self._store.get(predicted_ref)
        effects = _mean_effect_from_bytes(content, self._pert_col, self._control, candidate_ids)

        body = json.loads(response.stdout)
        receipt = body.get("receipt", {})
        return StatePrediction(
            data={
                "effects": effects,
                "effect_semantics": "mean absolute predicted change from control",
                "calibration": "uncalibrated",
                "checkpoint_sha256": self._state_revision,
                "provenance": {
                    "image_digest": receipt.get("image_digest"),
                    "gpus": list(self._gpus),
                    "elapsed_ms": receipt.get("duration_ms"),
                    "predicted_cells_sha256": predicted_ref.hash,
                },
            },
            predicted_cells=predicted_ref,
        )
