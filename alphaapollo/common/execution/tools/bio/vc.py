"""Sandboxed STATE predictor for Apollo-Bio.

Runs ``state tx infer`` inside the pinned ``alphaapollo-state`` image through the
canonical rootless-Podman sandbox. Inputs are staged via digest-checked ``copy_in``
(no bind mounts, no shell command construction); the checkpoint and arc-state
environment live inside the image.
"""

from __future__ import annotations

import hashlib
import tempfile
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from alphaapollo.common.execution import ArtifactStore
from alphaapollo.common.execution.bio.state import (
    STATE_CHECKPOINT_SHA256,
    load_state_inference_receipt,
    run_state_sandbox_inference,
)
from alphaapollo.common.execution.sandbox.base import VC_SANDBOX_PROFILE, SandboxProfile
from alphaapollo.common.execution.tools.bio.scientific import (
    PREDICTED_CELLS_ARTIFACT_TYPE,
    StatePrediction,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _mean_effect(
    h5ad_path: Path, pert_col: str, control: str, candidate_ids: tuple[str, ...]
) -> Mapping[str, float]:
    """Label-free mean absolute change from control, per candidate (uncalibrated)."""
    import anndata as ad
    import numpy as np

    adata = ad.read_h5ad(h5ad_path, backed="r")
    try:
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
    finally:
        adata.file.close()


class SandboxedVCPredictor:
    """Run STATE in the sandbox image and return a content-addressed h5ad artifact.

    ``basal_path`` and ``candidate_tsv`` are trusted host files. Their sha256 is
    recorded at construction and re-verified before every ``copy_in``, so a staged
    input can never be silently swapped.
    """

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
    ) -> None:
        if not basal_path.is_file() or basal_path.is_symlink():
            raise FileNotFoundError(f"basal h5ad is missing or a symlink: {basal_path}")
        if not candidate_tsv.is_file() or candidate_tsv.is_symlink():
            raise FileNotFoundError(f"candidate tsv is missing or a symlink: {candidate_tsv}")
        if not pert_col.strip():
            raise ValueError("pert_col must be non-empty")
        if not control_perturbation.strip():
            raise ValueError("control_perturbation must be non-empty")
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
        self._gpus = gpus
        self._state_revision = state_revision
        self._profile = profile

    def _verify_inputs(self) -> None:
        """Fail closed if either prepared input has changed since construction."""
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

        started = time.monotonic()
        with tempfile.TemporaryDirectory(prefix="apollo-state-predictor-") as staging_dir:
            output_path = Path(staging_dir) / "state-predicted.h5ad"
            run_state_sandbox_inference(
                basal_path=self._basal_path,
                candidate_tsv=self._candidate_tsv,
                output=output_path,
                gpus=self._gpus,
                control_perturbation=self._control,
                pert_col=self._pert_col,
                profile=self._profile,
            )
            receipt = load_state_inference_receipt(output_path)
            elapsed_ms = round((time.monotonic() - started) * 1000)
            artifact = self._store.put_file(
                output_path,
                type_=PREDICTED_CELLS_ARTIFACT_TYPE,
                created_by="apollo-bio-state-sandbox",
            )
            predicted_cells = self._store.ref(artifact)
            effects = _mean_effect(output_path, self._pert_col, self._control, candidate_ids)
            return StatePrediction(
                data={
                    "effects": effects,
                    "effect_semantics": "mean absolute predicted change from control",
                    "calibration": "uncalibrated",
                    "checkpoint_sha256": self._state_revision,
                    "provenance": {
                        "image_reference": receipt.image_reference,
                        "image_digest": receipt.image_digest,
                        "gpus": list(self._gpus),
                        "elapsed_ms": elapsed_ms,
                        "predicted_cells_sha256": predicted_cells.hash,
                    },
                },
                predicted_cells=predicted_cells,
            )
