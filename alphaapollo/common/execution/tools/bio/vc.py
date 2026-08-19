"""Sandboxed STATE predictor for Apollo-Bio.

Runs ``state tx infer`` inside the pinned ``alphaapollo-state`` image through the
canonical rootless-Podman sandbox. Inputs are staged via digest-checked ``copy_in``
(no bind mounts, no shell command construction); the checkpoint and arc-state
environment live inside the image.
"""

from __future__ import annotations

import hashlib
import shutil
import tempfile
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from alphaapollo.common.execution import ArtifactStore
from alphaapollo.common.execution.sandbox.base import VC_SANDBOX_PROFILE, SandboxProfile
from alphaapollo.common.execution.sandbox.manager import SandboxManager
from alphaapollo.common.execution.tools.bio.scientific import (
    PREDICTED_CELLS_ARTIFACT_TYPE,
    StatePrediction,
)

_STATE_MODEL_DIR = "/models/fewshot/k562"
_STATE_CHECKPOINT = f"{_STATE_MODEL_DIR}/checkpoints/best.ckpt"
_WORKSPACE = "/workspace"


def _capture_runner(argv: object) -> object:
    """Plain subprocess runner (no new session) that matches the manual invocation."""
    import subprocess

    from alphaapollo.common.execution.sandbox._podman.runner import PodmanResult

    completed = subprocess.run(list(argv), capture_output=True, text=True, timeout=3600)
    return PodmanResult(
        stdout=completed.stdout,
        stderr=completed.stderr,
        exit_code=completed.returncode,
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
        if not state_revision.strip():
            raise ValueError("state_revision must be non-empty")
        self._store = artifact_store
        self._basal_path = basal_path
        self._candidate_tsv = candidate_tsv
        self._basal_sha256 = _sha256(basal_path)
        self._candidate_sha256 = _sha256(candidate_tsv)
        self._pert_col = pert_col
        self._control = control_perturbation
        self._gpus = gpus
        self._state_revision = state_revision
        self._profile = profile.with_overrides(gpus=gpus) if profile.gpus != gpus else profile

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
        manager = SandboxManager()
        backend = manager.acquire(kind="podman", profile=self._profile, runner=_capture_runner)
        staging_dir = Path(tempfile.mkdtemp(prefix="apollo-state-"))
        output_path = staging_dir / "state-predicted.h5ad"
        try:
            backend.exec("mkdir -p /workspace/inputs /workspace/outputs")
            backend.copy_in(str(self._basal_path), f"{_WORKSPACE}/inputs/basal.h5ad")
            backend.copy_in(str(self._candidate_tsv), f"{_WORKSPACE}/inputs/candidates.tsv")

            # Fixed entrypoint via argv vector — no shell command construction.
            argv = [
                "state",
                "tx",
                "infer",
                "--model-dir",
                _STATE_MODEL_DIR,
                "--checkpoint",
                _STATE_CHECKPOINT,
                "--adata",
                f"{_WORKSPACE}/inputs/basal.h5ad",
                "--pert-col",
                self._pert_col,
                "--control-pert",
                self._control,
                "--tsv",
                f"{_WORKSPACE}/inputs/candidates.tsv",
                "--output",
                f"{_WORKSPACE}/outputs/state-predicted.h5ad",
                "--seed",
                "42",
                "--quiet",
            ]
            record = backend.exec_argv(argv)
            if record.exit_code != 0:
                raise RuntimeError(
                    f"STATE sandbox inference failed (exit {record.exit_code}): "
                    f"{record.stderr[-500:]}"
                )

            backend.copy_out(f"{_WORKSPACE}/outputs/state-predicted.h5ad", str(output_path))
        finally:
            backend.release()

        if not output_path.is_file():
            raise RuntimeError("STATE sandbox produced no predicted h5ad")

        elapsed_ms = round((time.monotonic() - started) * 1000)
        try:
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
                        "image": self._profile.image,
                        "gpus": list(self._gpus),
                        "elapsed_ms": elapsed_ms,
                        "predicted_cells_sha256": predicted_cells.hash,
                    },
                },
                predicted_cells=predicted_cells,
            )
        finally:
            shutil.rmtree(staging_dir, ignore_errors=True)
