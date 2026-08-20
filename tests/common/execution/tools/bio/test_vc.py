"""Negative tests for SandboxedVCPredictor construction + input digest verification."""

from __future__ import annotations

from pathlib import Path

import pytest

from alphaapollo.common.execution import ArtifactStore
from alphaapollo.common.execution.bio import STATE_CHECKPOINT_SHA256
from alphaapollo.common.execution.tools.bio.vc import SandboxedVCPredictor

anndata = pytest.importorskip("anndata", reason="needs the optional bio extra")


def _write_h5ad(path: Path) -> Path:
    import anndata as ad
    import numpy as np

    adata = ad.AnnData(
        X=np.ones((4, 8), dtype=np.float32),
        obs={"gene": ["non-targeting", "G1", "G2", "G3"]},
        var={"gene_ids": [f"g{i}" for i in range(8)]},
    )
    adata.write_h5ad(path)
    return path


def _write_tsv(path: Path) -> Path:
    path.write_text("perturbation\tnum_cells\nG1\t4\nG2\t4\nG3\t4\n")
    return path


def _make(tmp_path, *, basal=None, candidate=None, **kwargs):
    basal = _write_h5ad(tmp_path / "basal.h5ad") if basal is None else basal
    candidate = _write_tsv(tmp_path / "candidates.tsv") if candidate is None else candidate
    store = ArtifactStore(tmp_path / "artifacts")
    defaults = dict(
        artifact_store=store,
        basal_path=basal,
        candidate_tsv=candidate,
        pert_col="gene",
        control_perturbation="non-targeting",
        gpus=("1",),
        state_revision=STATE_CHECKPOINT_SHA256,
    )
    defaults.update(kwargs)
    return SandboxedVCPredictor(**defaults)


def test_constructor_rejects_missing_basal(tmp_path):
    with pytest.raises(FileNotFoundError):
        _make(tmp_path, basal=tmp_path / "nope.h5ad")


def test_constructor_rejects_symlink_basal(tmp_path):
    basal = _write_h5ad(tmp_path / "basal.h5ad")
    link = tmp_path / "basal-link.h5ad"
    link.symlink_to(basal)
    with pytest.raises(FileNotFoundError):
        _make(tmp_path, basal=link)


def test_constructor_rejects_empty_gpus(tmp_path):
    with pytest.raises(ValueError):
        _make(tmp_path, gpus=())


def test_constructor_rejects_non_string_gpus(tmp_path):
    with pytest.raises(ValueError):
        _make(tmp_path, gpus=(1,))


def test_constructor_rejects_blank_pert_col(tmp_path):
    with pytest.raises(ValueError):
        _make(tmp_path, pert_col="  ")


def test_constructor_rejects_blank_control(tmp_path):
    with pytest.raises(ValueError):
        _make(tmp_path, control_perturbation="")


def test_verify_inputs_fails_closed_after_tamper(tmp_path):
    basal = _write_h5ad(tmp_path / "basal.h5ad")
    predictor = _make(tmp_path, basal=basal)
    basal.write_bytes(b"tampered")
    with pytest.raises(RuntimeError):
        predictor._verify_inputs()
