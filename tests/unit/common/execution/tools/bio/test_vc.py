"""Negative tests for SandboxedVCPredictor construction + input digest verification."""

from __future__ import annotations

import csv
import io
from pathlib import Path

import pytest
from alphacore.artifacts.schemas import ArtifactRef

from alphaapollo.domains.bio.runtime import STATE_CHECKPOINT_SHA256
from alphaapollo.domains.bio.tools.sandbox_diagnostics import BioSandboxFailure
from alphaapollo.domains.bio.tools.vc import SandboxedVCPredictor
from alphaapollo.tool_execution import (
    ArtifactStore,
    ExecutionContext,
    ToolRequest,
    ToolResponse,
)
from alphaapollo.tool_execution.sandbox.base import VC_SANDBOX_PROFILE

anndata = pytest.importorskip("anndata", reason="needs the optional bio extra")
_IMAGE = f"localhost/alphaapollo-bio-vc@sha256:{'a' * 64}"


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
        expected_checkpoint_sha256=STATE_CHECKPOINT_SHA256,
        expected_model_spec_digest="b" * 64,
        tool_contract_version="1",
        gpu_count=1,
        seed=42,
        profile=VC_SANDBOX_PROFILE.with_overrides(image=_IMAGE),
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


def test_call_rejects_a_different_composition_basal(tmp_path):
    predictor = _make(tmp_path)
    with pytest.raises(RuntimeError, match="does not match"):
        predictor(
            basal_artifact=ArtifactRef(
                id="b" * 64,
                hash="b" * 64,
                type="application/x-anndata+h5ad",
            ),
            candidate_ids=("G1",),
            request=ToolRequest(call_id="state-1", tool_id="state_predict"),
            context=ExecutionContext(session_id="state-test"),
        )


def test_candidate_manifest_contains_only_the_requested_order(tmp_path):
    predictor = _make(tmp_path)
    ref = predictor._candidate_manifest(("G3", "G1"))
    rows = list(
        csv.DictReader(
            io.StringIO(ArtifactStore(tmp_path / "artifacts").get(ref).decode()),
            delimiter="\t",
        )
    )

    assert [row["perturbation"] for row in rows] == ["G3", "G1"]


@pytest.mark.parametrize(
    ("stderr", "code", "diagnostic"),
    [
        (
            '{"error":{"code":"backend_failure","details":{"diagnostic":"RuntimeError: STATE '
            'backend failed (exit 1): hidden size is not a multiple of the heads"}}}',
            "backend_failure",
            "RuntimeError: STATE backend failed (exit 1): "
            "hidden size is not a multiple of the heads",
        ),
        ('{"error":{"code":"backend_timeout"}}', "backend_timeout", None),
        ("not json", "backend_failure", None),
    ],
)
def test_a_failed_sandbox_call_raises_its_code_and_diagnostic(tmp_path, stderr, code, diagnostic):
    predictor = _make(tmp_path)
    predictor._sandbox.execute = lambda **kwargs: ToolResponse(
        call_id=kwargs["request"].call_id,
        tool_id="state_predict",
        stderr=stderr,
        exit_code=1,
    )

    with pytest.raises(BioSandboxFailure, match="STATE sandbox inference failed") as raised:
        predictor(
            basal_artifact=predictor.basal_artifact,
            candidate_ids=("G1",),
            request=ToolRequest(call_id="state-1", tool_id="state_predict"),
            context=ExecutionContext(session_id="state-test"),
        )

    assert raised.value.code == code
    assert raised.value.diagnostic == diagnostic


def test_constructor_rejects_mutable_default_profile(tmp_path):
    with pytest.raises(ValueError, match="image reference"):
        _make(tmp_path, profile=VC_SANDBOX_PROFILE)


def test_constructor_rejects_agent_visible_checkpoint_selector(tmp_path):
    with pytest.raises(TypeError):
        _make(tmp_path, checkpoint_ref="fewshot/k562")


def test_constructor_rejects_invalid_checkpoint_sha(tmp_path):
    with pytest.raises(ValueError, match="expected_checkpoint_sha256"):
        _make(tmp_path, expected_checkpoint_sha256="Z" * 64)


def test_constructor_rejects_gpu_count_mismatch(tmp_path):
    with pytest.raises(ValueError, match="gpu_count"):
        _make(tmp_path, gpu_count=2)


def test_constructor_exposes_binding_identities(tmp_path):
    predictor = _make(tmp_path)

    assert predictor.checkpoint_sha256 == STATE_CHECKPOINT_SHA256
    assert predictor.image_reference == _IMAGE
    assert predictor.gpu_count == 1
