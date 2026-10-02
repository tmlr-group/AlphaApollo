"""Binding -> SandboxedVCPredictor construction tests."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import pytest

from alphaapollo.common.artifacts.schemas import ArtifactRef
from alphaapollo.common.execution.bio.state_binding import load_state_model_binding
from alphaapollo.common.execution.sandbox.base import VC_SANDBOX_PROFILE
from alphaapollo.common.execution.tools.bio.vc import SandboxedVCPredictor

pytestmark = pytest.mark.skipif(
    sys.platform == "win32",
    reason="ArtifactStore directory fsync is not supported on Windows",
)


class _FakeArtifactStore:
    def put_file(self, path: Path, **kwargs: object) -> Path:
        return Path(path)

    def ref(self, item: Path) -> ArtifactRef:
        path = Path(item)
        return ArtifactRef(
            id="a" * 64,
            hash=hashlib.sha256(path.read_bytes()).hexdigest(),
            type="application/x-anndata+h5ad",
        )


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[5]


def test_packaged_k562_binding_constructs_predictor(tmp_path: Path) -> None:
    binding = load_state_model_binding(
        _repo_root() / "alphaapollo/configs/bio/state/models/state-fewshot-k562.yaml"
    )
    profile = VC_SANDBOX_PROFILE.with_overrides(image=binding.image_reference)

    basal = tmp_path / "basal.h5ad"
    candidates = tmp_path / "candidates.tsv"
    basal.write_bytes(b"basal")
    candidates.write_text("perturbation\tnum_cells\nG1\t4\n")

    predictor = SandboxedVCPredictor(
        artifact_store=_FakeArtifactStore(),
        basal_path=basal,
        candidate_tsv=candidates,
        pert_col="gene",
        control_perturbation="non-targeting",
        gpus=("1",),
        expected_checkpoint_sha256=binding.checkpoint_sha256,
        expected_model_spec_digest=binding.model_spec_digest,
        tool_contract_version=binding.runtime_binding.tool_contract_version,
        gpu_count=binding.gpu_count,
        seed=binding.seed,
        profile=profile,
    )

    assert predictor.checkpoint_sha256 == binding.checkpoint_sha256
    assert predictor.image_reference == binding.image_reference
    assert predictor.gpu_count == binding.gpu_count
