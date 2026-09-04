"""Full baked STATE image identity verification tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from alphaapollo.common.execution.tools.bio import state_image_identity


def _fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    model_dir = tmp_path / "model"
    (model_dir / "checkpoints").mkdir(parents=True)
    (model_dir / "checkpoints/best.ckpt").write_bytes(b"checkpoint")
    (model_dir / "config.yaml").write_bytes(b"config")
    (model_dir / "pert_onehot_map.pt").write_bytes(b"perturbations")
    (model_dir / "var_dims.pkl").write_bytes(b"genes")
    perturbations = ["G1", "G2"]
    genes = ["ENSG1", "ENSG2"]
    monkeypatch.setattr(state_image_identity, "_perturbation_axis", lambda path: perturbations)
    monkeypatch.setattr(state_image_identity, "_gene_axis", lambda path: genes)
    monkeypatch.setattr(state_image_identity.importlib.metadata, "version", lambda name: "0.11.1")
    mapping = {
        "schema_version": 1,
        "model_id": "state-fewshot-k562",
        "mode": "fewshot",
        "cell_context": "k562",
        "input_type": "X_hvg",
        "source": {
            "repository": "public/repo",
            "revision": "d" * 40,
            "immutable_url": "https://example.invalid/tree/" + "d" * 40,
            "files": {"public.h5ad": "e" * 64},
        },
        "perturbation_axis": perturbations,
        "gene_axis": genes,
        "split_membership": {
            context: {"train": ["G1"], "validation": [], "test": ["G2"]}
            for context in ("k562", "rpe1", "hepg2", "jurkat")
        },
    }
    mapping_path = tmp_path / "mapping.json"
    mapping_path.write_text(json.dumps(mapping), encoding="utf-8")
    spec = {
        "id": "state-fewshot-k562",
        "state_revision": "c" * 40,
        "arc_state_version": "0.11.1",
        "mode": "fewshot",
        "cell_context": "k562",
        "checkpoint_sha256": state_image_identity._sha256(model_dir / "checkpoints/best.ckpt"),
        "configuration_digest": state_image_identity._sha256(model_dir / "config.yaml"),
        "public_mapping_digest": state_image_identity._canonical_digest(mapping),
        "seed": 42,
        "perturbation_axis_digest": state_image_identity._axis_digest(perturbations),
        "gene_axis_digest": state_image_identity._axis_digest(genes),
        "license_disposition": "non-commercial-research-only",
    }
    identity = {
        "schema_version": 1,
        "model_spec": spec,
        "model_spec_digest": state_image_identity._canonical_digest(spec),
        "tool_contract_version": "1",
        "release": "fewshot/k562",
    }
    identity_path = tmp_path / "identity.json"
    identity_path.write_text(json.dumps(identity), encoding="utf-8")
    return identity_path, mapping_path, model_dir


def test_full_baked_identity_matches(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    identity_path, mapping_path, model_dir = _fixture(tmp_path, monkeypatch)

    result = state_image_identity.verify_state_image_identity(
        identity_path=identity_path,
        mapping_path=mapping_path,
        model_dir=model_dir,
    )

    assert result["tool_contract_version"] == "1"


def test_tampered_config_is_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    identity_path, mapping_path, model_dir = _fixture(tmp_path, monkeypatch)
    (model_dir / "config.yaml").write_bytes(b"tampered")

    with pytest.raises(ValueError, match="configuration_digest mismatch"):
        state_image_identity.verify_state_image_identity(
            identity_path=identity_path,
            mapping_path=mapping_path,
            model_dir=model_dir,
        )


def test_unsupported_contract_is_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    identity_path, mapping_path, model_dir = _fixture(tmp_path, monkeypatch)
    identity = json.loads(identity_path.read_text())
    identity["tool_contract_version"] = "2"
    identity_path.write_text(json.dumps(identity))

    with pytest.raises(ValueError, match="unsupported STATE tool contract"):
        state_image_identity.verify_state_image_identity(
            identity_path=identity_path,
            mapping_path=mapping_path,
            model_dir=model_dir,
        )
