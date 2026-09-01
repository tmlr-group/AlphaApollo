"""Strict STATE model/runtime binding loader tests."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from alphaapollo.common.execution.bio.state_model import (
    StateModelSpec,
    load_state_model_binding,
)


def _model_spec() -> dict[str, object]:
    return {
        "id": "state-fewshot-k562",
        "state_revision": "c2958735362cbef308ba1de407ba02c1e771c729a96e106cbde75ed3ddde4f41",
        "arc_state_version": "0.11.1",
        "mode": "fewshot",
        "cell_context": "k562",
        "checkpoint_sha256": "c2958735362cbef308ba1de407ba02c1e771c729a96e106cbde75ed3ddde4f41",
        "configuration_digest": "b" * 64,
        "public_mapping_digest": "c" * 64,
        "seed": 42,
        "perturbation_axis_digest": "d" * 64,
        "gene_axis_digest": "e" * 64,
        "license_disposition": "reviewed-compatible",
    }


def _binding(path: Path, *, spec_overrides=None, runtime_overrides=None) -> Path:
    spec = _model_spec()
    if spec_overrides:
        spec.update(spec_overrides)
    try:
        spec_digest = StateModelSpec.model_validate(spec).digest
    except Exception:
        spec_digest = "0" * 64
    payload = {
        "schema_version": 1,
        "model_spec": spec,
        "runtime_binding": {
            "model_spec_digest": spec_digest,
            "image_reference": f"localhost/alphaapollo-bio-vc@sha256:{'a' * 64}",
            "tool_contract_version": "1",
            "gpu_count": 1,
        },
    }
    if runtime_overrides:
        payload["runtime_binding"].update(runtime_overrides)
    path.write_text(
        yaml.safe_dump(payload, sort_keys=False),
        encoding="utf-8",
    )
    return path


def test_load_valid_binding_roundtrip(tmp_path: Path) -> None:
    path = _binding(tmp_path / "binding.yaml")
    binding = load_state_model_binding(path)

    assert binding.model_spec.id == "state-fewshot-k562"
    assert binding.checkpoint_sha256 == _model_spec()["checkpoint_sha256"]
    assert binding.image_reference.startswith("localhost/alphaapollo-bio-vc")
    assert "@sha256:" in binding.image_reference
    assert binding.seed == 42
    assert binding.gpu_count == 1
    assert binding.model_spec_digest == binding.model_spec.digest


def test_unknown_top_level_field_is_rejected(tmp_path: Path) -> None:
    path = _binding(tmp_path / "binding.yaml")
    payload = yaml.safe_load(path.read_text())
    payload["model_selector"] = "fewshot/k562"
    path.write_text(yaml.safe_dump(payload, sort_keys=False))

    with pytest.raises(ValueError, match="invalid STATE model binding"):
        load_state_model_binding(path)


def test_unknown_model_spec_field_is_rejected(tmp_path: Path) -> None:
    path = _binding(tmp_path / "binding.yaml")
    payload = yaml.safe_load(path.read_text())
    payload["model_spec"]["checkpoint_ref"] = "fewshot/k562"
    path.write_text(yaml.safe_dump(payload, sort_keys=False))

    with pytest.raises(ValueError, match="invalid STATE model binding"):
        load_state_model_binding(path)


def test_mutable_image_tag_is_rejected(tmp_path: Path) -> None:
    path = _binding(
        tmp_path / "binding.yaml",
        runtime_overrides={"image_reference": "localhost/alphaapollo-bio-vc:v1"},
    )

    with pytest.raises(ValueError, match="image reference"):
        load_state_model_binding(path)


def test_digest_pinned_image_with_tag_is_rejected(tmp_path: Path) -> None:
    path = _binding(
        tmp_path / "binding.yaml",
        runtime_overrides={"image_reference": f"localhost/alphaapollo-bio-vc:v1@sha256:{'a' * 64}"},
    )

    with pytest.raises(ValueError, match="mutable tag"):
        load_state_model_binding(path)


def test_model_spec_digest_mismatch_is_rejected(tmp_path: Path) -> None:
    path = _binding(
        tmp_path / "binding.yaml",
        runtime_overrides={"model_spec_digest": "0" * 64},
    )

    with pytest.raises(ValueError, match="does not match the canonical model spec"):
        load_state_model_binding(path)


def test_invalid_checkpoint_sha_is_rejected(tmp_path: Path) -> None:
    path = _binding(
        tmp_path / "binding.yaml",
        spec_overrides={"checkpoint_sha256": "not-a-sha256"},
    )

    with pytest.raises(ValueError, match="checkpoint_sha256"):
        load_state_model_binding(path)


def test_non_v1_schema_is_rejected(tmp_path: Path) -> None:
    path = _binding(tmp_path / "binding.yaml")
    payload = yaml.safe_load(path.read_text())
    payload["schema_version"] = 2
    path.write_text(yaml.safe_dump(payload, sort_keys=False))

    with pytest.raises(ValueError, match="schema_version"):
        load_state_model_binding(path)


def test_non_integer_seed_is_rejected(tmp_path: Path) -> None:
    path = _binding(
        tmp_path / "binding.yaml",
        spec_overrides={"seed": "42"},
    )

    with pytest.raises(ValueError, match="seed"):
        load_state_model_binding(path)


def test_packaged_k562_binding_loads() -> None:
    repo_root = Path(__file__).resolve().parents[4]
    binding = load_state_model_binding(
        repo_root / "alphaapollo/configs/bio/state/models/state-fewshot-k562.yaml"
    )

    assert binding.model_spec.id == "state-fewshot-k562"
    assert binding.image_reference.startswith("localhost/alphaapollo-bio-vc")
    assert "@sha256:" in binding.image_reference
    assert binding.model_spec.checkpoint_sha256 == (
        "c2958735362cbef308ba1de407ba02c1e771c729a96e106cbde75ed3ddde4f41"
    )
    assert binding.runtime_binding.model_spec_digest == binding.model_spec.digest


def _inventory_bindings() -> list[Path]:
    repo_root = Path(__file__).resolve().parents[4]
    return sorted((repo_root / "alphaapollo/configs/bio/state/models").glob("state-*.yaml"))


@pytest.mark.parametrize("binding_path", _inventory_bindings(), ids=lambda p: p.stem)
def test_every_packaged_binding_loads_and_is_digest_pinned(binding_path: Path) -> None:
    """Every published inventory binding round-trips with a pinned image digest."""

    binding = load_state_model_binding(binding_path)
    assert binding.runtime_binding.model_spec_digest == binding.model_spec.digest
    assert binding.image_reference.startswith("localhost/alphaapollo-bio-vc")
    assert "@sha256:" in binding.image_reference
    assert len(binding.checkpoint_sha256) == 64
    assert binding.gpu_count >= 1
    assert binding.seed >= 0
