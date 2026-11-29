"""STATE image preparation resolves mappings from their Diana owner."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest
from alphacore.environments.bio.state_model import load_state_model_binding
from alphadiana.data_preprocess.bio.state_mapping import load_state_public_mapping

from scripts import prepare_state_model_image as prepare

ROOT = Path(__file__).resolve().parents[4]
BINDINGS = sorted((ROOT / "alphaapollo/configs/domains/bio/state/models").glob("state-*.yaml"))


@pytest.mark.parametrize("binding_path", BINDINGS, ids=lambda path: path.stem)
@pytest.mark.parametrize("override_root", [False, True], ids=["diana", "explicit-root"])
def test_image_mapping_keeps_reviewed_digest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, binding_path: Path, override_root: bool
) -> None:
    binding = load_state_model_binding(binding_path)
    mapping = load_state_public_mapping(binding.model_spec)
    output = tmp_path / "identity"
    model = tmp_path / "model"
    argv = [
        "prepare_state_model_image.py",
        "--binding",
        str(binding_path),
        "--model-dir",
        str(model),
        "--output-dir",
        str(output),
    ]
    if override_root:
        source = tmp_path / "mapping override"
        source.mkdir()
        (source / f"sha256-{mapping.digest}.json").write_text(
            json.dumps(mapping.model_dump(mode="json"), indent=2), encoding="utf-8"
        )
        argv.extend(["--mapping-root", str(source)])
    verified = []
    monkeypatch.setattr(
        prepare, "verify_state_image_identity", lambda **kwargs: verified.append(kwargs)
    )
    monkeypatch.setattr(sys, "argv", argv)

    prepare.main()

    content = (output / "state-public-mapping.json").read_bytes()
    assert hashlib.sha256(content).hexdigest() == binding.model_spec.public_mapping_digest
    assert json.loads(content) == mapping.model_dump(mode="json")
    identity = json.loads((output / "state-model-identity.json").read_bytes())
    assert identity["model_spec"] == binding.model_spec.model_dump(mode="json")
    assert identity["model_spec_digest"] == binding.model_spec_digest
    assert verified == [
        {
            "identity_path": output / "state-model-identity.json",
            "mapping_path": output / "state-public-mapping.json",
            "model_dir": model,
            "verify_runtime_version": False,
        }
    ]


@pytest.mark.parametrize("invalid_mapping", ["missing", "tampered"])
def test_invalid_override_is_refused_before_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, invalid_mapping: str
) -> None:
    binding_path = BINDINGS[0]
    binding = load_state_model_binding(binding_path)
    source = tmp_path / "mapping override"
    source.mkdir()
    if invalid_mapping == "tampered":
        mapping = load_state_public_mapping(binding.model_spec).model_dump(mode="json")
        mapping["gene_axis"] = list(reversed(mapping["gene_axis"]))
        (source / f"sha256-{binding.model_spec.public_mapping_digest}.json").write_text(
            json.dumps(mapping), encoding="utf-8"
        )
    output = tmp_path / "identity"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prepare_state_model_image.py",
            "--binding",
            str(binding_path),
            "--mapping-root",
            str(source),
            "--model-dir",
            str(tmp_path / "model"),
            "--output-dir",
            str(output),
        ],
    )

    with pytest.raises((FileNotFoundError, ValueError), match="public mapping"):
        prepare.main()

    assert not output.exists()
