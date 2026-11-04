"""The fixed image verification operation needs no installed Alpha application."""

from __future__ import annotations

import json
import pickle
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from alphaapollo.common.execution.tools.bio import state_image_identity as identity

ROOT = Path(__file__).resolve().parents[2]
INVOCATIONS = (
    "examples/bio/Containerfile.vc",
    "examples/bio/Containerfile.vc.a100",
    "examples/bio/build_vc_image.sh",
    "examples/bio/build_vc_image_a100.sh",
)


def _staged_image(tmp_path, *, real_torch=False):
    tools = tmp_path / "opt/alphaapollo-bio"
    model = tmp_path / "models/state-model"
    tools.mkdir(parents=True)
    (model / "checkpoints").mkdir(parents=True)
    shutil.copyfile(identity.__file__, tools / "state_image_identity.py")
    (model / "checkpoints/best.ckpt").write_bytes(b"reviewed checkpoint fixture")
    (model / "config.yaml").write_bytes(b"reviewed configuration fixture")
    perturbations, genes = ["G1", "G2"], ["ENSG1", "ENSG2"]
    if real_torch:
        import torch

        torch.save(dict.fromkeys(perturbations), model / "pert_onehot_map.pt")
    else:
        (model / "pert_onehot_map.pt").write_text(json.dumps(dict.fromkeys(perturbations)))
    (model / "var_dims.pkl").write_bytes(pickle.dumps({"gene_names": genes}))
    mapping = {
        "model_id": "state-fewshot-k562",
        "mode": "fewshot",
        "cell_context": "k562",
        "perturbation_axis": perturbations,
        "gene_axis": genes,
    }
    spec = {
        "id": mapping["model_id"],
        "mode": mapping["mode"],
        "cell_context": mapping["cell_context"],
        "state_revision": "c" * 40,
        "arc_state_version": "0.11.1",
        "checkpoint_sha256": identity._sha256(model / "checkpoints/best.ckpt"),
        "configuration_digest": identity._sha256(model / "config.yaml"),
        "public_mapping_digest": identity._canonical_digest(mapping),
        "perturbation_axis_digest": identity._axis_digest(perturbations),
        "gene_axis_digest": identity._axis_digest(genes),
    }
    (tools / "state-public-mapping.json").write_text(json.dumps(mapping))
    (tools / "state-model-identity.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "model_spec": spec,
                "model_spec_digest": identity._canonical_digest(spec),
                "tool_contract_version": "1",
                "release": "fewshot/k562",
            }
        )
    )
    metadata = tmp_path / "arc_state-0.11.1.dist-info"
    metadata.mkdir()
    (metadata / "METADATA").write_text("Name: arc-state\nVersion: 0.11.1\n")


def _run_staged_invocation(tmp_path, source, *, real_torch=False):
    # Execute the actual command from each image recipe, relocating only its
    # fixed absolute image paths into this test-owned filesystem.
    commands = re.findall(r"python -c '([^']+)'", (ROOT / source).read_text())
    command = next(code for code in commands if "verify_state_image_identity" in code)
    command = command.replace('"/opt/', f'"{tmp_path}/opt/')
    command = command.replace('"/models/', f'"{tmp_path}/models/')
    setup = f"import sys; sys.path.insert(0, {str(tmp_path)!r}); "
    setup += (
        "sys.modules.update({name: None for name in "
        "('alphaapollo', 'alphacore', 'alphacore_cli', 'alphadiana', 'alphahebe')}); "
    )
    if not real_torch:
        # Model loading is the only substituted protocol in this stdlib-only
        # check; checkpoint/configuration/mapping/gene/runtime checks are real.
        setup += (
            "import types,json; from pathlib import Path; "
            "sys.modules['torch'] = types.SimpleNamespace("
            "load=lambda path, **kw: json.loads(Path(path).read_text())); "
        )
    return subprocess.run(
        [sys.executable, "-I", *([] if real_torch else ["-S"]), "-c", setup + command],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=30,
    )


@pytest.mark.parametrize("source", INVOCATIONS)
@pytest.mark.parametrize("tamper", [None, "checkpoint", "runtime"])
def test_copied_image_verification_preserves_identity_without_alpha_packages(
    tmp_path, source, tamper
):
    _staged_image(tmp_path)
    if tamper == "checkpoint":
        (tmp_path / "models/state-model/checkpoints/best.ckpt").write_bytes(b"tampered")
    elif tamper == "runtime":
        (tmp_path / "arc_state-0.11.1.dist-info/METADATA").write_text(
            "Name: arc-state\nVersion: 0.12.0\n"
        )
    result = _run_staged_invocation(tmp_path, source)
    if tamper is None:
        assert result.returncode == 0, result.stdout + result.stderr
    else:
        assert result.returncode != 0
        expected = (
            "checkpoint_sha256 mismatch" if tamper == "checkpoint" else "runtime version mismatch"
        )
        assert expected in result.stderr
        assert "ModuleNotFoundError" not in result.stderr


def test_copied_image_verification_with_actual_torch_serialization(tmp_path):
    pytest.importorskip("torch")
    _staged_image(tmp_path, real_torch=True)
    result = _run_staged_invocation(tmp_path, INVOCATIONS[0], real_torch=True)
    assert result.returncode == 0, result.stdout + result.stderr
