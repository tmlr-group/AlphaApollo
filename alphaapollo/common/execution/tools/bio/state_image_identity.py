"""Verify every identity component baked into a STATE runtime image."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import pickle
import re
from pathlib import Path
from typing import Any

_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_STATE_COMMIT = re.compile(r"^[0-9a-f]{40}$")
_CONTRACT_VERSION = "1"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_digest(payload: dict[str, Any]) -> str:
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _axis_digest(values: list[str]) -> str:
    encoded = json.dumps(values, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _perturbation_axis(path: Path) -> list[str]:
    import torch

    value = torch.load(path, map_location="cpu", weights_only=False)
    keys = list(value.keys()) if isinstance(value, dict) else list(value)
    return [str(key) for key in keys]


def _gene_axis(path: Path) -> list[str]:
    with path.open("rb") as handle:
        value = pickle.load(handle)  # noqa: S301 - reviewed baked model artifact
    try:
        return [str(name) for name in value["gene_names"]]
    except (KeyError, TypeError) as exc:
        raise ValueError("baked var_dims.pkl is missing gene_names") from exc


def verify_state_image_identity(
    *,
    identity_path: str | Path,
    mapping_path: str | Path,
    model_dir: str | Path,
    verify_runtime_version: bool = True,
) -> dict[str, Any]:
    """Fail closed unless all baked assets match the reviewed model spec."""

    identity = json.loads(Path(identity_path).read_text(encoding="utf-8"))
    expected_keys = {
        "schema_version",
        "model_spec",
        "model_spec_digest",
        "tool_contract_version",
        "release",
    }
    if set(identity) != expected_keys or identity["schema_version"] != 1:
        raise ValueError("STATE image identity does not match schema v1")
    spec = identity["model_spec"]
    if not isinstance(spec, dict) or _canonical_digest(spec) != identity["model_spec_digest"]:
        raise ValueError("STATE image model_spec_digest mismatch")
    if identity["tool_contract_version"] != _CONTRACT_VERSION:
        raise ValueError("unsupported STATE tool contract version")
    mode = spec.get("mode")
    context = spec.get("cell_context")
    if mode not in {"fewshot", "zero-shot"} or context not in {
        "k562",
        "rpe1",
        "hepg2",
        "jurkat",
    }:
        raise ValueError("unsupported STATE mode or cell_context")
    mode_id = "fewshot" if mode == "fewshot" else "zeroshot"
    if spec.get("id") != f"state-{mode_id}-{context}":
        raise ValueError("STATE id is inconsistent with mode and cell_context")
    if identity["release"] != f"{'fewshot' if mode == 'fewshot' else 'zeroshot'}/{context}":
        raise ValueError("STATE release is inconsistent with mode and cell_context")
    if _STATE_COMMIT.fullmatch(str(spec.get("state_revision", ""))) is None:
        raise ValueError("STATE upstream revision is not a full Git commit")
    for field in (
        "checkpoint_sha256",
        "configuration_digest",
        "public_mapping_digest",
        "perturbation_axis_digest",
        "gene_axis_digest",
    ):
        if _SHA256.fullmatch(str(spec.get(field, ""))) is None:
            raise ValueError(f"invalid STATE {field}")

    mapping = json.loads(Path(mapping_path).read_text(encoding="utf-8"))
    if _canonical_digest(mapping) != spec["public_mapping_digest"]:
        raise ValueError("STATE public mapping digest mismatch")
    if (
        mapping.get("model_id"),
        mapping.get("mode"),
        mapping.get("cell_context"),
    ) != (spec["id"], mode, context):
        raise ValueError("STATE public mapping identity mismatch")

    model_root = Path(model_dir)
    checks = {
        "checkpoint_sha256": _sha256(model_root / "checkpoints/best.ckpt"),
        "configuration_digest": _sha256(model_root / "config.yaml"),
        "perturbation_axis_digest": _axis_digest(
            _perturbation_axis(model_root / "pert_onehot_map.pt")
        ),
        "gene_axis_digest": _axis_digest(_gene_axis(model_root / "var_dims.pkl")),
    }
    for field, actual in checks.items():
        if actual != spec[field]:
            raise ValueError(
                f"STATE baked {field} mismatch: expected={spec[field]}, actual={actual}"
            )
    if mapping.get("perturbation_axis") != _perturbation_axis(model_root / "pert_onehot_map.pt"):
        raise ValueError("STATE public mapping perturbation axis differs from baked model")
    if mapping.get("gene_axis") != _gene_axis(model_root / "var_dims.pkl"):
        raise ValueError("STATE public mapping gene axis differs from baked model")
    if verify_runtime_version:
        actual_version = importlib.metadata.version("arc-state")
        if actual_version != spec.get("arc_state_version"):
            raise ValueError(
                f"STATE runtime version mismatch: expected={spec.get('arc_state_version')}, "
                f"actual={actual_version}"
            )
    return identity


def state_expression_contract(spec: dict[str, Any], *, control: str) -> dict[str, str]:
    """Identity shared by basal inputs, native outputs, and a frozen readout."""
    return {
        "expression_space": "checkpoint_native_X_hvg",
        "control": control,
        "checkpoint_sha256": spec["checkpoint_sha256"],
        "public_mapping_digest": spec["public_mapping_digest"],
        "gene_axis_digest": spec["gene_axis_digest"],
        "cell_context": spec["cell_context"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--identity", type=Path, required=True)
    parser.add_argument("--mapping", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, default=Path("/models/state-model"))
    args = parser.parse_args()
    identity = verify_state_image_identity(
        identity_path=args.identity,
        mapping_path=args.mapping,
        model_dir=args.model_dir,
    )
    print(json.dumps({"model_spec_digest": identity["model_spec_digest"], "status": "verified"}))


if __name__ == "__main__":
    main()


__all__ = ["verify_state_image_identity"]
