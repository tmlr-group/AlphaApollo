"""Reproducibly generate STATE model-spec identities from real on-disk assets.

This collector is the auditable source of every digest published in the
``alphaapollo/configs/bio/state/models/state-*.yaml`` bindings.  It reads the
reviewed checkpoint directory, the pinned public source manifest, and the
reconstructed model input H5AD per release, then emits one canonical record
per release:

- ``checkpoint_sha256``: raw SHA-256 of ``checkpoints/best.ckpt``.
- ``configuration_digest``: raw SHA-256 of the reviewed ``config.yaml``.
- ``public_mapping_digest``: raw SHA-256 of the pinned ``source-manifest.json``.
- ``seed``: ``training.train_seed`` read from ``config.yaml``.
- ``perturbation_axis_digest``: SHA-256 of the ordered perturbation keys from
  ``pert_onehot_map.pt`` encoded as a compact JSON array
  (``json.dumps(keys, separators=(",", ":"), ensure_ascii=False)``).
- ``gene_axis_digest``: SHA-256 of the ordered ``var_names`` from the model
  input ``input.h5ad`` encoded with the same compact JSON convention.

Run it with the STATE Python (arc-state 0.11.1) on the canonical A100-2 asset layout:

    python scripts/generate_state_model_specs.py \
        --model-root /path/to/state_replogle \
        --source-manifest /path/to/source-manifest.json \
        --inputs-root /path/to/derived-inputs \
        --out /path/to/state-model-specs.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import yaml

MODES = ("fewshot", "zeroshot")
CELLS = ("k562", "rpe1", "hepg2", "jurkat")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _compact_json_digest(values: list[str]) -> str:
    encoded = json.dumps(
        values,
        sort_keys=False,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _perturbation_keys(pert_onehot_map: Path) -> list[str]:
    import torch

    obj = torch.load(pert_onehot_map, map_location="cpu", weights_only=False)
    keys = list(obj.keys()) if isinstance(obj, dict) else list(obj)
    return [str(key) for key in keys]


def _gene_names(input_h5ad: Path) -> list[str]:
    import anndata as ad

    adata = ad.read_h5ad(input_h5ad, backed="r")
    try:
        return [str(name) for name in adata.var_names]
    finally:
        adata.file.close()


def _seed_from_config(config_path: Path) -> int:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    try:
        return int(config["training"]["train_seed"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"config.yaml is missing training.train_seed: {config_path}") from exc


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--inputs-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arc-state-version", default="0.11.1")
    parser.add_argument("--license-disposition", default="non-commercial-research-only")
    args = parser.parse_args()

    public_mapping_digest = _sha256(args.source_manifest)
    entries = []
    for mode in MODES:
        for cell in CELLS:
            model_dir = args.model_root / mode / cell
            input_h5ad = args.inputs_root / mode / cell / "input.h5ad"
            checkpoint = model_dir / "checkpoints" / "best.ckpt"
            if not model_dir.is_dir():
                raise FileNotFoundError(f"missing model dir: {model_dir}")
            for path, name in (
                (checkpoint, "checkpoint"),
                (model_dir / "config.yaml", "config.yaml"),
                (model_dir / "pert_onehot_map.pt", "pert_onehot_map.pt"),
                (input_h5ad, "input.h5ad"),
            ):
                if not path.is_file():
                    raise FileNotFoundError(f"missing {name}: {path}")
            entries.append(
                {
                    "release": f"{mode}/{cell}",
                    "id": f"state-{mode}-{cell}",
                    "mode": "fewshot" if mode == "fewshot" else "zero-shot",
                    "cell_context": cell,
                    "arc_state_version": args.arc_state_version,
                    "checkpoint_sha256": _sha256(checkpoint),
                    "configuration_digest": _sha256(model_dir / "config.yaml"),
                    "public_mapping_digest": public_mapping_digest,
                    "seed": _seed_from_config(model_dir / "config.yaml"),
                    "perturbation_axis_digest": _compact_json_digest(
                        _perturbation_keys(model_dir / "pert_onehot_map.pt")
                    ),
                    "gene_axis_digest": _compact_json_digest(_gene_names(input_h5ad)),
                    "license_disposition": args.license_disposition,
                }
            )
    payload = {
        "schema_version": 1,
        "arc_state_version": args.arc_state_version,
        "source_manifest": {"path": str(args.source_manifest), "sha256": public_mapping_digest},
        "inputs_root": str(args.inputs_root),
        "entries": entries,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {args.out}")
    print("release\tmode\tcell\tcheckpoint_sha256\tconfig_digest\tseed\tpert_axis\tgene_axis")
    for entry in entries:
        print(
            f"{entry['release']}\t{entry['mode']}\t{entry['cell_context']}\t"
            f"{entry['checkpoint_sha256'][:12]}\t{entry['configuration_digest'][:12]}\t"
            f"{entry['seed']}\t{entry['perturbation_axis_digest'][:12]}\t"
            f"{entry['gene_axis_digest'][:12]}"
        )


if __name__ == "__main__":
    main()
