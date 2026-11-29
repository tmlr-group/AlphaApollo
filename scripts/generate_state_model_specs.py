"""Generate STATE model specs and resolvable public split mappings.

The collector reads only reviewed model assets and the immutable public
State-Replogle-Filtered release. For every checkpoint it writes a compact,
content-addressed mapping with ordered model axes and context-qualified
train/validation/test perturbation membership. It never serializes cell
barcodes, expression matrices, or machine-local source paths.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any

import tomllib
import yaml

MODES = ("fewshot", "zeroshot")
CELLS = ("k562", "rpe1", "hepg2", "jurkat")
STATE_COMMIT = re.compile(r"^[0-9a-f]{40}$")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_bytes(payload: dict[str, Any]) -> bytes:
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")


def _compact_json_digest(values: list[str]) -> str:
    encoded = json.dumps(values, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _perturbation_keys(pert_onehot_map: Path) -> list[str]:
    import torch

    obj = torch.load(pert_onehot_map, map_location="cpu", weights_only=False)
    keys = list(obj.keys()) if isinstance(obj, dict) else list(obj)
    return [str(key) for key in keys]


def _gene_names(var_dims_path: Path) -> list[str]:
    import pickle

    with var_dims_path.open("rb") as handle:
        var_dims = pickle.load(handle)  # noqa: S301 - reviewed local model artifact
    try:
        names = var_dims["gene_names"]
    except (KeyError, TypeError) as exc:
        raise ValueError(f"var_dims.pkl is missing gene_names: {var_dims_path}") from exc
    return [str(name) for name in names]


def _public_perturbations_by_context(public_h5ad: Path) -> dict[str, set[str]]:
    import anndata as ad

    adata = ad.read_h5ad(public_h5ad, backed="r")
    try:
        required = {"cell_line", "gene"}
        if not required.issubset(adata.obs.columns):
            raise ValueError(f"public H5AD must contain obs columns {sorted(required)}")
        contexts: dict[str, set[str]] = {}
        for context, perturbation in zip(
            adata.obs["cell_line"].astype(str),
            adata.obs["gene"].astype(str),
            strict=True,
        ):
            contexts.setdefault(context.lower(), set()).add(perturbation)
        if set(contexts) != set(CELLS):
            raise ValueError(f"unexpected public cell contexts: {sorted(contexts)}")
        return contexts
    finally:
        adata.file.close()


def _seed_from_config(config_path: Path) -> int:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    try:
        return int(config["training"]["train_seed"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"config.yaml is missing training.train_seed: {config_path}") from exc


def _split_membership(
    *,
    mode: str,
    target_context: str,
    config_path: Path,
    perturbation_axis: list[str],
    public_by_context: dict[str, set[str]],
) -> dict[str, dict[str, list[str]]]:
    config = tomllib.loads(config_path.read_text(encoding="utf-8"))
    axis = set(perturbation_axis)
    memberships: dict[str, dict[str, list[str]]] = {}
    for context in CELLS:
        available = public_by_context[context] & axis
        split_sets = {"train": set(available), "validation": set(), "test": set()}
        key = f"replogle.{context}"
        if mode == "zeroshot" and key in config.get("zeroshot", {}):
            destination = str(config["zeroshot"][key])
            if destination not in split_sets:
                raise ValueError(f"unsupported zeroshot split {destination!r} in {config_path}")
            split_sets["train"].clear()
            split_sets[destination] = set(available)
        if mode == "fewshot" and key in config.get("fewshot", {}):
            for source_name, destination in (("val", "validation"), ("test", "test")):
                held_out = {str(item) for item in config["fewshot"][key].get(source_name, [])}
                missing = held_out - available
                if missing:
                    raise ValueError(
                        f"{config_path} lists {len(missing)} {source_name} perturbations "
                        f"outside public {context} model coverage"
                    )
                split_sets["train"] -= held_out
                split_sets[destination] = held_out
        memberships[context] = {name: sorted(values) for name, values in split_sets.items()}
    target = memberships[target_context]
    if not target["test"]:
        raise ValueError(f"{mode} target context {target_context} has no test membership")
    return memberships


def _source_identity(manifest_path: Path, config_name: str) -> dict[str, Any]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    files = {str(item["filename"]): str(item["sha256"]) for item in manifest["files"]}
    selected = {name: files[name] for name in ("replogle_concat.h5ad", config_name)}
    return {
        "repository": str(manifest["repo_id"]),
        "revision": str(manifest["revision"]),
        "immutable_url": str(manifest["source_url"]),
        "files": selected,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--source-config-root", type=Path, required=True)
    parser.add_argument("--public-h5ad", type=Path, required=True)
    parser.add_argument("--mapping-out-dir", type=Path, required=True)
    parser.add_argument("--state-revision", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arc-state-version", default="0.11.1")
    parser.add_argument("--license-disposition", default="non-commercial-research-only")
    args = parser.parse_args()

    if STATE_COMMIT.fullmatch(args.state_revision) is None:
        parser.error("--state-revision must be a 40-character lowercase Git commit")
    public_by_context = _public_perturbations_by_context(args.public_h5ad)
    entries = []
    args.mapping_out_dir.mkdir(parents=True, exist_ok=True)
    for mode in MODES:
        for cell in CELLS:
            model_dir = args.model_root / mode / cell
            var_dims_path = model_dir / "var_dims.pkl"
            checkpoint = model_dir / "checkpoints" / "best.ckpt"
            config_name = f"{cell}{'_zeroshot' if mode == 'zeroshot' else ''}.toml"
            public_config = args.source_config_root / config_name
            required = (
                checkpoint,
                model_dir / "config.yaml",
                model_dir / "pert_onehot_map.pt",
                var_dims_path,
                public_config,
            )
            for path in required:
                if not path.is_file():
                    raise FileNotFoundError(f"missing STATE identity input: {path}")

            perturbations = _perturbation_keys(model_dir / "pert_onehot_map.pt")
            genes = _gene_names(var_dims_path)
            public_mode = "fewshot" if mode == "fewshot" else "zero-shot"
            model_id = f"state-{mode}-{cell}"
            mapping = {
                "schema_version": 1,
                "model_id": model_id,
                "mode": public_mode,
                "cell_context": cell,
                "input_type": "X_hvg",
                "source": _source_identity(args.source_manifest, config_name),
                "perturbation_axis": perturbations,
                "gene_axis": genes,
                "split_membership": _split_membership(
                    mode=mode,
                    target_context=cell,
                    config_path=public_config,
                    perturbation_axis=perturbations,
                    public_by_context=public_by_context,
                ),
            }
            mapping_bytes = _canonical_bytes(mapping)
            mapping_digest = hashlib.sha256(mapping_bytes).hexdigest()
            (args.mapping_out_dir / f"sha256-{mapping_digest}.json").write_bytes(mapping_bytes)
            entries.append(
                {
                    "release": f"{mode}/{cell}",
                    "id": model_id,
                    "state_revision": args.state_revision,
                    "mode": public_mode,
                    "cell_context": cell,
                    "arc_state_version": args.arc_state_version,
                    "checkpoint_sha256": _sha256(checkpoint),
                    "configuration_digest": _sha256(model_dir / "config.yaml"),
                    "public_mapping_digest": mapping_digest,
                    "seed": _seed_from_config(model_dir / "config.yaml"),
                    "perturbation_axis_digest": _compact_json_digest(perturbations),
                    "gene_axis_digest": _compact_json_digest(genes),
                    "license_disposition": args.license_disposition,
                }
            )
    source = json.loads(args.source_manifest.read_text(encoding="utf-8"))
    payload = {
        "schema_version": 1,
        "arc_state_version": args.arc_state_version,
        "state_revision": args.state_revision,
        "public_source_revision": source["revision"],
        "entries": entries,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {args.out} and {len(entries)} public mappings")
    for entry in entries:
        print(
            f"{entry['release']}\tcheckpoint={entry['checkpoint_sha256'][:12]}\t"
            f"mapping={entry['public_mapping_digest'][:12]}\tseed={entry['seed']}"
        )


if __name__ == "__main__":
    main()
