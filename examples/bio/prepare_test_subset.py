"""Freeze a small STATE-compatible test split and export measured effect tables."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Literal

import yaml
from alphacore.environments.bio.state_model import load_state_model_binding
from alphadiana.data_preprocess.bio.state_mapping import load_state_public_mapping
from pydantic import BaseModel, ConfigDict, Field, model_validator

_ROOT = Path(__file__).resolve().parents[2]
_FREEZE = _ROOT / "examples/bio/minicell/freeze.json"
_BINDINGS = _ROOT / "alphaapollo/configs/domains/bio/state/models"
_ARMS = ("agent_only", "agent_state")


class SubsetConfig(BaseModel):
    """These settings prepare data and tasks; they do not submit experiments."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    schema_version: Literal[1]
    split_seed: int = Field(ge=0)
    cell_contexts: list[Literal["k562", "rpe1", "hepg2", "jurkat"]] = Field(min_length=1)
    dev_one_in: int = Field(ge=2)
    test_genes_per_cell: int = Field(ge=100)
    hallmarks: list[str] = Field(min_length=1)
    repeats: int = Field(ge=1)

    @model_validator(mode="after")
    def unique_axes(self):
        frozen = json.loads(_FREEZE.read_text())
        if len(set(self.cell_contexts)) != len(self.cell_contexts):
            raise ValueError("duplicate cell contexts")
        if len(set(self.hallmarks)) != len(self.hallmarks) or not set(self.hallmarks) <= set(
            frozen["phenotype_ids"]
        ):
            raise ValueError("Hallmarks must be unique IDs from the frozen 50-Hallmark axis")
        return self


def build_manifest(config: SubsetConfig) -> dict:
    """Partition genes without reading measured effects or selecting on performance."""
    historical = set(json.loads(_FREEZE.read_text())["candidate_ids"])
    cells = {}
    for cell in config.cell_contexts:
        binding = load_state_model_binding(_BINDINGS / f"state-fewshot-{cell}.yaml")
        mapping = load_state_public_mapping(binding.model_spec)
        membership = mapping.split_membership[cell]
        if membership.validation:
            raise ValueError("unexpected STATE validation partition; review the split policy")
        train = set(membership.train) - {"non-targeting"}
        heldout = set(membership.test) - {"non-targeting"}
        exposed = heldout & historical if cell == "k562" else set()
        fresh = heldout - exposed
        # Hash ordering is stable across Python versions and input ordering.
        ordered = sorted(
            fresh,
            key=lambda gene: (
                hashlib.sha256(f"{config.split_seed}:{cell}:{gene}".encode()).hexdigest(),
                gene,
            ),
        )
        n_dev = len(ordered) // config.dev_one_in
        if n_dev == 0 or len(ordered) - n_dev < config.test_genes_per_cell:
            raise ValueError(f"{cell}: insufficient fresh held-out genes for DEV and TEST")
        cells[cell] = {
            "state_model_id": binding.model_spec.id,
            "model_spec_digest": binding.model_spec.digest,
            "public_mapping_digest": mapping.digest,
            "source": mapping.source.model_dump(mode="json"),
            "state_train_genes": sorted(train),
            "previously_exposed_genes": sorted(exposed),
            "dev_genes": ordered[:n_dev],
            "test_genes": ordered[n_dev : n_dev + config.test_genes_per_cell],
            "reserved_test_genes": ordered[n_dev + config.test_genes_per_cell :],
        }
    tasks = [
        {"cell_context": cell, "hallmark": hallmark, "repeat": repeat, "arm": arm}
        for cell in config.cell_contexts
        for hallmark in config.hallmarks
        for repeat in range(config.repeats)
        for arm in _ARMS
    ]
    return {
        "schema_version": 1,
        "purpose": "small_test_data_preparation",
        "config": config.model_dump(mode="json"),
        "cells": cells,
        "tasks": tasks,
    }


def export_effects(manifest: dict, *, cell: str, source: Path, output: Path) -> dict:
    """Export public TRAIN and private DEV/TEST from one cell's measured Parquet."""
    import pandas as pd

    # Rebuild against the verified bindings: edited manifests cannot change membership.
    expected = build_manifest(SubsetConfig.model_validate(manifest["config"]))
    if manifest != expected:
        raise ValueError("manifest differs from the reproducible STATE split")
    if cell not in manifest["cells"]:
        raise ValueError(f"cell context is not selected: {cell}")
    if output.exists():
        raise FileExistsError(f"output already exists: {output}")
    axes = manifest["cells"][cell]
    hallmarks = manifest["config"]["hallmarks"]
    partitions = {
        "train": axes["state_train_genes"],
        "dev": axes["dev_genes"],
        "test": axes["test_genes"],
    }
    selected = [gene for genes in partitions.values() for gene in genes]
    frame = pd.read_parquet(
        source,
        columns=["pert", "pheno", "mean_diff"],
        filters=[("pert", "in", selected), ("pheno", "in", hallmarks)],
    )
    if frame.duplicated(["pert", "pheno"]).any():
        raise ValueError("measured table has duplicate gene/Hallmark rows")
    if not all(isinstance(x, (int, float)) and math.isfinite(x) for x in frame.mean_diff):
        raise ValueError("measured table has nonfinite or nonnumeric effects")
    indexed = frame.set_index(["pert", "pheno"])
    tables = {}
    for split, genes in partitions.items():
        index = pd.MultiIndex.from_product([genes, hallmarks], names=["pert", "pheno"])
        missing = index.difference(indexed.index)
        if len(missing):
            raise ValueError(
                f"{cell}/{split}: missing {len(missing)} measured gene/Hallmark pairs; "
                f"first missing: {missing[0]}. Supply a complete effect table."
            )
        table = indexed.reindex(index).reset_index()
        table["subset_split"] = split
        tables[split] = table
    # All membership and coverage checks finish before any output is created.
    output.mkdir(parents=True, exist_ok=False)
    (output / "public").mkdir()
    (output / "private").mkdir(mode=0o700)
    files = {}
    for split, table in tables.items():
        relative = f"{'public' if split == 'train' else 'private'}/{split}.parquet"
        path = output / relative
        table.to_parquet(path, index=False)
        files[relative] = {
            "rows": len(table),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    public_candidates = output / "public/candidates.json"
    public_candidates.write_text(
        json.dumps({"cell_context": cell, "hallmarks": hallmarks, "genes": axes["test_genes"]})
        + "\n"
    )
    files["public/candidates.json"] = {
        "sha256": hashlib.sha256(public_candidates.read_bytes()).hexdigest()
    }
    receipt = {
        "cell_context": cell,
        "source": {
            "filename": source.name,
            "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        },
        "manifest": manifest,
        "files": files,
    }
    # Written last: a directory without this receipt is an incomplete export.
    (output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="freeze candidate partitions and two-arm tasks")
    prepare.add_argument("--config", type=Path, required=True)
    prepare.add_argument("--output", type=Path, required=True)
    export = commands.add_parser(
        "export", help="slice one cell's measured Parquet after validation"
    )
    export.add_argument("--manifest", type=Path, required=True)
    export.add_argument("--cell", required=True)
    export.add_argument("--source", type=Path, required=True)
    export.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        config = SubsetConfig.model_validate(yaml.safe_load(args.config.read_text()))
        manifest = build_manifest(config)
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(manifest, indent=2) + "\n")
        print(json.dumps({"manifest": str(args.output), "tasks": len(manifest["tasks"])}))
    else:
        receipt = export_effects(
            json.loads(args.manifest.read_text()),
            cell=args.cell,
            source=args.source,
            output=args.output,
        )
        print(json.dumps({"cell_context": args.cell, "files": receipt["files"]}))


if __name__ == "__main__":
    main()
