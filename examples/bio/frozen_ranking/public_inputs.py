"""Load the released split axes used for public K562 regeneration."""

from collections.abc import Mapping
from pathlib import Path

from alphadiana.data_preprocess.bio.perturbhd.contracts import PerturbHDSplitManifest, load_contract

from .config import SPLITS

K562_DATASET = "replogle_k562_essential_full"


def load_k562_splits(
    directory: Path, selected: tuple[str, ...] = SPLITS
) -> dict[str, PerturbHDSplitManifest]:
    splits = {}
    for seed, split in enumerate(SPLITS, 1):
        if split not in selected:
            continue
        path = directory / f"{K562_DATASET}-seed{seed}.json"
        manifest = load_contract(path, PerturbHDSplitManifest)
        if (
            manifest.dataset_id != K562_DATASET
            or manifest.seed != seed
            or manifest.evidence_source != "artifact-derived"
        ):
            raise ValueError(f"{path} must bind released K562 split {seed}")
        splits[split] = manifest
    return splits


def k562_genes(splits: Mapping[str, PerturbHDSplitManifest]) -> list[str]:
    return sorted({member.perturbation for split in splits.values() for member in split.members})
