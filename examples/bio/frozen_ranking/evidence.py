"""Project verified source evidence onto the official complete candidate axes."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from alphadiana.data_preprocess.bio.perturbhd.contracts import (
    PerturbHDSplitManifest,
    load_contract,
)
from pydantic import StrictBool

from .config import HALLMARK, Digest, FrozenRankingConfig, PinnedArtifact, Settings, Split

SOURCE_FIELDS = {
    "state": ("state_features", "state_available"),
    "database": ("database_features", "database_available"),
}


class _SplitFit(Settings):
    split: int
    heads_sha256: Digest
    split_manifest: PinnedArtifact


class _TrainingManifest(Settings):
    schema_version: Literal[2]
    test_outcomes_read: StrictBool
    source_sha256: Digest
    splits: dict[str, _SplitFit]


@dataclass(frozen=True)
class SplitEvidence:
    split: str
    ids: tuple[str, ...]
    hallmarks: tuple[str, ...]
    state: np.ndarray
    database: np.ndarray | None
    database_weight: float

    def ranking(self, column: int) -> np.ndarray:
        scores = self.state[:, column].copy()
        if self.database is not None:
            complement = self.database[:, column]
            covered = (scores > 0) & (complement > 0)
            scores[covered] += self.database_weight * (complement[covered] - 0.5)
        return scores


def _ids(values: object, field: str, size: int | None = None) -> tuple[str, ...]:
    if (
        not isinstance(values, list)
        or not values
        or (size is not None and len(values) != size)
        or not all(isinstance(item, str) and item.strip() for item in values)
        or len(values) != len(set(values))
    ):
        raise ValueError(f"{field} must contain the complete list of unique identifiers")
    return tuple(values)


def load_candidate_axes(
    settings: Split, root: Path, split: str
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Resolve the pinned index and apply the same axis order in prediction and grading."""
    packet = json.loads(settings.candidate_index.resolve(root).read_text(encoding="utf-8"))
    if packet["split"] != int(split[-1]):
        raise ValueError(f"{split} candidate index belongs to a different split")
    ids = _ids(packet["candidate_ids"], "candidate_ids", 502)
    hallmarks = tuple(sorted(_ids(packet["hallmarks"], "hallmarks", 50)))
    if not all(HALLMARK.fullmatch(item) for item in hallmarks):
        raise ValueError(f"{split} contains an invalid Hallmark identifier")
    return ids, hallmarks


def _readout(
    archive,
    mapper,
    source: str,
    positions: list[int],
    gene_count: int,
    columns: int,
    train_ids: set[str],
) -> np.ndarray:
    feature_key, mask_key = SOURCE_FIELDS[source]
    feature_ids_key = f"{source}_feature_ids"
    bank_ids = _ids(archive[feature_ids_key].tolist(), f"evidence bank {feature_ids_key}")
    mapper_ids = _ids(mapper[feature_ids_key].tolist(), f"mapper {feature_ids_key}")
    if bank_ids != mapper_ids:
        raise ValueError(f"{source} feature IDs differ between the evidence bank and mapper")

    fit_ids_key = f"{source}_train_candidate_ids"
    fitted_ids = _ids(mapper[fit_ids_key].tolist(), f"mapper {fit_ids_key}")
    if not train_ids.issuperset(fitted_ids):
        raise ValueError(f"{source} mapper contains fitted candidates outside official TRAIN")

    features, mask = archive[feature_key], archive[mask_key]
    coefficients, intercept = mapper[f"{source}_coefficients"], mapper[f"{source}_intercept"]
    if (
        features.shape != (gene_count, len(bank_ids))
        or mask.shape != (gene_count,)
        or mask.dtype.kind != "b"
        or coefficients.shape != (columns, len(bank_ids))
        or intercept.shape != (columns,)
    ):
        raise ValueError(f"invalid {source} feature, mask or mapper shape")
    features, mask = features[positions], mask[positions]
    if not mask.any():
        raise ValueError(f"{source} evidence does not cover any benchmark candidates")
    values = features[mask].astype(float) @ coefficients.T + intercept
    if not np.isfinite(values).all():
        raise ValueError(f"{source} mapper produced nonfinite scores")
    ranks = np.full((len(positions), columns), -2.0)
    for j, column in enumerate(values.T):
        _, index, counts = np.unique(column, return_inverse=True, return_counts=True)
        mean_ranks = counts.cumsum() - (counts - 1) / 2
        ranks[mask, j] = mean_ranks[index] / mask.sum()
    return ranks


def prepare(config: FrozenRankingConfig, root: Path) -> dict[str, SplitEvidence]:
    """Bind verified features and TRAIN-only fits to the selected prediction tasks.

    Without `subset` this covers all three splits and 50 Hallmarks. A subset keeps the full
    readout and only drops unselected Hallmark columns, which are ranked independently.
    """
    manifest_path = config.training_manifest.resolve(root)
    manifest = _TrainingManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
    if manifest.test_outcomes_read:
        raise ValueError("training manifest must declare a TRAIN-only fit")
    if set(manifest.splits) != {split[-1] for split in config.splits}:
        if config.subset is None:
            raise ValueError("training manifest must bind exactly splits 1, 2 and 3")
        raise ValueError("training manifest must bind exactly the configured splits")
    source = config.evidence.resolve(root, manifest_digest=manifest.source_sha256)
    splits = {}
    with np.load(source, allow_pickle=False) as archive:
        genes = {
            gene: i for i, gene in enumerate(_ids(archive["genes"].tolist(), "evidence bank genes"))
        }
        for split in config.selected_splits:
            settings = config.splits[split]
            binding = manifest.splits[split[-1]]
            if binding.split != int(split[-1]) or settings.mapper.sha256 not in (
                None,
                binding.heads_sha256,
            ):
                raise ValueError(f"{split} STATE mapper does not match the TRAIN-only manifest")
            membership = load_contract(
                binding.split_manifest.resolve(manifest_path.parent), PerturbHDSplitManifest
            )
            if (
                membership.dataset_id != config.dataset
                or membership.seed != binding.split
                or membership.evidence_source != config.membership_source
            ):
                raise ValueError(
                    f"{split} needs the {config.membership_source} split manifest for "
                    f"{config.dataset}"
                )
            ids, hallmarks = load_candidate_axes(settings, root, split)
            if set(ids) != set(membership.test_perturbations):
                raise ValueError(
                    f"{split} candidate index does not match {config.membership_source} "
                    "TEST membership"
                )
            train_ids = {
                member.perturbation for member in membership.members if member.split == "train"
            }
            positions = [genes[gene] for gene in ids]
            path = settings.mapper.resolve(root, manifest_digest=binding.heads_sha256)
            with np.load(path, allow_pickle=False) as mapper:
                if _ids(mapper["hallmarks"].tolist(), "mapper hallmarks") != hallmarks:
                    raise ValueError(f"{split} mapper Hallmark axis differs from the task index")
                state = _readout(
                    archive, mapper, "state", positions, len(genes), len(hallmarks), train_ids
                )
                database = (
                    _readout(
                        archive,
                        mapper,
                        "database",
                        positions,
                        len(genes),
                        len(hallmarks),
                        train_ids,
                    )
                    if settings.database_weight
                    else None
                )
            selected = config.select_hallmarks(split, hallmarks)
            if selected != hallmarks:
                columns = [hallmarks.index(item) for item in selected]
                state = state[:, columns]
                database = None if database is None else database[:, columns]
            splits[split] = SplitEvidence(
                split, ids, selected, state, database, settings.database_weight
            )
    return splits
