"""Project verified source evidence onto the official complete candidate axes."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import SPLITS, FrozenRankingConfig

SOURCE_FIELDS = {
    "state": ("state_features", "state_available"),
    "database": ("database_features", "database_available"),
}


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


def _ids(values, size: int | None = None) -> tuple[str, ...]:
    ids = tuple(values)
    if (
        (size is not None and len(ids) != size)
        or not all(isinstance(item, str) and item for item in ids)
        or len(ids) != len(set(ids))
        or not ids
    ):
        raise ValueError("invalid or incomplete benchmark axis")
    return ids


def _readout(archive, mapper, source: str, positions: list[int], columns: int) -> np.ndarray:
    feature_key, mask_key = SOURCE_FIELDS[source]
    features = archive[feature_key][positions]
    mask = archive[mask_key][positions]
    coefficients, intercept = mapper[f"{source}_coefficients"], mapper[f"{source}_intercept"]
    if (
        features.ndim != 2
        or mask.shape != (len(positions),)
        or mask.dtype.kind != "b"
        or coefficients.shape != (columns, features.shape[1])
        or intercept.shape != (columns,)
        or not mask.any()
    ):
        raise ValueError(f"invalid {source} feature, mask or mapper shape")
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
    """Load the same feature bank once. Evo2 feature arrays stay unopened."""
    splits = {}
    manifest = json.loads(config.training_manifest.resolve(root).read_text())
    if manifest["test_outcomes_read"] is not False:
        raise ValueError("training manifest must declare a TRAIN-only fit")
    source_digest = manifest["source_sha256"]
    if not isinstance(source_digest, str):
        raise ValueError("TRAIN manifest must provide the evidence bank SHA-256")
    source = config.evidence.resolve(root, manifest_digest=source_digest)
    with np.load(source, allow_pickle=False) as archive:
        genes = {gene: i for i, gene in enumerate(_ids(archive["genes"].tolist()))}
        for split in SPLITS:
            settings = config.splits[split]
            binding = manifest["splits"][split[-1]]
            mapper_digest = binding["heads_sha256"]
            if (
                binding["split"] != int(split[-1])
                or not isinstance(mapper_digest, str)
                or settings.mapper.sha256 not in (None, mapper_digest)
            ):
                raise ValueError(f"{split} STATE mapper does not match the TRAIN-only manifest")
            packet = json.loads(settings.candidate_index.resolve(root).read_text())
            if packet["split"] != int(split[-1]):
                raise ValueError(f"{split} candidate index belongs to a different split")
            ids = _ids(packet["candidate_ids"], 502)
            hallmarks = tuple(sorted(_ids(packet["hallmarks"], 50)))
            if not all(re.fullmatch(r"HALLMARK_[A-Z0-9_]+", item) for item in hallmarks):
                raise ValueError(f"{split} contains an invalid Hallmark identifier")
            positions = [genes[gene] for gene in ids]
            path = settings.mapper.resolve(root, manifest_digest=mapper_digest)
            with np.load(path, allow_pickle=False) as mapper:
                if tuple(mapper["hallmarks"]) != hallmarks:
                    raise ValueError(f"{split} mapper Hallmark axis differs from the task index")
                state = _readout(archive, mapper, "state", positions, len(hallmarks))
                database = (
                    _readout(archive, mapper, "database", positions, len(hallmarks))
                    if settings.database_weight
                    else None
                )
            splits[split] = SplitEvidence(
                split, ids, hallmarks, state, database, settings.database_weight
            )
    return splits
