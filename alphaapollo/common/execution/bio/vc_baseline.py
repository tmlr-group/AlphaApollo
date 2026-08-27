"""Deterministic ranking from calibrated Virtual Cell effects alone."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from types import MappingProxyType

from alphaapollo.common.grader.bio.models import EvaluationKey, RankingRow, RankingSubmission

VC_BASELINE_REVISION = "apollo-bio-vc-ridge-v1"


@dataclass(frozen=True, slots=True)
class VCBaselineRanking:
    """A complete label-free ranking produced from VC-predicted mean differences."""

    ranking: tuple[str, ...]
    scores: Mapping[str, float]
    method_revision: str = VC_BASELINE_REVISION

    def __post_init__(self) -> None:
        ranking = tuple(self.ranking)
        scores = dict(self.scores)
        if not ranking or any(
            not isinstance(candidate, str) or not candidate for candidate in ranking
        ):
            raise ValueError("ranking candidates must be non-empty strings")
        if len(set(ranking)) != len(ranking) or set(ranking) != set(scores):
            raise ValueError("scores must cover every ranked candidate exactly once")
        for candidate, score in scores.items():
            if (
                not isinstance(candidate, str)
                or not candidate
                or isinstance(score, bool)
                or not isinstance(score, (int, float))
                or not math.isfinite(score)
            ):
                raise ValueError("VC baseline scores must be finite numbers by candidate")
        if not isinstance(self.method_revision, str) or not self.method_revision:
            raise ValueError("method_revision must be a non-empty string")
        object.__setattr__(self, "ranking", ranking)
        object.__setattr__(
            self,
            "scores",
            MappingProxyType({candidate: float(scores[candidate]) for candidate in ranking}),
        )

    def to_submission(self, phenotype: str) -> RankingSubmission:
        """Create a complete evaluator submission without reading protected labels."""

        if not isinstance(phenotype, str) or not phenotype:
            raise ValueError("phenotype must be a non-empty string")
        index = tuple(EvaluationKey(candidate, phenotype) for candidate in self.ranking)
        rows = tuple(
            RankingRow(candidate, phenotype, self.scores[candidate]) for candidate in self.ranking
        )
        return RankingSubmission.validate(rows, index)


def rank_vc_effects(candidates: Iterable[str], effects: Mapping[str, float]) -> VCBaselineRanking:
    """Rank candidates by calibrated predicted mean difference, largest first."""

    frozen_candidates = tuple(candidates)
    if not frozen_candidates:
        raise ValueError("VC baseline requires at least one candidate")
    if any(not isinstance(candidate, str) or not candidate for candidate in frozen_candidates):
        raise ValueError("candidates must be non-empty strings")
    if len(set(frozen_candidates)) != len(frozen_candidates):
        raise ValueError("candidates must not contain duplicates")
    normalized = dict(effects)
    if set(normalized) != set(frozen_candidates):
        raise ValueError("VC effects must exactly cover the frozen candidates")
    for candidate, score in normalized.items():
        if (
            isinstance(score, bool)
            or not isinstance(score, (int, float))
            or not math.isfinite(score)
        ):
            raise ValueError(f"VC effect for {candidate!r} must be a finite number")
    scores = {candidate: float(normalized[candidate]) for candidate in frozen_candidates}
    ranking = tuple(
        sorted(frozen_candidates, key=lambda candidate: (-scores[candidate], candidate))
    )
    return VCBaselineRanking(ranking=ranking, scores=scores)


__all__ = ["VC_BASELINE_REVISION", "VCBaselineRanking", "rank_vc_effects"]
