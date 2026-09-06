"""Artifact-neutral contracts for bounded search trials."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, TypeVar

from alphahebe.evidence import SearchTrialFeedback

CandidateT = TypeVar("CandidateT")


@dataclass(frozen=True, slots=True)
class TrialBudget:
    """Maximum complete artifact trials available to one method call."""

    max_trials: int

    def __post_init__(self) -> None:
        if isinstance(self.max_trials, bool) or not isinstance(self.max_trials, int):
            raise TypeError("max_trials must be an integer")
        if self.max_trials < 0:
            raise ValueError("max_trials must be non-negative")


class SearchTrialRunner(Protocol[CandidateT]):
    """Run bounded intermediate trials and expose only search feedback."""

    @property
    def trials_used(self) -> int: ...

    def run(self, candidate: CandidateT, *, candidate_id: str) -> SearchTrialFeedback: ...


__all__ = ["SearchTrialRunner", "TrialBudget"]
