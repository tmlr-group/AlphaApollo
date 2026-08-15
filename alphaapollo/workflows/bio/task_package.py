"""Frozen, label-free task contracts for Apollo-Bio discovery runs."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable
from dataclasses import dataclass


@dataclass(frozen=True, slots=True, order=True)
class CandidateKey:
    """One public row in the benchmark evaluation index."""

    pert: str
    pheno: str

    def __post_init__(self) -> None:
        for field_name in ("pert", "pheno"):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field_name} must be a non-empty string")

    def to_dict(self) -> dict[str, str]:
        return {"pert": self.pert, "pheno": self.pheno}


@dataclass(frozen=True, slots=True)
class TaskPackage:
    """Everything an Agent may know about a selected benchmark task.

    Hidden hit labels and measured perturbation responses deliberately have no
    field here.  They belong to the evaluator-only sandbox input.
    """

    task_id: str
    upstream_revision: str
    split: str
    evaluation_index: tuple[CandidateKey, ...]
    evaluator_digest: str
    state_checkpoint_revision: str
    datasets: tuple[str, ...] = ()
    budget_fraction: float = 0.05
    fdr_target: float = 0.20

    def __post_init__(self) -> None:
        for field_name in (
            "task_id",
            "upstream_revision",
            "split",
            "evaluator_digest",
            "state_checkpoint_revision",
        ):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field_name} must be a non-empty string")
        index = tuple(self.evaluation_index)
        if not index:
            raise ValueError("evaluation_index must not be empty")
        if any(not isinstance(item, CandidateKey) for item in index):
            raise TypeError("evaluation_index must contain CandidateKey values")
        if len(set(index)) != len(index):
            raise ValueError("evaluation_index contains duplicate (pert, pheno) rows")
        object.__setattr__(self, "evaluation_index", index)
        datasets = tuple(self.datasets)
        if any(not isinstance(item, str) or not item.strip() for item in datasets):
            raise ValueError("datasets must contain non-empty strings")
        if len(set(datasets)) != len(datasets):
            raise ValueError("datasets must not contain duplicates")
        object.__setattr__(self, "datasets", datasets)
        for field_name in ("budget_fraction", "fdr_target"):
            value = getattr(self, field_name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or not 0 < float(value) <= 1
            ):
                raise ValueError(f"{field_name} must be in (0, 1]")

    def manifest(self) -> dict[str, object]:
        return {
            "schema_version": 1,
            "task_id": self.task_id,
            "upstream_revision": self.upstream_revision,
            "split": self.split,
            "evaluation_index": [item.to_dict() for item in self.evaluation_index],
            "evaluator_digest": self.evaluator_digest,
            "state_checkpoint_revision": self.state_checkpoint_revision,
            "datasets": list(self.datasets),
            "budget_fraction": float(self.budget_fraction),
            "fdr_target": float(self.fdr_target),
        }

    @property
    def digest(self) -> str:
        payload = json.dumps(
            self.manifest(), sort_keys=True, separators=(",", ":"), ensure_ascii=True
        ).encode()
        return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True, slots=True)
class StateCompatibilityReport:
    """Compatibility result for one already-selected task/checkpoint pair."""

    task_package_digest: str
    checkpoint_revision: str
    missing_perturbations: tuple[str, ...]
    unused_checkpoint_perturbations: tuple[str, ...]

    @property
    def compatible(self) -> bool:
        return not self.missing_perturbations

    def require_compatible(self) -> None:
        if self.compatible:
            return
        preview = ", ".join(self.missing_perturbations[:5])
        suffix = "..." if len(self.missing_perturbations) > 5 else ""
        raise ValueError(
            f"STATE checkpoint does not cover the frozen evaluation index: {preview}{suffix}"
        )


def check_state_compatibility(
    package: TaskPackage,
    supported_perturbations: Iterable[str],
    *,
    checkpoint_revision: str,
) -> StateCompatibilityReport:
    """Compare without filtering either the benchmark or checkpoint vocabulary."""

    if not isinstance(package, TaskPackage):
        raise TypeError("package must be a TaskPackage")
    if not isinstance(checkpoint_revision, str) or not checkpoint_revision.strip():
        raise ValueError("checkpoint_revision must be a non-empty string")
    supported = frozenset(supported_perturbations)
    if any(not isinstance(item, str) or not item.strip() for item in supported):
        raise ValueError("supported_perturbations must contain non-empty strings")
    required = frozenset(item.pert for item in package.evaluation_index)
    return StateCompatibilityReport(
        task_package_digest=package.digest,
        checkpoint_revision=checkpoint_revision,
        missing_perturbations=tuple(sorted(required - supported)),
        unused_checkpoint_perturbations=tuple(sorted(supported - required)),
    )


__all__ = [
    "CandidateKey",
    "StateCompatibilityReport",
    "TaskPackage",
    "check_state_compatibility",
]
