"""Shared configuration boundary for the four stateful Math Verifiers."""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from alphaapollo.reasoning.verification import VerificationRequest

_SAFE_PROCESS_ENVIRONMENT = (
    "CONDA_PREFIX",
    "DYLD_LIBRARY_PATH",
    "LANG",
    "LC_ALL",
    "LD_LIBRARY_PATH",
    "PATH",
    "PYTHONPATH",
    "SYSTEMROOT",
    "TZ",
    "VIRTUAL_ENV",
)


@dataclass(frozen=True, slots=True)
class FeedbackVerifierConfig:
    """Resolved filesystem and execution settings supplied by ``type: custom``."""

    suite: Path
    workspace: Path
    algorithm_versions: Path
    round_budget: int
    timeout_s: float
    evidence_path: Path | None = None

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> FeedbackVerifierConfig:
        if not isinstance(value, Mapping):
            raise TypeError("Math Verifier config must be a mapping")
        raw = dict(value)
        allowed = {
            "suite",
            "workspace",
            "algorithm_versions",
            "round_budget",
            "timeout_s",
            "evidence_path",
        }
        unknown = sorted(set(raw) - allowed)
        if unknown:
            raise ValueError(f"Math Verifier config contains unknown keys: {unknown}")
        missing = sorted(
            {"suite", "workspace", "algorithm_versions", "round_budget", "timeout_s"} - set(raw)
        )
        if missing:
            raise ValueError(f"Math Verifier config is missing required keys: {missing}")
        round_budget = raw["round_budget"]
        if isinstance(round_budget, bool) or not isinstance(round_budget, int) or round_budget < 1:
            raise ValueError("Math Verifier round_budget must be a positive int")
        timeout_s = raw["timeout_s"]
        if (
            isinstance(timeout_s, bool)
            or not isinstance(timeout_s, (int, float))
            or not math.isfinite(timeout_s)
            or timeout_s <= 0
        ):
            raise ValueError("Math Verifier timeout_s must be finite and positive")
        evidence = raw.get("evidence_path")
        return cls(
            suite=_path(raw["suite"], "suite"),
            workspace=_path(raw["workspace"], "workspace"),
            algorithm_versions=_path(raw["algorithm_versions"], "algorithm_versions"),
            round_budget=round_budget,
            timeout_s=float(timeout_s),
            evidence_path=None if evidence is None else _path(evidence, "evidence_path"),
        )


def candidate_runtime_seconds(request: VerificationRequest) -> float:
    """Read the Runtime-owned wall time attached to the candidate being checked."""

    value = request.metadata.get("candidate_runtime_seconds", 0.0)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
        return 0.0
    return float(value)


def candidate_process_environment(workspace: Path) -> dict[str, str]:
    """Build a deterministic child environment without forwarding credentials."""

    environment = {key: os.environ[key] for key in _SAFE_PROCESS_ENVIRONMENT if key in os.environ}
    environment.update(
        PYTHONHASHSEED="0",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        PWD=str(workspace),
        TMPDIR=str(workspace),
    )
    return environment


def _path(value: object, name: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Math Verifier {name} must be a non-empty path string")
    return Path(value).resolve()
