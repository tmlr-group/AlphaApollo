"""Generic OptimizeAnything frontend with AlphaHebe-owned trial authority."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from math import isfinite
from typing import Any

TextCandidate = str | Mapping[str, str]
CandidateEvaluator = Callable[[TextCandidate], tuple[float, Mapping[str, Any]]]


@dataclass(frozen=True, slots=True)
class OptimizeAnythingRequest:
    """One text artifact, evaluator, and explicitly selected search engine."""

    seed_candidate: TextCandidate
    objective: str
    engine: str
    max_evals: int
    background: str = ""
    engine_config: Mapping[str, Any] = field(default_factory=dict)
    run_dir: str | None = None

    def __post_init__(self) -> None:
        for name in ("objective", "engine"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        _validate_candidate(self.seed_candidate, field_name="seed_candidate")
        if isinstance(self.max_evals, bool) or not isinstance(self.max_evals, int):
            raise TypeError("max_evals must be an integer")
        if self.max_evals < 1:
            raise ValueError("max_evals must be positive")
        if not isinstance(self.background, str):
            raise TypeError("background must be a string")
        if not isinstance(self.engine_config, Mapping):
            raise TypeError("engine_config must be a mapping")
        if self.run_dir is not None and not isinstance(self.run_dir, str):
            raise TypeError("run_dir must be a string or None")
        if isinstance(self.run_dir, str) and not self.run_dir.strip():
            raise ValueError("run_dir must not be empty")


@dataclass(frozen=True, slots=True)
class OptimizeAnythingResult:
    """Method-local best candidate returned to AlphaHebe as a proposal."""

    candidate: TextCandidate
    score: float
    frontend: str
    engine: str
    metadata: Mapping[str, Any] = field(default_factory=dict)


def optimize_anything(
    request: OptimizeAnythingRequest,
    *,
    evaluate_trial: CandidateEvaluator,
) -> OptimizeAnythingResult:
    """Run one upstream engine while delegating every evaluation to AlphaHebe.

    ``evaluate_trial`` is expected to be the controller's metered evaluator. The
    upstream ``max_evals`` value mirrors that allocation; it is not a second
    source of authority and the returned best remains only a proposal.
    """

    if not isinstance(request, OptimizeAnythingRequest):
        raise TypeError("request must be an OptimizeAnythingRequest")
    if not callable(evaluate_trial):
        raise TypeError("evaluate_trial must be callable")

    try:
        from gepa.optimize_anything import (
            OptimizeAnythingConfig,
        )
        from gepa.optimize_anything import (
            optimize_anything as upstream_optimize,
        )
    except (ImportError, AttributeError) as exc:
        raise ImportError(
            "OptimizeAnything requires a GEPA build with the public multi-engine "
            "OptimizeAnythingConfig API; install '.[alphahebe-optimize-anything]'"
        ) from exc

    config = OptimizeAnythingConfig(
        engine=request.engine,
        max_evals=request.max_evals,
        engine_config=dict(request.engine_config),
        run_dir=request.run_dir,
    )
    result = upstream_optimize(
        request.seed_candidate,
        evaluator=evaluate_trial,
        objective=request.objective,
        background=request.background,
        config=config,
    )
    candidate = result.best_candidate
    _validate_candidate(candidate, field_name="result.best_candidate")
    score = result.best_score
    if isinstance(score, bool) or not isinstance(score, (int, float)):
        raise TypeError("OptimizeAnything engine returned a non-numeric score")
    if not isfinite(score):
        raise ValueError("OptimizeAnything engine returned a non-finite score")
    metadata = getattr(result, "metadata", {}) or {}
    if not isinstance(metadata, Mapping):
        raise TypeError("OptimizeAnything engine returned non-mapping metadata")
    return OptimizeAnythingResult(
        candidate=candidate,
        score=float(score),
        frontend="optimize_anything",
        engine=request.engine,
        metadata=dict(metadata),
    )


def _validate_candidate(candidate: object, *, field_name: str) -> None:
    if isinstance(candidate, str):
        if not candidate.strip():
            raise ValueError(f"{field_name} must not be empty")
        return
    if not isinstance(candidate, Mapping):
        raise TypeError(f"{field_name} must be text or a mapping of text components")
    if not candidate:
        raise ValueError(f"{field_name} must not be empty")
    for key, value in candidate.items():
        if not isinstance(key, str) or not key.strip():
            raise ValueError(f"{field_name} contains an empty component name")
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{field_name}[{key!r}] must be non-empty text")


__all__ = [
    "CandidateEvaluator",
    "OptimizeAnythingRequest",
    "OptimizeAnythingResult",
    "TextCandidate",
    "optimize_anything",
]
