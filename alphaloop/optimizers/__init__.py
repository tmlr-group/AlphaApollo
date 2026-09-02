"""Optimizer frontends shared across artifact kinds."""

from alphaloop.optimizers.optimize_anything import (
    OptimizeAnythingRequest,
    OptimizeAnythingResult,
    TextCandidate,
    optimize_anything,
)

__all__ = [
    "OptimizeAnythingRequest",
    "OptimizeAnythingResult",
    "TextCandidate",
    "optimize_anything",
]
