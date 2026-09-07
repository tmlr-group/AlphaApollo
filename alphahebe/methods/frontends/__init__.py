"""Artifact-to-text frontends that delegate search to a selected engine."""

from alphahebe.methods.frontends.optimize_anything import (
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
