"""Optimizer frontends shared across artifact kinds."""

from alphahebe.methods.capabilities import OptimizerCapabilities
from alphahebe.methods.optimize_anything import (
    OptimizeAnythingRequest,
    OptimizeAnythingResult,
    TextCandidate,
    optimize_anything,
)
from alphahebe.methods.registry import (
    OptimizerRegistry,
    OptimizerSpec,
    builtin_optimizer_specs,
)

__all__ = [
    "OptimizeAnythingRequest",
    "OptimizeAnythingResult",
    "OptimizerCapabilities",
    "OptimizerRegistry",
    "OptimizerSpec",
    "TextCandidate",
    "builtin_optimizer_specs",
    "optimize_anything",
]
