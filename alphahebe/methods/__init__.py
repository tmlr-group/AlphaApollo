"""Shared method contracts, registry, and cross-artifact frontends."""

from alphahebe.methods.capabilities import OptimizerCapabilities
from alphahebe.methods.frontends import (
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
