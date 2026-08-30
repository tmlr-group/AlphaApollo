"""OpenEvolve-compatible circle-packing Environment."""

from alphaapollo.common.environment.circle_packing.environment import CirclePackingEnvironment
from alphaapollo.common.environment.circle_packing.evaluation import (
    CIRCLE_COUNT,
    CONSTRAINT_TOLERANCE,
    TARGET_SUM_RADII,
    PackingEvaluation,
    evaluate_packing,
)
from alphaapollo.common.environment.circle_packing.projection import project_program
from alphaapollo.common.environment.circle_packing.runner import (
    DEFAULT_CIRCLE_PACKING_IMAGE,
    DEFAULT_TIMEOUT_SECONDS,
    CandidateRun,
    CandidateRunner,
    SandboxedCandidateRunner,
)

__all__ = [
    "CIRCLE_COUNT",
    "CONSTRAINT_TOLERANCE",
    "DEFAULT_CIRCLE_PACKING_IMAGE",
    "DEFAULT_TIMEOUT_SECONDS",
    "TARGET_SUM_RADII",
    "CandidateRun",
    "CandidateRunner",
    "CirclePackingEnvironment",
    "PackingEvaluation",
    "SandboxedCandidateRunner",
    "evaluate_packing",
    "project_program",
]
