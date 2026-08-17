"""Superseded single-candidate response-scoring prototype.

This package is retained only for the original Apollo-Bio scripts and tests.
New discovery work must use ``TaskPackage``, scientific tools, ranking
evolution, and protected evaluation from the parent package.
"""

from alphaapollo.workflows.bio.legacy.loop import (
    external_proposer,
    random_proposer,
    render_context,
    run_loop,
)
from alphaapollo.workflows.bio.legacy.score import score
from alphaapollo.workflows.bio.legacy.task import (
    MODES,
    PRESETS,
    Task,
    make_task,
    to_pert_value,
)
from alphaapollo.workflows.bio.legacy.vc import (
    Prediction,
    fake_predict,
    released_predict,
    state_predict,
)

__all__ = [
    "MODES",
    "PRESETS",
    "Prediction",
    "Task",
    "external_proposer",
    "fake_predict",
    "make_task",
    "random_proposer",
    "released_predict",
    "render_context",
    "run_loop",
    "score",
    "state_predict",
    "to_pert_value",
]
