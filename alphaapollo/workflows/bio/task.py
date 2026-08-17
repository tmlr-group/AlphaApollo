"""Compatibility facade for the superseded task presets."""

from alphaapollo.workflows.bio.legacy.task import (
    MODES,
    PRESETS,
    Task,
    make_task,
    perturbations,
    to_pert_value,
)

__all__ = ["MODES", "PRESETS", "Task", "make_task", "perturbations", "to_pert_value"]
