# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Public Robotics planning API and single-run/ensemble execution routing.

Run composition and persistence live in :mod:`alphaapollo.workflows._robotics.run`.
The public entry validates the recipe before selecting either execution route.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from alphaapollo.workflows._robotics import run as run_module
from alphaapollo.workflows._robotics.readback import EpisodeReadback, read_episode
from alphaapollo.workflows._robotics.run import (
    build_robotics_episode_plan as build_robotics_episode_plan,
)
from alphaapollo.workflows.config import ConfigError, RunConfig, coerce_config
from alphaapollo.workflows.records import WorkflowInput
from alphaapollo.workflows.resources import validate_composition_config

__all__ = [
    "EpisodeReadback",
    "read_episode",
    "build_robotics_episode_plan",
    "run_robotics_evaluation",
]


def run_robotics_evaluation(
    config: RunConfig,
    *,
    inputs: Sequence[WorkflowInput] | None = None,
    workdir: str | Path | None = None,
    resume: bool | None = None,
) -> dict[str, Any]:
    """Compose one manifest-bound run and call the Reasoning evaluator."""

    normalized = coerce_config(config)
    if normalized.execution.mode != "robotics_evaluation":
        raise ConfigError("run_robotics_evaluation requires robotics_evaluation mode")

    validate_composition_config(normalized)
    if normalized.workflow is not None and normalized.workflow.ensemble is not None:
        from alphaapollo.workflows._robotics.ensemble import run_robotics_ensemble

        return run_robotics_ensemble(normalized, inputs=inputs, workdir=workdir, resume=resume)
    return run_module._run_robotics_evaluation_replica(
        normalized, inputs=inputs, workdir=workdir, resume=resume
    )
