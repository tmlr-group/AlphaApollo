"""Ordinary numeric robot scenes, independent of benchmark catalogs."""

from .workflow import (
    MujocoRunResult,
    PositionGoal,
    PositionGoalCheck,
    mujoco_identity,
    run_mujoco,
)

__all__ = ["MujocoRunResult", "PositionGoal", "PositionGoalCheck", "mujoco_identity", "run_mujoco"]
