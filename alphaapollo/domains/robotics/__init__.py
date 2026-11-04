"""Ordinary numeric robot scenes, independent of benchmark catalogs."""

from .workflow import MujocoRunResult, mujoco_identity, run_mujoco

__all__ = ["MujocoRunResult", "mujoco_identity", "run_mujoco"]
