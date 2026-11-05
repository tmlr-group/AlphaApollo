"""Lazy public robotics capabilities; importing a domain starts no workflow."""

from importlib import import_module

_EXPORTS = {
    "MujocoRunResult": "alphaapollo.domains.robotics.workflow",
    "PositionGoal": "alphaapollo.domains.robotics.workflow",
    "PositionGoalCheck": "alphaapollo.domains.robotics.workflow",
    "mujoco_identity": "alphaapollo.domains.robotics.workflow",
    "run_mujoco": "alphaapollo.domains.robotics.workflow",
}
__all__ = list(_EXPORTS)


def __getattr__(name):
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(name)
    value = getattr(import_module(module), name)
    globals()[name] = value
    return value
