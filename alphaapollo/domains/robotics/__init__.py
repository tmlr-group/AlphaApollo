"""Lazy public robotics capabilities; importing a domain starts no workflow."""

from importlib import import_module

_EXPORTS = {
    "PositionGoal": "alphaapollo.domains.robotics.numeric",
    "PositionGoalCheck": "alphaapollo.domains.robotics.numeric",
    "mujoco_identity": "alphaapollo.domains.robotics.numeric",
}
__all__ = list(_EXPORTS)


def __getattr__(name):
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(name)
    value = getattr(import_module(module), name)
    globals()[name] = value
    return value
