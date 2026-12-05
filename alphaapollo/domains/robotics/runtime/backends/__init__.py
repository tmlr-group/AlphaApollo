"""Lazy backend facade; benchmark policies load only when selected."""

from importlib import import_module
from importlib.util import find_spec

_EXPORTS = {
    "FakeBackend": "alphaapollo.domains.robotics.runtime.backends.fake",
    "LiberoBackend": "alphaapollo.domains.robotics.runtime.backends.libero",
    "LiberoConformanceError": "alphaapollo.domains.robotics.runtime.backends.libero",
    "validate_libero_task": "alphaapollo.domains.robotics.runtime.backends.libero",
    "EpisodeRecorder": "alphacore.environments.robotics.recording",
    "HttpRobotRpcTransport": "alphacore.environments.robotics.remote",
    "RemoteBackend": "alphacore.environments.robotics.remote",
    "RobotRpcError": "alphacore.environments.robotics.remote",
    "RobotRpcTransport": "alphacore.environments.robotics.remote",
    "RoboCasaBackend": "alphaapollo.domains.robotics.runtime.backends.robocasa",
    "validate_robocasa_task": "alphaapollo.domains.robotics.runtime.backends.robocasa",
    "RoboDojoBackend": "alphaapollo.domains.robotics.runtime.backends.robodojo",
    "validate_robodojo_task": "alphaapollo.domains.robotics.runtime.backends.robodojo",
    "RoboPaintBackend": "alphaapollo.domains.robotics.runtime.backends.robopaint",
    "validate_robopaint_task": "alphaapollo.domains.robotics.runtime.backends.robopaint",
    "VLABenchBackend": "alphaapollo.domains.robotics.runtime.backends.vlabench",
    "validate_vlabench_task": "alphaapollo.domains.robotics.runtime.backends.vlabench",
}


def _module_available(module_name):
    try:
        return find_spec(module_name) is not None
    except ImportError:
        return False


def _public_names():
    """Exported names whose module is installed, computed on first use.

    A distribution may omit benchmark backends; ``from ... import *`` and
    ``dir()`` then list only what can be imported.
    """

    names = globals().get("__all__")
    if names is None:
        available = {module for module in set(_EXPORTS.values()) if _module_available(module)}
        names = [name for name in sorted(_EXPORTS) if _EXPORTS[name] in available]
        globals()["__all__"] = names
    return names


def __getattr__(name):
    if name == "__all__":
        return _public_names()
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(name)
    return getattr(import_module(module), name)
