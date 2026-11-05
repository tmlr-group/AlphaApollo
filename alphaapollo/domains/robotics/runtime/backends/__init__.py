"""Lazy backend facade; benchmark policies load only when selected."""

from importlib import import_module

_EXPORTS = {
    "FakeBackend": "alphaapollo.domains.robotics.runtime.backends.fake",
    "LiberoBackend": "alphaapollo.domains.robotics.runtime.backends.libero",
    "LiberoConformanceError": "alphaapollo.domains.robotics.runtime.backends.libero",
    "validate_libero_task": "alphaapollo.domains.robotics.runtime.backends.libero",
    "EpisodeRecorder": "alphaapollo.domains.robotics.runtime.backends.recording",
    "HttpRobotRpcTransport": "alphaapollo.domains.robotics.runtime.backends.remote",
    "RemoteBackend": "alphaapollo.domains.robotics.runtime.backends.remote",
    "RobotRpcError": "alphaapollo.domains.robotics.runtime.backends.remote",
    "RobotRpcTransport": "alphaapollo.domains.robotics.runtime.backends.remote",
    "RoboCasaBackend": "alphaapollo.domains.robotics.runtime.backends.robocasa",
    "validate_robocasa_task": "alphaapollo.domains.robotics.runtime.backends.robocasa",
    "RoboDojoBackend": "alphaapollo.domains.robotics.runtime.backends.robodojo",
    "validate_robodojo_task": "alphaapollo.domains.robotics.runtime.backends.robodojo",
    "VLABenchBackend": "alphaapollo.domains.robotics.runtime.backends.vlabench",
    "validate_vlabench_task": "alphaapollo.domains.robotics.runtime.backends.vlabench",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name):
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(name)
    return getattr(import_module(module), name)
