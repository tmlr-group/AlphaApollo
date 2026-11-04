"""Lazy backend facade; benchmark policies load only when selected."""

from importlib import import_module

_EXPORTS = {
    "FakeBackend": "alphaapollo.common.execution.robotics.backends.fake",
    "LiberoBackend": "alphaapollo.common.execution.robotics.backends.libero",
    "LiberoConformanceError": "alphaapollo.common.execution.robotics.backends.libero",
    "validate_libero_task": "alphaapollo.common.execution.robotics.backends.libero",
    "EpisodeRecorder": "alphaapollo.common.execution.robotics.backends.recording",
    "HttpRobotRpcTransport": "alphaapollo.common.execution.robotics.backends.remote",
    "RemoteBackend": "alphaapollo.common.execution.robotics.backends.remote",
    "RobotRpcError": "alphaapollo.common.execution.robotics.backends.remote",
    "RobotRpcTransport": "alphaapollo.common.execution.robotics.backends.remote",
    "RoboCasaBackend": "alphaapollo.common.execution.robotics.backends.robocasa",
    "validate_robocasa_task": "alphaapollo.common.execution.robotics.backends.robocasa",
    "RoboDojoBackend": "alphaapollo.common.execution.robotics.backends.robodojo",
    "validate_robodojo_task": "alphaapollo.common.execution.robotics.backends.robodojo",
    "VLABenchBackend": "alphaapollo.common.execution.robotics.backends.vlabench",
    "validate_vlabench_task": "alphaapollo.common.execution.robotics.backends.vlabench",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name):
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(name)
    return getattr(import_module(module), name)
