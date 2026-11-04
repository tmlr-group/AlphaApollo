"""Episode capture, read-back, and persistence."""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS = {
    "EpisodeRecorder": "alphaapollo.records.trajectory.recorder",
    "EpisodeResult": "alphaapollo.records.trajectory.episode",
    "EpisodeTurn": "alphaapollo.records.trajectory.episode",
    "EnvironmentCapture": "alphaapollo.records.trajectory.recorder",
    "EnvironmentCaptureKind": "alphaapollo.records.trajectory.recorder",
    "EnvironmentCaptureRecord": "alphaapollo.records.trajectory.recorder",
    "EnvironmentEventKind": "alphaapollo.records.trajectory.recorder",
    "EnvironmentEventSink": "alphaapollo.records.trajectory.recorder",
    "EnvironmentReplayStep": "alphaapollo.records.trajectory.recorder",
    "EnvironmentTrajectoryError": "alphaapollo.records.trajectory.recorder",
    "EnvironmentTrajectoryReader": "alphaapollo.records.trajectory.recorder",
    "EnvironmentTrajectoryView": "alphaapollo.records.trajectory.recorder",
    "NullEnvironmentEventSink": "alphaapollo.records.trajectory.recorder",
    "RecordedEnvironmentEvent": "alphaapollo.records.trajectory.recorder",
    "RecordingEnvironmentEventSink": "alphaapollo.records.trajectory.recorder",
    "SensitiveEnvironmentInputError": "alphaapollo.records.trajectory.recorder",
    "TRAJECTORY_EVENT_SCHEMA_VERSION": "alphaapollo.records.trajectory.schemas",
    "TRAJECTORY_SCHEMA_VERSION": "alphaapollo.records.trajectory.schemas",
    "TrajectoryCaptureReader": "alphaapollo.records.trajectory.recorder",
    "TrajectoryCaptureStore": "alphaapollo.records.trajectory.recorder",
    "TrajectoryEnvironmentEventSink": "alphaapollo.records.trajectory.recorder",
    "TrajectoryEvent": "alphaapollo.records.trajectory.schemas",
    "TrajectoryEventType": "alphaapollo.records.trajectory.schemas",
    "TrajectoryQuery": "alphaapollo.records.trajectory.episode",
    "TrajectoryRef": "alphaapollo.records.trajectory.schemas",
    "TrajectoryReader": "alphaapollo.records.trajectory.episode",
    "TrajectorySink": "alphaapollo.records.trajectory.episode",
    "TrajectoryStore": "alphaapollo.records.trajectory.store",
    "TrajectoryStoreError": "alphaapollo.records.trajectory.store",
    "build_capture_envelope": "alphaapollo.records.trajectory.recorder",
    "ensure_safe_environment_input": "alphaapollo.records.trajectory.recorder",
    "sanitize_capture_value": "alphaapollo.records.trajectory.recorder",
}


def __getattr__(name: str) -> Any:
    module_name = _EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module_name), name)
    globals()[name] = value
    return value


__all__ = list(_EXPORTS)
