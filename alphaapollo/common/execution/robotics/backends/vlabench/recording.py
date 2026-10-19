# Copyright 2026 TMLR Group
# Licensed under the Apache License, Version 2.0.

"""VLABench trace/video projection; reset setup fails loudly, step failures are isolated."""

from alphaapollo.common.execution.robotics.backends.recording import EpisodeRecorder
from alphaapollo.common.execution.robotics.schemas import RobotEpisodeStatus, simulator_json_value


def record_step(recorder: EpisodeRecorder | None, raw, status: RobotEpisodeStatus, action=None):
    if recorder is None or not recorder.active:
        return
    import numpy as np

    rgb = raw["rgb"]
    recorder.record_step(
        step=status.episode_steps_used,
        action=action,
        reward=float(status.success is True),
        terminated=status.terminated,
        truncated=status.truncated,
        success=status.success,
        proprio={"ee_state": simulator_json_value(raw["ee_state"], path="ee_state")},
        frame=np.vstack((np.hstack(rgb[:2]), np.hstack(rgb[2:]))),
    )
    if status.done:
        recorder.finish(reason=status.termination_reason or "terminal")


def record_step_safely(
    recorder: EpisodeRecorder | None, raw, status: RobotEpisodeStatus, action=None
):
    try:
        record_step(recorder, raw, status, action)
    except Exception as exc:
        assert recorder is not None
        recorder.abort(reason="recording_failed", error=exc)
