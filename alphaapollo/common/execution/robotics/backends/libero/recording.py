# Copyright 2026 TMLR Group
# Licensed under the Apache License, Version 2.0.

"""LIBERO trace/video projection over the shared EpisodeRecorder.

The adapter supplies the measured episode status explicitly. Recording owns
neither the simulator nor episode state; reset uses record_step directly so
setup errors remain visible, while policy steps use record_step_safely.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from alphaapollo.common.execution.robotics.backends.libero.observation import upright_video_frame
from alphaapollo.common.execution.robotics.backends.recording import EpisodeRecorder
from alphaapollo.common.execution.robotics.schemas import RobotEpisodeStatus
from alphaapollo.common.execution.robotics.schemas import simulator_json_value as json_value


def record_step(
    recorder: EpisodeRecorder | None,
    raw: Any,
    *,
    status: RobotEpisodeStatus,
    action: Sequence[float] | None,
    reward: float | None,
) -> None:
    if recorder is None or not recorder.active:
        return
    proprio = (
        {
            key: json_value(raw[key], path=f"$.record.{key}")
            for key in (
                "robot0_joint_pos",
                "robot0_gripper_qpos",
                "robot0_eef_pos",
                "robot0_eef_quat",
            )
            if isinstance(raw, Mapping) and key in raw
        }
        if isinstance(raw, Mapping)
        else None
    )
    image = raw.get("agentview_image") if isinstance(raw, Mapping) else None
    frame = None if image is None else upright_video_frame(image)
    recorder.record_step(
        step=status.episode_steps_used,
        action=action,
        reward=reward,
        terminated=status.terminated,
        truncated=status.truncated,
        success=status.success,
        proprio=proprio,
        frame=frame,
    )


def record_step_safely(
    recorder: EpisodeRecorder | None,
    raw: Any,
    *,
    status: RobotEpisodeStatus,
    action: Sequence[float] | None,
    reward: float | None,
) -> None:
    try:
        record_step(recorder, raw, status=status, action=action, reward=reward)
    except Exception as exc:
        assert recorder is not None
        recorder.abort(reason="recording_failed", error=exc)


__all__ = ["record_step", "record_step_safely"]
