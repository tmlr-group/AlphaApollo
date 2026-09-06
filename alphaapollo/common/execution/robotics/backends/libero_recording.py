"""Recording projection for the shared LIBERO backend.

The simulator lifecycle stays in :mod:`libero`; this module owns the optional
human-facing trace/video projection so recording failures cannot affect the
authoritative transition path.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

from alphaapollo.common.execution.robotics.orientation import (
    PlannerImageTransform,
    planner_image_transform,
)


def upright_video_frame(frame: Any, *, orientation: str) -> Any:
    import numpy as np

    array = np.asarray(frame)
    if array.ndim < 2:
        raise ValueError("a video frame must have at least two dimensions")
    transform = planner_image_transform(orientation)
    if transform is PlannerImageTransform.FLIP_TOP_BOTTOM:
        array = array[::-1]
    elif transform is PlannerImageTransform.FLIP_LEFT_RIGHT:
        array = array[:, ::-1]
    return np.ascontiguousarray(array)


def record_step(
    backend: Any,
    raw: Any,
    *,
    action: Sequence[float] | None,
    reward: float | None,
    to_json: Callable[..., Any],
) -> None:
    recorder = backend._recorder
    if recorder is None or not recorder.active:
        return
    proprio = None
    frame = None
    if isinstance(raw, Mapping):
        proprio = {
            key: to_json(raw[key], path=f"$.record.{key}")
            for key in backend._PROPRIO_KEYS
            if key in raw
        }
        image = raw.get("agentview_image")
        if (
            image is not None
            and getattr(image, "size", None) != 0
            and not (isinstance(image, Sequence) and not image)
        ):
            frame = upright_video_frame(image, orientation=backend._IMAGE_ORIENTATION)
    recorder.record_step(
        step=backend._steps_used,
        action=action,
        reward=reward,
        terminated=backend._terminated,
        truncated=backend._truncated,
        success=backend._success,
        proprio=proprio,
        frame=frame,
    )


def record_step_safely(
    backend: Any,
    raw: Any,
    *,
    action: Sequence[float] | None,
    reward: float | None,
    to_json: Callable[..., Any],
) -> None:
    """Keep optional recorder failures out of the authoritative transition."""

    recorder = backend._recorder
    if recorder is None or not recorder.active:
        return
    try:
        record_step(backend, raw, action=action, reward=reward, to_json=to_json)
    except Exception as exc:
        recorder.abort(reason="recording_failed", error=exc)
