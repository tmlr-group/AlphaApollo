# Copyright 2026 TMLR Group
# Licensed under the Apache License, Version 2.0.

"""Project public camera roles and proprioception; no simulator lifecycle state."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from alphaapollo.common.execution.robotics.backends.imaging import encode_png
from alphaapollo.common.execution.robotics.protocol import RobotEvidenceError
from alphaapollo.common.execution.robotics.schemas import RobotObservation
from alphaapollo.common.execution.workspace import ArtifactStore

CAMERAS = ("right", "front", "wrist")
ROLES = ("auxiliary_camera", "fixed_camera", "wrist_camera")


def convert(raw: dict[str, Any], *, store: ArtifactStore, steps: int) -> RobotObservation:
    import numpy as np

    rgb = np.asarray(raw.get("rgb"))
    ee = np.asarray(raw.get("ee_state"), dtype=np.float64)
    if rgb.shape != (4, 480, 480, 3) or rgb.dtype != np.uint8:
        raise RobotEvidenceError("VLABench RGB must be four 480x480 uint8 images")
    if ee.shape != (8,) or not np.isfinite(ee).all() or abs(np.linalg.norm(ee[3:7]) - 1) > 1e-6:
        raise RobotEvidenceError(
            "VLABench ee_state requires finite position, unit wxyz quaternion and gripper"
        )
    if ee[7] not in (0.0, 1.0):
        raise RobotEvidenceError("VLABench gripper state must be a binary closed-state signal")
    instruction = raw.get("instruction")
    if not isinstance(instruction, str) or not instruction.strip():
        raise RobotEvidenceError("VLABench observation has no live instruction")
    # The reference policy consumes these three views. Four-view recordings
    # retain the unused left camera without introducing ambiguous auxiliaries.
    refs = tuple(
        store.ref(
            store.put(encode_png(rgb[index]), type_="image/png", created_by="vlabench-backend")
        )
        for index in (0, 2, 3)
    )
    return RobotObservation(
        state={
            "instruction": instruction,
            "proprio": {
                "eef_pos": ee[:3].tolist(),
                "eef_quat": ee[[4, 5, 6, 3]].tolist(),
                # Pinned Franka calls this get_ee_open_state, but returns True
                # when both finger positions are below 0.035 m. Preserve that
                # closed-state bit for the trained policy; it is not a length.
                "gripper_closed": bool(ee[7]),
            },
        },
        artifact_refs=refs,
        timestamp=datetime.now(timezone.utc).isoformat(),
        backend_metadata={
            "backend": "vlabench",
            "steps_used": steps,
            "artifact_roles": dict(zip(ROLES, (ref.id for ref in refs), strict=True)),
            "environment": {
                "image_orientation": "upright",
                "cameras": {
                    role: {"name": name, "height": 480, "width": 480}
                    for role, name in zip(ROLES, CAMERAS, strict=True)
                },
            },
        },
    )
