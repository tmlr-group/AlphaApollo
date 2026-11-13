"""Absolute EEF pose geometry and conversion to a normalized OSC delta step."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np


def vector(value: Any, size: int, name: str) -> np.ndarray:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ValueError(f"{name} must be a finite numeric vector of length {size}")
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in value):
        raise ValueError(f"{name} must contain numbers, not booleans")
    result = np.asarray(value, dtype=float)
    if result.shape != (size,) or not np.isfinite(result).all():
        raise ValueError(f"{name} must be a finite numeric vector of length {size}")
    return result


def quaternion(value: Any) -> np.ndarray:
    result = vector(value, 4, "quaternion_xyzw")
    norm = float(np.linalg.norm(result))
    if abs(norm - 1.0) > 1e-3:
        raise ValueError("quaternion_xyzw must be a unit quaternion")
    return result / norm


def rotation_error(target: Any, current: Any) -> np.ndarray:
    """Shortest world-frame axis-angle of target * inverse(current), xyzw."""
    a, b = quaternion(target), quaternion(current)
    xyz = -a[3] * b[:3] + b[3] * a[:3] - np.cross(a[:3], b[:3])
    w = a[3] * b[3] + np.dot(a[:3], b[:3])
    if w < 0:
        xyz, w = -xyz, -w
    length = float(np.linalg.norm(xyz))
    return np.zeros(3) if length < 1e-12 else xyz / length * (2 * math.atan2(length, w))


def x5_orientation(approach, jaw):
    """Build the X5 link6 orientation from its +X approach and +Y jaw axes."""
    from scipy.spatial.transform import Rotation

    x = np.asarray(approach, dtype=float)
    y = np.asarray(jaw, dtype=float)
    if min(np.linalg.norm(x), np.linalg.norm(y)) < 1e-6:
        raise ValueError("approach and jaw directions must be non-zero")
    x = x / np.linalg.norm(x)
    y = y / np.linalg.norm(y)
    if abs(np.dot(x, y)) > 0.05:
        raise ValueError("approach and jaw directions must be perpendicular")
    y = y - x * np.dot(x, y)
    y /= np.linalg.norm(y)
    return Rotation.from_matrix(np.column_stack((x, y, np.cross(x, y)))).as_quat().tolist()


def local_to_world(displacement: Sequence[float], orientation: Sequence[float]) -> np.ndarray:
    """Rotate a local displacement into the axes of its measured pose frame."""
    q = quaternion(orientation)
    local = np.asarray(displacement, dtype=float)
    return local + 2 * np.cross(q[:3], np.cross(q[:3], local) + q[3] * local)


def rotate_quaternion(current: Sequence[float], rotation: Sequence[float]) -> list[float]:
    """Apply a world-frame axis-angle increment to an xyzw quaternion."""
    q = quaternion(current)
    angle = float(np.linalg.norm(rotation))
    xyz = np.asarray(rotation) * (math.sin(angle / 2) / angle) if angle else np.zeros(3)
    w = math.cos(angle / 2)
    result = np.concatenate(
        (w * q[:3] + q[3] * xyz + np.cross(xyz, q[:3]), [w * q[3] - np.dot(xyz, q[:3])])
    )
    return (result / np.linalg.norm(result)).tolist()


def _osc_parameters(
    controller: Any,
    *,
    goal_update_mode: str | None = None,
    base_orientation: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Read shared OSC scaling and frame constraints without mutating the controller."""
    # robosuite 1.4 exposes use_delta; composite OSC controllers expose
    # input_type and may express their delta in the moving robot-base frame.
    input_type = getattr(controller, "input_type", None)
    delta_enabled = (
        input_type == "delta" if input_type is not None else getattr(controller, "use_delta", False)
    )
    if controller.name != "OSC_POSE" or not delta_enabled:
        raise ValueError("control_arm requires a delta OSC_POSE controller")
    if getattr(controller, "impedance_mode", "fixed") != "fixed":
        raise ValueError("control_arm requires fixed OSC impedance")
    mode = goal_update_mode or getattr(controller, "_goal_update_mode", "achieved")
    if mode != "achieved":
        raise ValueError("control_arm requires OSC goals relative to the achieved pose")
    scale = np.asarray(controller.output_max, dtype=float)
    if (
        scale.shape != (6,)
        or not np.isfinite(scale).all()
        or (scale <= 0).any()
        or not np.allclose(controller.output_min, -scale)
        or not np.allclose(controller.input_min, -1)
        or not np.allclose(controller.input_max, 1)
    ):
        raise ValueError("control_arm requires symmetric OSC bounds and normalized [-1, 1] inputs")
    frame = getattr(controller, "input_ref_frame", "world")
    origin = np.eye(3)
    if frame == "base":
        origin = np.asarray(
            getattr(controller, "origin_ori", None)
            if base_orientation is None
            else base_orientation,
            dtype=float,
        )
        if (
            origin.shape != (3, 3)
            or not np.isfinite(origin).all()
            or not np.allclose(origin.T @ origin, np.eye(3), atol=1e-6)
            or not np.isclose(np.linalg.det(origin), 1, atol=1e-6)
        ):
            raise ValueError("control_arm requires a measured controller base orientation")
    elif frame != "world":
        raise ValueError(f"control_arm does not support OSC reference frame {frame!r}")
    return scale, origin


def osc_action_layout(controller: Any, *, goal_update_mode: str | None = None):
    """Describe the live OSC channel semantics after validating the native controller."""
    from alphacore.environments.robotics.schemas import RobotActionComponent, RobotActionLayout

    _osc_parameters(controller, goal_update_mode=goal_update_mode)
    if controller.control_dim != 6:
        raise ValueError("OSC action layout requires six fixed-impedance arm channels")
    frame = "robot_base" if getattr(controller, "input_ref_frame", "world") == "base" else "world"
    return RobotActionLayout(
        layout_id="native_osc_pose_7d.v1",
        action_kind="continuous",
        controller_type="osc_pose",
        control_mode="delta_achieved_goal",
        components=(
            RobotActionComponent(
                "position", 3, "delta_xyz", "normalized_command", frame, (-1.0, 1.0)
            ),
            RobotActionComponent(
                "rotation", 3, "axis_angle_delta", "normalized_command", frame, (-1.0, 1.0)
            ),
            RobotActionComponent(
                "gripper", 1, "binary_close_positive", "normalized_command", "gripper", (-1.0, 1.0)
            ),
        ),
        robot_ids=("primary",),
        end_effector_ids=("primary",),
    )


def osc_action(
    controller: Any,
    *,
    position: Any,
    quaternion_xyzw: Any,
    gripper_closed: bool,
    current_position: Any,
    current_quaternion: Any,
) -> list[float]:
    """Use the live controller's scaling; refuse incompatible controllers."""
    scale, origin = _osc_parameters(controller)
    if not isinstance(gripper_closed, bool):
        raise ValueError("gripper_closed must be a boolean")
    delta = origin.T @ (
        vector(position, 3, "position") - vector(current_position, 3, "current_position")
    )
    rotation = origin.T @ rotation_error(quaternion_xyzw, current_quaternion)
    return [
        *np.clip(np.concatenate((delta, rotation)) / scale, -1, 1).tolist(),
        1.0 if gripper_closed else -1.0,
    ]


def osc_target_preview(
    controller: Any,
    actions: Sequence[Sequence[float]],
    *,
    current_position: Any,
    current_quaternion: Any,
    current_base_quaternion: Any = None,
    goal_update_mode: str | None = None,
) -> dict[str, Any]:
    """Integrate nominal controller targets, assuming each preceding target is achieved.

    No simulator, controller-state update, kinematics, or success oracle is used.
    ``goal_update_mode`` is supplied only when a native composite action selects
    its next mode explicitly; it never changes the live controller.
    """
    if any(
        getattr(controller, name, None) is not None
        for name in ("position_limits", "orientation_limits")
    ):
        raise ValueError("OSC preview does not support additional controller pose limits")
    base_orientation = None
    if current_base_quaternion is not None:
        x, y, z, w = quaternion(current_base_quaternion)
        skew = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
        base_orientation = np.eye(3) + 2 * w * skew + 2 * skew @ skew
    scale, origin = _osc_parameters(
        controller, goal_update_mode=goal_update_mode, base_orientation=base_orientation
    )
    if not isinstance(actions, Sequence) or isinstance(actions, (str, bytes)):
        raise ValueError("OSC preview requires an action sequence")
    if not 1 <= len(actions) <= 50:
        raise ValueError("OSC preview requires 1..50 native actions")
    position = vector(current_position, 3, "current_position")
    orientation = quaternion(current_quaternion)
    steps = []
    for values in actions:
        native = vector(values, 7, "native action")
        if native[6] == 0:
            raise ValueError(
                "OSC preview cannot represent a neutral gripper command as open/closed"
            )
        delta = np.clip(native[:6], -1, 1) * scale
        position = position + origin @ delta[:3]
        rotation = origin @ delta[3:]
        angle = float(np.linalg.norm(rotation))
        xyz = rotation * (math.sin(angle / 2) / angle) if angle else np.zeros(3)
        w = math.cos(angle / 2)
        orientation = np.concatenate(
            (
                w * orientation[:3] + orientation[3] * xyz + np.cross(xyz, orientation[:3]),
                [w * orientation[3] - np.dot(xyz, orientation[:3])],
            )
        )
        orientation /= np.linalg.norm(orientation)
        steps.append(
            {
                "position": position.tolist(),
                "quaternion_xyzw": orientation.tolist(),
                "gripper_closed": bool(native[6] > 0),
            }
        )
    return {
        "kind": "controller_targets",
        "frame": "world",
        "steps": steps,
        "limitations": (
            "Nominal OSC controller targets assuming each previous target is achieved, "
            "using the current fixed robot-base frame. Not forward kinematics or a prediction "
            "of physical motion, contact, grasping, object motion, or success. "
            "Gripper booleans indicate command direction, not measured finger state."
        ),
    }
