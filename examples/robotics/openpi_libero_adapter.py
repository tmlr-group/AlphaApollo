"""LIBERO ↔ OpenPI conversion for the Direct VLA baseline (#294).

Owns exactly the boundary the official OpenPI LIBERO evaluator owns on the
client side (pinned ``examples/libero/main.py``, commit ``15a9616a``):

- fixed-camera and wrist-camera selection;
- the 180-degree rotation into the policy's training view;
- resize-with-padding to 224 × 224 and ``uint8`` RGB — via the same
  ``openpi_client.image_tools`` helpers the official evaluator calls;
- the ordered 8-D state: EEF position + quaternion-to-axis-angle + gripper
  qpos;
- prompt construction;
- validation of the returned ``actions`` chunk and conversion to a finite
  float32 ``(N, 7)`` native-action chunk.

It does not own model loading or inference (``OpenPIPolicy``), OpenPI's
internal transforms or normalization (server-side), ``replan_steps``
slicing, or anything Simulator- or evaluator-related.

Frames must arrive in the **raw MuJoCo orientation**, as they do in the
official evaluator. Reconciling the backend's ``image_orientation`` storage
option back to raw is the composition root's job until the #292/#295
observation boundary freezes who performs it.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np

__all__ = ["OpenPILiberoAdapter", "NATIVE_ACTION_DIM", "POLICY_IMAGE_SIZE"]

POLICY_IMAGE_SIZE = 224
NATIVE_ACTION_DIM = 7

_PROPRIO_KEYS = ("robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos")


def _quat2axisangle(quat: np.ndarray) -> np.ndarray:
    """Verbatim from the pinned official LIBERO evaluator (robosuite origin).

    Kept byte-for-byte, including the ``math.isclose`` boundary, because the
    parity check compares against that exact implementation; the earlier
    ``pi05_vla_server.py`` variant used ``np.isclose`` and differs at
    ``den ≈ 0``.
    """
    # clip quaternion
    if quat[3] > 1.0:
        quat[3] = 1.0
    elif quat[3] < -1.0:
        quat[3] = -1.0

    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        # This is (close to) a zero degree rotation, immediately return
        return np.zeros(3)

    return (quat[:3] * 2.0 * math.acos(quat[3])) / den


class OpenPILiberoAdapter:
    """Encode policy-visible LIBERO observations for OpenPI and decode output."""

    def encode(
        self,
        *,
        instruction: str,
        fixed_rgb: np.ndarray,
        wrist_rgb: np.ndarray | None,
        proprio: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Build the official wire input (the keys ``LiberoInputs`` consumes).

        An absent wrist camera becomes a zero image rather than an error, the
        same padding the official transform applies to unused image slots.
        """
        from openpi_client import image_tools  # optional, example-only dependency

        if not str(instruction).strip():
            raise ValueError("instruction must be a non-empty string")
        missing = [key for key in _PROPRIO_KEYS if key not in proprio]
        if missing:
            raise ValueError(f"proprio is missing {missing}")

        image = _preprocess(image_tools, fixed_rgb, "fixed_rgb")
        wrist = (
            _preprocess(image_tools, wrist_rgb, "wrist_rgb")
            if wrist_rgb is not None
            else np.zeros((POLICY_IMAGE_SIZE, POLICY_IMAGE_SIZE, 3), dtype=np.uint8)
        )
        state = np.concatenate(
            (
                np.asarray(proprio["robot0_eef_pos"], dtype=np.float64),
                _quat2axisangle(np.asarray(proprio["robot0_eef_quat"], dtype=np.float64)),
                np.asarray(proprio["robot0_gripper_qpos"], dtype=np.float64),
            )
        )
        return {
            "observation/image": image,
            "observation/wrist_image": wrist,
            "observation/state": state,
            "prompt": str(instruction),
        }

    def decode(self, output: Mapping[str, Any]) -> np.ndarray:
        """Validate and return the action chunk as finite float32 ``(N, 7)``.

        Raises on every deviation the issue names — missing ``actions`` key,
        wrong rank, wrong width, empty chunk, non-finite values — and leaves
        classification (``PROTOCOL_INVALID``) to the composition root.
        """
        if "actions" not in output:
            raise ValueError("OpenPI output has no 'actions' key")
        actions = np.asarray(output["actions"], dtype=np.float64)
        if actions.ndim != 2 or actions.shape[1] != NATIVE_ACTION_DIM:
            raise ValueError(
                f"OpenPI 'actions' must be (N, {NATIVE_ACTION_DIM}), got shape {actions.shape}"
            )
        if actions.shape[0] == 0:
            raise ValueError("OpenPI 'actions' chunk is empty")
        if not np.isfinite(actions).all():
            raise ValueError("OpenPI 'actions' contains non-finite values")
        return actions.astype(np.float32)


def _preprocess(image_tools: Any, frame: np.ndarray, name: str) -> np.ndarray:
    """Rotate 180°, resize-with-pad to 224×224, convert to uint8 — official order."""
    frame = np.asarray(frame)
    if frame.ndim != 3 or frame.shape[-1] != 3:
        raise ValueError(f"{name} must be HxWx3 RGB, got shape {frame.shape}")
    rotated = np.ascontiguousarray(frame[::-1, ::-1])
    resized = image_tools.resize_with_pad(rotated, POLICY_IMAGE_SIZE, POLICY_IMAGE_SIZE)
    return image_tools.convert_to_uint8(resized)
