"""Native camera and measured dual-arm observation projection."""

from datetime import datetime, timezone
from io import BytesIO

import numpy as np

from alphaapollo.domains.robotics.runtime.backends.robodojo.control import _array
from alphaapollo.domains.robotics.runtime.schemas import PublicRobotArmState, RobotObservation

CAMERAS = {
    "cam_high": "fixed_camera",
    "cam_left_wrist": "left_wrist_camera",
    "cam_right_wrist": "right_wrist_camera",
}


class Observation:
    def _convert_observation(self, raw):
        from PIL import Image

        states = _array(raw["states"], (14,), "state")
        poses = _array(raw["eef_positions"], (2, 3), "EEF positions")
        quats = _array(raw["eef_quaternions_wxyz"], (2, 4), "EEF rotations")
        arms, refs, roles = {}, [], {}
        for i, name in enumerate(("left", "right")):
            offset = i * 7
            values = dict(
                joint_positions_rad=states[offset : offset + 6].tolist(),
                end_effector_position_m=poses[i].tolist(),
                end_effector_quaternion_xyzw=quats[i, [1, 2, 3, 0]].tolist(),
                gripper_opening=float(states[offset + 6]),
                end_effector_frame="environment_origin",
            )
            PublicRobotArmState(**values)
            arms[name] = values
        for native, public in CAMERAS.items():
            rgb = np.asarray(raw[native])
            if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
                raise ValueError(f"RoboDojo {native} must be uint8 HWC RGB")
            encoded = BytesIO()
            Image.fromarray(rgb).save(encoded, format="PNG")
            artifact = self._store.put(
                encoded.getvalue(),
                type_="image/png",
                created_by="robodojo-backend",
            )
            ref = self._store.ref(artifact)
            refs.append(ref)
            roles[public] = ref.id
        return RobotObservation(
            state={"arms": arms, "instruction": raw["instruction"]},
            artifact_refs=tuple(refs),
            timestamp=datetime.now(timezone.utc).isoformat(),
            backend_metadata={
                "artifact_roles": roles,
                "environment": {"image_orientation": "upright"},
            },
        )
