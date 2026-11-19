"""Native camera and measured dual-arm observation projection."""

from datetime import datetime, timezone
from io import BytesIO

import numpy as np
from alphacore.environments.robotics.schemas import PublicRobotArmState, RobotObservation

from alphaapollo.domains.robotics.runtime.backends.robodojo.control import _array

CAMERAS = {
    "cam_high": "fixed_camera",
    "cam_left_wrist": "left_wrist_camera",
    "cam_right_wrist": "right_wrist_camera",
}


class Observation:
    def back_project(self, *, camera, pixel_x, pixel_y):
        from alphacore.environments.robotics.geometry import ground_metric_depth

        sample = self._active_request(
            "depth_sample", camera=camera, pixel_x=pixel_x, pixel_y=pixel_y
        )
        if "error" in sample:
            raise ValueError(sample["error"])
        if sample["step_id"] != self.steps_used:
            raise ValueError("depth sample belongs to a different native step")
        return ground_metric_depth(
            camera=camera,
            pixel_x=pixel_x,
            pixel_y=pixel_y,
            image_width=sample["width"],
            image_height=sample["height"],
            depth_m=sample["depth_m"],
            intrinsics=sample["intrinsics"],
            camera_to_world=sample["extrinsics"],
            steps_used=self.steps_used,
            observation_timestamp=self.observe().timestamp,
        )

    def surface_objects(self, *, camera):
        """Read-only segmentation of surfaces above the support plane in one depth view."""
        reply = self._active_request("surface_objects", camera=camera)
        if "error" in reply:
            raise ValueError(reply["error"])
        if reply.pop("step_id") != self.steps_used:
            raise ValueError("surface map belongs to a different native step")
        return reply

    def _convert_observation(self, raw):
        from PIL import Image

        states = _array(raw["states"], (14,), "state")
        poses = _array(raw["eef_positions"], (2, 3), "EEF positions")
        quats = _array(raw["eef_quaternions_wxyz"], (2, 4), "EEF rotations")
        # Older workers report only the policy vector. Never synthesize physical
        # aperture from those two command channels.
        jaw_openings = {}
        if (
            "finger_joint_positions_m" in raw
            and "fixed_camera" in raw.get("metric_depth_cameras", ())
            and "fixed_camera" in raw.get("camera_calibration", {})
        ):
            fingers = _array(raw["finger_joint_positions_m"], (2, 2), "finger joint positions")
            # At q7=q8=0 the inner X5A pad surfaces are 0.807 mm apart
            # (joint origins and collision meshes of the pinned X5A URDF).
            jaw_openings = {
                arm: max(0.0, float(q7 + q8) + 0.000807)
                for arm, (q7, q8) in zip(("left", "right"), fingers, strict=True)
            }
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
                **(
                    {"detailed_instruction": raw["detailed_instruction"]}
                    if "detailed_instruction" in raw
                    else {}
                ),
                "artifact_roles": roles,
                "jaw_openings_m": jaw_openings,
                "metric_depth_cameras": [
                    name for name in CAMERAS.values() if name in raw.get("metric_depth_cameras", ())
                ],
                "environment": {
                    "image_orientation": "upright",
                    **(
                        {"cameras": raw["camera_calibration"]}
                        if "camera_calibration" in raw
                        else {}
                    ),
                },
            },
        )
