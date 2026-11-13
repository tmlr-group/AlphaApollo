"""Metric depth and optical calibration from the same single-slot tiled RGB capture."""

import numpy as np
from scipy.spatial.transform import Rotation

from alphaapollo.domains.robotics.runtime.backends.robodojo.observation import CAMERAS


def depth_frames(env, vision):
    capture = env.capture_manager
    manager = env.camera_manager
    # Core reports points in world; named-arm commands use environment_origin.
    # The supported single-slot evaluation has coincident origins.
    if not np.allclose(env.env_origins[0].cpu().numpy(), 0, atol=1e-7):
        return {}
    frames = {}
    for i, name in enumerate(manager.camera_names[0]):
        public = CAMERAS.get("cam_high" if name == "cam_head" else name)
        if public is None or name not in vision:
            continue
        height, width = vision[name]["color"].shape[:2]
        depth = None
        if "depth" in vision[name]:
            depth = np.asarray(vision[name]["depth"])
            if depth.shape == (height, width, 1):
                depth = depth[..., 0]
            if depth.shape != (height, width):
                continue
        params = capture._apollo_projection[i].get_data()
        if tuple(params.get("renderProductResolution", ())) != (
            width,
            height,
        ):
            continue
        matrix = np.asarray(params.get("cameraProjection", []))
        if params.get("cameraModel") != "pinhole" or matrix.size != 16:
            continue
        matrix = matrix.reshape(4, 4)
        # A perspective projection can carry principal point offsets at [2,0:2].
        # Skew or an oblique projection requires a different unprojection model.
        zero_terms = (matrix[0, 1:], matrix[1, [0, 2, 3]], matrix[3, [0, 1, 3]])
        if (
            not np.isfinite(matrix).all()
            or not np.allclose(np.concatenate(zero_terms), 0, atol=1e-8)
            or not np.isclose(matrix[2, 3], -1)
            or min(matrix[0, 0], matrix[1, 1]) <= 0
        ):
            continue
        # USD row-vector NDC to upright integer pixel centres.
        intrinsics = [
            [width * matrix[0, 0] / 2, 0, width * (1 - matrix[2, 0]) / 2 - 0.5],
            [0, height * matrix[1, 1] / 2, height * (1 + matrix[2, 1]) / 2 - 0.5],
            [0, 0, 1],
        ]
        position, wxyz = manager.cameras[0][i].get_world_pose(camera_axes="ros")
        optical = np.eye(4)
        optical[:3, :3] = Rotation.from_quat(np.roll(np.asarray(wxyz), -1)).as_matrix()
        optical[:3, 3] = np.asarray(position)
        frames[public] = (
            depth,
            dict(width=width, height=height, intrinsics=intrinsics, extrinsics=optical.tolist()),
        )
    return frames
