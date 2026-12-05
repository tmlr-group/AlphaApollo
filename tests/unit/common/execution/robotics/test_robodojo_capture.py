"""Repeated native soft resets must not accumulate unused render products."""

from types import SimpleNamespace

import numpy as np
import pytest

from alphaapollo.domains.robotics.runtime.backends.robodojo.capture import install_capture_reset


def test_fifteen_resets_keep_original_views_and_buffers():
    class Capture:
        def __init__(self):
            self.num_cams = 3
            self.cameras = [
                [SimpleNamespace(prim_path=str(i), _resolution=(640, 480)) for i in range(3)]
            ]
            self.tiled_cameras, self.tiled_render_products, self.annotator_type = [], [], []
            self.buffers = object()

        def reset(self):
            for _ in range(self.num_cams):
                self.tiled_cameras.append(object())
                self.tiled_render_products.append(object())
                self.annotator_type.append(["rgb"])

    install_capture_reset(Capture)
    install_capture_reset(Capture)
    capture = Capture()
    capture.reset()
    views = tuple(capture.tiled_cameras)
    buffers = capture.buffers
    for _ in range(14):
        capture.reset()
    assert tuple(capture.tiled_cameras) == views
    assert len(capture.tiled_render_products) == 3
    assert capture.buffers is buffers
    capture.cameras[0][0]._resolution = (320, 240)
    with pytest.raises(RuntimeError, match="topology changed"):
        capture.reset()


def test_v1_1_native_reuse_refreshes_camera_refs_without_rebuilding_views():
    class V11Capture:
        def __init__(self):
            self.num_cams = 2
            self.camera_manager = SimpleNamespace(
                cameras=[
                    [
                        SimpleNamespace(prim_path=f"/cam/{i}", _resolution=(640, 480))
                        for i in range(2)
                    ]
                ],
                camera_names=[["cam_head", "cam_left_wrist"]],
            )
            self.cameras = self.camera_manager.cameras
            self.camera_names = self.camera_manager.camera_names
            self.tiled_cameras, self.tiled_render_products, self.annotator_type = [], [], []
            self.reuse_calls = 0

        def _can_reuse_tiled_cameras(self):
            return len(self.tiled_cameras) == self.num_cams

        def reset(self):
            if self._can_reuse_tiled_cameras():
                self.reuse_calls += 1
                self.cameras = self.camera_manager.cameras
                self.camera_names = self.camera_manager.camera_names
                return
            for _ in range(self.num_cams):
                self.tiled_cameras.append(object())
                self.tiled_render_products.append(object())
                self.annotator_type.append(["rgb"])

    install_capture_reset(V11Capture)
    capture = V11Capture()
    capture.reset()
    views = tuple(capture.tiled_cameras)
    # CameraManager replaces its cameras list on soft reset while keeping topology identical.
    refreshed = [[SimpleNamespace(prim_path=f"/cam/{i}", _resolution=(640, 480)) for i in range(2)]]
    capture.camera_manager.cameras = refreshed
    capture.reset()
    assert tuple(capture.tiled_cameras) == views
    assert capture.cameras is refreshed
    assert capture.reuse_calls == 1
    # Changed resolution in camera_manager still fails closed.
    capture.camera_manager.cameras = [
        [SimpleNamespace(prim_path="/cam/0", _resolution=(320, 240)), refreshed[0][1]]
    ]
    with pytest.raises(RuntimeError, match="topology changed"):
        capture.reset()


def test_depth_calibration_matches_projection_resolution_and_optical_pose():
    from alphaapollo.domains.robotics.runtime.backends.robodojo.depth import depth_frames

    projection = np.array(
        [[2.0, 0, 0, 0], [0, 2.0, 0, 0], [0.25, -0.25, -1.0, -1.0], [0, 0, -0.01, 0]]
    )
    params = dict(
        cameraProjection=projection, cameraModel="pinhole", renderProductResolution=(8, 4)
    )

    def pose(*, camera_axes):
        assert camera_axes == "ros"
        return [1, 2, 3], [0, 0, 0, 1]

    position = np.zeros(3)
    env = SimpleNamespace(
        env_origins=[SimpleNamespace(cpu=lambda: SimpleNamespace(numpy=lambda: position))],
        capture_manager=SimpleNamespace(
            _apollo_projection=[SimpleNamespace(get_data=lambda: params)]
        ),
        camera_manager=SimpleNamespace(
            camera_names=[["cam_left_wrist"]], cameras=[[SimpleNamespace(get_world_pose=pose)]]
        ),
    )
    depth = np.ones((4, 8, 1))
    vision = {"cam_left_wrist": {"color": np.zeros((4, 8, 3)), "depth": depth}}
    measured, calibration = depth_frames(env, vision)["left_wrist_camera"]
    assert measured.shape == (4, 8)
    rgb_only = {"cam_left_wrist": {"color": vision["cam_left_wrist"]["color"]}}
    no_depth, rgb_calibration = depth_frames(env, rgb_only)["left_wrist_camera"]
    assert no_depth is None and rgb_calibration == calibration
    np.testing.assert_allclose(calibration["intrinsics"], [[8, 0, 2.5], [0, 4, 1], [0, 0, 1]])
    np.testing.assert_allclose(
        calibration["extrinsics"], [[-1, 0, 0, 1], [0, -1, 0, 2], [0, 0, 1, 3], [0, 0, 0, 1]]
    )
    position[0] = 1
    assert depth_frames(env, vision) == {}
    position[0] = 0
    projection[0, 1] = 0.1
    assert depth_frames(env, vision) == {}
    projection[0, 1] = 0
    params["renderProductResolution"] = (4, 8)
    assert depth_frames(env, vision) == {}
