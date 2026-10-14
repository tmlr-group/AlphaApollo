"""Repeated native soft resets must not accumulate unused render products."""

from types import SimpleNamespace

import pytest

from alphaapollo.common.execution.robotics.backends.robodojo.capture import install_capture_reset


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
                self.annotator_type.append(['rgb'])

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
    with pytest.raises(RuntimeError, match='topology changed'):
        capture.reset()
