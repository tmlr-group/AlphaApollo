"""Calibrated RGB marks must agree on a visible point in front of each camera."""

import numpy as np
import pytest

from alphaapollo.domains.robotics.tools._shared import ToolArgumentError
from alphaapollo.domains.robotics.tools.triangulation import triangulate_pixels


def calibrated_scene():
    origins = {"head": (0, 0), "left": (-0.2, 0), "right": (0.2, 0.04)}
    cameras, marks = {}, []
    for name, (x, y) in origins.items():
        pose = np.eye(4)
        pose[:2, 3] = [x, y]
        cameras[name] = {
            "width": 640,
            "height": 480,
            "intrinsics": [[500, 0, 320], [0, 500, 240], [0, 0, 1]],
            "extrinsics": pose.tolist(),
        }
        marks.append(
            {"camera": name, "pixel": {"x": round(345 - 250 * x), "y": round(240 - 250 * y)}}
        )
    return cameras, marks


@pytest.mark.parametrize("nviews", [2, 3])
def test_recovers_point_without_depth(nviews):
    cameras, marks = calibrated_scene()
    result = triangulate_pixels(cameras, marks[:nviews])
    np.testing.assert_allclose(result["world_xyz"], [0.1, 0, 2], atol=1e-9)
    assert max(result["reprojection_errors_px"]) < 1e-8


@pytest.mark.parametrize(
    "defect,error",
    [
        ("repeat", "distinct"),
        ("parallel", "parallax"),
        ("behind", "behind"),
        ("mismatch", "disagree"),
        ("outside", "outside"),
        ("absent", "calibration"),
    ],
)
def test_rejects_ambiguous_marks(defect, error):
    cameras, marks = calibrated_scene()
    marks = marks[:2]
    if defect == "repeat":
        marks[1] = marks[0]
    elif defect == "parallel":
        marks[1]["pixel"] = marks[0]["pixel"]
    elif defect == "behind":
        marks[1]["pixel"]["x"] = marks[0]["pixel"]["x"] - 20
    elif defect == "mismatch":
        marks[1]["pixel"]["y"] += 16
    elif defect == "outside":
        marks[1]["pixel"]["x"] = 640
    else:
        del cameras["left"]
    with pytest.raises(ToolArgumentError, match=error):
        triangulate_pixels(cameras, marks)
