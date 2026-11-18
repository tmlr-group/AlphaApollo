"""Surface segmentation from one synthetic metric depth view; no simulator state."""

import numpy as np

from alphaapollo.domains.robotics.runtime.backends.robodojo.geometry import tabletop_objects

WIDTH, HEIGHT, FOCAL = 160, 120, 150.0
CAMERA_Z, TABLE_Z = 1.5, 0.75


def _view(boxes, *, size=(WIDTH, HEIGHT, FOCAL)):
    """A camera looking straight down; boxes are (x0, y0, x1, y1, height) on the table."""
    WIDTH, HEIGHT, FOCAL = size
    intrinsics = [[FOCAL, 0, (WIDTH - 1) / 2], [0, FOCAL, (HEIGHT - 1) / 2], [0, 0, 1]]
    # Optical +Z points down the world -Z axis; optical +X is world +X.
    extrinsics = np.eye(4)
    extrinsics[:3, :3] = [[1, 0, 0], [0, -1, 0], [0, 0, -1]]
    extrinsics[:3, 3] = [0.0, 0.0, CAMERA_Z]
    depth = np.full((HEIGHT, WIDTH), CAMERA_Z - TABLE_Z)
    u, v = np.meshgrid(np.arange(WIDTH), np.arange(HEIGHT))
    for x0, y0, x1, y1, height in boxes:
        z = CAMERA_Z - TABLE_Z - height
        x = (u - intrinsics[0][2]) / FOCAL * z
        y = -(v - intrinsics[1][2]) / FOCAL * z
        depth[(x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)] = z
    return depth, dict(
        width=WIDTH, height=HEIGHT, intrinsics=intrinsics, extrinsics=extrinsics.tolist()
    )


def test_regions_report_measured_centre_size_and_axis():
    result = tabletop_objects(
        *_view([(-0.20, -0.05, -0.08, -0.02, 0.02), (0.10, 0.02, 0.14, 0.06, 0.05)])
    )

    assert abs(result["support_plane_z_m"] - TABLE_Z) < 0.003
    bar, cube = result["regions"]
    assert [bar["id"], cube["id"]] == [1, 2]  # ordered left to right in the image
    assert np.allclose(bar["centre_xyz"], [-0.14, -0.035, TABLE_Z + 0.02], atol=0.01)
    assert abs(bar["length_m"] - 0.12) < 0.015 and abs(bar["width_m"] - 0.03) < 0.012
    # The long axis is reported modulo a half turn.
    assert abs(np.sin(bar["long_axis_yaw_rad"])) < 0.1
    assert np.allclose(cube["centre_xyz"], [0.12, 0.04, TABLE_Z + 0.05], atol=0.01)
    assert not bar["touches_image_edge"]


def test_flat_marks_and_tall_structures_are_not_regions():
    result = tabletop_objects(
        *_view([(-0.2, 0.0, -0.1, 0.1, 0.002), (0.05, -0.1, 0.15, 0.0, 0.30)])
    )

    assert result["regions"] == []


def test_a_view_without_a_support_plane_is_an_error():
    depth, calibration = _view([])
    assert "error" in tabletop_objects(depth, calibration)
    assert "error" in tabletop_objects(np.full_like(depth, np.nan), calibration)


def test_an_object_on_a_flat_pad_is_reported_with_its_offset():
    pad = (-0.04, -0.04, 0.04, 0.04, 0.005)
    piece = (0.0, 0.01, 0.03, 0.035, 0.02)

    (region,) = tabletop_objects(*_view([pad, piece]))["regions"]

    (item,) = region["on_top"]
    assert np.allclose(region["centre_xyz"][:2], [0.0, 0.0], atol=0.008)
    assert np.allclose(item["offset_xy_m"], [0.015, 0.0225], atol=0.008)
    assert abs(item["height_above_support_m"] - 0.015) < 0.004


def test_a_plain_object_has_nothing_on_top():
    (region,) = tabletop_objects(*_view([(-0.05, -0.05, 0.05, 0.05, 0.03)]))["regions"]

    assert "on_top" not in region


def test_centre_comes_from_the_crown_not_a_low_side_face():
    # A 5 cm object with a low skirt on its -y side, as an oblique view sees the side
    # facing the camera: the reported centre stays over the top, not the skirt.
    (region,) = tabletop_objects(
        *_view([(0.10, 0.03, 0.18, 0.11, 0.05), (0.10, 0.00, 0.18, 0.03, 0.01)])
    )["regions"]

    assert np.allclose(region["centre_xyz"][:2], [0.14, 0.07], atol=0.006)
    assert abs(region["centre_xyz"][2] - (TABLE_Z + 0.05)) < 0.005


# The fixed camera's resolution: a finger in front of a pepper is about 15 px wide.
CAMERA = (640, 480, 600.0)


def test_an_object_split_by_a_thin_occluder_in_front_is_one_region():
    # T1 l0: a gripper finger at its reset pose hangs in front of a pepper; its depth
    # is too high above the table to be a surface, so it cut the pepper in two.
    pepper = (0.0, -0.02, 0.06, 0.02, 0.04)
    finger = (0.02, -0.06, 0.035, 0.06, 0.15)

    basket = (-0.30, -0.20, -0.15, -0.05, 0.05)  # the plane fit needs more than a pepper

    regions = tabletop_objects(*_view([pepper, finger, basket], size=CAMERA))["regions"]

    (region,) = [region for region in regions if region["centre_xyz"][0] > -0.1]
    assert np.allclose(region["centre_xyz"][:2], [0.03, 0.0], atol=0.008)
    assert abs(region["length_m"] - 0.06) < 0.015


def test_two_objects_on_either_side_of_a_thin_occluder_stay_apart():
    left, right = (-0.05, -0.02, -0.01, 0.02, 0.04), (0.01, -0.02, 0.05, 0.02, 0.04)
    finger = (-0.0075, -0.06, 0.0075, 0.06, 0.15)

    basket = (-0.30, -0.20, -0.15, -0.05, 0.05)

    regions = tabletop_objects(*_view([left, right, finger, basket], size=CAMERA))["regions"]

    assert len([region for region in regions if region["centre_xyz"][0] > -0.1]) == 2


def test_a_wide_occluder_does_not_join_the_parts_it_hides():
    pepper = (0.0, -0.02, 0.07, 0.02, 0.04)
    arm = (0.02, -0.06, 0.05, 0.06, 0.15)

    basket = (-0.30, -0.20, -0.15, -0.05, 0.05)

    regions = tabletop_objects(*_view([pepper, arm, basket], size=CAMERA))["regions"]

    assert len([region for region in regions if region["centre_xyz"][0] > -0.1]) == 2
