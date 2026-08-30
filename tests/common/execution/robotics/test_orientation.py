# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Tests for stored and planner-visible robot image orientation."""

from __future__ import annotations

import pytest

from alphaapollo.common.execution.robotics import (
    PlannerImageTransform,
    RobotImageOrientation,
    planner_image_transform,
    transform_stored_visible_pixel,
)


@pytest.mark.parametrize(
    ("orientation", "expected"),
    [
        (None, PlannerImageTransform.IDENTITY),
        (RobotImageOrientation.UPRIGHT, PlannerImageTransform.IDENTITY),
        ("upright", PlannerImageTransform.IDENTITY),
        (RobotImageOrientation.RAW, PlannerImageTransform.FLIP_TOP_BOTTOM),
        ("rotate_180", PlannerImageTransform.FLIP_LEFT_RIGHT),
    ],
)
def test_planner_image_transform_is_the_canonical_orientation_decision(
    orientation: RobotImageOrientation | str | None,
    expected: PlannerImageTransform,
) -> None:
    assert planner_image_transform(orientation) is expected


@pytest.mark.parametrize(
    ("orientation", "expected"),
    [
        (None, (6, 1)),
        (RobotImageOrientation.UPRIGHT, (6, 1)),
        (RobotImageOrientation.RAW, (6, 6)),
        (RobotImageOrientation.ROTATE_180, (1, 1)),
    ],
)
def test_pixel_transform_matches_the_planner_visible_raster(
    orientation: RobotImageOrientation | None,
    expected: tuple[int, int],
) -> None:
    assert (
        transform_stored_visible_pixel(
            pixel_x=6,
            pixel_y=1,
            image_width=8,
            image_height=8,
            orientation=orientation,
        )
        == expected
    )


@pytest.mark.parametrize("orientation", list(RobotImageOrientation) + [None])
def test_pixel_transform_is_its_own_inverse(
    orientation: RobotImageOrientation | None,
) -> None:
    visible_x, visible_y = transform_stored_visible_pixel(
        pixel_x=2,
        pixel_y=7,
        image_width=11,
        image_height=13,
        orientation=orientation,
    )

    assert transform_stored_visible_pixel(
        pixel_x=visible_x,
        pixel_y=visible_y,
        image_width=11,
        image_height=13,
        orientation=orientation,
    ) == (2, 7)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("pixel_x", True),
        ("pixel_x", 1.0),
        ("pixel_y", False),
        ("pixel_y", "1"),
    ],
)
def test_pixel_transform_rejects_non_integer_pixels(field: str, value: object) -> None:
    arguments: dict[str, object] = {
        "pixel_x": 1,
        "pixel_y": 1,
        "image_width": 4,
        "image_height": 3,
        "orientation": RobotImageOrientation.RAW,
    }
    arguments[field] = value

    with pytest.raises(TypeError, match=rf"^{field} must be an int$"):
        transform_stored_visible_pixel(**arguments)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("image_width", True, TypeError),
        ("image_height", 3.0, TypeError),
        ("image_width", 0, ValueError),
        ("image_height", -1, ValueError),
    ],
)
def test_pixel_transform_rejects_invalid_dimensions(
    field: str,
    value: object,
    error: type[Exception],
) -> None:
    arguments: dict[str, object] = {
        "pixel_x": 1,
        "pixel_y": 1,
        "image_width": 4,
        "image_height": 3,
        "orientation": RobotImageOrientation.RAW,
    }
    arguments[field] = value

    with pytest.raises(error):
        transform_stored_visible_pixel(**arguments)  # type: ignore[arg-type]


@pytest.mark.parametrize(("pixel_x", "pixel_y"), [(-1, 0), (4, 0), (0, -1), (0, 3)])
def test_pixel_transform_rejects_out_of_bounds_pixels(pixel_x: int, pixel_y: int) -> None:
    with pytest.raises(ValueError, match="pixel must lie inside the image"):
        transform_stored_visible_pixel(
            pixel_x=pixel_x,
            pixel_y=pixel_y,
            image_width=4,
            image_height=3,
            orientation=RobotImageOrientation.RAW,
        )


def test_planner_image_transform_rejects_unknown_orientation() -> None:
    with pytest.raises(ValueError, match="image orientation is unsupported"):
        planner_image_transform("sideways")
