# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Coordinate transforms between stored and planner-visible robot images."""

from __future__ import annotations

from enum import Enum

from alphaapollo.common.execution.robotics.schemas import RobotImageOrientation


class PlannerImageTransform(str, Enum):
    """Raster operation that makes a stored camera frame planner-visible."""

    IDENTITY = "identity"
    FLIP_TOP_BOTTOM = "flip_top_bottom"
    FLIP_LEFT_RIGHT = "flip_left_right"


def planner_image_transform(
    orientation: RobotImageOrientation | str | None,
) -> PlannerImageTransform:
    """Return the one raster transform from stored to planner-visible orientation.

    Every supported operation is its own inverse. The same decision therefore
    maps coordinates from planner-visible images back to stored image buffers.
    An absent declaration is identity: a backend that does not declare its
    storage convention must not have its image changed on a guess.
    """

    if orientation is None:
        return PlannerImageTransform.IDENTITY
    try:
        resolved = RobotImageOrientation(orientation)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"image orientation is unsupported: {orientation!r}") from exc
    if resolved is RobotImageOrientation.RAW:
        return PlannerImageTransform.FLIP_TOP_BOTTOM
    if resolved is RobotImageOrientation.ROTATE_180:
        return PlannerImageTransform.FLIP_LEFT_RIGHT
    return PlannerImageTransform.IDENTITY


def transform_stored_visible_pixel(
    *,
    pixel_x: int,
    pixel_y: int,
    image_width: int,
    image_height: int,
    orientation: RobotImageOrientation | str | None,
) -> tuple[int, int]:
    """Map one pixel between stored and planner-visible image coordinates.

    The mapping is bidirectional because identity and single-axis flips are
    involutions. Coordinates name integer pixel centers and must lie inside the
    declared image dimensions.
    """

    for name, value in (
        ("pixel_x", pixel_x),
        ("pixel_y", pixel_y),
        ("image_width", image_width),
        ("image_height", image_height),
    ):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{name} must be an int")
    if image_width < 1 or image_height < 1:
        raise ValueError("image_width and image_height must be positive")
    if not 0 <= pixel_x < image_width or not 0 <= pixel_y < image_height:
        raise ValueError("pixel must lie inside the image")

    transform = planner_image_transform(orientation)
    if transform is PlannerImageTransform.FLIP_TOP_BOTTOM:
        return pixel_x, image_height - 1 - pixel_y
    if transform is PlannerImageTransform.FLIP_LEFT_RIGHT:
        return image_width - 1 - pixel_x, pixel_y
    return pixel_x, pixel_y


__all__ = [
    "PlannerImageTransform",
    "planner_image_transform",
    "transform_stored_visible_pixel",
]
