"""Compatibility tests for the split math_view adapter facade."""

from __future__ import annotations

from examples.basic.replay.adapters import math_view
from examples.basic.replay.adapters._math_view.projector import (
    build_math_view as split_build_math_view,
)
from examples.basic.replay.adapters.math_view import build_math_view


def test_math_view_facade_reexports_split_implementation() -> None:
    assert build_math_view is split_build_math_view
    assert math_view.__all__ == ["build_math_view"]
