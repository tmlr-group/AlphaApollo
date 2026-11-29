"""Stable facade for projecting AlphaApollo-Math replays into the Workbench contract.

Implementations live in the sibling private package :mod:`._math_view`:
- ``tasks.py``: declarative task display, story, and scale specifications;
- ``scoring.py``: per-task score extractors, Gauss validation, and baseline comparisons;
- ``engines.py``: CGAL, MATLAB, and SageMath engine-workflow projections;
- ``projector.py``: ``build_math_view`` entry point and suite replay projection.

This module is the supported public import surface.
"""

from __future__ import annotations

from examples.basic.replay.adapters._math_view.projector import build_math_view

__all__ = ["build_math_view"]
