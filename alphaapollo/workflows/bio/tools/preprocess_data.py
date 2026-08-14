"""Normalise, log-transform and subset an .h5ad to a model's expected gene space.

Every step has to land in the manifest: a silently reordered gene axis scores
fine and means nothing.

Scaffold: no implementation. Tool name: ``scanpy.preprocess``.
"""

from __future__ import annotations

from typing import Any


def preprocess_data(**kwargs: Any) -> Any:
    raise NotImplementedError("scanpy.preprocess is a v2 scaffold; see design.md 4.1")
