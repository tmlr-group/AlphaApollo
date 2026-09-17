# Copyright 2026 TMLR Group
# Licensed under the Apache License, Version 2.0.
"""Locate robotics sources; each consumer verifies its own source contract."""

from __future__ import annotations

import os
from pathlib import Path


def source(name: str) -> Path:
    """Locate source lazily so host planning needs no simulator installation.

    An explicit container root never falls back to a host checkout. Consumers
    retain their existing existence, Git revision, cleanliness and origin checks.
    """
    if name not in {
        "libero",
        "liberopro",
        "calvin",
        "calvin_env",
        "robocasa",
        "robosuite",
        "robomme_benchmark",
        "vla-evaluation-harness",
    }:
        raise ValueError(f"unknown robotics source: {name!r}")
    configured = os.environ.get("ALPHAAPOLLO_ROBOTICS_SOURCES")
    if configured is not None:
        root = Path(configured).expanduser()
        if not configured.strip() or not root.is_absolute():
            raise ValueError("ALPHAAPOLLO_ROBOTICS_SOURCES must be an absolute source directory")
    else:
        root = Path(__file__).resolve().parents[4] / "third_party"
    return (root / name).resolve()
