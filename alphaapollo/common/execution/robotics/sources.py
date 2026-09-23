# Copyright 2026 TMLR Group
# Licensed under the Apache License, Version 2.0.
"""Locate robotics sources; each consumer verifies its own source contract."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

VERSIONS = json.loads(Path(__file__).with_name("versions.json").read_text(encoding="utf-8"))


def source(name: str) -> Path:
    """Locate source lazily so host planning needs no simulator installation.

    An explicit container root never falls back to a host checkout. Consumers
    retain their existing existence, Git revision, cleanliness and origin checks.
    """
    if name not in VERSIONS:
        raise ValueError(f"unknown robotics source: {name!r}")
    configured = os.environ.get("ALPHAAPOLLO_ROBOTICS_SOURCES")
    if configured is not None:
        root = Path(configured).expanduser()
        if not configured.strip() or not root.is_absolute():
            raise ValueError("ALPHAAPOLLO_ROBOTICS_SOURCES must be an absolute source directory")
    else:
        root = Path(__file__).resolve().parents[4] / "third_party"
    return (root / name).resolve()


def git_output(checkout: Path, *arguments: str) -> str:
    """Run one Git query inside a checkout, failing with context."""
    try:
        completed = subprocess.run(
            ("git", "-C", str(checkout), *arguments),
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        detail = getattr(exc, "stderr", "") or str(exc)
        raise RuntimeError(
            f"cannot verify the pinned checkout at {checkout}: {detail.strip()}"
        ) from exc
    return completed.stdout.strip()
