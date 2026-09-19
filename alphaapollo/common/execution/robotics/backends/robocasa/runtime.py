# Copyright 2026 TMLR Group
# Licensed under the Apache License, Version 2.0.

"""Verify the RoboCasa simulator revisions and imported source locations."""

from __future__ import annotations

import importlib
import re
import subprocess
from pathlib import Path
from typing import Any

from alphaapollo.common.execution.robotics.protocol import RobotEvidenceError, RobotProtocolError
from alphaapollo.common.execution.robotics.schemas import RobotTask
from alphaapollo.common.execution.robotics.sources import VERSIONS, source


class _RoboCasaProtocolValueError(RobotProtocolError, ValueError):
    """Protocol error that preserves direct-backend ``ValueError`` catches."""


class _RoboCasaEvidenceValueError(RobotEvidenceError, ValueError):
    """Evidence error that preserves direct-backend ``ValueError`` catches."""


ROBOCASA_REVISION = VERSIONS["robocasa"]
ROBOSUITE_REVISION = VERSIONS["robosuite"]


def _git_output(checkout: Path, *args: str) -> str:
    try:
        completed = subprocess.run(
            ("git", "-C", str(checkout), *args),
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        detail = getattr(exc, "stderr", "") or str(exc)
        raise RuntimeError(
            f"cannot verify the pinned official RoboCasa checkout at {checkout}: {detail.strip()}"
        ) from exc
    return completed.stdout.strip()


def verify(task: RobotTask) -> dict[str, Any]:
    """Verify pinned container sources before any simulator resource is acquired.

    Prepared task versions, Git revisions and import locations must agree.
    Tracked modifications are rejected; untracked downloaded assets are allowed.
    """

    expected = re.fullmatch(
        r"robocasa-([0-9a-f]{40})\+robosuite-([0-9a-f]{40})", task.environment_version
    )
    if expected is None:
        raise _RoboCasaProtocolValueError(
            "RoboCasa environment_version must be 'robocasa-<40-hex>+robosuite-<40-hex>' "
            f"to run against the official checkouts; got {task.environment_version!r}"
        )
    checkouts = (
        (
            "robocasa",
            source("robocasa"),
            ROBOCASA_REVISION,
            expected.group(1),
        ),
        (
            "robosuite",
            source("robosuite"),
            ROBOSUITE_REVISION,
            expected.group(2),
        ),
    )
    revisions: dict[str, str] = {}
    for name, checkout, official_revision, declared_revision in checkouts:
        if not (checkout / ".git").exists():
            raise RuntimeError(
                f"official {name} source is missing; run "
                "python -m alphaapollo.common.execution.robotics.containers exec; "
                "the launcher sets ALPHAAPOLLO_ROBOTICS_SOURCES"
            )
        measured = _git_output(checkout, "rev-parse", "HEAD")
        if measured != official_revision:
            raise RobotProtocolError(
                f"official {name} checkout revision mismatch: expected "
                f"{official_revision}, got {measured}"
            )
        if measured != declared_revision:
            raise _RoboCasaProtocolValueError(
                f"the prepared task requires the {name}-{declared_revision} runtime; "
                f"this repository pins {official_revision}. Rebuild the prepared "
                "dataset from the pinned official checkout."
            )
        if _git_output(checkout, "status", "--porcelain", "--untracked-files=no"):
            raise RobotProtocolError(
                f"official {name} checkout has tracked modifications; refusing "
                "non-reproducible runtime"
            )
        revisions[name] = measured
        try:
            module = importlib.import_module(name)
        except ImportError as exc:
            raise RuntimeError(
                f"the official {name} checkout is pinned but does not import; create "
                "the robotics environment with 'bash requirements/robotics-robocasa/install.sh "
                "--root <runtime-root>'"
            ) from exc
        origin = getattr(module, "__file__", None)
        if not isinstance(origin, str) or not origin:
            raise _RoboCasaEvidenceValueError(
                f"imported {name} exposes no source file; refusing foreign RoboCasa runtime"
            )
        resolved = Path(origin).resolve()
        try:
            resolved.relative_to(checkout)
        except ValueError:
            raise RobotProtocolError(
                f"imported {name} from {resolved}, outside the official checkout "
                f"{checkout}; remove other robocasa/robosuite entries from PYTHONPATH"
            ) from None
    if revisions["robocasa"] != task.backend_metadata.get("source_revision"):
        raise _RoboCasaProtocolValueError(
            "RoboCasa runtime disagrees with prepared source_revision"
        )
    return {
        "benchmark": "robocasa",
        "revision": revisions["robocasa"],
        "robosuite_revision": revisions["robosuite"],
    }
