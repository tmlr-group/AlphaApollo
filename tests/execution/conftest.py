"""Shared GPU-free / Docker-free fixtures for tests/execution.

The execution-substrate suite (SandboxManager, ToolRegistry, ArtifactStore,
WorkspaceSnapshotter — built in plans 02-02/02-03) exercises file-I/O and
process boundaries. This conftest provides the lightweight host fixtures those
tests share and registers the ``lean`` / ``docker`` markers loosely so the quick
GPU/Docker-free suite stays warning-free (markers are otherwise tolerated but
unregistered per TESTING.md).

No GPU/Docker/Ray imports at module top level (acceptance criterion).
"""

from __future__ import annotations

import logging
import os
import pathlib

import pytest

logger = logging.getLogger(__name__)


def pytest_configure(config: pytest.Config) -> None:
    """Register the ``lean`` / ``docker`` markers loosely (warning-free quick suite).

    Tests that need the real Lean image or a Docker daemon are marked so the
    default GPU/Docker-free run can deselect them with ``-m "not docker and not
    lean"``. Unregistered markers are tolerated (TESTING.md) — registering keeps
    the fast suite free of ``PytestUnknownMarkWarning``.
    """
    config.addinivalue_line("markers", "docker: requires a running Docker daemon")
    config.addinivalue_line("markers", "lean: requires the pinned Lean Docker image")


@pytest.fixture
def tmp_artifact_root(tmp_path: pathlib.Path) -> pathlib.Path:
    """A clean ``tmp_path``-based root for content-addressed ArtifactStore tests.

    Each test gets an isolated directory (pytest ``tmp_path`` is per-test) so
    sandbox / artifact-store round-trips never collide on disk.
    """
    root = tmp_path / "artifacts"
    root.mkdir(parents=True, exist_ok=True)
    return root


@pytest.fixture
def clean_env_marker() -> dict[str, str]:
    """A minimal clean environment for hardened-subprocess sandbox tests.

    The LocalSubprocessBackend (02-02) must NOT inherit the host environment
    (``os.environ.copy()`` is the known-debt leak — RESEARCH Pitfall 3). This
    fixture hands tests the minimal env the backend is expected to pass:
    ``PATH`` only + deterministic hashing, no host secrets.
    """
    return {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "PYTHONHASHSEED": "0",
        "PYTHONNOUSERSITE": "1",
    }
