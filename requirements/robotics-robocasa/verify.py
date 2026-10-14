#!/usr/bin/env python3
"""Check pinned RoboCasa sources inside the harness simulator image.

Checks the source aliases in the image (revisions, import sources) and installed
distributions without building a scene. Scene reset/step requires the kitchen
asset pool and a GL device and is a separate runtime check.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import subprocess
import sys
from pathlib import Path

from alphaapollo.common.execution.robotics.sources import VERSIONS

HARNESS_REVISION = VERSIONS["vla-evaluation-harness"]
ROBOCASA_REVISION = VERSIONS["robocasa"]
ROBOSUITE_REVISION = VERSIONS["robosuite"]
DISTRIBUTIONS = ("gymnasium", "h5py", "mujoco", "numba", "numpy", "scipy", "openpi-client")


class VerificationError(RuntimeError):
    pass


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise VerificationError(message)


def _git_head(checkout: Path) -> str:
    completed = subprocess.run(
        ("git", "-C", str(checkout), "rev-parse", "HEAD"),
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    )
    return completed.stdout.strip()


def _verify_checkout(
    name: str,
    revision: str,
    sentinels: tuple[str, ...],
    *,
    import_name: str | None = None,
) -> None:
    from alphaapollo.common.execution.robotics.sources import source

    checkout = source(name)
    _require(checkout.is_dir(), f"{name} submodule is missing: {checkout}")
    for sentinel in sentinels:
        _require((checkout / sentinel).is_file(), f"{name} is incomplete: missing {sentinel}")
    measured = _git_head(checkout)
    _require(
        measured == revision,
        f"{name} revision mismatch: expected {revision}, got {measured}",
    )
    dirty = subprocess.run(
        ("git", "-C", str(checkout), "status", "--porcelain", "--untracked-files=no"),
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    ).stdout.strip()
    # Untracked files are expected: the runtime-downloaded asset pool lives
    # inside the robocasa checkout and is never committed.
    _require(not dirty, f"{name} checkout has tracked modifications: {dirty!r}")
    module = importlib.import_module(import_name or name)
    source = getattr(module, "__file__", None)
    _require(
        isinstance(source, str) and Path(source).resolve().is_relative_to(checkout.resolve()),
        f"imported {import_name or name} does not resolve to the official checkout "
        f"{checkout}: {source}",
    )


def main() -> int:
    try:
        _verify_checkout(
            "vla-evaluation-harness",
            HARNESS_REVISION,
            ("pyproject.toml", "src/vla_eval/__init__.py"),
            import_name="vla_eval",
        )
        _verify_checkout(
            "robocasa",
            ROBOCASA_REVISION,
            (
                "setup.py",
                "robocasa/__init__.py",
                "robocasa/models/assets/box_links/box_links_assets.json",
            ),
        )
        _verify_checkout(
            "robosuite",
            ROBOSUITE_REVISION,
            ("setup.py", "robosuite/__init__.py"),
        )
        importlib.import_module("openpi_client.websocket_client_policy")
        versions = {name: importlib.metadata.version(name) for name in DISTRIBUTIONS}
    except (VerificationError, OSError, subprocess.SubprocessError, ImportError, ValueError) as exc:
        print(f"RoboCasa environment verification failed: {exc}", file=sys.stderr)
        return 1
    print(f"RoboCasa source/import verification passed: {versions}")
    print("Scene reset/step and policy execution were not exercised.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
