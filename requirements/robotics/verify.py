#!/usr/bin/env python3
"""Verify LIBERO sources and imports inside a pinned harness image."""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import json
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

from alphaapollo.common.execution.robotics.sources import VERSIONS

HARNESS_REVISION = VERSIONS["vla-evaluation-harness"]
LIBERO_REVISION = VERSIONS["libero"]
LIBEROPRO_REVISION = VERSIONS["liberopro"]
# Kept literal because this verifier is also an independent pin-consistency
# consumer checked against the authoritative top-level OpenPI gitlink.
OPENPI_REVISION = "15a9616a00943ada6c20a0f158e3adb39df2ccac"
DISTRIBUTIONS = (
    "h5py",
    "mujoco",
    "numpy",
    "openpi-client",
    "robosuite",
    "torch",
    "vla-eval",
)


class VerificationError(RuntimeError):
    """The harness image does not match its recorded source contract."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise VerificationError(message)


def _git(checkout: Path, *arguments: str) -> str:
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
        raise VerificationError(f"cannot inspect source checkout {checkout}: {detail}") from exc
    return completed.stdout.strip()


def _verify_checkout(
    name: str,
    revision: str,
    sentinels: tuple[str, ...],
    *,
    import_name: str,
) -> None:
    from alphaapollo.common.execution.robotics.sources import source

    checkout = source(name)
    _require(checkout.is_dir(), f"{name} source is missing: {checkout}")
    for sentinel in sentinels:
        _require((checkout / sentinel).is_file(), f"{name} is incomplete: missing {sentinel}")
    measured = _git(checkout, "rev-parse", "HEAD")
    _require(measured == revision, f"{name} revision mismatch: expected {revision}, got {measured}")
    dirty = _git(checkout, "status", "--porcelain", "--untracked-files=no")
    _require(not dirty, f"{name} checkout has tracked modifications: {dirty!r}")
    module = importlib.import_module(import_name)
    module_file = getattr(module, "__file__", None)
    _require(
        isinstance(module_file, str)
        and Path(module_file).resolve().is_relative_to(checkout.resolve()),
        f"imported {import_name} does not resolve to official source {checkout}: {module_file}",
    )


def _verify_openpi_client() -> None:
    distribution = importlib.metadata.distribution("openpi-client")
    direct_url_text = distribution.read_text("direct_url.json")
    _require(direct_url_text is not None, "openpi-client has no direct source provenance")
    try:
        direct_url = json.loads(direct_url_text)
    except json.JSONDecodeError as exc:
        raise VerificationError("openpi-client direct source provenance is invalid JSON") from exc
    _require(
        isinstance(direct_url, dict), "openpi-client direct source provenance must be an object"
    )
    vcs = direct_url.get("vcs_info", {})
    _require(
        direct_url.get("url") == "https://github.com/Physical-Intelligence/openpi.git"
        and direct_url.get("subdirectory") == "packages/openpi-client"
        and vcs.get("vcs") == "git"
        and vcs.get("commit_id") == OPENPI_REVISION,
        "openpi-client was not installed from the pinned official OpenPI revision",
    )
    module = importlib.import_module("openpi_client.websocket_client_policy")
    module_file = getattr(module, "__file__", None)
    package_root = Path(distribution.locate_file("openpi_client")).resolve()
    _require(
        isinstance(module_file, str) and Path(module_file).resolve().is_relative_to(package_root),
        f"openpi_client import escaped its installed distribution: {module_file}",
    )


def verify_environment(environment: str) -> dict[str, str]:
    if environment not in {"libero", "liberopro"}:
        raise VerificationError(f"unsupported LIBERO environment {environment!r}")
    _verify_checkout(
        "vla-evaluation-harness",
        HARNESS_REVISION,
        ("pyproject.toml", "src/vla_eval/__init__.py"),
        import_name="vla_eval",
    )
    source_name = environment
    revision = LIBERO_REVISION if environment == "libero" else LIBEROPRO_REVISION
    _verify_checkout(
        source_name,
        revision,
        ("setup.py", "libero/libero/benchmark/__init__.py", "libero/libero/envs/__init__.py"),
        import_name="libero.libero",
    )
    _require(
        OPENPI_REVISION == VERSIONS["openpi"],
        "OpenPI client pin disagrees with the robotics version authority",
    )
    _verify_openpi_client()
    return {name: importlib.metadata.version(name) for name in DISTRIBUTIONS}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env", required=True, choices=("libero", "liberopro"))
    args = parser.parse_args(argv)
    try:
        versions = verify_environment(args.env)
    except (VerificationError, ImportError, ValueError) as exc:
        print(f"Robotics environment verification failed: {exc}", file=sys.stderr)
        return 1
    print(f"{args.env} harness source/import verification passed: {versions}")
    print("Scene reset/step and policy execution were not exercised.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
