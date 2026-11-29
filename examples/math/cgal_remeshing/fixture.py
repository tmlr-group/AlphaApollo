"""Pinned fixture acquisition for the CGAL Math Workflow."""

from __future__ import annotations

import gzip
import hashlib
import shutil
import urllib.request
from collections.abc import Mapping
from pathlib import Path


def download_verified_fixture(manifest: Mapping[str, str], fixture_dir: Path) -> Path:
    """Download once, enforce the archive digest, and atomically extract the PLY."""

    fixture_dir.mkdir(parents=True, exist_ok=True)
    archive = fixture_dir / manifest["compressed_filename"]
    expected_digest = manifest["sha256"]
    if archive.exists():
        actual_digest = sha256(archive)
        if actual_digest != expected_digest:
            raise RuntimeError(
                f"cached fixture digest mismatch at {archive}; remove it before retrying "
                f"(expected {expected_digest}, got {actual_digest})"
            )
    else:
        partial = archive.with_suffix(f"{archive.suffix}.part")
        partial.unlink(missing_ok=True)
        request = urllib.request.Request(
            manifest["url"], headers={"User-Agent": "AlphaApollo-CGAL-workflow/1"}
        )
        try:
            with (
                urllib.request.urlopen(request, timeout=60) as response,
                partial.open("wb") as output,
            ):
                shutil.copyfileobj(response, output, length=1024 * 1024)
            actual_digest = sha256(partial)
            if actual_digest != expected_digest:
                raise RuntimeError(
                    "downloaded fixture digest mismatch "
                    f"(expected {expected_digest}, got {actual_digest})"
                )
            partial.replace(archive)
        except BaseException:
            partial.unlink(missing_ok=True)
            raise

    mesh = fixture_dir / manifest["mesh_filename"]
    partial_mesh = mesh.with_suffix(f"{mesh.suffix}.part")
    partial_mesh.unlink(missing_ok=True)
    try:
        with gzip.open(archive, "rb") as compressed, partial_mesh.open("wb") as output:
            shutil.copyfileobj(compressed, output, length=1024 * 1024)
        with partial_mesh.open("rb") as stream:
            if stream.read(3) != b"ply":
                raise RuntimeError("decompressed CGAL fixture is not a PLY file")
        partial_mesh.replace(mesh)
    except BaseException:
        partial_mesh.unlink(missing_ok=True)
        raise
    return mesh


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


__all__ = ["download_verified_fixture", "sha256"]
