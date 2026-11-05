"""Tests for previews derived from CGAL's binary mesh output."""

from __future__ import annotations

import struct
from pathlib import Path

import pytest

from examples.math.cgal_remeshing.preview import MeshPreviewError, build_mesh_previews


def _write_mesh(path: Path, *, moved: bool = False) -> None:
    vertices = [
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
        (0.01, 0.01, 0.0),
        (0.0, 0.0, 1.0),
        (1.0, 0.0, 1.0),
        (0.0, 1.0 if not moved else 1.1, 1.0),
    ]
    faces = [(0, 1, 2), (3, 4, 5)]
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {len(vertices)}\n"
        "property double x\nproperty double y\nproperty double z\n"
        f"element face {len(faces)}\n"
        "property list uchar int vertex_indices\n"
        "end_header\n"
    ).encode("ascii")
    body = b"".join(struct.pack("<ddd", *vertex) for vertex in vertices)
    body += b"".join(struct.pack("<Biii", 3, *face) for face in faces)
    path.write_bytes(header + body)


def test_preview_is_derived_from_a_contiguous_real_mesh_sequence(tmp_path: Path) -> None:
    _write_mesh(tmp_path / "round-00-baseline.ply")
    _write_mesh(tmp_path / "round-01.ply", moved=True)

    preview = build_mesh_previews(tmp_path)

    assert preview["source"] == "real binary PLY snapshots emitted by CGAL"
    assert [round_["bad_triangles"] for round_ in preview["rounds"]] == [1, 1]
    assert preview["rounds"][0]["changed"] == []
    assert len(preview["rounds"][1]["changed"]) == 3
    assert len(preview["rounds"][0]["surface"]) == 18
    assert len(preview["rounds"][0]["defects"]) == 3


def test_preview_rejects_a_missing_round(tmp_path: Path) -> None:
    _write_mesh(tmp_path / "round-00-baseline.ply")
    _write_mesh(tmp_path / "round-02.ply")

    with pytest.raises(MeshPreviewError, match="contiguous"):
        build_mesh_previews(tmp_path)
