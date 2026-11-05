"""Build compact, browser-safe previews from CGAL's real PLY snapshots."""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_HEADER_END = b"end_header\n"
_YAW_RADIANS = -0.36
_SURFACE_SAMPLE_SIZE = 5_000


class MeshPreviewError(ValueError):
    """A CGAL snapshot cannot be represented faithfully in the examples.basic.replay."""


@dataclass(frozen=True, slots=True)
class _Mesh:
    path: Path
    vertices: np.ndarray
    faces: np.ndarray


def build_mesh_previews(snapshot_directory: Path) -> dict[str, object]:
    """Project the baseline and each round's real mesh into a compact replay."""

    paths = sorted(snapshot_directory.glob("round-*.ply"))
    if not paths or "baseline" not in paths[0].stem:
        raise MeshPreviewError("CGAL previews require a round-00-baseline.ply snapshot")
    meshes = tuple(_read_binary_triangle_ply(path) for path in paths)
    expected_names = ["round-00-baseline", *(f"round-{i:02}" for i in range(1, len(meshes)))]
    if [mesh.path.stem for mesh in meshes] != expected_names:
        raise MeshPreviewError("CGAL snapshots must form one contiguous baseline-to-round sequence")

    projected = tuple(_project(mesh.vertices) for mesh in meshes)
    all_projected = np.concatenate(projected, axis=0)
    lower = all_projected.min(axis=0)
    span = np.maximum(np.ptp(all_projected, axis=0), 1e-12)

    rounds: list[dict[str, object]] = []
    previous_vertices: np.ndarray | None = None
    for iteration, (mesh, coordinates) in enumerate(zip(meshes, projected, strict=True)):
        normalized = (coordinates - lower) / span
        surface_indices = np.linspace(
            0,
            len(mesh.vertices) - 1,
            min(_SURFACE_SAMPLE_SIZE, len(mesh.vertices)),
            dtype=np.int64,
        )
        minimum_angles = _minimum_face_angles(mesh.vertices, mesh.faces)
        defect_mask = minimum_angles < 15.0
        defect_centers = normalized[mesh.faces[defect_mask]].mean(axis=1)
        severity = np.clip((15.0 - minimum_angles[defect_mask]) / 15.0, 0.0, 1.0)

        if previous_vertices is None:
            changed = np.empty((0, 3), dtype=np.float64)
        elif previous_vertices.shape != mesh.vertices.shape:
            raise MeshPreviewError("CGAL preview snapshots changed vertex count")
        else:
            displacement = np.linalg.norm(mesh.vertices - previous_vertices, axis=1)
            changed = normalized[displacement > 1e-9]

        rounds.append(
            {
                "iteration": iteration,
                "snapshot_sha256": hashlib.sha256(mesh.path.read_bytes()).hexdigest(),
                "vertices": len(mesh.vertices),
                "faces": len(mesh.faces),
                "bad_triangles": int(defect_mask.sum()),
                "surface": _quantize(normalized[surface_indices]),
                "defects": _quantize_with_severity(defect_centers, severity),
                "changed": _quantize(changed),
            }
        )
        previous_vertices = mesh.vertices

    return {
        "source": "real binary PLY snapshots emitted by CGAL",
        "projection": "fixed orthographic front view; yaw=-0.36rad",
        "coordinate_scale": 1000,
        "rounds": rounds,
    }


def _read_binary_triangle_ply(path: Path) -> _Mesh:
    with path.open("rb") as stream:
        header = bytearray()
        while not header.endswith(_HEADER_END):
            line = stream.readline()
            if not line:
                raise MeshPreviewError(f"{path.name} has no complete PLY header")
            header.extend(line)
        header_text = header.decode("ascii")
        if "format binary_little_endian 1.0" not in header_text:
            raise MeshPreviewError(f"{path.name} is not a binary little-endian PLY")
        vertex_count = _element_count(header_text, "vertex")
        face_count = _element_count(header_text, "face")
        if not re.search(
            r"element vertex \d+\nproperty double x\nproperty double y\nproperty double z\n",
            header_text,
        ):
            raise MeshPreviewError(f"{path.name} does not contain packed double xyz vertices")

        vertex_bytes = stream.read(vertex_count * 3 * 8)
        if len(vertex_bytes) != vertex_count * 3 * 8:
            raise MeshPreviewError(f"{path.name} ended inside its vertex data")
        vertices = np.frombuffer(vertex_bytes, dtype="<f8").reshape(vertex_count, 3).copy()

        face_dtype = np.dtype([("size", "u1"), ("indices", "<i4", (3,))])
        face_bytes = stream.read(face_count * face_dtype.itemsize)
        if len(face_bytes) != face_count * face_dtype.itemsize:
            raise MeshPreviewError(f"{path.name} ended inside its face data")
        records = np.frombuffer(face_bytes, dtype=face_dtype)
        if not np.all(records["size"] == 3):
            raise MeshPreviewError(f"{path.name} contains a non-triangle face")
        faces = records["indices"].astype(np.int64, copy=True)
        if faces.size and (faces.min() < 0 or faces.max() >= vertex_count):
            raise MeshPreviewError(f"{path.name} contains an invalid vertex index")
    return _Mesh(path=path, vertices=vertices, faces=faces)


def _element_count(header: str, element: str) -> int:
    match = re.search(rf"^element {re.escape(element)} (\d+)$", header, re.MULTILINE)
    if match is None:
        raise MeshPreviewError(f"PLY header has no {element} count")
    return int(match.group(1))


def _project(vertices: np.ndarray) -> np.ndarray:
    cosine = math.cos(_YAW_RADIANS)
    sine = math.sin(_YAW_RADIANS)
    horizontal = vertices[:, 0] * cosine + vertices[:, 2] * sine
    depth = -vertices[:, 0] * sine + vertices[:, 2] * cosine
    return np.column_stack((horizontal, vertices[:, 1], depth))


def _minimum_face_angles(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    triangles = vertices[faces]
    angles = []
    for vertex in range(3):
        first = triangles[:, (vertex + 1) % 3] - triangles[:, vertex]
        second = triangles[:, (vertex + 2) % 3] - triangles[:, vertex]
        denominator = np.linalg.norm(first, axis=1) * np.linalg.norm(second, axis=1)
        cosine = np.divide(
            np.einsum("ij,ij->i", first, second),
            denominator,
            out=np.ones_like(denominator),
            where=denominator > 0,
        )
        angles.append(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))
    return np.minimum.reduce(angles)


def _quantize(points: np.ndarray) -> list[int]:
    if not len(points):
        return []
    values = np.rint(np.clip(points, 0.0, 1.0) * 1000).astype(np.int64)
    return values.flatten().tolist()


def _quantize_with_severity(points: np.ndarray, severity: np.ndarray) -> list[int]:
    if not len(points):
        return []
    coordinates = np.rint(np.clip(points[:, :2], 0.0, 1.0) * 1000).astype(np.int64)
    levels = np.rint(severity * 255).astype(np.int64)
    return np.column_stack((coordinates, levels)).flatten().tolist()


__all__ = ["MeshPreviewError", "build_mesh_previews"]
