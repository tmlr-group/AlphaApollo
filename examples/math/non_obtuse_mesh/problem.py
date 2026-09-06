#!/usr/bin/env python3
"""Trusted instances, scoring, and replay export for non-obtuse mesh repair."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import ConvexHull, Delaunay, QhullError

SCHEMA_VERSION = 7
GENERATOR_VERSION = "warped-random-defects-v6"
_ANGLE_EPSILON = 1e-8
_WARP_AMPLITUDE = 0.16
_LOCAL_JITTER = 0.14
_OUTPUT_POINT_FACTOR = 3

Point = tuple[float, float]
Triangle = tuple[int, int, int]


class MeshDataError(ValueError):
    """An instance or optimizer output violates the demo contract."""


@dataclass(frozen=True, slots=True)
class MeshCase:
    id: str
    point_count: int
    seed: int
    scaffold_shape: tuple[int, int]
    split: str
    display: bool

    @property
    def output_point_limit(self) -> int:
        """Runtime guard, not a target or per-run optimization budget."""

        return _OUTPUT_POINT_FACTOR * self.point_count


@dataclass(frozen=True, slots=True)
class MeshSuite:
    task_id: str
    statement: str
    generator_version: str
    cases: tuple[MeshCase, ...]

    @property
    def training_cases(self) -> tuple[MeshCase, ...]:
        return tuple(case for case in self.cases if case.split == "training")

    @property
    def evaluation_cases(self) -> tuple[MeshCase, ...]:
        return tuple(case for case in self.cases if case.split == "evaluation")

    @property
    def display_cases(self) -> tuple[MeshCase, ...]:
        return tuple(case for case in self.evaluation_cases if case.display)


@dataclass(frozen=True, slots=True)
class MeshGeometry:
    """Public damaged mesh plus a private proof that it can be repaired."""

    fixed_points: tuple[Point, ...]
    domain_polygon: tuple[Point, ...]
    completion_certificate: tuple[Point, ...]


@dataclass(frozen=True, slots=True)
class ScoredMesh:
    iteration: int
    label: str
    added_points: tuple[Point, ...]
    triangles: tuple[Triangle, ...]
    obtuse: tuple[bool, ...]
    obtuse_count: int
    angle_excess: float
    max_angle: float

    @property
    def rank(self) -> tuple[float, ...]:
        if self.obtuse_count == 0:
            return 0.0, float(len(self.added_points)), self.max_angle
        return float(self.obtuse_count), self.angle_excess, float(len(self.added_points))


@dataclass(frozen=True, slots=True)
class MeshCaseResult:
    case_id: str
    status: str
    candidate: ScoredMesh | None
    best: ScoredMesh


@dataclass(frozen=True, slots=True)
class MeshRound:
    iteration: int
    agent_summary: str
    algorithm: str
    algorithm_sha256: str
    code_changed: bool
    agent_seconds: float | None
    evaluation_seconds: float
    cases: tuple[MeshCaseResult, ...]
    error: str | None = None


def _positive_int(value: object, *, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise MeshDataError(f"{where} must be a positive integer")
    return value


def load_suite(path: Path) -> MeshSuite:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise MeshDataError(f"could not load mesh suite: {exc}") from exc
    if not isinstance(payload, dict):
        raise MeshDataError("mesh suite must be one JSON object")
    required = {"task_id", "statement", "generator_version", "cases"}
    if set(payload) != required:
        raise MeshDataError(f"mesh suite fields must be exactly {sorted(required)}")
    if payload["generator_version"] != GENERATOR_VERSION:
        raise MeshDataError(f"unsupported generator {payload['generator_version']!r}")
    for field in ("task_id", "statement"):
        if not isinstance(payload[field], str) or not payload[field].strip():
            raise MeshDataError(f"{field} must be a non-empty string")
    raw_cases = payload["cases"]
    if not isinstance(raw_cases, list) or not raw_cases:
        raise MeshDataError("cases must be a non-empty array")
    case_fields = {"id", "point_count", "seed", "scaffold_shape", "split", "display"}
    cases: list[MeshCase] = []
    for index, raw in enumerate(raw_cases):
        where = f"cases[{index}]"
        if not isinstance(raw, dict) or set(raw) != case_fields:
            raise MeshDataError(f"{where} fields must be exactly {sorted(case_fields)}")
        if not isinstance(raw["id"], str) or not raw["id"].strip():
            raise MeshDataError(f"{where}.id must be a non-empty string")
        split = raw["split"]
        if split not in {"training", "evaluation"}:
            raise MeshDataError(f"{where}.split must be training or evaluation")
        if not isinstance(raw["display"], bool) or raw["display"] and split != "evaluation":
            raise MeshDataError(f"{where}.display must identify an evaluation case")
        point_count = _positive_int(raw["point_count"], where=f"{where}.point_count")
        scaffold_shape = _shape(raw["scaffold_shape"], where=f"{where}.scaffold_shape")
        if point_count < 12 or math.prod(scaffold_shape) <= point_count:
            raise MeshDataError(f"{where} has an unsupported scale")
        cases.append(
            MeshCase(
                id=raw["id"].strip(),
                point_count=point_count,
                seed=_positive_int(raw["seed"], where=f"{where}.seed"),
                scaffold_shape=scaffold_shape,
                split=split,
                display=raw["display"],
            )
        )
    if len({case.id for case in cases}) != len(cases):
        raise MeshDataError("case ids must be unique")
    suite = MeshSuite(
        task_id=payload["task_id"].strip(),
        statement=payload["statement"].strip(),
        generator_version=payload["generator_version"],
        cases=tuple(cases),
    )
    for count in sorted({case.point_count for case in suite.cases}):
        if sum(case.point_count == count for case in suite.training_cases) != 1:
            raise MeshDataError(f"{count} points needs exactly one training case")
        evaluations = tuple(case for case in suite.evaluation_cases if case.point_count == count)
        if len(evaluations) < 2 or sum(case.display for case in evaluations) != 1:
            raise MeshDataError(f"{count} points needs evaluations and one display case")
    _validate_suite_geometry(suite)
    return suite


def _shape(value: object, *, where: str) -> tuple[int, int]:
    if not isinstance(value, list) or len(value) != 2:
        raise MeshDataError(f"{where} must be a two-integer array")
    shape = (
        _positive_int(value[0], where=f"{where}[0]"),
        _positive_int(value[1], where=f"{where}[1]"),
    )
    if min(shape) < 4:
        raise MeshDataError(f"{where} dimensions must be at least four")
    return shape


@cache
def generate_geometry(case: MeshCase) -> MeshGeometry:
    """Remove random interior nodes from a warped, locally irregular mesh."""

    rng = np.random.default_rng(case.seed)
    rows, columns = case.scaffold_shape
    row_height = math.sqrt(3.0) / 2.0
    phases = rng.uniform(0.0, 2.0 * math.pi, size=4)
    raw_points: list[Point] = []
    lattice_locations: list[tuple[int, int]] = []
    for row in range(rows):
        v = row / (rows - 1)
        for column in range(columns):
            u = column / (columns - 1)
            envelope = math.sin(math.pi * u) * math.sin(math.pi * v)
            warp_x = (
                _WARP_AMPLITUDE
                * envelope
                * (
                    0.65 * math.sin(2.0 * math.pi * u + phases[0])
                    + 0.45 * math.sin(3.0 * math.pi * v + phases[1])
                )
            )
            warp_y = (
                _WARP_AMPLITUDE
                * envelope
                * (
                    0.65 * math.sin(2.0 * math.pi * v + phases[2])
                    + 0.45 * math.sin(3.0 * math.pi * u + phases[3])
                )
            )
            if envelope:
                warp_x += float(rng.uniform(-_LOCAL_JITTER, _LOCAL_JITTER)) * envelope
                warp_y += float(rng.uniform(-_LOCAL_JITTER, _LOCAL_JITTER)) * envelope
            raw_points.append((column + 0.5 * row + warp_x, row_height * row + warp_y))
            lattice_locations.append((row, column))

    raw = np.asarray(raw_points, dtype=np.float64)
    center = (np.min(raw, axis=0) + np.max(raw, axis=0)) / 2.0
    scale = 0.88 / float(np.max(np.ptp(raw, axis=0)))
    transformed = (raw - center) * scale + 0.5
    all_points = tuple((float(point[0]), float(point[1])) for point in transformed)

    missing_count = len(all_points) - case.point_count
    repair_pool: list[int] = []
    for index, (row, column) in enumerate(lattice_locations):
        if 0 < row < rows - 1 and 0 < column < columns - 1:
            repair_pool.append(index)
    rng.shuffle(repair_pool)
    if len(repair_pool) < missing_count:
        raise MeshDataError(f"{case.id} cannot place enough interior defects")
    missing_indices = set(repair_pool[:missing_count])
    fixed = [point for index, point in enumerate(all_points) if index not in missing_indices]
    completion = [all_points[index] for index in repair_pool[:missing_count]]
    coordinates = np.asarray(fixed, dtype=np.float64)
    hull = ConvexHull(coordinates)
    domain = tuple(fixed[int(index)] for index in hull.vertices)
    return MeshGeometry(tuple(fixed), domain, tuple(completion))


def _point(value: object, *, where: str) -> Point:
    if not isinstance(value, list) or len(value) != 2:
        raise MeshDataError(f"{where} must be a two-number array")
    coordinates: list[float] = []
    for raw in value:
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise MeshDataError(f"{where} coordinates must be numbers")
        coordinate = float(raw)
        if not math.isfinite(coordinate) or not 0.0 <= coordinate <= 1.0:
            raise MeshDataError(f"{where} must lie inside the unit square")
        coordinates.append(coordinate)
    return coordinates[0], coordinates[1]


def _angles(points: np.ndarray, triangle: Triangle) -> tuple[float, float, float]:
    values: list[float] = []
    for vertex in range(3):
        origin = points[triangle[vertex]]
        left = points[triangle[(vertex + 1) % 3]] - origin
        right = points[triangle[(vertex + 2) % 3]] - origin
        denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
        if denominator <= 1e-15:
            raise MeshDataError("triangulation contains a degenerate edge")
        cosine = float(np.clip(np.dot(left, right) / denominator, -1.0, 1.0))
        values.append(math.degrees(math.acos(cosine)))
    return values[0], values[1], values[2]


def score_mesh(
    fixed_points: tuple[Point, ...],
    *,
    iteration: int,
    label: str,
    added_points: tuple[Point, ...],
) -> ScoredMesh:
    all_points = fixed_points + added_points
    try:
        triangulation = Delaunay(np.asarray(all_points, dtype=np.float64))
    except QhullError as exc:
        raise MeshDataError(f"points cannot be triangulated: {exc}") from exc
    triangles = tuple(tuple(int(value) for value in raw) for raw in triangulation.simplices)
    coordinates = np.asarray(all_points, dtype=np.float64)
    maxima: list[float] = []
    for triangle in triangles:
        maxima.append(max(_angles(coordinates, triangle)))
    flags = tuple(angle > 90.0 + _ANGLE_EPSILON for angle in maxima)
    return ScoredMesh(
        iteration=iteration,
        label=label,
        added_points=added_points,
        triangles=triangles,
        obtuse=flags,
        obtuse_count=sum(flags),
        angle_excess=math.fsum(max(0.0, angle - 90.0) for angle in maxima),
        max_angle=max(maxima),
    )


def _validate_suite_geometry(suite: MeshSuite) -> None:
    """Refuse challenges without both visible damage and a valid completion."""

    for case in suite.cases:
        geometry = generate_geometry(case)
        if len(geometry.fixed_points) != case.point_count:
            raise MeshDataError(f"{case.id} generated the wrong number of points")
        baseline = score_mesh(
            geometry.fixed_points, iteration=0, label="No added points", added_points=()
        )
        if baseline.obtuse_count == 0:
            raise MeshDataError(f"{case.id} is already non-obtuse")
        certificate = score_mesh(
            geometry.fixed_points,
            iteration=0,
            label="private feasibility certificate",
            added_points=geometry.completion_certificate,
        )
        if certificate.obtuse_count != 0:
            raise MeshDataError(
                f"{case.id} completion leaves {certificate.obtuse_count} obtuse triangles"
            )


def _inside_domain(point: Point, polygon: tuple[Point, ...]) -> bool:
    for start, end in zip(polygon, polygon[1:] + polygon[:1], strict=True):
        cross = (end[0] - start[0]) * (point[1] - start[1]) - (end[1] - start[1]) * (
            point[0] - start[0]
        )
        if cross < -1e-12:
            return False
    return True


def baseline_meshes(cases: tuple[MeshCase, ...]) -> dict[str, ScoredMesh]:
    return {
        case.id: score_mesh(
            generate_geometry(case).fixed_points,
            iteration=0,
            label="No added points",
            added_points=(),
        )
        for case in cases
    }


def parse_and_score_candidate(
    cases: tuple[MeshCase, ...], payload: object, *, iteration: int
) -> tuple[str, dict[str, ScoredMesh]]:
    if not isinstance(payload, dict) or set(payload) != {"algorithm", "cases"}:
        raise MeshDataError("optimizer output fields must be exactly algorithm and cases")
    algorithm = payload["algorithm"]
    if not isinstance(algorithm, str) or not algorithm.strip():
        raise MeshDataError("algorithm must be a non-empty string")
    raw_cases = payload["cases"]
    if not isinstance(raw_cases, list) or len(raw_cases) != len(cases):
        raise MeshDataError("optimizer must return every requested case exactly once")
    expected = {case.id: case for case in cases}
    scored: dict[str, ScoredMesh] = {}
    for index, raw in enumerate(raw_cases):
        where = f"cases[{index}]"
        if not isinstance(raw, dict) or set(raw) != {"id", "added_points"}:
            raise MeshDataError(f"{where} fields must be exactly id and added_points")
        case_id = raw["id"]
        if not isinstance(case_id, str) or case_id not in expected or case_id in scored:
            raise MeshDataError(f"unknown or duplicate case id {case_id!r}")
        case = expected[case_id]
        raw_points = raw["added_points"]
        if not isinstance(raw_points, list) or len(raw_points) > case.output_point_limit:
            raise MeshDataError(f"{where}.added_points exceeds the runtime safety limit")
        added = tuple(
            _point(value, where=f"{where}.added_points[{point_index}]")
            for point_index, value in enumerate(raw_points)
        )
        geometry = generate_geometry(case)
        fixed = geometry.fixed_points
        if len(set(added)) != len(added) or set(added).intersection(fixed):
            raise MeshDataError(f"{where}.added_points contains duplicates")
        if any(not _inside_domain(point, geometry.domain_polygon) for point in added):
            raise MeshDataError(f"{where}.added_points must stay inside the original hull")
        scored[case_id] = score_mesh(
            fixed,
            iteration=iteration,
            label=algorithm.strip(),
            added_points=added,
        )
    return algorithm.strip(), scored


def candidate_status(candidate: ScoredMesh, best: ScoredMesh) -> str:
    if candidate.rank < best.rank:
        return "improved"
    if candidate.rank > best.rank:
        return "regressed"
    return "matched-best"


def _mesh_payload(mesh: ScoredMesh, baseline: ScoredMesh) -> dict[str, Any]:
    return {
        "added_points": [list(point) for point in mesh.added_points],
        "triangles": [list(triangle) for triangle in mesh.triangles],
        "obtuse": list(mesh.obtuse),
        "obtuse_count": mesh.obtuse_count,
        "angle_excess": mesh.angle_excess,
        "max_angle": mesh.max_angle,
        "improvement_percent": (
            0.0
            if baseline.obtuse_count == 0
            else (baseline.obtuse_count - mesh.obtuse_count) / baseline.obtuse_count * 100.0
        ),
    }


def _public_agent_summary(summary: str) -> str:
    """Keep agent evidence while removing local Markdown link destinations."""

    return re.sub(r"\[([^\]\n]+)\]\(/[^)\n]+\)", r"\1", summary)


def demo_payload(
    suite: MeshSuite, *, rounds: tuple[MeshRound, ...], provenance: dict[str, Any]
) -> dict[str, Any]:
    if tuple(round_.iteration for round_ in rounds) != tuple(range(1, len(rounds) + 1)):
        raise MeshDataError("rounds must be consecutive and start at one")
    baselines = baseline_meshes(suite.evaluation_cases)
    cases: list[dict[str, Any]] = []
    for display_case in suite.display_cases:
        family = tuple(
            case for case in suite.evaluation_cases if case.point_count == display_case.point_count
        )
        baseline = baselines[display_case.id]
        frames: list[dict[str, Any]] = [
            {
                "iteration": 0,
                "status": "unanswered",
                "candidate": None,
                "best": _mesh_payload(baseline, baseline),
                "aggregate": {
                    "best_obtuse_per_100": math.fsum(
                        baselines[case.id].obtuse_count / case.point_count * 100.0
                        for case in family
                    )
                    / len(family),
                    "case_count": len(family),
                },
            }
        ]
        for round_ in rounds:
            by_id = {result.case_id: result for result in round_.cases}
            family_results = tuple(by_id[case.id] for case in family)
            result = by_id[display_case.id]
            frames.append(
                {
                    "iteration": round_.iteration,
                    "status": result.status,
                    "candidate": (
                        None
                        if result.candidate is None
                        else _mesh_payload(result.candidate, baseline)
                    ),
                    "best": _mesh_payload(result.best, baseline),
                    "aggregate": {
                        "best_obtuse_per_100": math.fsum(
                            item.best.obtuse_count / case.point_count * 100.0
                            for item, case in zip(family_results, family, strict=True)
                        )
                        / len(family),
                        "case_count": len(family),
                    },
                }
            )
        cases.append(
            {
                "id": display_case.id,
                "point_count": display_case.point_count,
                "evaluation_case_count": len(family),
                "fixed_points": [
                    list(point) for point in generate_geometry(display_case).fixed_points
                ],
                "domain_polygon": [
                    list(point) for point in generate_geometry(display_case).domain_polygon
                ],
                "solutions": frames,
            }
        )
    return {
        "schema_version": SCHEMA_VERSION,
        "source": "alphaapollo_feedback_loop_external_codex",
        "suite": {
            "task_id": suite.task_id,
            "generator_version": suite.generator_version,
            "objective": "non_obtuse_delaunay_with_few_free_steiner_points",
        },
        "run": {
            "algorithm": rounds[-1].algorithm if rounds else "no submitted solution",
            "iterations": [
                {
                    "iteration": round_.iteration,
                    "agent_summary": _public_agent_summary(round_.agent_summary),
                    "algorithm": round_.algorithm,
                    "code_changed": round_.code_changed,
                    "agent_seconds": round_.agent_seconds,
                    "evaluation_seconds": round_.evaluation_seconds,
                    "valid": round_.error is None,
                    "error": round_.error,
                }
                for round_ in rounds
            ],
            **provenance,
        },
        "cases": cases,
    }


def write_demo_javascript(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    path.write_text(f"window.MESH_SCALE_RUN={encoded};\n", encoding="utf-8")
