#!/usr/bin/env python3
"""Trusted geometry, candidate parsing, and replay export for the Steiner example.

The optimization agent owns ``optimizer.py``. This module owns the immutable
terminal family, candidate validation, objective calculation, and published
data contract. Neither the agent nor the browser can provide a trusted score.
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

SCHEMA_VERSION = 6
GENERATOR_VERSION = "random-field-mixture-lcg-v3"
_IMPROVEMENT_EPSILON = 1e-10

Point = tuple[float, ...]
Edge = tuple[int, int]


class SteinerDataError(ValueError):
    """An instance or optimizer output violates the demo contract."""


@dataclass(frozen=True, slots=True)
class ScaleCase:
    id: str
    terminal_count: int
    seed: int
    max_steiner_points: int
    minimum_improvement_percent: float
    split: str
    display: bool
    dimension: int = 2


@dataclass(frozen=True, slots=True)
class ScaleSuite:
    task_id: str
    statement: str
    generator_version: str
    cases: tuple[ScaleCase, ...]

    @property
    def training_cases(self) -> tuple[ScaleCase, ...]:
        return tuple(case for case in self.cases if case.split == "training")

    @property
    def evaluation_cases(self) -> tuple[ScaleCase, ...]:
        return tuple(case for case in self.cases if case.split == "evaluation")

    @property
    def display_cases(self) -> tuple[ScaleCase, ...]:
        return tuple(case for case in self.evaluation_cases if case.display)


@dataclass(frozen=True, slots=True)
class ScoredCandidate:
    iteration: int
    label: str
    steiner_points: tuple[Point, ...]
    length: float
    edges: tuple[Edge, ...]
    largest_edge: float
    degree_one_steiner: int
    degree_two_steiner: int


@dataclass(frozen=True, slots=True)
class RoundCaseResult:
    case_id: str
    status: str
    candidate: ScoredCandidate | None
    best: ScoredCandidate


@dataclass(frozen=True, slots=True)
class OptimizationRound:
    iteration: int
    agent_summary: str
    algorithm: str
    algorithm_sha256: str
    code_changed: bool
    agent_seconds: float | None
    evaluation_seconds: float
    cases: tuple[RoundCaseResult, ...]
    error: str | None = None


def _point(value: object, *, dimension: int, where: str) -> Point:
    if not isinstance(value, list) or len(value) != dimension:
        raise SteinerDataError(f"{where} must be a {dimension}-number JSON array")
    coordinates: list[float] = []
    for axis, raw in zip(("x", "y", "z")[:dimension], value, strict=True):
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise SteinerDataError(f"{where}.{axis} must be a number")
        coordinate = float(raw)
        if not math.isfinite(coordinate):
            raise SteinerDataError(f"{where}.{axis} must be finite")
        coordinates.append(coordinate)
    return tuple(coordinates)


def _positive_int(value: object, *, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise SteinerDataError(f"{where} must be a positive integer")
    return value


def _bounded_percent(value: object, *, where: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or not 0.0 < value < 100.0
    ):
        raise SteinerDataError(f"{where} must be finite and between 0 and 100")
    return float(value)


def load_suite(path: Path) -> ScaleSuite:
    """Load the immutable training and held-out case metadata."""

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise SteinerDataError(f"could not read instance {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise SteinerDataError(f"instance {path} is not valid JSON: {exc}") from exc
    if not isinstance(payload, list) or len(payload) != 1 or not isinstance(payload[0], dict):
        raise SteinerDataError("instance file must contain exactly one JSON object")
    raw = payload[0]
    required = {"task_id", "statement", "generator_version", "scales"}
    if set(raw) != required:
        raise SteinerDataError(
            f"instance fields must be exactly {sorted(required)}, got {sorted(raw)}"
        )
    for name in ("task_id", "statement", "generator_version"):
        if not isinstance(raw[name], str) or not raw[name].strip():
            raise SteinerDataError(f"instance {name} must be a non-empty string")
    if raw["generator_version"] != GENERATOR_VERSION:
        raise SteinerDataError(
            f"unsupported generator {raw['generator_version']!r}; expected {GENERATOR_VERSION!r}"
        )
    raw_scales = raw["scales"]
    if not isinstance(raw_scales, list) or not raw_scales:
        raise SteinerDataError("instance scales must be a non-empty array")

    fields = {
        "id",
        "terminal_count",
        "seed",
        "max_steiner_points",
        "minimum_improvement_percent",
        "split",
        "display",
        "dimension",
    }
    cases: list[ScaleCase] = []
    for index, raw_case in enumerate(raw_scales):
        where = f"scales[{index}]"
        if not isinstance(raw_case, dict) or set(raw_case) != fields:
            raise SteinerDataError(f"{where} fields must be exactly {sorted(fields)}")
        case_id = raw_case["id"]
        if not isinstance(case_id, str) or not case_id.strip():
            raise SteinerDataError(f"{where}.id must be a non-empty string")
        terminal_count = _positive_int(raw_case["terminal_count"], where=f"{where}.terminal_count")
        seed = _positive_int(raw_case["seed"], where=f"{where}.seed")
        maximum = _positive_int(raw_case["max_steiner_points"], where=f"{where}.max_steiner_points")
        if terminal_count < 3:
            raise SteinerDataError(f"{where}.terminal_count must be at least three")
        if maximum > terminal_count - 2:
            raise SteinerDataError(f"{where}.max_steiner_points may not exceed n - 2")
        split = raw_case["split"]
        if split not in {"training", "evaluation"}:
            raise SteinerDataError(f"{where}.split must be 'training' or 'evaluation'")
        display = raw_case["display"]
        if not isinstance(display, bool):
            raise SteinerDataError(f"{where}.display must be a boolean")
        if display and split != "evaluation":
            raise SteinerDataError(f"{where}.display is only valid for evaluation cases")
        dimension = _positive_int(raw_case["dimension"], where=f"{where}.dimension")
        if dimension not in {2, 3}:
            raise SteinerDataError(f"{where}.dimension must be two or three")
        cases.append(
            ScaleCase(
                id=case_id.strip(),
                terminal_count=terminal_count,
                seed=seed,
                max_steiner_points=maximum,
                minimum_improvement_percent=_bounded_percent(
                    raw_case["minimum_improvement_percent"],
                    where=f"{where}.minimum_improvement_percent",
                ),
                split=split,
                display=display,
                dimension=dimension,
            )
        )
    if len({case.id for case in cases}) != len(cases):
        raise SteinerDataError("scale case ids must be unique")
    suite = ScaleSuite(
        task_id=raw["task_id"].strip(),
        statement=raw["statement"].strip(),
        generator_version=raw["generator_version"],
        cases=tuple(cases),
    )
    families = {(case.dimension, case.terminal_count) for case in suite.cases}
    for dimension, terminal_count in families:
        training = [
            case
            for case in suite.training_cases
            if (case.dimension, case.terminal_count) == (dimension, terminal_count)
        ]
        evaluation = [
            case
            for case in suite.evaluation_cases
            if (case.dimension, case.terminal_count) == (dimension, terminal_count)
        ]
        displayed = [case for case in evaluation if case.display]
        if len(training) != 1:
            raise SteinerDataError(
                f"{dimension}D {terminal_count} terminals must have one training case"
            )
        if len(evaluation) < 2:
            raise SteinerDataError(
                f"{dimension}D {terminal_count} terminals needs at least two evaluations"
            )
        if len(displayed) != 1:
            raise SteinerDataError(
                f"{dimension}D {terminal_count} terminals must have one display case"
            )
    if len(suite.training_cases) != len(suite.display_cases):
        raise SteinerDataError("training and displayed scale families must match")
    return suite


def _lcg(seed: int) -> Iterator[float]:
    state = seed & 0xFFFFFFFF
    while True:
        state = (1664525 * state + 1013904223) & 0xFFFFFFFF
        yield state / 4294967296.0


def _fold_into_unit_interval(value: float, margin: float = 0.018) -> float:
    """Reflect a coordinate into the square without piling points on its boundary."""

    span = 1.0 - 2.0 * margin
    reflected = (value - margin) % (2.0 * span)
    if reflected > span:
        reflected = 2.0 * span - reflected
    return margin + reflected


def _normal_pair(random_values: Iterator[float]) -> Point:
    radius = math.sqrt(-2.0 * math.log(max(next(random_values), 1e-12)))
    angle = 2.0 * math.pi * next(random_values)
    return radius * math.cos(angle), radius * math.sin(angle)


def _allocate_counts(total: int, weights: tuple[float, ...]) -> tuple[int, ...]:
    scaled = [total * weight / math.fsum(weights) for weight in weights]
    counts = [math.floor(value) for value in scaled]
    remainder_order = sorted(
        range(len(weights)),
        key=lambda index: (scaled[index] - counts[index], -index),
        reverse=True,
    )
    for index in remainder_order[: total - sum(counts)]:
        counts[index] += 1
    return tuple(counts)


def _weighted_index(random_value: float, weights: list[float]) -> int:
    threshold = random_value * math.fsum(weights)
    cumulative = 0.0
    for index, weight in enumerate(weights):
        cumulative += weight
        if threshold < cumulative:
            return index
    return len(weights) - 1


def _cubic_bezier(control: tuple[Point, Point, Point, Point], t: float) -> Point:
    complement = 1.0 - t
    weights = (
        complement**3,
        3.0 * complement * complement * t,
        3.0 * complement * t * t,
        t**3,
    )
    return (
        math.fsum(weight * point[0] for weight, point in zip(weights, control, strict=True)),
        math.fsum(weight * point[1] for weight, point in zip(weights, control, strict=True)),
    )


def _generate_3d_terminals(case: ScaleCase) -> tuple[Point, ...]:
    """Generate a shuffled mix of 3D fields, clusters, and curved filaments."""

    random_values = _lcg(case.seed)
    background_count, cluster_count, filament_count = _allocate_counts(
        case.terminal_count,
        (0.34 + next(random_values), 0.45 + next(random_values), 0.28 + next(random_values)),
    )
    terminals: list[Point] = []
    for _ in range(background_count):
        x = 0.025 + 0.95 * next(random_values)
        y = 0.025 + 0.95 * next(random_values)
        z = 0.025 + 0.95 * next(random_values)
        warp = 0.045 * math.sin(2.0 * math.pi * (x + z))
        terminals.append(
            (
                _fold_into_unit_interval(x + warp),
                _fold_into_unit_interval(y + 0.04 * math.cos(2.0 * math.pi * (x - z))),
                _fold_into_unit_interval(z + 0.04 * math.sin(2.0 * math.pi * (x + y))),
            )
        )

    family_count = max(6, round(case.terminal_count ** (1.0 / 3.0)))
    centers = [
        (
            0.08 + 0.84 * next(random_values),
            0.08 + 0.84 * next(random_values),
            0.08 + 0.84 * next(random_values),
        )
        for _ in range(family_count)
    ]
    cluster_weights = [0.15 + next(random_values) for _ in centers]
    cluster_scales = [0.018 + 0.06 * next(random_values) for _ in centers]
    for _ in range(cluster_count):
        family = _weighted_index(next(random_values), cluster_weights)
        normal_x, normal_y = _normal_pair(random_values)
        normal_z, _ = _normal_pair(random_values)
        scale = cluster_scales[family]
        center = centers[family]
        terminals.append(
            tuple(
                _fold_into_unit_interval(center[axis] + scale * normal)
                for axis, normal in enumerate((normal_x, normal_y, normal_z))
            )
        )

    filament_family_count = max(4, round(case.terminal_count ** (1.0 / 3.0) / 1.7))
    filaments = [
        (
            tuple(tuple(0.05 + 0.90 * next(random_values) for _ in range(3)) for _ in range(4)),
            0.004 + 0.018 * next(random_values),
        )
        for _ in range(filament_family_count)
    ]
    for index in range(filament_count):
        control, width = filaments[index % len(filaments)]
        t = (next(random_values) + next(random_values)) / 2.0
        complement = 1.0 - t
        weights = (
            complement**3,
            3.0 * complement * complement * t,
            3.0 * complement * t * t,
            t**3,
        )
        center = tuple(
            math.fsum(weight * point[axis] for weight, point in zip(weights, control, strict=True))
            for axis in range(3)
        )
        normal_x, normal_y = _normal_pair(random_values)
        normal_z, _ = _normal_pair(random_values)
        terminals.append(
            tuple(
                _fold_into_unit_interval(center[axis] + width * normal)
                for axis, normal in enumerate((normal_x, normal_y, normal_z))
            )
        )

    for index in range(len(terminals) - 1, 0, -1):
        swap_index = int(next(random_values) * (index + 1))
        terminals[index], terminals[swap_index] = terminals[swap_index], terminals[index]
    if len(terminals) != case.terminal_count or len(set(terminals)) != case.terminal_count:
        raise RuntimeError(f"generator {GENERATOR_VERSION} produced invalid 3D terminals")
    return tuple(terminals)


def generate_terminals(case: ScaleCase) -> tuple[Point, ...]:
    """Generate a shuffled mixture of random fields, clusters, curves, and arcs."""

    if case.dimension == 3:
        return _generate_3d_terminals(case)

    random_values = _lcg(case.seed)
    mixture_weights = (
        0.24 + 0.22 * next(random_values),
        0.22 + 0.20 * next(random_values),
        0.16 + 0.18 * next(random_values),
        0.10 + 0.14 * next(random_values),
    )
    background_count, clustered_count, filament_count, arc_count = _allocate_counts(
        case.terminal_count,
        mixture_weights,
    )
    terminals: list[Point] = []

    # A seed-specific smooth field warps independent uniform samples into broad,
    # irregular density changes without creating a visible lattice.
    phase_x = 2.0 * math.pi * next(random_values)
    phase_y = 2.0 * math.pi * next(random_values)
    frequency_x = 1 + int(4 * next(random_values))
    frequency_y = 1 + int(4 * next(random_values))
    for _ in range(background_count):
        source_x = next(random_values)
        source_y = next(random_values)
        x = source_x + 0.065 * math.sin(2.0 * math.pi * frequency_x * source_y + phase_x)
        x += 0.025 * math.sin(2.0 * math.pi * (source_x + source_y) + phase_y)
        y = source_y + 0.065 * math.sin(2.0 * math.pi * frequency_y * source_x + phase_y)
        y += 0.025 * math.cos(2.0 * math.pi * (source_x - source_y) + phase_x)
        terminals.append(
            (
                _fold_into_unit_interval(0.025 + 0.95 * x),
                _fold_into_unit_interval(0.025 + 0.95 * y),
            )
        )

    # Unequally weighted anisotropic clusters vary independently in scale,
    # orientation, and curvature; point allocation is random rather than cyclic.
    cluster_family_count = max(5, round(math.sqrt(case.terminal_count) / 2.5))
    clusters: list[tuple[float, float, float, float, float, float]] = []
    cluster_weights: list[float] = []
    for _ in range(cluster_family_count):
        center_x = 0.07 + 0.86 * next(random_values)
        center_y = 0.07 + 0.86 * next(random_values)
        angle = next(random_values) * math.pi
        major = 0.018 + 0.052 * next(random_values)
        minor = major * (0.22 + 0.68 * next(random_values))
        bend = 1.4 * (next(random_values) - 0.5)
        clusters.append((center_x, center_y, angle, major, minor, bend))
        cluster_weights.append(0.15 + next(random_values) ** 2)
    for _ in range(clustered_count):
        family = _weighted_index(next(random_values), cluster_weights)
        center_x, center_y, angle, major, minor, bend = clusters[family]
        normal_x, normal_y = _normal_pair(random_values)
        along = normal_x * major
        across = normal_y * minor + bend * along * along / major
        terminals.append(
            (
                _fold_into_unit_interval(
                    center_x + along * math.cos(angle) - across * math.sin(angle)
                ),
                _fold_into_unit_interval(
                    center_y + along * math.sin(angle) + across * math.cos(angle)
                ),
            )
        )

    # Several random cubic filaments create crossings and long-range structure.
    filament_family_count = max(3, round(math.sqrt(case.terminal_count) / 6.5))
    filaments: list[tuple[tuple[Point, Point, Point, Point], float]] = []
    filament_weights: list[float] = []
    for _ in range(filament_family_count):
        control = tuple(
            (0.04 + 0.92 * next(random_values), 0.04 + 0.92 * next(random_values)) for _ in range(4)
        )
        filaments.append((control, 0.004 + 0.018 * next(random_values)))
        filament_weights.append(0.2 + next(random_values))
    for _ in range(filament_count):
        family = _weighted_index(next(random_values), filament_weights)
        control, width = filaments[family]
        t = (next(random_values) + next(random_values)) / 2.0
        x, y = _cubic_bezier(control, t)
        complement = 1.0 - t
        derivative_x = (
            3.0 * complement * complement * (control[1][0] - control[0][0])
            + 6.0 * complement * t * (control[2][0] - control[1][0])
            + 3.0 * t * t * (control[3][0] - control[2][0])
        )
        derivative_y = (
            3.0 * complement * complement * (control[1][1] - control[0][1])
            + 6.0 * complement * t * (control[2][1] - control[1][1])
            + 3.0 * t * t * (control[3][1] - control[2][1])
        )
        tangent_length = max(math.hypot(derivative_x, derivative_y), 1e-12)
        perpendicular_x = -derivative_y / tangent_length
        perpendicular_y = derivative_x / tangent_length
        normal, _ = _normal_pair(random_values)
        terminals.append(
            (
                _fold_into_unit_interval(x + perpendicular_x * normal * width),
                _fold_into_unit_interval(y + perpendicular_y * normal * width),
            )
        )

    # Partial ellipses add curved pockets that are neither clusters nor paths.
    arc_family_count = max(3, round(math.sqrt(case.terminal_count) / 8.0))
    arcs: list[tuple[float, float, float, float, float, float, float]] = []
    arc_weights: list[float] = []
    for _ in range(arc_family_count):
        arcs.append(
            (
                0.12 + 0.76 * next(random_values),
                0.12 + 0.76 * next(random_values),
                0.07 + 0.22 * next(random_values),
                0.35 + 0.60 * next(random_values),
                2.0 * math.pi * next(random_values),
                math.pi * (0.35 + 1.35 * next(random_values)),
                0.004 + 0.014 * next(random_values),
            )
        )
        arc_weights.append(0.2 + next(random_values))
    for _ in range(arc_count):
        family = _weighted_index(next(random_values), arc_weights)
        center_x, center_y, radius, ratio, start, span, width = arcs[family]
        angle = start + span * next(random_values)
        radial_noise, _ = _normal_pair(random_values)
        noisy_radius = radius + radial_noise * width
        terminals.append(
            (
                _fold_into_unit_interval(center_x + noisy_radius * math.cos(angle)),
                _fold_into_unit_interval(center_y + ratio * noisy_radius * math.sin(angle)),
            )
        )

    # Input order carries no spatial grouping that an optimizer can exploit by index.
    for index in range(len(terminals) - 1, 0, -1):
        swap_index = int(next(random_values) * (index + 1))
        terminals[index], terminals[swap_index] = terminals[swap_index], terminals[index]

    if len(terminals) != case.terminal_count:
        raise RuntimeError(f"generator {GENERATOR_VERSION} produced the wrong point count")
    if len(set(terminals)) != case.terminal_count:
        raise RuntimeError(f"generator {GENERATOR_VERSION} produced duplicate terminals")
    return tuple(terminals)


def minimum_spanning_tree(
    points: tuple[Point, ...],
) -> tuple[float, tuple[Edge, ...], float]:
    """Return a deterministic complete-graph Euclidean MST using vectorized Prim."""

    if not points:
        raise SteinerDataError("an MST requires at least one point")
    coordinates = np.asarray(points, dtype=np.float64)
    if (
        coordinates.ndim != 2
        or coordinates.shape[0] != len(points)
        or coordinates.shape[1] not in {2, 3}
        or not np.isfinite(coordinates).all()
    ):
        raise SteinerDataError("MST points must be a finite n-by-2 or n-by-3 array")
    count = len(points)
    available = np.ones(count, dtype=np.bool_)
    best_squared = np.full(count, np.inf, dtype=np.float64)
    parent = np.full(count, -1, dtype=np.int32)
    best_squared[0] = 0.0
    edges: list[Edge] = []
    lengths: list[float] = []
    for _ in range(count):
        current = int(np.argmin(np.where(available, best_squared, np.inf)))
        if not available[current] or not math.isfinite(float(best_squared[current])):
            raise SteinerDataError("complete Euclidean graph unexpectedly became disconnected")
        available[current] = False
        if parent[current] >= 0:
            edges.append((int(parent[current]), current))
            lengths.append(math.sqrt(float(best_squared[current])))
        delta = coordinates - coordinates[current]
        distance_squared = np.einsum("ij,ij->i", delta, delta)
        better = available & (distance_squared < best_squared)
        best_squared[better] = distance_squared[better]
        parent[better] = current
        ties = available & (distance_squared == best_squared) & ((parent < 0) | (current < parent))
        parent[ties] = current
    return math.fsum(lengths), tuple(edges), max(lengths, default=0.0)


def _validate_steiner_points(
    case: ScaleCase,
    terminals: tuple[Point, ...],
    value: object,
    *,
    where: str,
) -> tuple[Point, ...]:
    if not isinstance(value, list):
        raise SteinerDataError(f"{where} must be an array")
    if len(value) > case.max_steiner_points:
        raise SteinerDataError(
            f"{where} contains {len(value)} points; maximum is {case.max_steiner_points}"
        )
    points = tuple(
        _point(raw, dimension=case.dimension, where=f"{where}[{index}]")
        for index, raw in enumerate(value)
    )
    if len(set(points)) != len(points):
        raise SteinerDataError(f"{where} contains duplicate points")
    if set(points).intersection(terminals):
        raise SteinerDataError(f"{where} repeats a fixed terminal")
    for index, point in enumerate(points):
        if any(not 0.0 <= coordinate <= 1.0 for coordinate in point):
            raise SteinerDataError(f"{where}[{index}] lies outside the unit cube")
    return points


def _validate_tree_edges(
    points: tuple[Point, ...],
    value: object,
    *,
    where: str,
) -> tuple[Edge, ...]:
    if not isinstance(value, list):
        raise SteinerDataError(f"{where} must be an array")
    expected_count = len(points) - 1
    if len(value) != expected_count:
        raise SteinerDataError(
            f"{where} must contain exactly {expected_count} edges for {len(points)} nodes"
        )

    edges: list[Edge] = []
    seen: set[Edge] = set()
    parent = list(range(len(points)))

    def find(vertex: int) -> int:
        while parent[vertex] != vertex:
            parent[vertex] = parent[parent[vertex]]
            vertex = parent[vertex]
        return vertex

    for index, raw in enumerate(value):
        edge_where = f"{where}[{index}]"
        if not isinstance(raw, list) or len(raw) != 2:
            raise SteinerDataError(f"{edge_where} must be a two-integer array")
        if any(isinstance(vertex, bool) or not isinstance(vertex, int) for vertex in raw):
            raise SteinerDataError(f"{edge_where} must contain integers")
        first, second = raw
        if not 0 <= first < len(points) or not 0 <= second < len(points):
            raise SteinerDataError(f"{edge_where} references a node outside [0, {len(points) - 1}]")
        if first == second:
            raise SteinerDataError(f"{edge_where} is a self-loop")
        edge = (min(first, second), max(first, second))
        if edge in seen:
            raise SteinerDataError(f"{edge_where} duplicates edge {edge}")
        seen.add(edge)
        first_root = find(first)
        second_root = find(second)
        if first_root == second_root:
            raise SteinerDataError(f"{edge_where} creates a cycle")
        parent[first_root] = second_root
        edges.append(edge)

    root = find(0)
    if any(find(vertex) != root for vertex in range(1, len(points))):
        raise SteinerDataError(f"{where} does not connect every node")
    return tuple(edges)


def score_candidate(
    terminals: tuple[Point, ...],
    *,
    iteration: int,
    label: str,
    steiner_points: tuple[Point, ...],
    edges: tuple[Edge, ...],
) -> ScoredCandidate:
    points = terminals + steiner_points
    edge_lengths = [math.dist(points[first], points[second]) for first, second in edges]
    degrees = [0] * len(points)
    for first, second in edges:
        degrees[first] += 1
        degrees[second] += 1
    steiner_degrees = degrees[len(terminals) :]
    return ScoredCandidate(
        iteration=iteration,
        label=label,
        steiner_points=steiner_points,
        length=math.fsum(edge_lengths),
        edges=edges,
        largest_edge=max(edge_lengths, default=0.0),
        degree_one_steiner=sum(degree == 1 for degree in steiner_degrees),
        degree_two_steiner=sum(degree == 2 for degree in steiner_degrees),
    )


def baseline_candidates(cases: tuple[ScaleCase, ...]) -> dict[str, ScoredCandidate]:
    """Compute the explicit terminal-only MST baseline for each case."""

    baselines: dict[str, ScoredCandidate] = {}
    for case in cases:
        terminals = generate_terminals(case)
        _, edges, _ = minimum_spanning_tree(terminals)
        baselines[case.id] = score_candidate(
            terminals,
            iteration=0,
            label="Terminal-only minimum spanning tree",
            steiner_points=(),
            edges=edges,
        )
    return baselines


def parse_and_score_candidate(
    cases: tuple[ScaleCase, ...],
    payload: object,
    *,
    iteration: int,
) -> tuple[str, dict[str, ScoredCandidate]]:
    """Strictly parse explicit trees and sum only their submitted edges."""

    if not isinstance(payload, dict) or set(payload) != {"algorithm", "cases"}:
        raise SteinerDataError("optimizer output fields must be exactly 'algorithm' and 'cases'")
    algorithm = payload["algorithm"]
    if not isinstance(algorithm, str) or not algorithm.strip():
        raise SteinerDataError("optimizer output algorithm must be a non-empty string")
    raw_cases = payload["cases"]
    if not isinstance(raw_cases, list) or len(raw_cases) != len(cases):
        raise SteinerDataError("optimizer output must contain every requested case exactly once")

    expected = {case.id: case for case in cases}
    scored: dict[str, ScoredCandidate] = {}
    for index, raw_case in enumerate(raw_cases):
        where = f"cases[{index}]"
        required = {"id", "steiner_points", "edges"}
        if not isinstance(raw_case, dict) or set(raw_case) != required:
            raise SteinerDataError(f"{where} fields must be exactly {sorted(required)}")
        case_id = raw_case["id"]
        if not isinstance(case_id, str) or case_id not in expected or case_id in scored:
            raise SteinerDataError(f"unknown or duplicate optimizer case id {case_id!r}")
        case = expected[case_id]
        terminals = generate_terminals(case)
        points = _validate_steiner_points(
            case,
            terminals,
            raw_case["steiner_points"],
            where=f"{where}.steiner_points",
        )
        all_points = terminals + points
        edges = _validate_tree_edges(
            all_points,
            raw_case["edges"],
            where=f"{where}.edges",
        )
        scored[case.id] = score_candidate(
            terminals,
            iteration=iteration,
            label=algorithm.strip(),
            steiner_points=points,
            edges=edges,
        )
    return algorithm.strip(), scored


def candidate_status(candidate: ScoredCandidate, best: ScoredCandidate) -> str:
    """Classify a valid raw candidate against the best score seen before it."""

    if candidate.length < best.length - _IMPROVEMENT_EPSILON:
        return "improved"
    if candidate.length > best.length + _IMPROVEMENT_EPSILON:
        return "regressed"
    return "matched-best"


def _candidate_payload(candidate: ScoredCandidate, baseline: float) -> dict[str, Any]:
    return {
        "steiner_points": [list(point) for point in candidate.steiner_points],
        "edges": [list(edge) for edge in candidate.edges],
        "length": candidate.length,
        "largest_edge": candidate.largest_edge,
        "degree_one_steiner": candidate.degree_one_steiner,
        "degree_two_steiner": candidate.degree_two_steiner,
        "improvement_percent": (baseline - candidate.length) / baseline * 100.0,
    }


def demo_payload(
    suite: ScaleSuite,
    *,
    rounds: tuple[OptimizationRound, ...],
    provenance: dict[str, Any],
) -> dict[str, Any]:
    """Build the single schema consumed by the Canvas replay."""

    expected_iterations = tuple(range(1, len(rounds) + 1))
    if tuple(round_.iteration for round_ in rounds) != expected_iterations:
        raise SteinerDataError("optimization rounds must be consecutive and start at one")
    baselines = baseline_candidates(suite.evaluation_cases)
    cases = []
    for case in suite.display_cases:
        family = tuple(
            candidate
            for candidate in suite.evaluation_cases
            if (candidate.dimension, candidate.terminal_count)
            == (case.dimension, case.terminal_count)
        )
        baseline = baselines[case.id]
        frames = [
            {
                "iteration": 0,
                "status": "unanswered",
                "representative_status": "unanswered",
                "candidate": None,
                "best": _candidate_payload(baseline, baseline.length),
                "aggregate": {
                    "candidate_normalized_length": None,
                    "best_normalized_length": 1.0,
                    "candidate_improvement_percent": None,
                    "best_improvement_percent": 0.0,
                    "case_count": len(family),
                },
            }
        ]
        previous_aggregate_best = 1.0
        for round_ in rounds:
            results_by_id = {item.case_id: item for item in round_.cases}
            if any(candidate.id not in results_by_id for candidate in family):
                raise SteinerDataError(
                    f"round {round_.iteration} is missing evaluation cases for "
                    f"{case.dimension}D {case.terminal_count} terminals"
                )
            family_results = tuple(results_by_id[candidate.id] for candidate in family)
            result = results_by_id[case.id]
            raw_normalized = (
                None
                if any(item.candidate is None for item in family_results)
                else math.fsum(
                    item.candidate.length / baselines[item.case_id].length
                    for item in family_results
                    if item.candidate is not None
                )
                / len(family_results)
            )
            best_normalized = math.fsum(
                item.best.length / baselines[item.case_id].length for item in family_results
            ) / len(family_results)
            if raw_normalized is None:
                aggregate_status = "invalid"
            elif best_normalized < previous_aggregate_best - _IMPROVEMENT_EPSILON:
                aggregate_status = "improved"
            elif raw_normalized > previous_aggregate_best + _IMPROVEMENT_EPSILON:
                aggregate_status = "regressed"
            else:
                aggregate_status = "matched-best"
            previous_aggregate_best = min(previous_aggregate_best, best_normalized)
            frames.append(
                {
                    "iteration": round_.iteration,
                    "status": aggregate_status,
                    "representative_status": result.status,
                    "candidate": (
                        None
                        if result.candidate is None
                        else _candidate_payload(result.candidate, baseline.length)
                    ),
                    "best": _candidate_payload(result.best, baseline.length),
                    "aggregate": {
                        "candidate_normalized_length": raw_normalized,
                        "best_normalized_length": best_normalized,
                        "candidate_improvement_percent": (
                            None if raw_normalized is None else (1.0 - raw_normalized) * 100.0
                        ),
                        "best_improvement_percent": (1.0 - best_normalized) * 100.0,
                        "case_count": len(family),
                    },
                }
            )
        cases.append(
            {
                "id": case.id,
                "dimension": case.dimension,
                "terminal_count": case.terminal_count,
                "max_steiner_points": case.max_steiner_points,
                "minimum_improvement_percent": case.minimum_improvement_percent,
                "evaluation_case_count": len(family),
                "terminals": [list(point) for point in generate_terminals(case)],
                "solutions": frames,
            }
        )
    iteration_metadata = [
        {
            "iteration": round_.iteration,
            "agent_summary": round_.agent_summary,
            "algorithm": round_.algorithm,
            "algorithm_sha256": round_.algorithm_sha256,
            "code_changed": round_.code_changed,
            "agent_seconds": round_.agent_seconds,
            "evaluation_seconds": round_.evaluation_seconds,
            "valid": round_.error is None,
            "error": round_.error,
        }
        for round_ in rounds
    ]
    latest_algorithm = rounds[-1].algorithm if rounds else "no submitted solution"
    return {
        "schema_version": SCHEMA_VERSION,
        "source": "alphaapollo_feedback_loop_external_codex",
        "suite": {
            "task_id": suite.task_id,
            "generator_version": suite.generator_version,
            "objective": "explicit_tree_length",
            "training_case_count": len(suite.training_cases),
            "evaluation_case_count": len(suite.evaluation_cases),
        },
        "run": {
            "algorithm": latest_algorithm,
            "iterations": iteration_metadata,
            **provenance,
        },
        "cases": cases,
    }


def write_demo_javascript(payload: dict[str, Any], path: Path) -> None:
    """Write a classic-script assignment so the static page can load the replay."""

    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    path.write_text(f"window.STEINER_SCALE_RUN={encoded};\n", encoding="utf-8")


def _score_command(arguments: argparse.Namespace) -> int:
    suite = load_suite(arguments.instance)
    try:
        payload = json.loads(arguments.candidate.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SteinerDataError(f"candidate is not valid JSON: {exc}") from exc
    algorithm, scored = parse_and_score_candidate(
        suite.evaluation_cases,
        payload,
        iteration=1,
    )
    print(
        json.dumps(
            {
                "algorithm": algorithm,
                "cases": [
                    {
                        "id": case.id,
                        "length": scored[case.id].length,
                        "steiner_points": len(scored[case.id].steiner_points),
                    }
                    for case in suite.evaluation_cases
                ],
            },
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
    )
    return 0


def _argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    score = subparsers.add_parser("score", help="recompute one optimizer candidate")
    score.add_argument("--instance", type=Path, required=True)
    score.add_argument("--candidate", type=Path, required=True)
    score.set_defaults(handler=_score_command)
    return parser


def main() -> int:
    arguments = _argument_parser().parse_args()
    try:
        return int(arguments.handler(arguments))
    except (SteinerDataError, OSError) as exc:
        print(f"evaluation failed: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
