#!/usr/bin/env python3
"""Run a network-free CGAL boundary smoke on a deterministic creased cube."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path
from typing import Any

from examples.math.cgal_remeshing.contracts import FIXTURE_ID, CgalToolSession
from examples.math.cgal_remeshing.problem import invariant_errors
from examples.math.cgal_remeshing.runner import DEFAULT_IMAGE, CgalToolRunner

SMOKE_FACE_BUDGET = 300


def write_small_fixture(path: Path, *, divisions: int = 6) -> None:
    """Write one closed triangulated cube with shared edges and sharp creases."""

    if divisions < 4:
        raise ValueError("smoke fixture divisions must be at least 4")
    limit = divisions
    frames = (
        ((limit, -limit, -limit), (0, 2, 0), (0, 0, 2)),
        ((-limit, -limit, -limit), (0, 0, 2), (0, 2, 0)),
        ((-limit, limit, -limit), (0, 0, 2), (2, 0, 0)),
        ((-limit, -limit, -limit), (2, 0, 0), (0, 0, 2)),
        ((-limit, -limit, limit), (2, 0, 0), (0, 2, 0)),
        ((-limit, -limit, -limit), (0, 2, 0), (2, 0, 0)),
    )
    vertices: list[tuple[int, int, int]] = []
    vertex_ids: dict[tuple[int, int, int], int] = {}
    faces: list[tuple[int, int, int]] = []

    def vertex_id(point: tuple[int, int, int]) -> int:
        existing = vertex_ids.get(point)
        if existing is not None:
            return existing
        index = len(vertices)
        vertex_ids[point] = index
        vertices.append(point)
        return index

    for origin, u_step, v_step in frames:
        grid: list[list[int]] = []
        for u_index in range(divisions + 1):
            row: list[int] = []
            for v_index in range(divisions + 1):
                point = tuple(
                    origin[axis] + u_step[axis] * u_index + v_step[axis] * v_index
                    for axis in range(3)
                )
                row.append(vertex_id(point))
            grid.append(row)
        for u_index in range(divisions):
            for v_index in range(divisions):
                low = grid[u_index][v_index]
                right = grid[u_index + 1][v_index]
                high = grid[u_index + 1][v_index + 1]
                left = grid[u_index][v_index + 1]
                faces.extend(((low, right, high), (low, high, left)))

    lines = ["OFF", f"{len(vertices)} {len(faces)} 0"]
    lines.extend(
        " ".join(f"{coordinate / divisions:.17g}" for coordinate in point) for point in vertices
    )
    lines.extend(f"3 {a} {b} {c}" for a, b, c in faces)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_smoke(*, image: str = DEFAULT_IMAGE) -> dict[str, Any]:
    """Execute one bounded real-tool candidate without network or model calls."""

    with tempfile.TemporaryDirectory(prefix="alphaapollo-cgal-small-") as directory:
        root = Path(directory)
        reference = root / "creased-cube.off"
        write_small_fixture(reference)
        runner = CgalToolRunner(
            root,
            reference_mesh=reference,
            image=image,
            timeout_s=180,
            face_budget=SMOKE_FACE_BUDGET,
        )
        session = CgalToolSession(runner)
        baseline = session.invoke(
            call_id="small-initialize",
            arguments={"fixture_id": FIXTURE_ID, "action": "initialize"},
        )
        candidate = session.invoke(
            call_id="small-rebalance",
            arguments={
                "fixture_id": FIXTURE_ID,
                "action": "rebalance",
                "snapshot_id": baseline.result["snapshot_id"],
                "focus_token": _feedback_token(baseline.result, "hotspots", "silhouette"),
                "donor_token": _feedback_token(baseline.result, "donors", "flat"),
                "batch_faces": 100,
                "target_edge_scale": 0.9,
                "placement_policy": "bounded_normal_change",
                "prior_call_id": baseline.request.call_id,
            },
        )
        errors = invariant_errors(
            candidate.result["metrics"],
            baseline.result["metrics"],
            face_budget=SMOKE_FACE_BUDGET,
        )
        if errors:
            raise RuntimeError("small CGAL smoke failed invariants: " + "; ".join(errors))
        return {
            "engine_version": candidate.result["engine_version"],
            "face_budget": SMOKE_FACE_BUDGET,
            "baseline": baseline.result["metrics"],
            "candidate": candidate.result["metrics"],
        }


def _feedback_token(result: dict[str, Any], group: str, kind: str) -> str:
    for item in result.get(group, []):
        if isinstance(item, dict) and item.get("kind") == kind:
            token = item.get("token")
            if isinstance(token, str):
                return token
    raise RuntimeError(f"CGAL smoke result did not issue a {group} token for {kind!r}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", default=DEFAULT_IMAGE)
    arguments = parser.parse_args()
    print(json.dumps(run_smoke(image=arguments.image), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["SMOKE_FACE_BUDGET", "run_smoke", "write_small_fixture"]
