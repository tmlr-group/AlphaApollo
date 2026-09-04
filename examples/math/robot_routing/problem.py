#!/usr/bin/env python3
"""Trusted robot-routing instances, simulation, scoring, and replay export."""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1
GENERATOR_VERSION = "warehouse-aisles-lcg-v1"
MOVES = {
    "U": (0, -1),
    "D": (0, 1),
    "L": (-1, 0),
    "R": (1, 0),
    "W": (0, 0),
}

Cell = tuple[int, int]


class MapfDataError(ValueError):
    """An instance or planner output violates the MAPF demo contract."""


@dataclass(frozen=True, slots=True)
class GridCase:
    id: str
    width: int
    height: int
    agent_count: int
    seed: int
    max_steps: int
    split: str
    display: bool


@dataclass(frozen=True, slots=True)
class MapSuite:
    task_id: str
    statement: str
    generator_version: str
    cases: tuple[GridCase, ...]

    @property
    def training_cases(self) -> tuple[GridCase, ...]:
        return tuple(case for case in self.cases if case.split == "training")

    @property
    def evaluation_cases(self) -> tuple[GridCase, ...]:
        return tuple(case for case in self.cases if case.split == "evaluation")

    @property
    def display_cases(self) -> tuple[GridCase, ...]:
        return tuple(case for case in self.evaluation_cases if case.display)


@dataclass(frozen=True, slots=True)
class Agent:
    start: Cell
    goal: Cell


@dataclass(frozen=True, slots=True)
class WarehouseInstance:
    case: GridCase
    obstacles: frozenset[Cell]
    agents: tuple[Agent, ...]


@dataclass(frozen=True, slots=True)
class CollisionSample:
    time: int
    kind: str
    cells: tuple[Cell, ...]


@dataclass(frozen=True, slots=True)
class ScoredPlan:
    iteration: int
    label: str
    paths: tuple[str, ...]
    invalid_moves: int
    unfinished_agents: int
    vertex_collisions: int
    edge_swaps: int
    makespan: int
    total_cost: int
    move_steps: int
    wait_steps: int
    lower_bound_makespan: int
    lower_bound_total_cost: int
    collision_samples: tuple[CollisionSample, ...]

    @property
    def collisions(self) -> int:
        return self.vertex_collisions + self.edge_swaps

    @property
    def feasible(self) -> bool:
        return self.invalid_moves == 0 and self.unfinished_agents == 0 and self.collisions == 0

    @property
    def quality_key(self) -> tuple[int, int, int, int, int]:
        return (
            self.invalid_moves,
            self.unfinished_agents,
            self.collisions,
            self.makespan,
            self.total_cost,
        )


@dataclass(frozen=True, slots=True)
class RoundCaseResult:
    case_id: str
    status: str
    candidate: ScoredPlan | None
    best: ScoredPlan | None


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


def _positive_int(value: object, *, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise MapfDataError(f"{where} must be a positive integer")
    return value


def load_suite(path: Path) -> MapSuite:
    """Load immutable public-training and held-out warehouse metadata."""

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise MapfDataError(f"could not read instance {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise MapfDataError(f"instance {path} is not valid JSON: {exc}") from exc
    if not isinstance(payload, list) or len(payload) != 1 or not isinstance(payload[0], dict):
        raise MapfDataError("instance file must contain exactly one JSON object")
    raw = payload[0]
    required = {"task_id", "statement", "generator_version", "cases"}
    if set(raw) != required:
        raise MapfDataError(f"instance fields must be exactly {sorted(required)}")
    for name in ("task_id", "statement", "generator_version"):
        if not isinstance(raw[name], str) or not raw[name].strip():
            raise MapfDataError(f"instance {name} must be a non-empty string")
    if raw["generator_version"] != GENERATOR_VERSION:
        raise MapfDataError(
            f"unsupported generator {raw['generator_version']!r}; expected {GENERATOR_VERSION!r}"
        )
    raw_cases = raw["cases"]
    if not isinstance(raw_cases, list) or not raw_cases:
        raise MapfDataError("instance cases must be a non-empty array")

    fields = {
        "id",
        "width",
        "height",
        "agent_count",
        "seed",
        "max_steps",
        "split",
        "display",
    }
    cases: list[GridCase] = []
    for index, raw_case in enumerate(raw_cases):
        where = f"cases[{index}]"
        if not isinstance(raw_case, dict) or set(raw_case) != fields:
            raise MapfDataError(f"{where} fields must be exactly {sorted(fields)}")
        case_id = raw_case["id"]
        if not isinstance(case_id, str) or not case_id.strip():
            raise MapfDataError(f"{where}.id must be a non-empty string")
        width = _positive_int(raw_case["width"], where=f"{where}.width")
        height = _positive_int(raw_case["height"], where=f"{where}.height")
        agent_count = _positive_int(raw_case["agent_count"], where=f"{where}.agent_count")
        seed = _positive_int(raw_case["seed"], where=f"{where}.seed")
        max_steps = _positive_int(raw_case["max_steps"], where=f"{where}.max_steps")
        if width < 15 or height < 15:
            raise MapfDataError(f"{where} grid dimensions must be at least 15")
        if max_steps < width + height:
            raise MapfDataError(f"{where}.max_steps must cover at least width + height")
        split = raw_case["split"]
        if split not in {"training", "evaluation"}:
            raise MapfDataError(f"{where}.split must be 'training' or 'evaluation'")
        display = raw_case["display"]
        if not isinstance(display, bool):
            raise MapfDataError(f"{where}.display must be a boolean")
        if display and split != "evaluation":
            raise MapfDataError(f"{where}.display is only valid for evaluation cases")
        cases.append(
            GridCase(
                id=case_id.strip(),
                width=width,
                height=height,
                agent_count=agent_count,
                seed=seed,
                max_steps=max_steps,
                split=split,
                display=display,
            )
        )
    if len({case.id for case in cases}) != len(cases):
        raise MapfDataError("case ids must be unique")
    suite = MapSuite(
        task_id=raw["task_id"].strip(),
        statement=raw["statement"].strip(),
        generator_version=raw["generator_version"],
        cases=tuple(cases),
    )
    for agent_count in {case.agent_count for case in suite.cases}:
        training = [case for case in suite.training_cases if case.agent_count == agent_count]
        evaluation = [case for case in suite.evaluation_cases if case.agent_count == agent_count]
        displayed = [case for case in evaluation if case.display]
        if len(training) != 1:
            raise MapfDataError(f"agent count {agent_count} must have exactly one training case")
        if len(evaluation) < 2:
            raise MapfDataError(
                f"agent count {agent_count} must have at least two evaluation cases"
            )
        if len(displayed) != 1:
            raise MapfDataError(f"agent count {agent_count} must have exactly one display case")
    if len(suite.training_cases) != len(suite.display_cases):
        raise MapfDataError("training and displayed scale families must match")
    return suite


def _lcg(seed: int) -> Iterator[float]:
    state = seed & 0xFFFFFFFF
    while True:
        state = (1664525 * state + 1013904223) & 0xFFFFFFFF
        yield state / 4294967296.0


def _shuffle(values: list[Cell], random_values: Iterator[float]) -> None:
    for index in range(len(values) - 1, 0, -1):
        swap_index = int(next(random_values) * (index + 1))
        values[index], values[swap_index] = values[swap_index], values[index]


def _warehouse_obstacles(case: GridCase) -> frozenset[Cell]:
    spacing = 5 + case.seed % 2
    cross_spacing = 9 + (case.seed // 3) % 4
    x_offset = 3 + (case.seed // 11) % spacing
    y_offset = (case.seed // 17) % cross_spacing
    obstacles: set[Cell] = set()
    for shelf_x in range(x_offset, case.width - 3, spacing):
        for x in (shelf_x, shelf_x + 1):
            if x >= case.width - 2:
                continue
            for y in range(2, case.height - 2):
                cross_position = (y - y_offset) % cross_spacing
                if cross_position in {0, 1}:
                    continue
                obstacles.add((x, y))
    return frozenset(obstacles)


def _reachable_cells(case: GridCase, obstacles: frozenset[Cell]) -> frozenset[Cell]:
    free = {
        (x, y) for y in range(case.height) for x in range(case.width) if (x, y) not in obstacles
    }
    start = next(iter(free))
    reached = {start}
    frontier = [start]
    while frontier:
        x, y = frontier.pop()
        for delta_x, delta_y in MOVES.values():
            neighbor = x + delta_x, y + delta_y
            if (
                0 <= neighbor[0] < case.width
                and 0 <= neighbor[1] < case.height
                and neighbor in free
                and neighbor not in reached
            ):
                reached.add(neighbor)
                frontier.append(neighbor)
    return frozenset(reached)


def generate_instance(case: GridCase) -> WarehouseInstance:
    """Generate one deterministic, connected, bidirectional warehouse flow."""

    random_values = _lcg(case.seed)
    obstacles = _warehouse_obstacles(case)
    reachable = _reachable_cells(case, obstacles)
    free_count = case.width * case.height - len(obstacles)
    if len(reachable) != free_count:
        raise RuntimeError(f"generator {GENERATOR_VERSION} produced a disconnected grid")

    left_limit = case.width // 3
    right_limit = case.width - 1 - left_limit
    left = [cell for cell in reachable if cell[0] <= left_limit]
    right = [cell for cell in reachable if cell[0] >= right_limit]
    _shuffle(left, random_values)
    _shuffle(right, random_values)
    if len(left) < case.agent_count or len(right) < case.agent_count:
        raise RuntimeError(f"generator {GENERATOR_VERSION} lacks endpoint capacity for {case.id}")

    left_to_right = (case.agent_count + 1) // 2
    right_to_left = case.agent_count - left_to_right
    left_starts = left[:left_to_right]
    left_goals = left[left_to_right : left_to_right + right_to_left]
    right_starts = right[:right_to_left]
    right_goals = right[right_to_left : right_to_left + left_to_right]
    _shuffle(left_goals, random_values)
    _shuffle(right_goals, random_values)
    agents = tuple(
        Agent(start=start, goal=goal)
        for start, goal in zip(
            left_starts + right_starts,
            right_goals + left_goals,
            strict=True,
        )
    )
    starts = {agent.start for agent in agents}
    goals = {agent.goal for agent in agents}
    if len(agents) != case.agent_count or len(starts) != len(agents):
        raise RuntimeError(f"generator {GENERATOR_VERSION} produced duplicate starts")
    if len(goals) != len(agents) or starts.intersection(goals):
        raise RuntimeError(f"generator {GENERATOR_VERSION} produced overlapping endpoints")
    return WarehouseInstance(case=case, obstacles=obstacles, agents=agents)


def _arrival_time(positions: list[Cell], goal: Cell, max_steps: int) -> int:
    if positions[-1] != goal:
        return max_steps
    last_non_goal = -1
    for time, position in enumerate(positions):
        if position != goal:
            last_non_goal = time
    return last_non_goal + 1


def score_plan(
    instance: WarehouseInstance,
    *,
    iteration: int,
    label: str,
    paths: tuple[str, ...],
) -> ScoredPlan:
    """Simulate simultaneous moves and retain graded infeasibility diagnostics."""

    case = instance.case
    positions = [agent.start for agent in instance.agents]
    histories = [[position] for position in positions]
    invalid_moves = 0
    vertex_collisions = 0
    edge_swaps = 0
    move_steps = 0
    wait_steps = 0
    samples: list[CollisionSample] = []
    horizon = max((len(path) for path in paths), default=0)
    for time in range(1, horizon + 1):
        previous = positions
        current: list[Cell] = []
        for index, position in enumerate(previous):
            move = paths[index][time - 1] if time <= len(paths[index]) else "W"
            delta_x, delta_y = MOVES[move]
            proposed = position[0] + delta_x, position[1] + delta_y
            if (
                not 0 <= proposed[0] < case.width
                or not 0 <= proposed[1] < case.height
                or proposed in instance.obstacles
            ):
                invalid_moves += 1
                proposed = position
            if proposed == position:
                wait_steps += 1
            else:
                move_steps += 1
            current.append(proposed)

        occupants: dict[Cell, list[int]] = defaultdict(list)
        for index, position in enumerate(current):
            occupants[position].append(index)
        for cell, indices in occupants.items():
            if len(indices) < 2:
                continue
            vertex_collisions += len(indices) * (len(indices) - 1) // 2
            if len(samples) < 48:
                samples.append(CollisionSample(time, "vertex", (cell,)))

        movements: dict[tuple[Cell, Cell], int] = defaultdict(int)
        for before, after in zip(previous, current, strict=True):
            if before != after:
                movements[(before, after)] += 1
        for (before, after), count in movements.items():
            if before >= after:
                continue
            reverse_count = movements.get((after, before), 0)
            if reverse_count:
                edge_swaps += count * reverse_count
                if len(samples) < 48:
                    samples.append(CollisionSample(time, "edge-swap", (before, after)))

        positions = current
        for history, position in zip(histories, positions, strict=True):
            history.append(position)

    unfinished_agents = sum(
        position != agent.goal for position, agent in zip(positions, instance.agents, strict=True)
    )
    arrivals = [
        _arrival_time(history, agent.goal, case.max_steps)
        for history, agent in zip(histories, instance.agents, strict=True)
    ]
    lower_bounds = [
        abs(agent.start[0] - agent.goal[0]) + abs(agent.start[1] - agent.goal[1])
        for agent in instance.agents
    ]
    return ScoredPlan(
        iteration=iteration,
        label=label,
        paths=paths,
        invalid_moves=invalid_moves,
        unfinished_agents=unfinished_agents,
        vertex_collisions=vertex_collisions,
        edge_swaps=edge_swaps,
        makespan=max(arrivals, default=0),
        total_cost=sum(arrivals),
        move_steps=move_steps,
        wait_steps=wait_steps,
        lower_bound_makespan=max(lower_bounds, default=1),
        lower_bound_total_cost=max(sum(lower_bounds), 1),
        collision_samples=tuple(samples),
    )


def parse_and_score_candidate(
    cases: tuple[GridCase, ...],
    payload: object,
    *,
    iteration: int,
) -> tuple[str, dict[str, ScoredPlan]]:
    """Strictly parse planner paths, then simulate every requested case."""

    if not isinstance(payload, dict) or set(payload) != {"algorithm", "cases"}:
        raise MapfDataError("planner output fields must be exactly 'algorithm' and 'cases'")
    algorithm = payload["algorithm"]
    if not isinstance(algorithm, str) or not algorithm.strip():
        raise MapfDataError("planner output algorithm must be a non-empty string")
    raw_cases = payload["cases"]
    if not isinstance(raw_cases, list) or len(raw_cases) != len(cases):
        raise MapfDataError("planner output must contain every requested case exactly once")

    expected = {case.id: case for case in cases}
    scored: dict[str, ScoredPlan] = {}
    for index, raw_case in enumerate(raw_cases):
        where = f"cases[{index}]"
        if not isinstance(raw_case, dict) or set(raw_case) != {"id", "paths"}:
            raise MapfDataError(f"{where} fields must be exactly ['id', 'paths']")
        case_id = raw_case["id"]
        if not isinstance(case_id, str) or case_id not in expected or case_id in scored:
            raise MapfDataError(f"unknown or duplicate planner case id {case_id!r}")
        case = expected[case_id]
        raw_paths = raw_case["paths"]
        if not isinstance(raw_paths, list) or len(raw_paths) != case.agent_count:
            raise MapfDataError(f"{where}.paths must contain exactly {case.agent_count} strings")
        paths: list[str] = []
        for path_index, raw_path in enumerate(raw_paths):
            path_where = f"{where}.paths[{path_index}]"
            if not isinstance(raw_path, str):
                raise MapfDataError(f"{path_where} must be a string")
            if len(raw_path) > case.max_steps:
                raise MapfDataError(
                    f"{path_where} has {len(raw_path)} steps; maximum is {case.max_steps}"
                )
            unknown = set(raw_path).difference(MOVES)
            if unknown:
                raise MapfDataError(f"{path_where} contains unknown moves {sorted(unknown)}")
            paths.append(raw_path)
        instance = generate_instance(case)
        scored[case.id] = score_plan(
            instance,
            iteration=iteration,
            label=algorithm.strip(),
            paths=tuple(paths),
        )
    return algorithm.strip(), scored


def candidate_status(candidate: ScoredPlan, best: ScoredPlan | None) -> str:
    if best is None or candidate.quality_key < best.quality_key:
        return "improved"
    if candidate.quality_key > best.quality_key:
        return "regressed"
    return "matched-best"


def _plan_payload(plan: ScoredPlan) -> dict[str, Any]:
    return {
        "paths": list(plan.paths),
        "feasible": plan.feasible,
        "invalid_moves": plan.invalid_moves,
        "unfinished_agents": plan.unfinished_agents,
        "vertex_collisions": plan.vertex_collisions,
        "edge_swaps": plan.edge_swaps,
        "collisions": plan.collisions,
        "makespan": plan.makespan,
        "total_cost": plan.total_cost,
        "makespan_ratio": plan.makespan / plan.lower_bound_makespan,
        "total_cost_ratio": plan.total_cost / plan.lower_bound_total_cost,
        "move_steps": plan.move_steps,
        "wait_steps": plan.wait_steps,
        "collision_samples": [
            {
                "time": sample.time,
                "kind": sample.kind,
                "cells": [list(cell) for cell in sample.cells],
            }
            for sample in plan.collision_samples
        ],
    }


def _aggregate_plans(plans: tuple[ScoredPlan, ...]) -> dict[str, Any]:
    feasible = tuple(plan for plan in plans if plan.feasible)
    return {
        "case_count": len(plans),
        "feasible_cases": len(feasible),
        "invalid_moves": sum(plan.invalid_moves for plan in plans),
        "unfinished_agents": sum(plan.unfinished_agents for plan in plans),
        "vertex_collisions": sum(plan.vertex_collisions for plan in plans),
        "edge_swaps": sum(plan.edge_swaps for plan in plans),
        "collisions": sum(plan.collisions for plan in plans),
        "mean_makespan_ratio": (
            math.fsum(plan.makespan / plan.lower_bound_makespan for plan in feasible)
            / len(feasible)
            if feasible
            else None
        ),
        "mean_total_cost_ratio": (
            math.fsum(plan.total_cost / plan.lower_bound_total_cost for plan in feasible)
            / len(feasible)
            if feasible
            else None
        ),
    }


def _aggregate_key(aggregate: dict[str, Any]) -> tuple[float, ...]:
    return (
        float(aggregate["invalid_moves"]),
        float(aggregate["unfinished_agents"]),
        float(aggregate["collisions"]),
        float(aggregate["mean_makespan_ratio"] or math.inf),
        float(aggregate["mean_total_cost_ratio"] or math.inf),
    )


def demo_payload(
    suite: MapSuite,
    *,
    rounds: tuple[OptimizationRound, ...],
    provenance: dict[str, Any],
) -> dict[str, Any]:
    """Build the measured schema consumed by the MAPF Canvas replay."""

    expected_iterations = tuple(range(1, len(rounds) + 1))
    if tuple(round_.iteration for round_ in rounds) != expected_iterations:
        raise MapfDataError("optimization rounds must be consecutive and start at one")
    cases = []
    for case in suite.display_cases:
        family = tuple(
            candidate
            for candidate in suite.evaluation_cases
            if candidate.agent_count == case.agent_count
        )
        instance = generate_instance(case)
        frames: list[dict[str, Any]] = [
            {
                "iteration": 0,
                "status": "unanswered",
                "phase": "unanswered",
                "representative_status": "unanswered",
                "candidate": None,
                "best": None,
                "aggregate": None,
                "aggregate_best": None,
            }
        ]
        previous_best_key: tuple[float, ...] | None = None
        for round_ in rounds:
            results_by_id = {item.case_id: item for item in round_.cases}
            if any(candidate.id not in results_by_id for candidate in family):
                raise MapfDataError(
                    f"round {round_.iteration} is missing cases for {case.agent_count} agents"
                )
            family_results = tuple(results_by_id[candidate.id] for candidate in family)
            result = results_by_id[case.id]
            raw_plans = tuple(
                item.candidate for item in family_results if item.candidate is not None
            )
            best_plans = tuple(item.best for item in family_results if item.best is not None)
            aggregate = (
                _aggregate_plans(raw_plans) if len(raw_plans) == len(family_results) else None
            )
            aggregate_best = (
                _aggregate_plans(best_plans) if len(best_plans) == len(family_results) else None
            )
            best_key = None if aggregate_best is None else _aggregate_key(aggregate_best)
            if aggregate is None:
                status = "invalid"
                phase = "invalid"
            elif previous_best_key is None or (
                best_key is not None and best_key < previous_best_key
            ):
                status = "improved"
                phase = (
                    "feasible"
                    if aggregate["feasible_cases"] == aggregate["case_count"]
                    else "conflicted"
                )
            elif _aggregate_key(aggregate) > previous_best_key:
                status = "regressed"
                phase = (
                    "feasible"
                    if aggregate["feasible_cases"] == aggregate["case_count"]
                    else "conflicted"
                )
            else:
                status = "matched-best"
                phase = (
                    "feasible"
                    if aggregate["feasible_cases"] == aggregate["case_count"]
                    else "conflicted"
                )
            if best_key is not None and (previous_best_key is None or best_key < previous_best_key):
                previous_best_key = best_key
            frames.append(
                {
                    "iteration": round_.iteration,
                    "status": status,
                    "phase": phase,
                    "representative_status": result.status,
                    "candidate": (
                        None if result.candidate is None else _plan_payload(result.candidate)
                    ),
                    "best": None if result.best is None else _plan_payload(result.best),
                    "aggregate": aggregate,
                    "aggregate_best": aggregate_best,
                }
            )
        cases.append(
            {
                "id": case.id,
                "agent_count": case.agent_count,
                "width": case.width,
                "height": case.height,
                "max_steps": case.max_steps,
                "evaluation_case_count": len(family),
                "obstacles": [list(cell) for cell in sorted(instance.obstacles)],
                "agents": [
                    {"start": list(agent.start), "goal": list(agent.goal)}
                    for agent in instance.agents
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
            "objective": "lexicographic_mapf",
            "training_case_count": len(suite.training_cases),
            "evaluation_case_count": len(suite.evaluation_cases),
        },
        "run": {
            "algorithm": rounds[-1].algorithm if rounds else "no submitted solution",
            "iterations": [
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
            ],
            **provenance,
        },
        "cases": cases,
    }


def write_demo_javascript(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    path.write_text(f"window.MAPF_SCALE_RUN={encoded};\n", encoding="utf-8")


def _score_command(arguments: argparse.Namespace) -> int:
    suite = load_suite(arguments.instance)
    try:
        payload = json.loads(arguments.candidate.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise MapfDataError(f"candidate is not valid JSON: {exc}") from exc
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
                        **_plan_payload(scored[case.id]),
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
    score = subparsers.add_parser("score", help="recompute one planner candidate")
    score.add_argument("--instance", type=Path, required=True)
    score.add_argument("--candidate", type=Path, required=True)
    score.set_defaults(handler=_score_command)
    return parser


def main() -> int:
    arguments = _argument_parser().parse_args()
    try:
        return int(arguments.handler(arguments))
    except (MapfDataError, OSError) as exc:
        print(f"evaluation failed: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
